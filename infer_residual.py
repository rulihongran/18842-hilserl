#!/usr/bin/env python
"""Run a trained residual SAC checkpoint on the arm: no learner, no training, nothing sent anywhere.

Same env as training (residual_env.py, e.g. configs/residual_grasp_env.json: Diffusion grasps, then the residual
places). The SAC action is DETERMINISTIC by default: a = tanh(mean) (no exploration noise), like a deployment.

    python ~/18842-hilserl/infer_residual.py \\
        --checkpoint=~/vials/outputs/hilserl_residual_v1/learner_10/checkpoints/0006000 \\
        --residual_config=~/18842-hilserl/configs/residual_grasp_env.json --control=ps5 --episodes=10

    --checkpoint=none   a = 0 (plain Diffusion), as a baseline with the same env / grasp phase
    --stochastic        sample a = tanh(mean + std * eps) as during training

Buttons as in training (PS5): SQUARE start, R2 grasp done, O success, X failure, R1 discard, L1 takeover,
TRIANGLE quit. Episodes with a takeover are counted separately (not as autonomous successes).
Results: <output_dir>/episodes.csv and a summary at the end (also in <output_dir>/infer.log).
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from residual_env import ResidualEnvConfig, ResidualSO101Env  # noqa: E402

log = logging.getLogger("infer")


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True,
                   help="learner checkpoint dir (…/checkpoints/0006000) or its pretrained_model; 'none' = a = 0")
    p.add_argument("--residual_config", default=str(here / "configs/residual_grasp_env.json"))
    p.add_argument("--control", choices=("keyboard", "ps5"), default=None, help="overrides the config's control")
    p.add_argument("--episodes", type=int, default=10, help="stop after this many finished (not discarded) episodes")
    p.add_argument("--stochastic", action="store_true", help="sample the action (training behaviour)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", default=None,
                   help="default: ~/vials/outputs/hilserl_residual_v1/infer_<checkpoint>_<HHMMSS>")
    return p.parse_args()


class ResidualPolicy:
    """SAC actor from a learner checkpoint, with the same observation pipeline as run_actor.py."""

    def __init__(self, path: Path, device: str, stochastic: bool):
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.processor import (AddBatchDimensionProcessorStep, DataProcessorPipeline, DeviceProcessorStep,
                                       VanillaObservationProcessorStep, identity_transition)

        if (path / "pretrained_model").is_dir():
            path = path / "pretrained_model"
        cfg = PreTrainedConfig.from_pretrained(str(path))
        cfg.pretrained_path = str(path)
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(str(path), config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": device}})
        self.input_keys = set(cfg.input_features)
        # run_actor.make_processors without a crop (the env resizes to 128 with OpenCV)
        self.env_proc = DataProcessorPipeline(
            steps=[VanillaObservationProcessorStep(), AddBatchDimensionProcessorStep(), DeviceProcessorStep(device)],
            to_transition=identity_transition, to_output=identity_transition)
        self.stochastic = stochastic
        log.info("SAC actor loaded from %s (%s, %s)", path, device, "stochastic" if stochastic else "deterministic")

    @torch.no_grad()
    def __call__(self, raw_obs: dict) -> np.ndarray:
        from lerobot.processor import TransitionKey, create_transition

        t = self.env_proc(data=create_transition(observation=raw_obs))
        obs = {k: v for k, v in t[TransitionKey.OBSERVATION].items() if k in self.input_keys}
        obs = self.pre.process_observation(obs)
        actor = self.policy.actor
        feats = actor.encoder.get_cached_image_features(obs) if actor.encoder.has_images else None
        sampled, _, means = actor(obs, feats)
        a = sampled if self.stochastic else torch.tanh(means)
        a = self.post.process_action(a)
        return a.squeeze(0).float().cpu().numpy()


def main():
    a = parse_args()
    ck = None if a.checkpoint.lower() == "none" else Path(a.checkpoint).expanduser()
    if ck is not None and ck.name == "pretrained_model":
        ck = ck.parent
    tag = "diffusion" if ck is None else f"{ck.parent.parent.name}_{ck.name}"  # e.g. learner_10_0006000
    out = Path(a.output_dir).expanduser() if a.output_dir else (
        Path.home() / "vials/outputs/hilserl_residual_v1" / f"infer_{tag}_{time.strftime('%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        force=True, handlers=[logging.StreamHandler(), logging.FileHandler(out / "infer.log")])
    log.info("checkpoint %s -> results in %s", a.checkpoint, out)

    policy = None if ck is None else ResidualPolicy(ck, a.device, a.stochastic)  # load before the arm connects
    cfg = ResidualEnvConfig.load(str(Path(a.residual_config).expanduser()))
    if a.control:
        cfg.control = a.control
    env = ResidualSO101Env(cfg)

    stop = {"flag": False}

    def on_sigint(*_):
        if stop["flag"]:
            return
        stop["flag"] = True
        log.warning("Ctrl+C: stopping after cleanup (do not press again)")

    signal.signal(signal.SIGINT, on_sigint)
    env.should_stop = lambda: stop["flag"]

    rows, done = [], 0
    f = open(out / "episodes.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["episode", "outcome", "takeover", "steps", "steps_human", "seconds", "mean_abs_a"])
    try:
        while done < a.episodes and not stop["flag"] and not env.quit_requested:
            obs, _ = env.reset()
            if stop["flag"]:
                break
            steps = human = 0
            abs_a = []
            t0 = time.perf_counter()
            while True:
                act = np.zeros(6, dtype=np.float32) if policy is None else policy(obs)
                obs, r, term, trunc, info = env.step(act)
                steps += 1
                human += int(info["is_intervention"])
                if not info["is_intervention"]:
                    abs_a.append(np.abs(info["executed_action"]).mean())
                if term or trunc or stop["flag"]:
                    break
            if stop["flag"] and not term:
                log.info("episode %d interrupted, not counted", env.episode)
                break
            outcome = ("discard" if info["discard"] else "success" if info["success"]
                       else "failure")
            row = [env.episode, outcome, int(human > 0), steps, human, round(time.perf_counter() - t0, 1),
                   round(float(np.mean(abs_a)), 3) if abs_a else ""]
            w.writerow(row)
            f.flush()
            rows.append(row)
            if outcome != "discard":
                done += 1
            c = [r for r in rows if r[1] != "discard"]
            log.info("episode %d: %s%s  | so far: autonomous success %d/%d (%d/%d counted)", env.episode,
                     outcome.upper(), " WITH TAKEOVER" if human else "",
                     sum(1 for r in c if r[1] == "success" and not r[2]), len(c), done, a.episodes)
    finally:
        f.close()
        env.close()
        counted = [r for r in rows if r[1] != "discard"]
        n = len(counted)
        auto = sum(1 for r in counted if r[1] == "success" and not r[2])
        succ = sum(1 for r in counted if r[1] == "success")
        took = sum(1 for r in counted if r[2])
        summary = (f"SUMMARY {tag} ({'stochastic' if a.stochastic else 'deterministic'}): {n} episodes, "
                   f"autonomous success (no takeover) {auto}/{n}"
                   + (f" = {auto / n:.0%}" if n else "")
                   + f", success incl. takeover {succ}/{n}, episodes with takeover {took}")
        log.info(summary)
        log.info("per-episode results: %s", out / "episodes.csv")
        os._exit(0)  # gamepad reader thread


if __name__ == "__main__":
    main()
