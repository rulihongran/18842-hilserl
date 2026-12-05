#!/usr/bin/env python
"""Turn the placing demos (collect_place_demos.py, raw npz) into hybrid-SAC transitions for the learner's human
(intervention / "offline") buffer.

Labels, same convention as place_env.py:
    arm      a[0:5] = clip((target_end - target_start) / step_scale, -1, 1)      (step_scale from the env config)
    gripper  a[5]   = 0 CLOSE / 1 STAY / 2 OPEN from the ABSOLUTE commanded gripper with hysteresis:
                      closed -> OPEN when cmd > open_above;  open -> CLOSE when cmd < close_below
    discrete_penalty = env gripper_penalty on a switch;  reward / done from the demo (1 on the last step if success)

    python place_demos.py                      # summary + labels check, writes <demos>/place_demos.pt
    python place_demos.py --open_above 18 --close_below 13

run_learner.py --demos=<file.pt> loads the file into the human buffer at start (see load_into()).
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("place_demos")
CLOSE, STAY, OPEN = 0, 1, 2
DEMOS = Path.home() / "vials/outputs/hilserl_place/demos"


def gripper_labels(cmd: np.ndarray, start: float, open_above: float, close_below: float):
    state = OPEN if start > open_above else CLOSE
    lab = np.full(len(cmd), STAY, np.int64)
    for t, g in enumerate(cmd):
        if state == CLOSE and g > open_above:
            lab[t], state = OPEN, OPEN
        elif state == OPEN and g < close_below:
            lab[t], state = CLOSE, CLOSE
    return lab


def convert(a):
    env = json.loads(Path(a.place_config).read_text())
    scale = np.asarray(env["step_scale"], np.float32)
    penalty = float(env.get("gripper_penalty", -0.02))
    files = sorted(glob.glob(str(Path(a.demos) / "ep_*.npz")))
    eps, n_clip, n_arm = [], 0, 0
    print(f"step_scale {scale.tolist()}  gripper: OPEN when cmd > {a.open_above}, CLOSE when cmd < {a.close_below}  "
          f"penalty {penalty}")
    for f in files:
        d = np.load(f)
        name = Path(f).stem
        if name in a.skip:
            print(f"{name}: skipped (--skip)")
            continue
        cmd = d["gripper_cmd"]
        lab = gripper_labels(cmd, float(d["target_start"][0, 5]), a.open_above, a.close_below)
        if (lab == OPEN).sum() == 0:
            print(f"{name}: SKIPPED, the gripper never opens (cmd {cmd.min():.1f}..{cmd.max():.1f})")
            continue
        raw = (d["target_end"][:, :5] - d["target_start"][:, :5]) / scale
        n_clip += int((np.abs(raw) > 1).sum())
        n_arm += raw.size
        arm = np.clip(raw, -1, 1).astype(np.float32)
        action = np.concatenate([arm, lab[:, None].astype(np.float32)], 1)
        pen = np.where(lab != STAY, penalty, 0.0).astype(np.float32)
        t_open = int(np.argmax(lab == OPEN))
        print(f"{name}: {len(cmd):3d} steps  success {bool(d['success'])}  OPEN at step {t_open} "
              f"(cmd {cmd[max(t_open - 1, 0)]:.1f} -> {cmd[t_open]:.1f})  CLOSE x{int((lab == CLOSE).sum())}")
        eps.append({"state": d["state"].astype(np.float32), "img_ego": d["img_ego"],
                    "img_external_D455": d["img_external_D455"], "action": action,
                    "reward": d["reward"].astype(np.float32), "done": d["done"].astype(bool), "penalty": pen,
                    "name": name})
    n = sum(len(e["action"]) for e in eps)
    print(f"\n{len(eps)} episodes, {n} transitions; arm labels clipped at +-1: {100 * n_clip / max(n_arm, 1):.1f}%")
    import torch

    out = Path(a.out) if a.out else Path(a.demos) / "place_demos.pt"
    torch.save({"episodes": eps, "step_scale": scale.tolist(), "open_above": a.open_above,
                "close_below": a.close_below, "penalty": penalty}, out)
    print(f"written {out}")


def load_into(buffer, path: str, device="cpu") -> int:
    """Add every demo transition to `buffer` (format of the actor's transitions, is_intervention True)."""
    import torch

    blob = torch.load(path, weights_only=False)
    n = 0
    for e in blob["episodes"]:
        T = len(e["action"])

        def obs(t):
            return {
                "observation.state": torch.as_tensor(e["state"][t]).unsqueeze(0),
                "observation.images.ego": torch.as_tensor(e["img_ego"][t]).permute(2, 0, 1).unsqueeze(0).float()
                / 255.0,
                "observation.images.external_D455": torch.as_tensor(e["img_external_D455"][t])
                .permute(2, 0, 1).unsqueeze(0).float() / 255.0,
            }

        cur = obs(0)
        for t in range(T):
            nxt = obs(t + 1)
            buffer.add(state=cur, action=torch.as_tensor(e["action"][t]).unsqueeze(0),
                       reward=float(e["reward"][t]), next_state=nxt, done=bool(e["done"][t]), truncated=False,
                       complementary_info={"discrete_penalty": torch.tensor([float(e["penalty"][t])]),
                                           "is_intervention": True})
            cur = nxt
            n += 1
    log.info("demos: %d transitions from %d episodes loaded from %s (step_scale %s, OPEN > %s, CLOSE < %s)", n,
             len(blob["episodes"]), path, blob["step_scale"], blob["open_above"], blob["close_below"])
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demos", default=str(DEMOS))
    p.add_argument("--place_config", default=str(Path(__file__).resolve().parent / "configs/place_env.json"))
    p.add_argument("--open_above", type=float, default=15.0)
    p.add_argument("--close_below", type=float, default=12.0)
    p.add_argument("--skip", nargs="*", default=[], help="episode names to leave out, e.g. ep_000")
    p.add_argument("--out", default="")
    convert(p.parse_args())
