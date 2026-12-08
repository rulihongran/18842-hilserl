#!/usr/bin/env python
"""HIL-SERL actor for the residual env: LeRobot 0.6.1 `lerobot.rl.actor` with our env patched in.

    python ~/18842-hilserl/run_actor.py --config_path=~/18842-hilserl/configs/train_residual_sac.json \
        --residual_config=~/18842-hilserl/configs/residual_env.json --output_dir=<actor log dir>

Patches (in memory, LeRobot is not modified), all on names bound inside `lerobot.rl.actor`:
  make_robot_env                    -> ResidualSO101Env (robot + Diffusion base + leader intervention + keys)
  make_processors                   -> observation pipeline (images crop/resize, batch, device) and a pass-through
                                       action pipeline (no LeRobot teleop: the env handles the leader itself)
  step_env_and_process_transition   -> stores the EXECUTED residual and the intervention flag from the env
  push_transitions_to_transport_queue -> drops the whole episode when it was ended with `r` (discard)
"""

from __future__ import annotations

import logging
import sys

# Learner and actor run on the same CPU: with torch's default (one thread per core) in both, the threads fight
# and Diffusion went from ~1 ms to 60-170 ms per tick. Must be set before torch is imported.
import os  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

import lerobot.rl.actor as A  # noqa: E402
from lerobot.processor import (  # noqa: E402
    AddBatchDimensionProcessorStep,
    DataProcessorPipeline,
    DeviceProcessorStep,
    ImageCropResizeProcessorStep,
    ProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    identity_transition,
)
from lerobot.teleoperators.utils import TeleopEvents  # noqa: E402

from residual_env import ResidualEnvConfig, ResidualSO101Env  # noqa: E402
from keys import pop_control_arg  # noqa: E402
from residual_init import set_init_std_from_argv, wrap_make_policy  # noqa: E402

log = logging.getLogger("run_actor")


def _pop_arg(name: str) -> str | None:
    for i, arg in enumerate(sys.argv):
        if arg.startswith(f"--{name}="):
            sys.argv.pop(i)
            return str(Path(arg.split("=", 1)[1]).expanduser())
    return None


RESIDUAL_CONFIG = _pop_arg("residual_config")
PLACE_CONFIG = _pop_arg("place_config")  # given -> hybrid SAC placing env (no base policy, discrete gripper)
DSRL_CONFIG = _pop_arg("dsrl_config")  # given -> DSRL env (SAC picks the Diffusion noise) instead of residual
CONTROL = pop_control_arg(sys.argv)  # --control=keyboard|ps5 overrides the env config's "control"
set_init_std_from_argv()
ENV: ResidualSO101Env | None = None


@dataclass
class ResidualActionPassThrough(ProcessorStep):
    """Action pipeline: keep the policy action, mark it as the executed action (the env overwrites it after the
    step with what really ran), and clear reward / done carried over from the previous transition."""

    def __call__(self, transition):
        t = transition.copy()
        comp = dict(t.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        comp["teleop_action"] = t[TransitionKey.ACTION]
        t[TransitionKey.COMPLEMENTARY_DATA] = comp
        t[TransitionKey.REWARD] = 0.0
        t[TransitionKey.DONE] = False
        t[TransitionKey.TRUNCATED] = False
        t[TransitionKey.INFO] = {}
        return t

    def transform_features(self, features):
        return features


def _with_control(env_cfg):
    if CONTROL:
        env_cfg.control = CONTROL
    return env_cfg


def make_robot_env(cfg):
    global ENV
    if PLACE_CONFIG:
        from place_env import PlaceEnvConfig, PlaceSO101Env

        ENV = PlaceSO101Env(_with_control(PlaceEnvConfig.load(PLACE_CONFIG)))
    elif DSRL_CONFIG:
        from dsrl_env import DSRLEnvConfig, DSRLSO101Env

        ENV = DSRLSO101Env(_with_control(DSRLEnvConfig.load(DSRL_CONFIG)))
    else:
        ENV = ResidualSO101Env(_with_control(ResidualEnvConfig.load(RESIDUAL_CONFIG)))
    if SHUTDOWN is not None:
        ENV.should_stop = SHUTDOWN.is_set
    return ENV, None


def make_processors(env, teleop_device, cfg, device="cpu"):
    ip = cfg.processor.image_preprocessing
    env_steps = [VanillaObservationProcessorStep()]
    # the env already resizes with OpenCV (cfg.obs_image_size); LeRobot's CPU resize is only used for a crop
    if ip is not None and ip.crop_params_dict and getattr(env, "cfg", None) is not None:
        env.cfg.obs_image_size = 0  # a crop needs the full-size image: let LeRobot crop + resize
    env_resizes = bool(getattr(getattr(env, "cfg", None), "obs_image_size", 0))
    if ip is not None and (ip.crop_params_dict or (ip.resize_size and not env_resizes)):
        env_steps.append(ImageCropResizeProcessorStep(crop_params_dict=ip.crop_params_dict,
                                                      resize_size=ip.resize_size))
    env_steps += [AddBatchDimensionProcessorStep(), DeviceProcessorStep(device=device)]
    return (
        DataProcessorPipeline(steps=env_steps, to_transition=identity_transition, to_output=identity_transition),
        DataProcessorPipeline(steps=[ResidualActionPassThrough()], to_transition=identity_transition,
                              to_output=identity_transition),
    )


_orig_step = A.step_env_and_process_transition


def step_env_and_process_transition(env, transition, action, env_processor, action_processor):
    new_t = _orig_step(env=env, transition=transition, action=action, env_processor=env_processor,
                       action_processor=action_processor)
    info = env.last_info
    comp = dict(new_t[TransitionKey.COMPLEMENTARY_DATA] or {})
    comp["teleop_action"] = torch.as_tensor(info["executed_action"], dtype=torch.float32)
    if "discrete_penalty" in info:  # place env: gripper switch penalty for the discrete critic
        comp["discrete_penalty"] = float(info["discrete_penalty"])
    new_t[TransitionKey.COMPLEMENTARY_DATA] = comp
    new_info = dict(new_t[TransitionKey.INFO] or {})
    new_info[TeleopEvents.IS_INTERVENTION] = bool(info["is_intervention"])
    new_t[TransitionKey.INFO] = new_info
    return new_t


_orig_push = A.push_transitions_to_transport_queue


def push_transitions_to_transport_queue(transitions, transitions_queue):
    if ENV is not None and ENV.discard_episode:
        log.warning("episode %d DISCARDED: %d transitions not sent to the learner", ENV.episode, len(transitions))
        return
    n_int = sum(bool(t["complementary_info"].get("is_intervention")) for t in transitions)
    log.info("episode %d: sending %d transitions (%d with intervention)", ENV.episode if ENV else -1,
             len(transitions), n_int)
    _orig_push(transitions, transitions_queue)


_orig_act = A.act_with_policy


def act_with_policy(cfg, shutdown_event, *args, **kwargs):
    """Give the env LeRobot's shutdown event (Ctrl+C) so reset() stops waiting for ENTER."""
    global SHUTDOWN
    SHUTDOWN = shutdown_event
    return _orig_act(cfg, shutdown_event, *args, **kwargs)


SHUTDOWN = None
A.act_with_policy = act_with_policy
A.make_policy = wrap_make_policy(A.make_policy)
A.make_robot_env = make_robot_env
A.make_processors = make_processors
A.step_env_and_process_transition = step_env_and_process_transition
A.push_transitions_to_transport_queue = push_transitions_to_transport_queue


if __name__ == "__main__":
    import os

    code = 0
    try:
        A.actor_cli()
    except BaseException:  # noqa: BLE001
        code = 1
        logging.exception("actor stopped with an error")
    finally:
        if ENV is not None:
            ENV.close()  # follower back home, torque off on both arms (verified)
        # LeRobot's gRPC sender/receiver threads can block interpreter exit for a long time; the arms are safe
        # now, so exit the process right away.
        logging.shutdown()
        os._exit(code)
