#!/usr/bin/env python
"""Dry run of the residual env on the arm: residual = 0 (pure Diffusion), no learner, no training.
Checks keys (s / esc / r / space / enter / q), leader takeover / hand-back, episode timing and reset.

    python ~/18842-hilserl/dry_run.py --residual_config=~/18842-hilserl/configs/residual_env.json --episodes=3
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from residual_env import ResidualEnvConfig, ResidualSO101Env  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--residual_config", default=str(Path(__file__).resolve().parent / "configs/residual_env.json"),
                   help="configs/residual_grasp_env.json = with the grasp phase (Diffusion grasps, then a = 0)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--control", choices=("keyboard", "ps5"), default=None, help="overrides the config's control")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        force=True)  # an import configures logging first; without force nothing is shown
    cfg = ResidualEnvConfig.load(str(Path(a.residual_config).expanduser()))
    if a.control:
        cfg.control = a.control
    env = ResidualSO101Env(cfg)
    summary = []
    try:
        for _ in range(a.episodes):
            env.reset()
            steps = human = 0
            reward = 0.0
            while True:
                _, r, term, trunc, info = env.step(np.zeros(6, dtype=np.float32))
                steps += 1
                reward += r
                human += int(info["is_intervention"])
                if term or trunc:
                    break
            summary.append((env.episode, steps, human, reward, "DISCARD" if info["discard"] else ""))
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    print("\nepisode  steps  steps-with-intervention  reward")
    for ep, st, hu, rw, d in summary:
        print(f"{ep:7d}  {st:5d}  {hu:23d}  {rw:6.1f}  {d}")


if __name__ == "__main__":
    main()
