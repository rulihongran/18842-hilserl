#!/usr/bin/env python
"""Collect human demonstrations of the PLACING task (vial in the gripper -> rack) for the hybrid-SAC human buffer.

Same reset pose as place_env.py (random near the calibrated ones, gripper open). As soon as the follower is there,
the leader holds its pose (torque on) until you hold it and press SPACE, then goes limp in your hand (torque off):
put the vial in and close the gripper with the leader, NOT recorded,
then press ENTER: recording starts. It stops when you press s / esc / r. Recorded at the RL rate (10 Hz = every 3rd tick of 30 Hz), same observation as the env (2 cameras 128x128 +
6 joints). The gripper is stored as ABSOLUTE values (commanded and measured); the open/close thresholds and the
arm action scale are chosen later, when the demos are converted into the learner's buffer.

    enter  START recording (after the reset, when you are ready)
    s      success: stop and save the episode (reward 1 on the last step)
    esc    failure: stop and save the episode (reward 0)
    r      discard: stop, do not save (before ENTER: skip to a new reset pose)
    q      quit after this episode (episode discarded if still running)
    Ctrl+C stop now (episode discarded), arm goes home, torque off

    conda activate hilserl
    source ~/Sim-to-Real-SO-101-Workshop/docker/env   (+ the CAMERA_* exports)
    python ~/18842-hilserl/collect_place_demos.py --episodes=20

Output: <out_dir>/ep_NNN.npz (one file per saved episode, numbering continues across runs), arrays:
    state        (T+1, 6)  measured joints at each RL step (last row = after the last step)
    img_ego, img_external_D455  (T+1, 128, 128, 3) uint8 RGB
    target_start (T, 6)    follower command at the start of the step (= end of the previous one)
    target_end   (T, 6)    follower command sent at the last tick of the step
    leader       (T, 6)    leader position read at the last tick of the step
    gripper_cmd  (T,)      absolute commanded gripper (= target_end[:, 5])
    gripper_pos  (T+1,)    absolute measured gripper (= state[:, 5])
    reward, done (T,)      reward 1 / done on the last step if success; done on the last step anyway
    reset_pose   (6,)      sampled reset pose (state[0] = where recording started);  success (bool);  fps (10)
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from place_env import JOINTS, PlaceEnvConfig, PlaceSO101Env  # noqa: E402

log = logging.getLogger("collect_place_demos")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--place_config", default=str(Path(__file__).resolve().parent / "configs/place_env.json"))
    p.add_argument("--out_dir", default=str(Path.home() / "vials/outputs/hilserl_place/demos"))
    p.add_argument("--episodes", type=int, default=20, help="stop after this many SAVED episodes")
    p.add_argument("--episode_s", type=float, default=40.0, help="timeout (s) -> saved as failure")
    p.add_argument("--auto_takeover", action="store_true",
                   help="also hand the leader over when a push is detected (default: only space)")
    p.add_argument("--mock", action="store_true", help="fake hardware (test only)")
    p.add_argument("--control", choices=("keyboard", "ps5"), default=None, help="overrides the config's control")
    return p.parse_args()


def check_leader_free(env):
    """Read back the leader torque; turn it off again if any motor still has it on."""
    if env.leader is None:
        return
    bus = env.leader.bus
    for i in range(3):
        on = [m for m, v in bus.sync_read("Torque_Enable", normalize=False, num_retry=3).items() if v]
        if not on:
            log.info("leader torque OFF (verified): move the leader")
            return
        log.warning("leader torque still on for %s, turning it off (try %d)", on, i + 1)
        env.leader.disable()
    log.error("leader torque could not be turned off: Ctrl+C and run python ~/18842-hilserl/torque_off.py /dev/ttyACM1")


def next_index(out: Path) -> int:
    ids = [int(f.stem.split("_")[1]) for f in out.glob("ep_*.npz") if f.stem.split("_")[1].isdigit()]
    return max(ids, default=-1) + 1


def main():
    a = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", force=True)
    cfg = PlaceEnvConfig.load(a.place_config)
    if a.control:
        cfg.control = a.control
    cfg.episode_s = a.episode_s
    # the leader holds its pose (torque on, mirroring the follower) until you grab it: a push is detected
    # (thresholds.json) or you press space -> torque off while you are holding it, so it does not fall
    cfg.intervention.auto_takeover = a.auto_takeover
    cfg.intervention.allow_handback = False
    if a.mock:
        cfg.mock, cfg.display = True, False
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "collect_config.json").write_text(json.dumps({"place_config": a.place_config, "episode_s": a.episode_s,
                                                         "joints": JOINTS}, indent=2))

    env = PlaceSO101Env(cfg)
    env.announce_running = False  # the env's "episode running" line does not apply here
    stop = {"flag": False}

    def on_sigint(*_):
        if not stop["flag"]:
            log.warning("Ctrl+C: stopping (episode discarded), arm goes home")
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_sigint)
    env.should_stop = lambda: stop["flag"]
    saved = 0
    n = cfg.ticks_per_step
    try:
        while saved < a.episodes and not stop["flag"] and not env.quit_requested:
            reset_pose = env.move_to_reset_pose()  # gripper open, leader mirroring
            if stop["flag"] or env.quit_requested:
                break
            env.episode += 1
            env.target = reset_pose.copy()
            sent = reset_pose.copy()
            env._deadline = None

            def ticks(start, force_takeover=False):
                """One RL step at 30 Hz. Leader holding (POLICY): follower holds `start`, leader mirrors it.
                Grabbed (push detected / space) -> leader torque off, follower follows the leader."""
                nonlocal sent
                lp = None
                for _ in range(n):
                    toggle = env.keys.take("toggle") or force_takeover
                    force_takeover = False
                    info = env.li.pre_tick(manual_toggle=toggle and env.li.state == "POLICY")
                    if info["takeover"]:
                        check_leader_free(env)
                    lp_d = info["leader_pos"]
                    lp = np.array([lp_d[m] for m in JOINTS], dtype=np.float32)
                    sent = env._send(lp) if info["state"] == "HUMAN" else env._send(start)
                    env.li.post_tick(dict(zip(JOINTS, sent.tolist())))
                    env._tick_wait()
                return lp

            # 1. free teleop, NOT recording, until ENTER
            env.keys.clear()
            k = env.keys.label
            print(f"\n=== episode {env.episode}: NOT recording. HOLD the leader and press {k('toggle')} (torque off), "
                  f"put the vial in, close the gripper with the leader. {k('enter')} = START recording, "
                  f"{k('discard')} = new reset pose, {k('quit')} = quit ===", flush=True)
            begin, k = None, 0
            while begin is None:
                ticks(sent.copy())
                k += 1
                if env._viz:
                    env._display(env._obs_raw(), sent=sent, intervention=float(env.li.state == "HUMAN"))
                if stop["flag"]:
                    begin = "stop"
                elif env.keys.take("enter"):
                    if env.li.state == "POLICY":
                        print(f"    leader still holding: hold it and press {k('toggle')} first, then {k('enter')}",
                              flush=True)
                    else:
                        begin = "go"
                elif env.keys.take("discard"):
                    begin = "skip"
                elif env.keys.take("quit"):
                    env.quit_requested, begin = True, "quit"
            if begin != "go":
                log.warning("episode %d: %s before recording started, nothing saved", env.episode, begin)
                env.keys.clear()
                continue

            # 2. recording until s / esc / r / timeout
            env.keys.clear()
            obs = env._make_obs(env._obs_raw())
            states, ego, ext = [obs["agent_pos"]], [obs["pixels"]["ego"]], [obs["pixels"]["external_D455"]]
            t_start, t_end, leader = [], [], []
            end = None
            env.ep_start = time.perf_counter()
            log.info("episode %d: RECORDING", env.episode)
            print(f"=== episode {env.episode}: RECORDING. {k('success')} = stop+save success, "
                  f"{k('failure')} = stop+save failure, {k('discard')} = stop+discard ===", flush=True)
            while end is None:
                start = sent.copy()
                lp = ticks(start)
                raw = env._obs_raw()
                o = env._make_obs(raw)
                states.append(o["agent_pos"])
                ego.append(o["pixels"]["ego"])
                ext.append(o["pixels"]["external_D455"])
                t_start.append(start)
                t_end.append(sent.copy())
                leader.append(lp)
                if env._viz:
                    env._display(raw, sent=sent, intervention=1.0)
                if stop["flag"]:
                    end = "stop"
                elif env.keys.take("discard"):
                    end = "discard"
                elif env.keys.take("quit"):
                    env.quit_requested, end = True, "quit"
                elif env.keys.take("success"):
                    end = "success"
                elif env.keys.take("failure"):
                    end = "failure"
                elif time.perf_counter() - env.ep_start > cfg.episode_s:
                    end = "timeout"
            env.keys.clear()
            T = len(t_end)
            if end in ("stop", "discard", "quit"):
                log.warning("episode %d %s: %d steps NOT saved", env.episode, end, T)
                continue
            success = end == "success"
            reward = np.zeros(T, np.float32)
            done = np.zeros(T, bool)
            done[-1] = True
            reward[-1] = 1.0 if success else 0.0
            t_end_a = np.stack(t_end).astype(np.float32)
            st = np.stack(states).astype(np.float32)
            f = out / f"ep_{next_index(out):03d}.npz"
            np.savez_compressed(
                f, state=st, img_ego=np.stack(ego), img_external_D455=np.stack(ext),
                target_start=np.stack(t_start).astype(np.float32), target_end=t_end_a,
                leader=np.stack(leader).astype(np.float32), gripper_cmd=t_end_a[:, 5], gripper_pos=st[:, 5],
                reward=reward, done=done, reset_pose=reset_pose, success=success,
                fps=np.float32(cfg.control_fps / n), episode_s=np.float32(cfg.episode_s))
            saved += 1
            g = t_end_a[:, 5]
            log.info("saved %s: %s, %d steps (%.1f s) | gripper cmd min %.1f max %.1f | measured min %.1f max %.1f "
                     "| %d/%d saved this run", f.name, end.upper(), T, T * n / cfg.control_fps, g.min(), g.max(),
                     st[:, 5].min(), st[:, 5].max(), saved, a.episodes)
    finally:
        env.close()  # follower home, torque off on both arms (verified)
    log.info("done: %d episodes saved to %s", saved, out)


if __name__ == "__main__":
    main()
