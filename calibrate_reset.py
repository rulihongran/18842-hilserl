"""Calibrate (record) the RESET pose for the "place the vial in the rack" SAC task.

Normal teleoperation: the leader arm is free (torque off), the follower follows it. Move the follower to the pose
where each RL episode should start (e.g. vial in the gripper, above / near the rack) and press ENTER to save it.
Save several slightly different poses if you want the episodes to start from a small random region.

    enter      save the current follower pose
    u          undo the last saved pose
    q / esc    finish (also Ctrl+C)

At the end the follower moves back to the pose it had when the script started, then torque off.
The gripper opens/closes back to that start value too, so take the vial out of the gripper before quitting.

Output: ~/vials/outputs/hilserl_place/reset_pose.json  (list of poses + mean + per-joint min/max)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np

from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader import SO101LeaderConfig

from leader_follow_test import CALIB_ROOT, JOINTS, Leader, cleanup, torque_off_verified

log = logging.getLogger("calibrate_reset")


def parse_args():
    env = os.environ
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot_port", default=env.get("ROBOT_PORT", "/dev/ttyACM0"))
    p.add_argument("--robot_id", default=env.get("ROBOT_ID", "stC_robot"))
    p.add_argument("--teleop_port", default=env.get("TELEOP_PORT", "/dev/ttyACM1"))
    p.add_argument("--teleop_id", default=env.get("TELEOP_ID", "stC_teleop"))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max_relative_target", type=float, default=10.0, help="follower per-step clamp")
    p.add_argument("--control", choices=("keyboard", "ps5"), default="keyboard",
                   help="ps5: SQUARE = save pose, R1 = undo, TRIANGLE = finish")
    p.add_argument("--out", default=str(Path.home() / "vials/outputs/hilserl_place/reset_pose.json"))
    return p.parse_args()


class ResetKeys:
    def __init__(self):
        self.lock = threading.Lock()
        self.flags = {"save": False, "undo": False, "quit": False}
        from pynput import keyboard

        def on_press(k):
            name = None
            if k == keyboard.Key.enter:
                name = "save"
            elif k == keyboard.Key.esc:
                name = "quit"
            elif hasattr(k, "char") and k.char:
                name = {"u": "undo", "q": "quit"}.get(k.char.lower())
            if name:
                with self.lock:
                    self.flags[name] = True

        self.listener = keyboard.Listener(on_press=on_press)
        self.listener.start()

    def stop(self):
        self.listener.stop()

    def take(self, name):
        with self.lock:
            v, self.flags[name] = self.flags[name], False
        return v


class GamepadResetKeys:
    """Same flags as ResetKeys from the DualSense: SQUARE = save, R1 = undo, TRIANGLE = finish."""

    MAP = {"save": "enter", "undo": "discard", "quit": "quit"}

    def __init__(self):
        from gamepad import Gamepad

        self.gp = Gamepad()

    def take(self, name):
        return self.gp.take(self.MAP[name])

    def stop(self):
        self.gp.close()


def save(path: Path, poses: list[dict], args):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array([[p[m] for m in JOINTS] for p in poses], dtype=np.float64)
    data = {
        "joints": JOINTS,
        "units": "LeRobot normalised, use_degrees=false (arm -100..100, gripper 0..100)",
        "robot_id": args.robot_id,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "poses": [{m: round(float(p[m]), 2) for m in JOINTS} for p in poses],
        "mean": {m: round(float(v), 2) for m, v in zip(JOINTS, arr.mean(0))},
        "min": {m: round(float(v), 2) for m, v in zip(JOINTS, arr.min(0))},
        "max": {m: round(float(v), 2) for m, v in zip(JOINTS, arr.max(0))},
    }
    path.write_text(json.dumps(data, indent=2))
    return data


def main():
    a = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    out = Path(a.out)
    if out.exists():
        bak = out.with_name(f"reset_pose_{time.strftime('%Y%m%d_%H%M%S')}.bak.json")
        out.rename(bak)
        log.info("old file kept as %s", bak)

    robot = make_robot_from_config(SO101FollowerConfig(
        port=a.robot_port, id=a.robot_id, use_degrees=False, max_relative_target=a.max_relative_target,
        cameras={}, calibration_dir=CALIB_ROOT / "robots/so101_follower"))
    teleop = make_teleoperator_from_config(SO101LeaderConfig(
        port=a.teleop_port, id=a.teleop_id, use_degrees=False,
        calibration_dir=CALIB_ROOT / "teleoperators/so101_leader"))
    robot.connect()  # follower torque ON
    try:
        teleop.connect()
    except BaseException:
        torque_off_verified(robot.bus, "follower")
        robot.disconnect()
        raise
    leader = Leader(teleop, p_gain=0, torque_limit=0)  # only used by cleanup(); gains are never changed

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    keys = GamepadResetKeys() if a.control == "ps5" else ResetKeys()
    poses: list[dict] = []
    follower_start = None
    try:
        leader.disable()
        follower_start = dict(robot.bus.sync_read("Present_Position"))
        log.info("follower start pose: %s", {m: round(v, 1) for m, v in follower_start.items()})
        print("\n=== move the LEADER: the follower follows. "
              + ("SQUARE = save pose, R1 = undo, TRIANGLE = finish" if a.control == "ps5"
                 else "ENTER = save pose, u = undo, q/esc = finish") + " ===\n")
        last_print = 0.0
        while not stop["flag"]:
            t0 = time.perf_counter()
            target = teleop.get_action()
            robot.send_action(target)
            if keys.take("quit"):
                break
            if keys.take("undo") and poses:
                poses.pop()
                log.info("undo -> %d pose(s) saved", len(poses))
                if poses:
                    save(out, poses, a)
            if keys.take("save"):
                pos = dict(robot.bus.sync_read("Present_Position", num_retry=2))
                poses.append(pos)
                save(out, poses, a)
                log.info("pose %d saved: %s", len(poses), {m: round(v, 1) for m, v in pos.items()})
            if time.perf_counter() - last_print > 0.5:
                pos = robot.bus.sync_read("Present_Position", num_retry=2)
                print("\r  follower: " + "  ".join(f"{m[:8]} {pos[m]:6.1f}" for m in JOINTS), end="", flush=True)
                last_print = time.perf_counter()
            time.sleep(max(0.0, 1 / a.fps - (time.perf_counter() - t0)))
        print()
    finally:
        if poses:
            data = save(out, poses, a)
            log.info("%d pose(s) -> %s", len(poses), out)
            log.info("mean: %s", data["mean"])
            log.info("spread (max-min): %s", {m: round(data["max"][m] - data["min"][m], 1) for m in JOINTS})
        else:
            log.warning("no pose saved")
        cleanup(robot, teleop, leader, follower_start, a.fps)
        keys.stop()


if __name__ == "__main__":
    main()
