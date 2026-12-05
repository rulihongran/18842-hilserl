#!/usr/bin/env python
"""PS5 gamepad end-effector teleop for the SO-101 follower (no leader, no cameras, no policy).

    left stick           x (up = forward) / y (left = left)        velocity, <= --lin_speed m/s
    d-pad up / down      z                                          <= --z_speed m/s
    right stick up/down  pitch (tool tips down / up)                <= --pitch_speed rad/s
    right stick l/r      roll (wrist_roll)                          <= --roll_speed rad/s
    d-pad right / left   gripper open / close                       --grip_speed units/s
    square  []           start an episode (motion enabled)
    circle  O / cross X  end episode: success / failure (logged; arm holds, motion disabled)
    R1                   end episode: discard
    triangle /\\         stop: return to start pose, torque OFF, exit          (Ctrl+C does the same)

Modes
    --mode=teleop  (default) the above.
    --mode=fk      torque stays OFF: move the arm by hand and check the printed x, y, z, pitch with a ruler.

Safety: target clamped to z >= --z_min, --r_min <= radius <= --r_max; IK must converge (else the target stays
at the last reachable pose); joint jump per tick limited; follower max_relative_target. Gamepad disconnect = hold.

    conda activate hilserl
    source ~/Sim-to-Real-SO-101-Workshop/docker/env
    python ~/18842-hilserl/gamepad_ee_teleop.py --mode=fk
    python ~/18842-hilserl/gamepad_ee_teleop.py --lin_speed=0.05
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time

import numpy as np

from ee_kinematics import ARM, CALIB_DIR, SO101Kinematics
from gamepad import Gamepad

JOINTS = ARM + ["gripper"]
log = logging.getLogger("gp_teleop")


def parse_args():
    env = os.environ
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["teleop", "fk"], default="teleop")
    p.add_argument("--robot_port", default=env.get("ROBOT_PORT", "/dev/ttyACM0"))
    p.add_argument("--robot_id", default=env.get("ROBOT_ID", "stB_robot"))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--lin_speed", type=float, default=0.10, help="m/s, left stick (x, y)")
    p.add_argument("--z_speed", type=float, default=0.05, help="m/s, d-pad up/down")
    p.add_argument("--pitch_speed", type=float, default=1.0, help="rad/s")
    p.add_argument("--roll_speed", type=float, default=1.5, help="rad/s")
    p.add_argument("--grip_speed", type=float, default=60.0, help="gripper units (0..100) per s")
    p.add_argument("--invert_pitch", action="store_true", help="right stick up = tool tips UP")
    p.add_argument("--deadzone", type=float, default=0.1)
    p.add_argument("--z_min", type=float, default=0.01, help="m, lowest gripper_frame height in base_link")
    p.add_argument("--r_min", type=float, default=0.10, help="m, min horizontal distance from the base axis")
    p.add_argument("--r_max", type=float, default=0.40, help="m")
    p.add_argument("--max_joint_step", type=float, default=0.15, help="rad per tick, larger IK jump = rejected")
    p.add_argument("--max_relative_target", type=float, default=10.0, help="follower per-step clamp (units)")
    return p.parse_args()


def clamp_workspace(pos, a):
    pos = pos.copy()
    pos[2] = max(pos[2], a.z_min)
    r = float(np.hypot(pos[0], pos[1]))
    if r > 1e-6 and not a.r_min <= r <= a.r_max:
        pos[:2] *= np.clip(r, a.r_min, a.r_max) / r
    return pos


def fmt(pos, pitch, roll, grip=None):
    s = (f"x={pos[0]*100:6.1f} y={pos[1]*100:6.1f} z={pos[2]*100:6.1f} cm  "
         f"pitch={np.rad2deg(pitch):6.1f}  roll={np.rad2deg(roll):6.1f} deg")
    return s + (f"  grip={grip:5.1f}" if grip is not None else "")


# --------------------------------------------------------------------------------------------------------------
def run_fk(a, kin: SO101Kinematics):
    """Torque never enabled: plain bus with the follower calibration."""
    import json

    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    cal = json.loads((CALIB_DIR / f"{a.robot_id}.json").read_text())
    motors = {m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.RANGE_M100_100)
              for i, m in enumerate(JOINTS)}
    bus = FeetechMotorsBus(a.robot_port, motors, calibration={m: MotorCalibration(**cal[m]) for m in JOINTS})
    bus.connect()
    try:
        bus.disable_torque(num_retry=5)
        log.info("torque OFF. Move the arm by hand; Ctrl+C to stop.")
        while True:
            pos = bus.sync_read("Present_Position", num_retry=3)
            q = kin.norm_to_rad([pos[m] for m in ARM])
            p, pitch = kin.fk(q)
            print(fmt(p, pitch, q[4], pos["gripper"]) + "   norm " +
                  " ".join(f"{pos[m]:6.1f}" for m in JOINTS), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect(disable_torque=False)


# --------------------------------------------------------------------------------------------------------------
def make_follower(a):
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower import SO101FollowerConfig

    robot = make_robot_from_config(SO101FollowerConfig(
        port=a.robot_port, id=a.robot_id, use_degrees=False, max_relative_target=a.max_relative_target,
        cameras={}, calibration_dir=CALIB_DIR))
    robot.connect()
    return robot


def follower_cleanup(robot, start: dict, fps: int):
    """Smoothly back to the start pose, then torque OFF (verified). A Ctrl+C here only skips the move."""
    from leader_follow_test import smooth_follower, torque_off_verified

    abort = {"flag": False}

    def on_signal(*_):
        if not abort["flag"]:
            log.warning("Ctrl+C during cleanup: skipping the return to start, turning torque OFF now")
        abort["flag"] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)
    log.info("cleaning up, do not unplug...")
    try:
        if start is not None and robot.is_connected:
            log.info("returning follower to its start pose...")
            cur = robot.bus.sync_read("Present_Position", num_retry=5)
            smooth_follower(robot, cur, start, 2.0, fps, abort=abort)
    except BaseException as e:  # noqa: BLE001
        log.error("return to start failed: %s", e)
    try:
        if robot.is_connected:
            torque_off_verified(robot.bus, "follower")
            robot.disconnect()
    except BaseException as e:  # noqa: BLE001
        log.error("follower torque off / disconnect failed: %s", e)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)
    log.info("cleanup done")


def run_teleop(a, kin: SO101Kinematics):
    gp = Gamepad(deadzone=a.deadzone)
    robot = make_follower(a)
    start = None
    try:
        start = robot.bus.sync_read("Present_Position", num_retry=5)
        q_cmd = kin.norm_to_rad([start[m] for m in ARM])
        grip = float(start["gripper"])
        pos, pitch = kin.fk(q_cmd)
        roll = float(q_cmd[4])
        log.info("start pose: %s", fmt(pos, pitch, roll, grip))
        log.info("press [] (square) to start, /\\ (triangle) to stop")
        dt = 1.0 / a.fps
        active, episode, n_reject, t_next, t_log = False, 0, 0, time.perf_counter(), 0.0
        was_connected, t_hint = None, 0.0
        gp.clear()
        while True:
            if gp.connected != was_connected:
                was_connected = gp.connected
                if was_connected:
                    log.info("gamepad OK (%s)%s", gp.name, "" if active else ": press [] (square) to start")
                else:
                    log.warning("gamepad NOT connected: arm holds, buttons do nothing")
            if not active and gp.connected and time.perf_counter() - t_hint > 5.0:
                t_hint = time.perf_counter()
                log.info("waiting: press [] (square) to start episode %d, /\\ (triangle) to stop", episode + 1)
            # ---- buttons
            if gp.take("quit"):
                log.info("/\\ stop")
                break
            if not active and gp.take("enter"):
                episode += 1
                active = True
                log.info("========== episode %d STARTED: sticks / d-pad now move the arm ==========", episode)
            for name in ("success", "failure", "discard"):
                if gp.take(name) and active:
                    active = False
                    log.info("episode %d: %s  (motion disabled, [] = next episode)", episode, name.upper())
            gp.clear("toggle")
            # ---- motion
            if active and gp.connected:
                ax = gp.axes()
                sp = -1.0 if a.invert_pitch else 1.0
                new_pos = clamp_workspace(pos + dt * np.array([a.lin_speed * ax["x"], a.lin_speed * ax["y"],
                                                               a.z_speed * ax["z"]]), a)
                new_pitch = float(np.clip(pitch + sp * dt * a.pitch_speed * ax["pitch"],
                                          np.deg2rad(-90), np.deg2rad(135)))
                new_roll = float(np.clip(roll + dt * a.roll_speed * ax["roll"], kin.lo[4], kin.hi[4]))
                grip = float(np.clip(grip + dt * a.grip_speed * ax["grip"], 0.0, 100.0))
                if any(v != 0.0 for k, v in ax.items() if k != "grip"):
                    q, ok, pe, ae = kin.ik(new_pos, new_pitch, new_roll, q_cmd)
                    if ok and np.abs(q - q_cmd).max() <= a.max_joint_step:
                        q_cmd, pos, pitch, roll = q, new_pos, new_pitch, new_roll
                    else:
                        n_reject += 1
                        if n_reject % 15 == 1:
                            log.warning("target not reachable (pos err %.1f mm, pitch err %.1f deg): holding",
                                        pe * 1000, np.rad2deg(ae))
            norm = kin.rad_to_norm(q_cmd)
            robot.send_action({**{f"{m}.pos": float(v) for m, v in zip(ARM, norm)}, "gripper.pos": grip})
            now = time.perf_counter()
            if now - t_log > 0.5:
                t_log = now
                print(("RUN " if active else "IDLE") + ("    " if gp.connected else " NO-PAD ")
                      + fmt(pos, pitch, roll, grip), flush=True)
            t_next += dt
            time.sleep(max(0.0, t_next - time.perf_counter()))
            if time.perf_counter() - t_next > 0.1:  # fell behind (e.g. a slow serial read): resync the clock
                t_next = time.perf_counter()
    except KeyboardInterrupt:
        log.info("Ctrl+C")
    finally:
        gp.close()
        follower_cleanup(robot, start, a.fps)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    a = parse_args()
    kin = SO101Kinematics(CALIB_DIR / f"{a.robot_id}.json")
    (run_fk if a.mode == "fk" else run_teleop)(a, kin)
    os._exit(0)  # gamepad reader thread blocks in read_loop


if __name__ == "__main__":
    main()
