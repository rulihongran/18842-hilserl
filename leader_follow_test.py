#!/usr/bin/env python
"""Leader-follows-follower test with automatic human-takeover detection (SO-101, LeRobot 0.6.1).

Step 1 of the HIL-SERL residual plan. Nothing is trained here. The script checks that:
  * the SO-101 leader arm, with torque on and soft gains, follows the follower during a policy rollout,
  * a human grabbing / pushing the leader is detected automatically (tracking error over a threshold),
  * control then passes to the human (leader torque off, follower follows the leader),
  * and returns to the policy when the human lets go (leader still for --release_time s).

Modes
  --mode=calibrate   Policy runs, leader follows, DO NOT TOUCH THE LEADER. Records the normal tracking error
                     per joint and writes thresholds to --thresholds (json).
  --mode=detect      Same, with detection, takeover and hand-back. Push the leader to take over.

Policy
  --policy=<pretrained_model folder>  Diffusion (or any LeRobot 0.6.1 policy) drives the follower.
  --policy=none                       Follower holds its start pose (safest first test of the detection).

Keys (terminal window does not need focus; needs a desktop session): space = toggle takeover / hand-back
manually, esc = stop. Ctrl+C also stops.

Runs in the existing `lerobot` conda env; no extra packages. LeRobot is not modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import signal
import time
from pathlib import Path

import numpy as np

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader import SO101LeaderConfig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = JOINTS[:5]
CALIB_ROOT = Path.home() / ".cache/huggingface/lerobot/calibration"

log = logging.getLogger("leader_follow")


# --------------------------------------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------------------------------------
def parse_args():
    env = os.environ
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["calibrate", "detect"], required=True)
    p.add_argument("--policy", required=True, help="pretrained_model folder, or 'none' to hold the start pose")
    p.add_argument("--task", default="Pick up the vial and place it in the rack")
    p.add_argument("--duration", type=float, default=30.0, help="seconds")
    p.add_argument("--fps", type=int, default=30)
    # hardware (defaults from ~/Sim-to-Real-SO-101-Workshop/docker/env)
    p.add_argument("--robot_port", default=env.get("ROBOT_PORT", "/dev/ttyACM0"))
    p.add_argument("--robot_id", default=env.get("ROBOT_ID", "stC_robot"))
    p.add_argument("--teleop_port", default=env.get("TELEOP_PORT", "/dev/ttyACM1"))
    p.add_argument("--teleop_id", default=env.get("TELEOP_ID", "stC_teleop"))
    p.add_argument("--cam_gripper", default=env.get("CAMERA_GRIPPER", "2"))
    p.add_argument("--cam_external", default=env.get("CAMERA_EXTERNAL", "0"))
    p.add_argument("--max_relative_target", type=float, default=10.0, help="follower per-step clamp")
    # leader compliance
    p.add_argument("--leader_p", type=int, default=20,
                   help="leader P gain = stiffness felt when pushing (factory 32; sag is handled by gravity comp)")
    p.add_argument("--leader_torque_limit", type=int, default=1000, help="leader Torque_Limit 0..1000 (RAM)")
    # software gravity compensation of the leader (arm joints): integral of the tracking error added to its goal
    p.add_argument("--gravity_comp", action=argparse.BooleanOptionalAction, default=True,
                   help="offset leader goals to cancel sag (default on; --no-gravity_comp to disable)")
    p.add_argument("--comp_ki", type=float, default=1.0, help="offset += ki * error * dt (1/s)")
    p.add_argument("--comp_max", type=float, default=10.0, help="max |offset| per joint (units)")
    p.add_argument("--comp_ki_settle", type=float, default=3.0,
                   help="faster ki during the grace period (start / after hand-back, nobody touching)")
    p.add_argument("--comp_freeze", type=float, default=0.5,
                   help="detect: stop integrating when any joint error > comp_freeze * its threshold "
                        "(so a slow human push is not resisted more and more)")
    # detection
    p.add_argument("--thresholds", default=str(Path.home() / "vials/outputs/hilserl_leader_test/thresholds.json"))
    p.add_argument("--margin", type=float, default=1.5, help="calibrate: threshold = margin * p99 + floor")
    p.add_argument("--floor", type=float, default=2.0, help="calibrate: added to every threshold (units)")
    p.add_argument("--k", type=int, default=3, help="frames over threshold in a row to declare takeover")
    p.add_argument("--grace", type=float, default=2.0, help="s after start / hand-back without detection")
    p.add_argument("--release_speed", type=float, default=4.0, help="units/s: leader counted as still below this")
    p.add_argument("--release_time", type=float, default=0.8, help="s of leader still -> hand back to policy")
    p.add_argument("--log_dir", default=str(Path.home() / "vials/outputs/hilserl_leader_test"))
    p.add_argument("--display", action="store_true", help="rerun viewer (as --display_data in lerobot)")
    return p.parse_args()


def cam_index(v: str):
    return int(v) if str(v).isdigit() else v


# --------------------------------------------------------------------------------------------------------------
# hardware
# --------------------------------------------------------------------------------------------------------------
def make_hardware(a):
    cams = {
        "ego": OpenCVCameraConfig(index_or_path=cam_index(a.cam_gripper), width=640, height=480, fps=30),
        "external_D455": OpenCVCameraConfig(index_or_path=cam_index(a.cam_external), width=640, height=480, fps=30),
    }
    robot = make_robot_from_config(
        SO101FollowerConfig(
            port=a.robot_port,
            id=a.robot_id,
            use_degrees=False,  # same normalisation as the class datasets / policies
            max_relative_target=a.max_relative_target,
            cameras=cams,
            calibration_dir=CALIB_ROOT / "robots/so101_follower",
        )
    )
    leader = make_teleoperator_from_config(
        SO101LeaderConfig(
            port=a.teleop_port,
            id=a.teleop_id,
            use_degrees=False,  # leader positions in the same units as the follower actions
            calibration_dir=CALIB_ROOT / "teleoperators/so101_leader",
        )
    )
    return robot, leader


class Leader:
    """Thin wrapper around the SO-101 leader bus: safe torque on/off, compliance, state reads."""

    def __init__(self, teleop, p_gain: int, torque_limit: int):
        self.t = teleop
        self.bus = teleop.bus
        self.p_gain = p_gain
        self.torque_limit = torque_limit
        self.saved = {}
        self.torque_on = False

    def setup(self):
        # Remember the original values so we can restore them (other teams use this leader for teleop).
        self.saved = {
            "P_Coefficient": self.bus.sync_read("P_Coefficient", normalize=False),
            "Torque_Limit": self.bus.sync_read("Torque_Limit", normalize=False),
        }
        log.info("leader original gains: %s", self.saved)
        # P_Coefficient is in the EPROM area: write it with torque off (lock released).
        self.bus.disable_torque()
        for m in JOINTS:
            self.bus.write("P_Coefficient", m, self.p_gain)
            self.bus.write("Torque_Limit", m, self.torque_limit)

    def restore(self):
        try:
            self.bus.disable_torque()
            for name, vals in self.saved.items():
                for m, v in vals.items():
                    self.bus.write(name, m, int(v))
            log.info("leader gains restored, torque off")
        except Exception as e:  # noqa: BLE001
            log.error("could not restore leader gains: %s", e)

    def pos(self) -> dict[str, float]:
        return self.bus.sync_read("Present_Position", num_retry=2)

    def load(self) -> dict[str, float]:
        return self.bus.sync_read("Present_Load", normalize=False, num_retry=2)

    def enable(self):
        """Torque on WITHOUT a jump: goal := present position first."""
        present = self.pos()
        self.bus.sync_write("Goal_Position", present)
        self.bus.enable_torque()
        self.torque_on = True

    def disable(self):
        self.bus.disable_torque()
        self.torque_on = False

    def goal(self, target: dict[str, float]):
        self.bus.sync_write("Goal_Position", {m: target[m] for m in JOINTS})


# --------------------------------------------------------------------------------------------------------------
# policy
# --------------------------------------------------------------------------------------------------------------
class PolicyRunner:
    def __init__(self, path: str, robot, task: str):
        import torch

        from lerobot.common.control_utils import predict_action
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.policies.utils import make_robot_action
        from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features

        self._predict, self._to_action, self._frame = predict_action, make_robot_action, build_dataset_frame
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(cfg.device)
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": cfg.device}}
        )
        self.features = combine_feature_dicts(
            hw_to_dataset_features(robot.observation_features, "observation"),
            hw_to_dataset_features(robot.action_features, "action"),
        )
        self.task, self.robot_type = task, robot.name
        log.info("policy %s loaded from %s on %s", cfg.type, path, cfg.device)

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def __call__(self, obs: dict) -> dict[str, float]:
        frame = self._frame(self.features, obs, prefix="observation")
        act = self._predict(frame, self.policy, self.device, self.pre, self.post, False, self.task, self.robot_type)
        return self._to_action(act, self.features)


class HoldRunner:
    """--policy=none: keep the follower at its start pose."""

    def __init__(self, start: dict[str, float]):
        # start: bus reading keyed by motor name -> same "<motor>.pos" keys as a policy action
        self.start = {f"{m}.pos": float(start[m]) for m in JOINTS}

    def reset(self):
        pass

    def __call__(self, obs):
        return dict(self.start)


# --------------------------------------------------------------------------------------------------------------
# keyboard (optional)
# --------------------------------------------------------------------------------------------------------------
class Keys:
    def __init__(self):
        self.toggle = False
        self.stop = False
        try:
            from pynput import keyboard

            def on_press(k):
                if k == keyboard.Key.space:
                    self.toggle = True
                elif k == keyboard.Key.esc:
                    self.stop = True

            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()
            log.info("keys: space = manual takeover / hand-back, esc = stop")
        except Exception as e:  # noqa: BLE001
            self.listener = None
            log.warning("keyboard disabled (%s); use Ctrl+C to stop", e)

    def take_toggle(self) -> bool:
        t, self.toggle = self.toggle, False
        return t


# --------------------------------------------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------------------------------------------
def smooth_follower(robot, start: dict, target: dict, seconds: float = 2.0, fps: int = 30, abort=None):
    n = max(int(seconds * fps), 1)
    for i in range(1, n + 1):
        if abort is not None and abort["flag"]:
            log.warning("return to start aborted (Ctrl+C)")
            return
        t = i / n
        robot.send_action({f"{m}.pos": start[m] * (1 - t) + target[m] * t for m in JOINTS})
        time.sleep(1 / fps)


def smooth_leader(leader: Leader, target: dict, seconds: float = 2.0, fps: int = 30):
    cur = leader.pos()
    n = max(int(seconds * fps), 1)
    for i in range(1, n + 1):
        t = i / n
        leader.goal({m: cur[m] * (1 - t) + target[m] * t for m in JOINTS})
        time.sleep(1 / fps)


def main():
    a = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    thr = None
    if a.mode == "detect":
        if not Path(a.thresholds).exists():
            raise SystemExit(f"No thresholds file {a.thresholds}: run --mode=calibrate first.")
        thr_file = json.loads(Path(a.thresholds).read_text())
        thr = thr_file["error_threshold"]
        keys_ = ("gravity_comp", "leader_p", "leader_torque_limit", "comp_ki", "comp_max")
        calib = {k: thr_file.get(k) for k in keys_}
        now_set = {k: getattr(a, k) for k in keys_}
        if calib != now_set:
            log.warning("thresholds were calibrated with %s but this run uses %s -> run --mode=calibrate again "
                        "with the same options, otherwise expect false takeovers", calib, now_set)
        log.info("thresholds (units): %s", {m: round(thr[m], 1) for m in JOINTS})

    viz = None
    if a.display:  # rerun BEFORE the cameras open (a viewer spawned later keeps /dev/videoN busy)
        from viz import Viz

        viz = Viz("leader_follow", plots=("joints", "sent"))
    robot, teleop = make_hardware(a)
    robot.connect()  # NOTE: leaves follower torque ON
    try:
        teleop.connect()
    except BaseException:
        torque_off_verified(robot.bus, "follower")
        robot.disconnect()
        raise
    leader = Leader(teleop, a.leader_p, a.leader_torque_limit)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))

    rows, events = [], []
    errs = {m: [] for m in JOINTS}
    loads = {m: [] for m in JOINTS}
    follower_start = None
    try:
        leader.setup()
        follower_start = {m: v for m, v in robot.bus.sync_read("Present_Position").items()}
        runner = HoldRunner(follower_start) if a.policy.lower() == "none" else PolicyRunner(a.policy, robot, a.task)

        # Bring the leader onto the follower pose (leader torque on, soft gains).
        log.info("moving leader to follower pose (do not hold the leader)...")
        leader.enable()
        smooth_leader(leader, follower_start, 2.0, a.fps)
        time.sleep(0.5)

        keys = Keys()
        state = "POLICY"
        over = 0
        still_t = 0.0
        grace_until = time.perf_counter() + a.grace
        prev_goal = dict(follower_start)
        comp = {m: 0.0 for m in JOINTS}  # gravity-compensation offset on the leader goal (arm joints only)
        prev_leader = leader.pos()
        n_takeover = 0
        dt = 1.0 / a.fps
        t0 = time.perf_counter()
        log.info("=== %s: %s for %.0f s ===", a.mode.upper(),
                 "DO NOT TOUCH THE LEADER" if a.mode == "calibrate" else "push the leader to take over", a.duration)

        while not stop["flag"] and not keys.stop and time.perf_counter() - t0 < a.duration:
            t_loop = time.perf_counter()
            now = t_loop - t0
            obs = robot.get_observation()
            lp = leader.pos()
            ld = leader.load()
            speed = max(abs(lp[m] - prev_leader[m]) for m in ARM) / dt
            prev_leader = lp
            err_s = {m: prev_goal[m] - lp[m] for m in JOINTS}  # desired leader pose last step - actual
            err = {m: abs(err_s[m]) for m in JOINTS}
            hit = []
            # a human may be starting to push: freeze the gravity-comp integral well before a takeover
            settling = t_loop <= grace_until  # start / just after hand-back: nobody should touch the leader
            near = ([m for m in JOINTS if err[m] > a.comp_freeze * thr[m]]
                    if thr is not None and not settling else [])
            toggle = keys.take_toggle()
            event = ""

            if state == "POLICY":
                trig = False
                if a.mode == "calibrate":
                    if t_loop > grace_until:
                        for m in JOINTS:
                            errs[m].append(err[m])
                            loads[m].append(abs(ld[m]))
                elif t_loop > grace_until:
                    hit = [m for m in JOINTS if err[m] > thr[m]]
                    over = over + 1 if hit else 0
                    trig = over >= a.k
                    if trig:
                        event = "auto takeover (" + ",".join(f"{m}:{err[m]:.1f}>{thr[m]:.1f}" for m in hit) + ")"
                if toggle and a.mode == "detect":
                    trig, event = True, "manual takeover (space)"
                if trig:
                    leader.disable()
                    state, over, still_t = "HUMAN", 0, 0.0
                    n_takeover += 1
                    target = {m: lp[m] for m in JOINTS}
                else:
                    act = runner(obs)
                    target = {m: act[f"{m}.pos"] for m in JOINTS}
            else:  # HUMAN: follower follows the leader
                target = {m: lp[m] for m in JOINTS}
                still_t = still_t + dt if speed < a.release_speed else 0.0
                back = toggle or still_t >= a.release_time
                if back:
                    event = "manual hand-back (space)" if toggle else f"auto hand-back (still {still_t:.1f}s)"
                    leader.enable()  # holds where the human left it
                    runner.reset()  # stale observation history
                    state, grace_until = "POLICY", time.perf_counter() + a.grace

            sent = robot.send_action({f"{m}.pos": target[m] for m in JOINTS})
            sent = {m: sent[f"{m}.pos"] for m in JOINTS}
            if state == "POLICY" and leader.torque_on:
                # Gravity compensation: integrate the tracking error while nobody is pushing (frozen while any
                # joint is over its threshold, so a human push is not "compensated away"), clamp, add to goal.
                if a.gravity_comp and not event and not hit and not near:
                    for m in ARM:
                        ki = a.comp_ki_settle if settling else a.comp_ki
                        comp[m] = float(np.clip(comp[m] + ki * err_s[m] * dt, -a.comp_max, a.comp_max))
                goal = {m: float(np.clip(sent[m] + comp[m], -100.0, 100.0)) for m in ARM}
                goal["gripper"] = sent["gripper"]
                leader.goal(goal)  # leader mirrors what the follower was actually commanded (+ compensation)
            prev_goal = sent if state == "POLICY" else lp

            if event:
                events.append((round(now, 2), event))
                log.info("t=%.2fs %s", now, event)
            rows.append([round(now, 3), state] + [round(err[m], 2) for m in JOINTS]
                        + [int(ld[m]) for m in JOINTS] + [round(lp[m], 2) for m in JOINTS]
                        + [round(sent[m], 2) for m in JOINTS] + [round(comp[m], 2) for m in ARM] + [event])
            if viz is not None and "ego" in obs:
                viz.log({k: obs[k] for k in ("ego", "external_D455") if k in obs},
                        joints=[obs[f"{m}.pos"] for m in JOINTS], sent=[sent[m] for m in JOINTS])

            busy = time.perf_counter() - t_loop
            if busy < dt:
                time.sleep(dt - busy)

        # ---------------- results ----------------
        if a.gravity_comp:
            print("gravity-comp offsets at the end (units):", {m: round(comp[m], 1) for m in ARM})
        if a.mode == "calibrate":
            if not errs["gripper"]:
                raise SystemExit("No calibration samples recorded (run longer than --grace).")
            stats, thr_out = {}, {}
            for m in JOINTS:
                e = np.array(errs[m])
                stats[m] = {"p50": float(np.percentile(e, 50)), "p95": float(np.percentile(e, 95)),
                            "p99": float(np.percentile(e, 99)), "max": float(e.max()),
                            "load_p99": float(np.percentile(loads[m], 99))}
                thr_out[m] = a.margin * stats[m]["p99"] + a.floor
            print("\nTracking error while following (units, -100..100 scale; gripper 0..100):")
            print(f"{'joint':<14}{'p50':>7}{'p95':>7}{'p99':>7}{'max':>7}{'load p99':>10}{'-> thr':>9}")
            for m in JOINTS:
                s = stats[m]
                print(f"{m:<14}{s['p50']:7.2f}{s['p95']:7.2f}{s['p99']:7.2f}{s['max']:7.2f}"
                      f"{s['load_p99']:10.0f}{thr_out[m]:9.2f}")
            out = {"error_threshold": thr_out, "stats": stats, "policy": a.policy, "gravity_comp": a.gravity_comp,
                   "leader_p": a.leader_p, "leader_torque_limit": a.leader_torque_limit,
                   "comp_ki": a.comp_ki, "comp_max": a.comp_max, "date": stamp}
            Path(a.thresholds).write_text(json.dumps(out, indent=2))
            print(f"\nthresholds written to {a.thresholds}")
        else:
            print(f"\n{n_takeover} takeover(s). Events:")
            for t, e in events:
                print(f"  {t:7.2f}s  {e}")
    finally:
        csv_path = log_dir / f"{a.mode}_{stamp}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "state"] + [f"err_{m}" for m in JOINTS] + [f"load_{m}" for m in JOINTS]
                       + [f"leader_{m}" for m in JOINTS] + [f"sent_{m}" for m in JOINTS]
                       + [f"comp_{m}" for m in ARM] + ["event"])
            w.writerows(rows)
        print(f"log: {csv_path}")
        cleanup(robot, teleop, leader, follower_start, a.fps)


def torque_off_verified(bus, label: str, tries: int = 5) -> bool:
    """Disable torque on every motor and read it back; retry until all report 0."""
    for i in range(tries):
        try:
            bus.disable_torque(num_retry=5)
            state = bus.sync_read("Torque_Enable", normalize=False, num_retry=5)
            if not any(state.values()):
                log.info("%s torque OFF (verified)", label)
                return True
            log.warning("%s torque still on for %s (try %d)", label, [m for m, v in state.items() if v], i + 1)
        except BaseException as e:  # noqa: BLE001
            log.warning("%s torque-off try %d failed: %s", label, i + 1, e)
        time.sleep(0.1)
    log.error("!!! %s TORQUE MAY STILL BE ON. Support the arm, then: python ~/18842-hilserl/torque_off.py <port>", label)
    return False


def cleanup(robot, teleop, leader, follower_start, fps):
    """Every step guarded on its own, so one failure (e.g. a serial read error) never leaves the follower
    holding torque. Further Ctrl+C presses cannot kill it: they only skip the return-to-start motion, so the torque
    is always turned off."""
    abort = {"flag": False}

    def on_signal(*_):
        if not abort["flag"]:
            log.warning("Ctrl+C during cleanup: skipping the return to start, turning torque OFF now")
        abort["flag"] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, on_signal)  # replaces LeRobot's handler, which force-exits on a 2nd Ctrl+C
        except ValueError:  # not in the main thread
            pass
    log.info("cleaning up, do not unplug or close the terminal...")
    try:
        if follower_start is not None and robot.is_connected:
            log.info("returning follower to its start pose...")
            cur = robot.bus.sync_read("Present_Position", num_retry=5)
            smooth_follower(robot, cur, follower_start, 2.0, fps, abort=abort)
    except BaseException as e:  # noqa: BLE001
        log.error("return to start failed: %s", e)
    # Follower first: it is the arm that must be free afterwards (same end state as lerobot-rollout).
    try:
        if robot.is_connected:
            torque_off_verified(robot.bus, "follower")
    except BaseException as e:  # noqa: BLE001
        log.error("follower torque off failed: %s", e)
    leader.restore()  # leader gains back, torque off
    try:
        if teleop.is_connected:
            torque_off_verified(teleop.bus, "leader")
    except BaseException as e:  # noqa: BLE001
        log.error("leader torque off failed: %s", e)
    for dev, name in ((teleop, "leader"), (robot, "follower")):
        try:
            if dev.is_connected:
                dev.disconnect()
        except BaseException as e:  # noqa: BLE001
            log.error("%s disconnect failed: %s", name, e)
    # cleanup done: Ctrl+C must work normally again (it was only blocked to protect the torque-off)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, signal.SIG_DFL)
        except ValueError:
            pass
    log.info("cleanup done")


if __name__ == "__main__":
    main()
