"""Hybrid-SAC env for HIL-SERL on the SO-101: ONLY the placing part (vial already in the gripper -> rack).

No base policy. SAC action = 5 continuous + 1 discrete (LeRobot `num_discrete_actions: 3`, gripper = last dim):
    a[0:5] in [-1, 1]   arm joint deltas: target += step_scale * a   (once per RL step, spread over the ticks)
    a[5]   in {0,1,2}   gripper: 0 = CLOSE, 1 = STAY, 2 = OPEN       (absolute targets gripper_closed / _open)
One env step (10 Hz) = `ticks_per_step` control ticks at 30 Hz.

Reset (randomised near the calibrated poses in calibrate_reset.py's reset_pose.json):
    pose = random convex mix of 2 calibrated poses + uniform noise (+-reset_noise), clipped to the calibrated
    per-joint [min, max] widened by reset_noise. The follower goes there with the gripper OPEN, you put the vial
    in the gripper and press ENTER, the gripper closes, the episode starts.

Human intervention (space, leader arm): follower follows the leader. Stored label for that step
    arm: clip((sent_end - target_start) / step_scale, -1, 1); gripper: 0/2 if the leader gripper crossed the
    middle between closed and open towards closed/open, else 1.

Reward: s = success 1, esc / timeout = failure 0, r = discard. Gripper penalty (`discrete_penalty`, only for the
discrete critic as in HIL-SERL) when the gripper command switches open <-> closed.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

from keys import make_input
from leader_intervention import InterventionConfig, LeaderIntervention
from residual_env import HIGH, JOINTS, LOW, ResidualSO101Env, _MockKeys

log = logging.getLogger("place_env")

CLOSE, STAY, OPEN = 0, 1, 2


@dataclass
class PlaceEnvConfig:
    task: str = "Place the vial in the rack"
    reset_poses: str = str(Path.home() / "vials/outputs/hilserl_place/reset_pose.json")
    reset_noise: float = 3.0  # +- units per arm joint around the mix of two calibrated poses
    reset_seconds: float = 3.0
    # arm workspace: calibrated [min, max] widened by bound_margin; explicit lists override (5 arm joints)
    bound_margin: float = 25.0
    joint_low: list[float] | None = None
    joint_high: list[float] | None = None
    # continuous action: units per RL step at a = 1 (10 Hz -> 2 units/step = 20 units/s)
    step_scale: list[float] = field(default_factory=lambda: [2.0, 2.0, 2.0, 2.0, 2.0])
    max_lead: float = 8.0  # commanded target kept within this of the measured joint (no wind-up against the rack)
    # gripper (0..100, smaller = more closed); closed = calibrated gripper + gripper_squeeze (squeezes the vial)
    gripper_closed: float | None = None
    gripper_squeeze: float = -4.0
    gripper_open: float = 35.0
    gripper_penalty: float = -0.02
    control_fps: int = 30
    ticks_per_step: int = 3
    episode_s: float = 20.0
    max_relative_target: float = 10.0
    robot_port: str = ""
    robot_id: str = ""
    teleop_port: str = ""
    teleop_id: str = ""
    cam_gripper: str = ""
    cam_external: str = ""
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    obs_image_size: int = 128
    display: bool = True
    mock: bool = False
    control: str = "keyboard"  # episode buttons: keyboard | ps5 (DualSense); scripts override with --control=

    @classmethod
    def load(cls, path: str | None) -> "PlaceEnvConfig":
        if not path:
            return cls()
        d = json.loads(Path(path).read_text())
        icfg = InterventionConfig(**d.pop("intervention", {}))
        return cls(**d, intervention=icfg)


class PlaceSO101Env(ResidualSO101Env):
    """Reuses the residual env's helpers (send, display, timing, close); own __init__ / reset / step."""

    def __init__(self, cfg: PlaceEnvConfig):
        gym.Env.__init__(self)
        self.cfg = cfg
        self.dt = 1.0 / cfg.control_fps
        self.scale = np.asarray(cfg.step_scale, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({})
        self._load_reset_poses()
        self.rng = np.random.default_rng()
        self.keys = make_input(cfg.control) if not cfg.mock else _MockKeys()
        self._viz = False
        if cfg.display and not cfg.mock:
            try:
                from viz import Viz

                self.viz = Viz("hilserl_place", plots=("joints", "gripper", "sent", "arm_action", "gripper_cmd",
                                                       "intervention"))
                self._viz = True
            except Exception as e:  # noqa: BLE001
                log.warning("rerun display disabled: %s", e)
        self.robot, self.teleop, self.leader, self.li = _make_parts(cfg)
        self.home = None
        self.target = None  # commanded arm+gripper target (6)
        self.grip_state = CLOSE
        self.last_state = None
        self.last_info: dict = {}
        self.discard_episode = False
        self.quit_requested = False
        self.closed = False
        self.ep_start = 0.0
        self.episode = 0
        self._started = False
        self._tm = defaultdict(float)
        self._last_step_end = None
        self._deadline = None
        self.should_stop = lambda: False

    # ------------------------------------------------------------------ reset poses
    def _load_reset_poses(self):
        c = self.cfg
        p = Path(c.reset_poses)
        if not p.exists():
            raise SystemExit(f"No reset poses {p}: run calibrate_reset.py first.")
        d = json.loads(p.read_text())
        self.poses = np.array([[q[m] for m in JOINTS] for q in d["poses"]], dtype=np.float32)
        lo, hi = self.poses.min(0), self.poses.max(0)
        self.reset_lo = lo[:5] - c.reset_noise
        self.reset_hi = hi[:5] + c.reset_noise
        self.low = np.asarray(c.joint_low, np.float32) if c.joint_low else lo[:5] - c.bound_margin
        self.high = np.asarray(c.joint_high, np.float32) if c.joint_high else hi[:5] + c.bound_margin
        self.low, self.high = np.maximum(self.low, LOW[:5]), np.minimum(self.high, HIGH[:5])
        g = c.gripper_closed if c.gripper_closed is not None else float(self.poses[:, 5].mean()) + c.gripper_squeeze
        self.g_closed = float(np.clip(g, 0, 100))
        self.g_open = float(c.gripper_open)
        log.info("%d reset poses from %s", len(self.poses), p)
        log.info("reset range  low %s  high %s", np.round(self.reset_lo, 1).tolist(), np.round(self.reset_hi, 1).tolist())
        log.info("arm bounds   low %s  high %s", np.round(self.low, 1).tolist(), np.round(self.high, 1).tolist())
        log.info("gripper closed %.1f  open %.1f", self.g_closed, self.g_open)

    def sample_reset_pose(self) -> np.ndarray:
        i, j = self.rng.integers(len(self.poses), size=2)
        w = self.rng.uniform()
        arm = w * self.poses[i, :5] + (1 - w) * self.poses[j, :5]
        arm = arm + self.rng.uniform(-self.cfg.reset_noise, self.cfg.reset_noise, size=5)
        arm = np.clip(arm, self.reset_lo, self.reset_hi)
        return np.concatenate([arm, [self.g_open]]).astype(np.float32)

    # ------------------------------------------------------------------ helpers
    def _move_to(self, goal: np.ndarray, seconds: float):
        cur = self._state(self._obs_raw())
        n = max(int(seconds * self.cfg.control_fps), 1)
        for i in range(1, n + 1):
            if self.should_stop():
                return
            t0 = time.perf_counter()
            sent = self._send(cur + (goal - cur) * i / n)
            self.li.follow(dict(zip(JOINTS, sent.tolist())))
            if self._viz and i % 3 == 0:
                self._display(self._obs_raw(), sent=sent)
            self._sleep_rest(t0)

    def _hold_until_enter(self, pose: np.ndarray, msg: str) -> bool:
        """Hold `pose` until ENTER. Returns False on q / Ctrl+C."""
        self.keys.clear()
        print(msg, flush=True)
        k = 0
        while not self.keys.take("enter"):
            if self.should_stop():
                return False
            if self.keys.take("quit"):
                self.quit_requested = True
                return False
            t0 = time.perf_counter()
            k += 1
            if self._viz and k % 3 == 0:
                self._display(self._obs_raw(), intervention=0.0)
            sent = self._send(pose)
            self.li.follow(dict(zip(JOINTS, sent.tolist())))
            self._sleep_rest(t0)
        self.keys.clear()
        return True

    def move_to_reset_pose(self) -> np.ndarray:
        """First call: leader onto the follower. Then: gripper opens where it is, arm moves to a new random reset
        pose (leader in POLICY mode, mirroring). Returns the pose (gripper open)."""
        if not self._started:
            start = self.robot.bus.sync_read("Present_Position")
            self.home = np.array([start[m] for m in JOINTS], dtype=np.float32)
            self.li.start({m: float(self.home[i]) for i, m in enumerate(JOINTS)})
            self._started = True
            log.info("home pose (used at exit) = follower pose at start: %s", np.round(self.home, 1).tolist())
        self.li.hand_back()
        pose = self.sample_reset_pose()
        log.info("episode %d reset pose: %s", self.episode + 1, np.round(pose, 1).tolist())
        # gripper opens first (where it is), then the arm moves: a vial left in the gripper drops near the rack
        cur = self._state(self._obs_raw())
        self._move_to(np.concatenate([cur[:5], [self.g_open]]), 0.7)
        self._move_to(pose, self.cfg.reset_seconds)
        return pose

    def _make_obs(self, obs, *_):
        return {"agent_pos": self._state(obs), "pixels": {k: self._small(obs[k]) for k in ("ego", "external_D455")}}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if self.quit_requested:
            log.info("quit requested (q): cleaning up")
            self.close()
            import os

            os._exit(0)
        pose = self.move_to_reset_pose()
        ok = self._hold_until_enter(pose, f"\n=== episode {self.episode + 1}: put the vial in the gripper, then "
                                          f"{self.keys.label('enter')} (gripper closes; "
                                          f"{self.keys.label('quit')} = quit) ===")
        if not ok:
            if self.quit_requested:
                return self.reset()
            log.info("stop requested (Ctrl+C) during reset")
        closed = np.concatenate([pose[:5], [self.g_closed]])
        self._move_to(closed, 0.7)
        t_end = time.perf_counter() + 0.5  # let the grip settle
        while time.perf_counter() < t_end and not self.should_stop():
            t0 = time.perf_counter()
            sent = self._send(closed)
            self.li.follow(dict(zip(JOINTS, sent.tolist())))
            self._sleep_rest(t0)

        self.li.hand_back()
        self.target = closed.copy()
        self.grip_state = CLOSE
        obs = self._obs_raw()
        self.last_state = self._state(obs)
        self.discard_episode = False
        self.ep_start = time.perf_counter()
        self._tm.clear()
        self._last_step_end = None
        self._deadline = None
        self.episode += 1
        if getattr(self, "announce_running", True):
            k = self.keys.label
            print(f"=== episode {self.episode} running: {k('success')}=success  {k('failure')}=failure  "
                  f"{k('discard')}=discard  {k('toggle')}=take over until the episode ends ===", flush=True)
        return self._make_obs(obs), {}

    def step(self, action):
        t_step = time.perf_counter()
        if self._last_step_end is not None:
            self._tm["actor outside env (SAC, processors, queues)"] += (t_step - self._last_step_end) * 1e3
        a = np.asarray(action.detach().cpu() if hasattr(action, "detach") else action, dtype=np.float32).reshape(-1)
        arm_a = np.clip(a[:5], -1.0, 1.0)
        g_cmd = int(np.clip(np.round(a[5]), 0, 2)) if a.shape[0] > 5 else STAY

        # policy targets for this step
        start_target = self.target.copy()
        pos = self.last_state  # measured at the end of the previous step (no extra camera read)
        arm_goal = np.clip(start_target[:5] + self.scale * arm_a, self.low, self.high)
        arm_goal = np.clip(arm_goal, pos[:5] - self.cfg.max_lead, pos[:5] + self.cfg.max_lead)
        new_grip = self.grip_state if g_cmd == STAY else g_cmd
        g_goal = self.g_closed if new_grip == CLOSE else self.g_open

        human_ticks, events = 0, []
        sent = start_target
        leader_g0 = None
        n = self.cfg.ticks_per_step
        for tick in range(n):
            t0 = time.perf_counter()
            info = self._timed("leader read", self.li.pre_tick, manual_toggle=self.keys.take("toggle"))
            if info["event"]:
                events.append(info["event"])
            if info["state"] == "HUMAN":
                human_ticks += 1
                lp = info["leader_pos"]
                tgt = np.array([lp[m] for m in JOINTS], dtype=np.float32)
                if leader_g0 is None:
                    leader_g0 = float(sent[5])
            else:
                f = (tick + 1) / n
                tgt = np.concatenate([start_target[:5] + (arm_goal - start_target[:5]) * f, [g_goal]])
            sent = self._send(tgt)
            self._timed("leader write", self.li.post_tick, dict(zip(JOINTS, sent.tolist())))
            self._tm["tick overruns"] += (time.perf_counter() - t0) > self.dt
            self._timed("sleep (idle)", self._tick_wait)

        # executed action (what the learner stores)
        if human_ticks:
            arm_exec = np.clip((sent[:5] - start_target[:5]) / self.scale, -1.0, 1.0)
            mid = 0.5 * (self.g_closed + self.g_open)
            g_exec = STAY
            if self.grip_state == OPEN and sent[5] < mid:
                g_exec = CLOSE
            elif self.grip_state == CLOSE and sent[5] > mid:
                g_exec = OPEN
            self.target = sent.copy()
        else:
            arm_exec = arm_a
            g_exec = g_cmd
            self.target = np.concatenate([arm_goal, [g_goal]]).astype(np.float32)
        switched = (g_exec == CLOSE and self.grip_state == OPEN) or (g_exec == OPEN and self.grip_state == CLOSE)
        if g_exec != STAY:
            self.grip_state = g_exec
        executed = np.concatenate([arm_exec, [float(g_exec)]]).astype(np.float32)

        obs = self._obs_raw()
        self.last_state = self._state(obs)
        success = self.keys.take("success")
        failure = self.keys.take("failure")
        discard = self.keys.take("discard")
        quit_ = self.keys.take("quit")
        timeout = time.perf_counter() - self.ep_start > self.cfg.episode_s
        if quit_:
            self.quit_requested = True
        terminated = success or failure or discard or timeout or quit_
        reward = 1.0 if success else 0.0
        if discard or quit_:
            self.discard_episode = True
        if terminated:
            why = ("SUCCESS" if success else "DISCARD (r)" if discard else "failure (esc)" if failure
                   else "quit (q), episode discarded" if quit_ else "timeout")
            log.info("episode %d end: %s", self.episode, why)
            self._log_timing()
        info = {
            "is_intervention": human_ticks > 0,
            "executed_action": executed,
            "discrete_penalty": self.cfg.gripper_penalty if switched else 0.0,
            "discard": self.discard_episode,
            "events": events,
            "success": success,
        }
        self.last_info = info
        self._timed("rerun display", self._display, obs, arm_action=executed[:5], gripper_cmd=executed[5:],
                    sent=sent, intervention=float(human_ticks > 0), reward=reward)
        out = self._timed("obs resize", self._make_obs, obs)
        self._tm["steps"] += 1
        self._tm["env step total"] += (time.perf_counter() - t_step) * 1e3
        self._last_step_end = None if terminated else time.perf_counter()
        return out, reward, terminated, False, info


# ---------------------------------------------------------------------------------------------------------------
def _make_parts(cfg: PlaceEnvConfig):
    if cfg.mock:
        from residual_env import _make_mock_parts

        robot, _, _, li, _ = _make_mock_parts(cfg)
        return robot, None, None, li
    import os
    import types

    from leader_follow_test import Leader, make_hardware, torque_off_verified

    env = os.environ
    a = types.SimpleNamespace(
        robot_port=cfg.robot_port or env.get("ROBOT_PORT", "/dev/ttyACM0"),
        robot_id=cfg.robot_id or env.get("ROBOT_ID", "stC_robot"),
        teleop_port=cfg.teleop_port or env.get("TELEOP_PORT", "/dev/ttyACM1"),
        teleop_id=cfg.teleop_id or env.get("TELEOP_ID", "stC_teleop"),
        cam_gripper=cfg.cam_gripper or env.get("CAMERA_GRIPPER", "2"),
        cam_external=cfg.cam_external or env.get("CAMERA_EXTERNAL", "0"),
        max_relative_target=cfg.max_relative_target,
    )
    robot, teleop = make_hardware(a)
    robot.connect()
    try:
        teleop.connect()
        leader = Leader(teleop, cfg.intervention.leader_p, cfg.intervention.leader_torque_limit)
        li = LeaderIntervention(leader, cfg.intervention, cfg.control_fps)
    except BaseException:
        torque_off_verified(robot.bus, "follower")
        if teleop.is_connected:
            teleop.disconnect()
        robot.disconnect()
        raise
    log.info("place env config: %s", asdict(cfg))
    return robot, teleop, leader, li
