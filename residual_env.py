"""Residual RL env for HIL-SERL on the SO-101: frozen Diffusion base policy + SAC residual + leader intervention.

One env step (10 Hz) = `ticks_per_step` control ticks at 30 Hz. Each tick:
    base  = Diffusion(current observation)                 (absolute joint targets, -100..100 / gripper 0..100)
    POLICY: follower <- clip(base + delta * a)             a = SAC action in [-1, 1]^6, held for the whole step
    HUMAN : follower <- leader position                    (leader grabbed -> torque off, see leader_intervention)
The action reported to the learner is what was really executed, as a residual: clip((sent - base) / delta, -1, 1).

Observation (raw, before LeRobot's VanillaObservationProcessorStep):
    agent_pos          6 follower joints                          -> observation.state
    environment_state  base action the next tick will use (6)     -> observation.environment_state
    pixels             {"ego", "external_D455"} HxWx3 uint8       -> observation.images.*  (cropped / resized later)

Episode end (keys.py): s = success (reward 1), esc = failure, r = discard (info["discard"]), timeout = failure.
All ends are `terminated` (no bootstrapping across episodes; see README).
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

from keys import Keys
from leader_intervention import InterventionConfig, LeaderIntervention

log = logging.getLogger("residual_env")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LOW = np.array([-100, -100, -100, -100, -100, 0], dtype=np.float32)
HIGH = np.array([100, 100, 100, 100, 100, 100], dtype=np.float32)


@dataclass
class ResidualEnvConfig:
    policy_path: str = str(Path.home() / "vials/outputs/diffusion_vials_all_v1_t1/checkpoints/last/pretrained_model")
    task: str = "Pick up the vial and place it in the rack"
    # residual scale per joint (units of the -100..100 joint scale; gripper 0..100)
    delta: list[float] = field(default_factory=lambda: [3.0, 3.0, 3.0, 3.0, 3.0, 6.0])
    control_fps: int = 30
    ticks_per_step: int = 3  # env fps = control_fps / ticks_per_step = 10 Hz
    episode_s: float = 45.0
    home_seconds: float = 3.0
    max_relative_target: float = 10.0
    intervention_penalty: float = 0.0  # added to the reward of every step with a human takeover (e.g. -0.05)
    # hardware: empty = from ~/Sim-to-Real-SO-101-Workshop/docker/env variables
    robot_port: str = ""
    robot_id: str = ""
    teleop_port: str = ""
    teleop_id: str = ""
    cam_gripper: str = ""
    cam_external: str = ""
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    obs_image_size: int = 128  # images resized here with OpenCV (LeRobot's CPU resize is sometimes ~70 ms); 0 = off
    display: bool = True  # rerun window: both cameras + base / residual / sent / intervention curves
    mock: bool = False  # fake robot / leader / base policy, for testing actor <-> learner without hardware

    @classmethod
    def load(cls, path: str | None) -> "ResidualEnvConfig":
        if not path:
            return cls()
        d = json.loads(Path(path).read_text())
        icfg = InterventionConfig(**d.pop("intervention", {}))
        return cls(**d, intervention=icfg)


class ResidualSO101Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: ResidualEnvConfig):
        super().__init__()
        self.cfg = cfg
        self.delta = np.asarray(cfg.delta, dtype=np.float32)
        self.dt = 1.0 / cfg.control_fps
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({})  # unused by LeRobot's actor
        self.keys = Keys() if not cfg.mock else _MockKeys()
        # rerun BEFORE the cameras open: a viewer spawned later inherits the camera file handles and keeps
        # /dev/videoN busy after this program exits
        self._viz = False
        if cfg.display and not cfg.mock:
            try:
                from lerobot.utils.visualization_utils import init_rerun

                init_rerun(session_name="hilserl_residual")
                self._viz = True
            except Exception as e:  # noqa: BLE001
                log.warning("rerun display disabled: %s", e)
        self.robot, self.teleop, self.leader, self.li, self.base = _make_parts(cfg)
        self.home = None
        self.pending_base: np.ndarray | None = None
        self.last_info: dict = {}
        self.discard_episode = False
        self.quit_requested = False
        self.closed = False
        self.ep_start = 0.0
        self.episode = 0
        self._started = False
        self._tm = defaultdict(float)  # per-episode timing sums (ms), logged at episode end
        self._last_step_end = None
        self._deadline = None
        # set by run_actor.py to LeRobot's shutdown event (Ctrl+C), so reset() does not block on ENTER
        self.should_stop = lambda: False

    # ------------------------------------------------------------------ helpers
    def _timed(self, name, f, *a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            self._tm[name] += (time.perf_counter() - t) * 1e3

    def _obs_raw(self):
        return self._timed("obs (cameras+follower read)", self.robot.get_observation)

    @staticmethod
    def _state(obs) -> np.ndarray:
        return np.array([obs[f"{m}.pos"] for m in JOINTS], dtype=np.float32)

    def _base(self, obs) -> np.ndarray:
        act = self._timed("diffusion", self.base, obs)
        return np.array([act[f"{m}.pos"] for m in JOINTS], dtype=np.float32)

    def _send(self, target: np.ndarray) -> np.ndarray:
        target = np.clip(target, LOW, HIGH)
        sent = self._timed("follower send", self.robot.send_action,
                           {f"{m}.pos": float(target[i]) for i, m in enumerate(JOINTS)})
        return np.array([sent[f"{m}.pos"] for m in JOINTS], dtype=np.float32)

    def _make_obs(self, obs, base_next: np.ndarray) -> dict:
        return {
            "agent_pos": self._state(obs),
            "environment_state": base_next.astype(np.float32),
            "pixels": {k: self._small(obs[k]) for k in ("ego", "external_D455")},
        }

    def _small(self, img):
        n = self.cfg.obs_image_size
        if not n or img.shape[:2] == (n, n):
            return img
        import cv2

        return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)

    def _display(self, obs, **curves):
        """Best effort: a display problem must never stop the arm."""
        if not self._viz:
            return
        try:
            from lerobot.utils.visualization_utils import log_rerun_data

            import cv2

            # half size + JPEG: full-size raw frames filled rerun's 1 GiB buffer within about a minute
            o = {k: cv2.resize(obs[k], (obs[k].shape[1] // 2, obs[k].shape[0] // 2), interpolation=cv2.INTER_AREA)
                 for k in ("ego", "external_D455")}
            o["state"] = self._state(obs)
            o.update({k: v for k, v in curves.items() if k in ("intervention", "reward", "episode")})
            act = {k: np.asarray(v, dtype=np.float32) for k, v in curves.items()
                   if k not in ("intervention", "reward", "episode")}
            log_rerun_data(observation=o, action=act or None, compress_images=True)
        except Exception as e:  # noqa: BLE001
            log.warning("rerun display error (display turned off): %s", e)
            self._viz = False

    def _tick_wait(self):
        """Episode ticks run on a fixed 30 Hz clock: time the actor spends outside step() (SAC, LeRobot processors)
        is taken out of the next tick's sleep instead of being added on top. More than one tick behind -> resync."""
        now = time.perf_counter()
        if self._deadline is None or now > self._deadline + self.dt:
            self._deadline = now
        else:
            self._deadline += self.dt
            if self._deadline > now:
                time.sleep(self._deadline - now)

    def _sleep_rest(self, t0: float):
        busy = time.perf_counter() - t0
        if busy < self.dt:
            time.sleep(self.dt - busy)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.quit_requested:
            log.info("quit requested (q): cleaning up")
            self.close()
            import os

            os._exit(0)
        if not self._started:
            start = self.robot.bus.sync_read("Present_Position")
            self.home = np.array([start[m] for m in JOINTS], dtype=np.float32)
            self.li.start({m: float(self.home[i]) for i, m in enumerate(JOINTS)})
            self._started = True
            log.info("home pose = follower pose at start: %s", np.round(self.home, 1).tolist())

        # 1. leader back to policy mode, follower smoothly home (leader mirrors it)
        self.li.hand_back()
        cur = self._state(self._obs_raw())
        n = max(int(self.cfg.home_seconds * self.cfg.control_fps), 1)
        for i in range(1, n + 1):
            if self.should_stop():
                break
            t0 = time.perf_counter()
            sent = self._send(cur + (self.home - cur) * i / n)
            self.li.follow(dict(zip(JOINTS, sent.tolist())))
            self._sleep_rest(t0)

        # 2. wait for the scene reset (hold pose)
        self.keys.clear()
        print(f"\n=== episode {self.episode + 1}: reset the vial / rack, then press ENTER "
              f"(q = quit) ===", flush=True)
        wait_ticks = 0
        while not self.keys.take("enter"):
            if self.should_stop():
                log.info("stop requested (Ctrl+C) while waiting for ENTER")
                break
            t0 = time.perf_counter()
            wait_ticks += 1
            if self._viz and wait_ticks % 6 == 0:
                self._display(self._obs_raw(), intervention=0.0)
            if self.keys.take("quit"):
                self.quit_requested = True
                return self.reset()
            sent = self._send(self.home)
            self.li.follow(dict(zip(JOINTS, sent.tolist())))
            self._sleep_rest(t0)
        self.keys.clear()

        # 3. fresh base-policy history, detection grace, first observation
        self.base.reset()
        self.li.hand_back()
        obs = self._obs_raw()
        self._begin_episode(obs)
        self.discard_episode = False
        self.ep_start = time.perf_counter()
        self._tm.clear()
        self._last_step_end = None
        self._deadline = None
        self.episode += 1
        hint = ("space=takeover" if self.cfg.intervention.auto_takeover or self.cfg.intervention.allow_handback
                else "space=take over until the episode ends")
        print(f"=== episode {self.episode} running: s=success  esc=failure  r=discard  {hint} ===",
              flush=True)
        return self._make_obs(obs, self.pending_base), {}

    def _begin_episode(self, obs):
        """First observation of an episode (subclasses may override)."""
        self.pending_base = self._base(obs)

    def step(self, action):
        t_step = time.perf_counter()
        if self._last_step_end is not None:
            self._tm["actor outside env (SAC, processors, queues)"] += (t_step - self._last_step_end) * 1e3
        a = np.asarray(action.detach().cpu() if hasattr(action, "detach") else action, dtype=np.float32).reshape(-1)
        a = np.clip(a[:6], -1.0, 1.0)
        human_ticks, events = 0, []
        base = self.pending_base
        obs = None
        sent = base
        for tick in range(self.cfg.ticks_per_step):
            t0 = time.perf_counter()
            info = self._timed("leader read", self.li.pre_tick, manual_toggle=self.keys.take("toggle"))
            if info["event"]:
                events.append(info["event"])
            if info["handback"]:
                self.base.reset()  # stale observation history after the human drove the arm
                obs = self._obs_raw()
                base = self._base(obs)
            elif tick > 0:
                obs = self._obs_raw()
                base = self._base(obs)
            if info["state"] == "HUMAN":
                human_ticks += 1
                lp = info["leader_pos"]
                target = np.array([lp[m] for m in JOINTS], dtype=np.float32)
            else:
                target = base + self.delta * a
            sent = self._send(target)
            self._timed("leader write", self.li.post_tick, dict(zip(JOINTS, sent.tolist())))
            busy = (time.perf_counter() - t0) * 1e3
            self._tm["tick overruns"] += busy > self.dt * 1e3
            self._timed("sleep (idle)", self._tick_wait)

        executed = np.clip((sent - base) / self.delta, -1.0, 1.0).astype(np.float32)
        obs = self._obs_raw()
        self.pending_base = self._base(obs)

        success = self.keys.take("success")
        failure = self.keys.take("failure")
        discard = self.keys.take("discard")
        quit_ = self.keys.take("quit")
        timeout = time.perf_counter() - self.ep_start > self.cfg.episode_s
        if quit_:
            self.quit_requested = True
        terminated = success or failure or discard or timeout or quit_
        reward = 1.0 if success else 0.0
        if human_ticks:
            reward += self.cfg.intervention_penalty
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
            "discard": self.discard_episode,
            "events": events,
            "success": success,
        }
        self.last_info = info
        self._timed("rerun display", self._display, obs, base=base, residual=executed, sent=sent,
                    intervention=float(human_ticks > 0), reward=reward)
        out = self._timed("obs resize", self._make_obs, obs, self.pending_base)
        self._tm["steps"] += 1
        self._tm["env step total"] += (time.perf_counter() - t_step) * 1e3
        self._last_step_end = None if terminated else time.perf_counter()
        return out, reward, terminated, False, info

    def _log_timing(self):
        tm, n = self._tm, max(self._tm["steps"], 1)
        total = tm["env step total"] + tm["actor outside env (SAC, processors, queues)"]
        lines = [f"episode {self.episode} timing: {n:.0f} steps, {1000 * n / max(total, 1e-6):.1f} Hz "
                 f"(target {self.cfg.control_fps / self.cfg.ticks_per_step:.0f}), "
                 f"{tm['tick overruns']:.0f} of {n * self.cfg.ticks_per_step:.0f} ticks over {self.dt * 1e3:.0f} ms"]
        for k, v in sorted(tm.items(), key=lambda kv: -kv[1]):
            if k not in ("steps", "tick overruns"):
                lines.append(f"    {k:45s} {v / n:7.1f} ms/step")
        log.info("\n".join(lines))
        self._tm.clear()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.cfg.mock:
            return
        from leader_follow_test import cleanup

        home = None if self.home is None else {m: float(self.home[i]) for i, m in enumerate(JOINTS)}
        cleanup(self.robot, self.teleop, self.leader, home, self.cfg.control_fps)


# ---------------------------------------------------------------------------------------------------------------
def _make_parts(cfg: ResidualEnvConfig):
    if cfg.mock:
        return _make_mock_parts(cfg)
    import os
    import types

    from leader_follow_test import Leader, PolicyRunner, make_hardware, torque_off_verified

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
    robot.connect()  # follower torque ON from here
    try:
        teleop.connect()
        leader = Leader(teleop, cfg.intervention.leader_p, cfg.intervention.leader_torque_limit)
        li = LeaderIntervention(leader, cfg.intervention, cfg.control_fps)
        base = PolicyRunner(cfg.policy_path, robot, cfg.task)
    except BaseException:
        torque_off_verified(robot.bus, "follower")
        if teleop.is_connected:
            teleop.disconnect()
        robot.disconnect()
        raise
    log.info("residual env config: %s", asdict(cfg))
    return robot, teleop, leader, li, base


# ----------------------------------------------------------------------------- mock hardware (cfg.mock = true)
class _MockKeys:
    """Scripted keys: episodes 1, 2 succeed after 20 steps; episode 3 is discarded (r) after 10 steps."""

    def __init__(self):
        self.n = 0
        self.ep = 0

    def take(self, name):
        if name == "enter":
            self.ep += 1
            self.n = 0
            return True
        if name == "toggle":
            self.n += 1
            return False
        steps = self.n // 3  # 3 ticks per env step
        if name == "discard":
            return self.ep % 3 == 0 and steps >= 10
        if name == "success":
            return self.ep % 3 != 0 and steps >= 20
        return False

    def peek(self, name):
        return name != "enter" and self.take(name)

    def clear(self, *a):
        pass


def _make_mock_parts(cfg):
    class Bus:
        def sync_read(self, name, **k):
            return {m: 0.0 for m in JOINTS}

    class Robot:
        name = "so_follower"

        def __init__(self):
            self.bus, self.q = Bus(), np.zeros(6, dtype=np.float32)

        def get_observation(self):
            o = {f"{m}.pos": float(self.q[i]) for i, m in enumerate(JOINTS)}
            o["ego"] = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            o["external_D455"] = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            return o

        def send_action(self, act):
            self.q = np.array([act[f"{m}.pos"] for m in JOINTS], dtype=np.float32)
            return dict(act)

    class LI:
        """Human 'takes over' during ticks 30..59 of every episode, leader held at 5 on every joint."""

        def __init__(self):
            self.state, self.n = "POLICY", 0

        def start(self, *a): pass
        def follow(self, *a): pass
        def post_tick(self, *a): pass

        def hand_back(self):
            self.state, self.n = "POLICY", 0

        def pre_tick(self, manual_toggle=False):
            self.n += 1
            new = "HUMAN" if 30 <= self.n < 60 else "POLICY"
            ev = {"takeover": new == "HUMAN" and self.state == "POLICY",
                  "handback": new == "POLICY" and self.state == "HUMAN"}
            self.state = new
            event = "mock takeover" if ev["takeover"] else "mock hand-back" if ev["handback"] else ""
            return {"state": new, "event": event, **ev, "leader_pos": {m: 5.0 for m in JOINTS}}

    class Base:
        def __init__(self):
            self.t = 0

        def reset(self):
            self.t = 0

        def __call__(self, obs):
            self.t += 1
            return {f"{m}.pos": 10.0 * np.sin(self.t / 30.0) for m in JOINTS}

    return Robot(), None, None, LI(), Base()
