"""Leader-arm intervention for the residual HIL-SERL env.

Same behaviour as the loop in `leader_follow_test.py` (which stays the stand-alone test tool), packaged as a class
that an env calls twice per 30 Hz control tick:

    info = li.pre_tick(manual_toggle)     # read leader, detect takeover / hand-back
    ... follower command = policy (POLICY) or info["leader_pos"] (HUMAN) ...
    li.post_tick(sent)                    # leader follows what the follower was sent (+ gravity comp)

States: "POLICY" (leader torque on, follows the follower) / "HUMAN" (leader torque off, follower follows leader).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leader_follow_test import ARM, JOINTS, Leader, smooth_leader

log = logging.getLogger("leader_intervention")


@dataclass
class InterventionConfig:
    thresholds: str = str(Path.home() / "vials/outputs/hilserl_leader_test/thresholds.json")
    leader_p: int = 20
    leader_torque_limit: int = 1000
    k: int = 3  # frames over threshold -> takeover
    grace: float = 2.0  # s without detection after start / hand-back
    auto_handback: bool = False  # default: hand back with space while still holding the leader
    release_speed: float = 4.0
    release_time: float = 0.8
    gravity_comp: bool = True
    comp_ki: float = 1.0
    comp_ki_settle: float = 3.0
    comp_max: float = 10.0
    comp_freeze: float = 0.5
    auto_takeover: bool = True  # False: only space takes over (no detection, no false takeovers)
    allow_handback: bool = True  # False: once taken over, the human keeps control until the episode ends


def load_thresholds(cfg: InterventionConfig) -> dict[str, float]:
    p = Path(cfg.thresholds)
    if not p.exists():
        raise SystemExit(f"No thresholds file {p}: run leader_follow_test.py --mode=calibrate first.")
    f = json.loads(p.read_text())
    keys = ("gravity_comp", "leader_p", "leader_torque_limit", "comp_ki", "comp_max")
    calib = {k: f.get(k) for k in keys}
    now = {k: getattr(cfg, k) for k in keys}
    if calib != now:
        log.warning("thresholds calibrated with %s but intervention uses %s -> recalibrate with the same "
                    "options, otherwise expect false takeovers", calib, now)
    return f["error_threshold"]


class LeaderIntervention:
    def __init__(self, leader: Leader, cfg: InterventionConfig, fps: int):
        self.leader, self.cfg, self.dt = leader, cfg, 1.0 / fps
        self.fps = fps
        if cfg.auto_takeover:
            self.thr = load_thresholds(cfg)
        elif Path(cfg.thresholds).exists():  # still used to freeze gravity comp while the leader is pushed
            self.thr = json.loads(Path(cfg.thresholds).read_text())["error_threshold"]
        else:
            self.thr = {m: float("inf") for m in JOINTS}
        self.state = "POLICY"
        self.comp = {m: 0.0 for m in JOINTS}
        self.prev_goal: dict[str, float] | None = None
        self.prev_leader: dict[str, float] | None = None
        self.over = 0
        self.still_t = 0.0
        self.grace_until = 0.0
        self._hit: list[str] = []
        self._near: list[str] = []
        self._settling = True
        self._err_s: dict[str, float] = {}
        self._event = ""
        self.n_takeover = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self, follower_pos: dict[str, float]):
        """Leader torque on and moved onto the follower pose (do not hold the leader)."""
        self.leader.setup()
        self.leader.enable()
        smooth_leader(self.leader, follower_pos, 2.0, self.fps)
        self.state = "POLICY"
        self.prev_goal = dict(follower_pos)
        self.prev_leader = self.leader.pos()
        self.grace_until = time.perf_counter() + self.cfg.grace

    def hand_back(self):
        """Force POLICY state (e.g. at episode end / reset). Leader holds where it is."""
        if self.state == "HUMAN":
            self.leader.enable()
            self.prev_goal = self.leader.pos()
        self.state, self.over, self.still_t = "POLICY", 0, 0.0
        self.grace_until = time.perf_counter() + self.cfg.grace

    # ------------------------------------------------------------------ per 30 Hz tick
    def pre_tick(self, manual_toggle: bool = False) -> dict:
        c, now = self.cfg, time.perf_counter()
        lp = self.leader.pos()
        speed = max(abs(lp[m] - self.prev_leader[m]) for m in ARM) / self.dt
        self.prev_leader = lp
        self._err_s = {m: self.prev_goal[m] - lp[m] for m in JOINTS}
        err = {m: abs(v) for m, v in self._err_s.items()}
        self._settling = now <= self.grace_until
        self._hit = []
        self._near = [] if self._settling else [m for m in JOINTS if err[m] > c.comp_freeze * self.thr[m]]
        event, takeover, handback = "", False, False

        if self.state == "POLICY":
            if not self._settling and self.cfg.auto_takeover:
                self._hit = [m for m in JOINTS if err[m] > self.thr[m]]
                self.over = self.over + 1 if self._hit else 0
                if self.over >= c.k:
                    takeover = True
                    event = "auto takeover (" + ",".join(
                        f"{m}:{err[m]:.1f}>{self.thr[m]:.1f}" for m in self._hit) + ")"
            if manual_toggle:
                takeover, event = True, "manual takeover (space)"
            if takeover:
                self.leader.disable()
                self.state, self.over, self.still_t = "HUMAN", 0, 0.0
                self.n_takeover += 1
        else:
            self.still_t = self.still_t + self.dt if speed < c.release_speed else 0.0
            if c.allow_handback and (manual_toggle or (c.auto_handback and self.still_t >= c.release_time)):
                handback = True
                event = "manual hand-back (space)" if manual_toggle else f"auto hand-back (still {self.still_t:.1f}s)"
                self.leader.enable()
                self.state, self.grace_until = "POLICY", time.perf_counter() + c.grace
        self._event = event
        if event:
            log.info(event)
        return {"state": self.state, "event": event, "takeover": takeover, "handback": handback,
                "leader_pos": lp, "err": err}

    def follow(self, sent: dict[str, float]):
        """Leader mirrors the follower (with the current gravity offset) without detection / integration.
        Used while the env moves the follower to the home pose and waits for the scene reset."""
        if self.state == "POLICY" and self.leader.torque_on:
            goal = {m: float(np.clip(sent[m] + self.comp[m], -100.0, 100.0)) for m in ARM}
            goal["gripper"] = sent["gripper"]
            self.leader.goal(goal)
        self.prev_goal = dict(sent)
        self.prev_leader = self.leader.pos()

    def post_tick(self, sent: dict[str, float]):
        """`sent`: follower command actually sent (motor-name keys)."""
        c = self.cfg
        if self.state == "POLICY" and self.leader.torque_on:
            if c.gravity_comp and not self._event and not self._hit and not self._near:
                ki = c.comp_ki_settle if self._settling else c.comp_ki
                for m in ARM:
                    self.comp[m] = float(np.clip(self.comp[m] + ki * self._err_s[m] * self.dt,
                                                 -c.comp_max, c.comp_max))
            goal = {m: float(np.clip(sent[m] + self.comp[m], -100.0, 100.0)) for m in ARM}
            goal["gripper"] = sent["gripper"]
            self.leader.goal(goal)
            self.prev_goal = dict(sent)
        else:
            self.prev_goal = dict(self.prev_leader)
