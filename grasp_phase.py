"""Grasp detection for the grasp phase (Diffusion alone grasps the vial, then the RL episode starts).

Per 30 Hz tick, from the follower gripper state g and the gripper command c that was sent:
    held  = c < cmd_max  and  g - c > gap_min  and  g > state_min  and  |g - g_prev| < vel_max
            (commanded closed, but the jaws stopped open on the vial and are not moving)
    onset = held for hold_s (short drop-outs below lost_s are tolerated)
    done  = after onset, the end effector rose lift_cm above its lowest z since onset (FK, ee_kinematics)

Thresholds from autorobo/vials_all_v1 (621 demos, 30 Hz; see grasp_stats in the commit message / CLAUDE.md):
    empty closed gripper state  p99 4.1      holding the vial  p1 10.8, p50 13.2, p99 19.0
    rule above with hold 0.3 s finds a grasp in 598/621 demos (96%; misses = barely squeezing, gap < 6)
    onset -> +3 cm lift: p50 0.5 s, p95 1.1 s; gripper still held at +3 cm in 98.8%
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("grasp_phase")


@dataclass
class GraspConfig:
    cmd_max: float = 12.0  # gripper command below this = "closing / closed"
    gap_min: float = 6.0  # follower gripper state - command above this = jaws blocked by the vial
    state_min: float = 7.0  # follower gripper state above this (empty closed <= ~4)
    vel_max: float = 0.5  # |gripper state change| per tick below this = jaws not moving
    hold_s: float = 0.3  # held this long -> grasp onset
    lost_s: float = 0.3  # not held this long -> onset cleared
    lift_cm: float = 3.0  # rise after onset needed to switch; 0 = switch at onset
    timeout_s: float = 25.0  # no grasp by then -> back home, retry (nothing stored)


class GraspDetector:
    def __init__(self, cfg: GraspConfig, fps: int, kin=None):
        """kin: ee_kinematics.SO101Kinematics (needed when cfg.lift_cm > 0)."""
        self.cfg, self.kin = cfg, kin
        self.hold_n = max(1, round(cfg.hold_s * fps))
        self.lost_n = max(1, round(cfg.lost_s * fps))
        if cfg.lift_cm > 0 and kin is None:
            raise ValueError("lift_cm > 0 needs a kinematics model")
        self.reset()

    def reset(self):
        self.prev_g = None
        self.run = self.lost = 0
        self.z_min = None  # lowest z since onset (None = no onset)
        self.rise = 0.0

    def _z(self, state) -> float:
        return float(self.kin.fk(self.kin.norm_to_rad(state[:5]))[0][2])

    def update(self, state: np.ndarray, cmd: np.ndarray) -> bool:
        """state: 6 follower joints, cmd: 6 joint command sent this tick. True = grasped and lifted."""
        c = self.cfg
        g, gc = float(state[5]), float(cmd[5])
        vel = 0.0 if self.prev_g is None else abs(g - self.prev_g)
        self.prev_g = g
        held = gc < c.cmd_max and g - gc > c.gap_min and g > c.state_min and vel < c.vel_max
        if held:
            self.run, self.lost = self.run + 1, 0
        else:
            self.lost += 1
            if self.lost >= self.lost_n:
                if self.z_min is not None:
                    log.info("grasp lost before the lift (gripper %.1f, cmd %.1f)", g, gc)
                self.run, self.z_min, self.rise = 0, None, 0.0
        if self.z_min is None and self.run >= self.hold_n:
            self.z_min = self._z(state) if c.lift_cm > 0 else 0.0
            log.info("grasp onset: gripper %.1f (cmd %.1f)", g, gc)
        if self.z_min is None:
            return False
        if c.lift_cm <= 0:
            return True
        z = self._z(state)
        self.z_min = min(self.z_min, z)
        self.rise = z - self.z_min
        return self.rise * 100 >= c.lift_cm
