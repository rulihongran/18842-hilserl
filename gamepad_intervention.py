"""PS5 gamepad takeover for the HIL-SERL envs: same interface as leader_intervention.LeaderIntervention
(start / follow / hand_back / pre_tick / post_tick, state "POLICY" | "HUMAN", info["leader_pos"]), so the envs use
it unchanged. The leader arm is not used at all.

    L1                   take over (and hand back, if intervention.allow_handback)
    left stick           end effector x (up = forward) / y (left = left)     velocity
    d-pad up / down      z
    right stick up/down  pitch,  left/right  roll (wrist_roll)
    d-pad right / left   gripper open / close

On takeover the end-effector target starts at the follower command that was being sent (no jump). Each tick the
target moves with the sticks, IK (ee_kinematics, 4-joint DLS for x, y, z, pitch) gives the joint command; a target
that IK cannot reach, or that needs a joint jump > max_joint_step, is refused (the arm holds). Workspace clamp:
z >= z_min, r_min <= horizontal radius <= r_max. Sticks released = hold.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from ee_kinematics import ARM

log = logging.getLogger("gamepad_intervention")
JOINTS = ARM + ["gripper"]


@dataclass
class GamepadTakeoverConfig:
    lin_speed: float = 0.05  # m/s at full stick (x, y)
    z_speed: float = 0.04  # m/s, d-pad
    pitch_speed: float = 0.8  # rad/s
    roll_speed: float = 1.2  # rad/s
    grip_speed: float = 60.0  # gripper units (0..100) per s
    invert_pitch: bool = False  # True: right stick up = tool tips up
    z_min: float = 0.01  # m, lowest gripper_frame height
    r_min: float = 0.10  # m, horizontal radius from the base axis
    r_max: float = 0.40
    max_joint_step: float = 0.15  # rad per tick; larger IK jump = refused


class GamepadIntervention:
    def __init__(self, gamepad, kin, cfg: GamepadTakeoverConfig, fps: int, allow_handback: bool = False):
        """gamepad: gamepad.Gamepad (the env's button device, shared). kin: ee_kinematics.SO101Kinematics."""
        self.gp, self.kin, self.cfg = gamepad, kin, cfg
        self.dt = 1.0 / fps
        self.allow_handback = allow_handback
        self.state = "POLICY"
        self.n_takeover = 0
        self.last_sent: dict[str, float] | None = None
        self._n_reject = 0

    # ------------------------------------------------------------------ LeaderIntervention interface
    def start(self, follower_pos: dict[str, float]):
        self.last_sent = dict(follower_pos)
        self.state = "POLICY"

    def follow(self, sent: dict[str, float]):
        self.last_sent = dict(sent)

    def post_tick(self, sent: dict[str, float]):
        self.last_sent = dict(sent)

    def hand_back(self):
        if self.state == "HUMAN":
            log.info("gamepad hand-back")
        self.state = "POLICY"

    def pre_tick(self, manual_toggle: bool = False) -> dict:
        event, takeover, handback = "", False, False
        if self.state == "POLICY":
            if manual_toggle:
                if self.last_sent is None:
                    log.warning("gamepad takeover refused: no follower command yet")
                else:
                    self._begin()
                    takeover, event = True, "gamepad takeover (L1)"
        elif manual_toggle and self.allow_handback:
            self.state, handback, event = "POLICY", True, "gamepad hand-back (L1)"
        if event:
            log.info(event)
        lp = self._tick() if self.state == "HUMAN" else None
        return {"state": self.state, "event": event, "takeover": takeover, "handback": handback,
                "leader_pos": lp, "err": {}}

    # ------------------------------------------------------------------ end-effector control
    def _begin(self):
        s = self.last_sent
        self.q_cmd = self.kin.norm_to_rad([s[m] for m in ARM])
        self.grip = float(s["gripper"])
        self.pos, self.pitch = self.kin.fk(self.q_cmd)
        self.roll = float(self.q_cmd[4])
        self.state = "HUMAN"
        self.n_takeover += 1
        if not self.gp.connected:
            log.warning("gamepad NOT connected: the arm holds until it reconnects")

    def _clamp(self, pos):
        c, pos = self.cfg, pos.copy()
        pos[2] = max(pos[2], c.z_min)
        r = float(np.hypot(pos[0], pos[1]))
        if r > 1e-6 and not c.r_min <= r <= c.r_max:
            pos[:2] *= np.clip(r, c.r_min, c.r_max) / r
        return pos

    def _tick(self) -> dict[str, float]:
        c, dt = self.cfg, self.dt
        ax = self.gp.axes()  # all 0 when disconnected = hold
        self.grip = float(np.clip(self.grip + dt * c.grip_speed * ax["grip"], 0.0, 100.0))
        if any(v != 0.0 for k, v in ax.items() if k != "grip"):
            sp = -1.0 if c.invert_pitch else 1.0
            new_pos = self._clamp(self.pos + dt * np.array([c.lin_speed * ax["x"], c.lin_speed * ax["y"],
                                                             c.z_speed * ax["z"]]))
            new_pitch = float(np.clip(self.pitch + sp * dt * c.pitch_speed * ax["pitch"],
                                      np.deg2rad(-90), np.deg2rad(135)))
            new_roll = float(np.clip(self.roll + dt * c.roll_speed * ax["roll"], self.kin.lo[4], self.kin.hi[4]))
            q, ok, pe, ae = self.kin.ik(new_pos, new_pitch, new_roll, self.q_cmd)
            if ok and np.abs(q - self.q_cmd).max() <= c.max_joint_step:
                self.q_cmd, self.pos, self.pitch, self.roll = q, new_pos, new_pitch, new_roll
            else:
                self._n_reject += 1
                if self._n_reject % 15 == 1:
                    log.warning("gamepad target not reachable (pos err %.1f mm, pitch err %.1f deg): holding",
                                pe * 1000, np.rad2deg(ae))
        norm = self.kin.rad_to_norm(self.q_cmd)
        return {**{m: float(v) for m, v in zip(ARM, norm)}, "gripper": self.grip}


def _selftest():
    """Offline: fake gamepad pushing the left stick forward, check continuity at takeover and motion."""
    from ee_kinematics import SO101Kinematics

    class FakePad:
        connected = True

        def __init__(self):
            self.ax = {"x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "roll": 0.0, "grip": 0.0}

        def axes(self):
            return dict(self.ax)

    kin = SO101Kinematics(None)
    pad = FakePad()
    gi = GamepadIntervention(pad, kin, GamepadTakeoverConfig(), 30)
    sent = {"shoulder_pan": 5.0, "shoulder_lift": -20.0, "elbow_flex": 30.0, "wrist_flex": 40.0,
            "wrist_roll": 3.0, "gripper": 12.0}
    gi.post_tick(sent)
    info = gi.pre_tick(manual_toggle=True)
    jump = max(abs(info["leader_pos"][m] - sent[m]) for m in JOINTS)
    print(f"state {info['state']}, takeover {info['takeover']}, jump at takeover {jump:.3f} units")
    p0 = gi.pos.copy()
    pad.ax["x"], pad.ax["grip"] = 1.0, -1.0
    ts = []
    for _ in range(30):
        t = time.perf_counter()
        lp = gi.pre_tick()["leader_pos"]
        ts.append(time.perf_counter() - t)
        gi.post_tick(lp)
    print(f"1 s full stick forward: moved {np.round((gi.pos - p0) * 100, 2)} cm (expect ~[5, 0, 0]), "
          f"gripper {lp['gripper']:.1f} (expect 0), tick time median {np.median(ts)*1e3:.2f} ms "
          f"max {np.max(ts)*1e3:.1f} ms")
    pad.ax["x"] = pad.ax["grip"] = 0.0
    a = gi.pre_tick()["leader_pos"]
    b = gi.pre_tick()["leader_pos"]
    print("sticks released -> hold:", max(abs(a[m] - b[m]) for m in JOINTS) < 1e-9)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _selftest()
