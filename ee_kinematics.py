"""SO-101 end-effector kinematics (placo FK on urdf/so101/so101_kinematics.urdf).

The SO-101 arm has 5 joints, so the controllable end-effector coordinates are
    x, y, z  (gripper_frame_link in base_link, metres; x = forward at shoulder_pan 0, y = left, z = up)
    pitch    tool axis angle below horizontal (rad, + = pointing down, 0 = horizontal, pi/2 = straight down)
    roll     = the wrist_roll joint itself (the tool axis is the wrist_roll axis)
Yaw follows from x, y (shoulder_pan) and is not controllable.

IK: damped least squares on [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex] for (x, y, z, pitch) with
wrist_roll fixed to the commanded roll; numerical Jacobian, joint limits from the follower calibration.

Units: LeRobot use_degrees=False normalises arm joints to -100..100 over the calibrated range;
degrees (LeRobot use_degrees=True, = URDF angle for so101_new_calib) = norm/100 * (max-min)/2 * 360/4095.

    python ee_kinematics.py      # offline self-test: random joints -> FK -> IK round trip
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import placo

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
URDF = Path(__file__).resolve().parent / "urdf/so101/so101_kinematics.urdf"
TIP = "gripper_frame_link"
CALIB_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so101_follower"


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class SO101Kinematics:
    def __init__(self, calib_path: str | Path | None = None, urdf: str | Path = URDF, margin: float = 3.0,
                 pitch_weight: float = 0.1):
        """calib_path: follower calibration json (None = ideal +-180 deg ranges, for offline tests).
        margin: units (of -100..100) kept away from the calibrated limits. pitch_weight: m per rad in IK."""
        self.robot = placo.RobotWrapper(str(urdf))
        self.w = pitch_weight
        # norm -> rad scale per joint
        if calib_path is not None:
            cal = json.loads(Path(calib_path).read_text())
            for m in ARM:
                if cal[m].get("drive_mode", 0):
                    raise ValueError(f"{m}: drive_mode 1 not supported")
            self.scale = np.array([(cal[m]["range_max"] - cal[m]["range_min"]) / 2 * 2 * np.pi / 4095 / 100
                                   for m in ARM])
        else:
            self.scale = np.full(5, np.pi / 100)
        lim_cal = (100 - margin) * self.scale
        # the calibrated range is what the motors can actually reach (URDF limits are generic)
        self.lo, self.hi = -lim_cal, lim_cal
        # heading of the arm plane, fixed in shoulder_link (horizontal direction of the arm at pan = 0)
        self._set(np.zeros(5))
        self.h0 = self.robot.get_T_world_frame("shoulder_link")[:3, :3].T @ np.array([1.0, 0.0, 0.0])

    # ---------------------------------------------------------------- units
    def norm_to_rad(self, norm) -> np.ndarray:
        return np.asarray(norm, float)[:5] * self.scale

    def rad_to_norm(self, q) -> np.ndarray:
        return np.asarray(q, float)[:5] / self.scale

    # ---------------------------------------------------------------- FK
    def _set(self, q):
        for m, v in zip(ARM, q):
            self.robot.set_joint(m, float(v))
        self.robot.update_kinematics()

    def fk(self, q) -> tuple[np.ndarray, float]:
        """q: 5 joint angles (rad). Returns position (m) and pitch (rad)."""
        self._set(q)
        T = self.robot.get_T_world_frame(TIP)
        a = T[:3, 2]  # tool axis (forward when the arm is stretched out at q = 0)
        h = self.robot.get_T_world_frame("shoulder_link")[:3, :3] @ self.h0
        h[2] = 0.0
        h /= max(np.linalg.norm(h), 1e-9)
        return T[:3, 3].copy(), float(np.arctan2(-a[2], a @ h))

    def _task(self, q) -> np.ndarray:
        p, pitch = self.fk(q)
        return np.array([*p, pitch])

    # ---------------------------------------------------------------- IK
    def ik(self, pos, pitch: float, roll: float, q0, iters: int = 30, tol_pos: float = 1e-3,
           tol_pitch: float = np.deg2rad(1.0), lam: float = 1e-3):
        """Returns (q, ok, pos_err_m, pitch_err_rad). q0 = warm start (rad). roll is set on wrist_roll."""
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        q[4] = np.clip(roll, self.lo[4], self.hi[4])
        target = np.array([*pos, pitch])
        W = np.array([1.0, 1.0, 1.0, self.w])
        eps = 1e-5
        for _ in range(iters):
            f = self._task(q)
            e = target - f
            e[3] = wrap(e[3])
            if np.linalg.norm(e[:3]) < tol_pos and abs(e[3]) < tol_pitch:
                break
            J = np.zeros((4, 4))
            for j in range(4):
                dq = q.copy()
                dq[j] += eps
                d = self._task(dq) - f
                d[3] = wrap(d[3])
                J[:, j] = d / eps
            Jw, ew = J * W[:, None], e * W
            step = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam * np.eye(4), ew)
            # limit one iteration to 0.2 rad per joint (keeps the solution on the same branch)
            step *= min(1.0, 0.2 / max(np.abs(step).max(), 1e-12))
            q[:4] = np.clip(q[:4] + step, self.lo[:4], self.hi[:4])
        f = self._task(q)
        pe, ae = float(np.linalg.norm(target[:3] - f[:3])), abs(wrap(target[3] - f[3]))
        return q, (pe < 2 * tol_pos and ae < 2 * tol_pitch), pe, ae


if __name__ == "__main__":
    import sys
    import time

    calib = sys.argv[1] if len(sys.argv) > 1 else None
    k = SO101Kinematics(calib)
    print("limits deg:", np.round(np.rad2deg(k.lo), 1), np.round(np.rad2deg(k.hi), 1))
    print("q=0:", *[np.round(v, 3) for v in k.fk(np.zeros(5))])
    rng = np.random.default_rng(0)
    n_ok, errs, ts = 0, [], []
    for _ in range(300):
        q_true = rng.uniform(k.lo * 0.8, k.hi * 0.8)
        p, pitch = k.fk(q_true)
        q0 = np.clip(q_true + rng.normal(0, 0.15, 5), k.lo, k.hi)  # warm start nearby, like a teleop tick
        t = time.perf_counter()
        q, ok, pe, ae = k.ik(p, pitch, q_true[4], q0)
        ts.append(time.perf_counter() - t)
        n_ok += ok
        errs.append(pe)
    print(f"IK ok {n_ok}/300, pos err median {np.median(errs)*1000:.3f} mm, "
          f"time median {np.median(ts)*1000:.2f} ms max {np.max(ts)*1000:.1f} ms")
