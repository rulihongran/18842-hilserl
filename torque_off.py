#!/usr/bin/env python
"""Turn torque OFF on an SO-101 arm (follower or leader) and verify it. SUPPORT THE ARM FIRST: it will drop.

    python ~/18842-hilserl/torque_off.py                 # follower, $ROBOT_PORT or /dev/ttyACM0
    python ~/18842-hilserl/torque_off.py /dev/ttyACM1    # leader
"""

import os
import sys

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

port = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ROBOT_PORT", "/dev/ttyACM0")
bus = FeetechMotorsBus(port=port, motors={m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
                                          for i, m in enumerate(JOINTS)})
bus.connect(handshake=False)
try:
    bus.disable_torque(num_retry=5)
    state = bus.sync_read("Torque_Enable", normalize=False, num_retry=5)
    print(port, "Torque_Enable:", state)
    print("torque OFF" if not any(state.values()) else "WARNING: some motors still on, run again")
finally:
    bus.disconnect(disable_torque=False)
