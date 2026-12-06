#!/usr/bin/env python
"""PS5 DualSense (Bluetooth or USB) via evdev (kernel driver hid_playstation). No pygame / hidapi needed.

Mapping (end-effector teleop, see gamepad_ee_teleop.py):
    left stick  x / y    end effector y / x   (stick up = forward +x, stick left = +y)
    right stick y / x    pitch / roll
    d-pad up / down      z up / down
    d-pad right / left   gripper open / close
    circle    (O)        success                 (keyboard s)
    cross     (X)        failure                 (keyboard esc)
    triangle  (/\\)      stop / quit             (keyboard q)
    square    ([])       start next episode      (keyboard enter)
    R1                   discard episode         (keyboard r)
    L1                   takeover toggle         (keyboard space)
    R2                   grasp phase: grasp done (keyboard g)

`Gamepad` has the same take / peek / clear interface as keys.Keys, so the env can use either.
If the controller disconnects, all axes read 0 (= hold still) and it reconnects by itself.

    python ~/18842-hilserl/gamepad.py     # live print of the normalised state, Ctrl+C to stop
"""

from __future__ import annotations

import logging
import threading
import time

import evdev
from evdev import ecodes as E

log = logging.getLogger("gamepad")

# linux input-event-codes (hid_playstation); numbers because older evdev lacks the BTN_EAST/NORTH/WEST names
BTN_SOUTH, BTN_EAST, BTN_NORTH, BTN_WEST, BTN_TL, BTN_TR, BTN_TR2 = 0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x139
BUTTONS = {
    BTN_EAST: "success",  # circle
    BTN_SOUTH: "failure",  # cross
    BTN_NORTH: "quit",  # triangle
    BTN_WEST: "enter",  # square
    BTN_TR: "discard",  # R1
    BTN_TL: "toggle",  # L1
    BTN_TR2: "grasp",  # R2 (digital click of the trigger)
}
STICKS = {E.ABS_X: "lx", E.ABS_Y: "ly", E.ABS_RX: "rx", E.ABS_RY: "ry"}


NAMES = {BTN_SOUTH: "cross", BTN_EAST: "circle", BTN_NORTH: "triangle", BTN_WEST: "square", BTN_TL: "L1",
         BTN_TR: "R1", BTN_TR2: "R2"}
_denied: set[str] = set()


def find_dualsense() -> evdev.InputDevice | None:
    """The main DualSense device (not its 'Motion Sensors' / 'Touchpad' siblings)."""
    import glob

    for path in sorted(glob.glob("/dev/input/event*")):
        try:
            d = evdev.InputDevice(path)
        except PermissionError:
            _denied.add(path)
            continue
        except OSError:
            continue
        name = d.name.lower()
        caps = d.capabilities()
        if (("dualsense" in name or "wireless controller" in name) and "motion" not in name
                and "touchpad" not in name and BTN_SOUTH in caps.get(E.EV_KEY, [])
                and any(c == E.ABS_X for c, _ in caps.get(E.EV_ABS, []))):
            return d
        d.close()
    return None


class Gamepad:
    control = "ps5"

    def label(self, name: str) -> str:
        from keys import LABELS

        return LABELS[self.control][name]

    def __init__(self, deadzone: float = 0.1, expo: float = 2.0):
        self.deadzone, self.expo = deadzone, expo
        self._lock = threading.Lock()
        self._flags = {v: False for v in BUTTONS.values()}
        self._raw = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "hx": 0, "hy": 0}
        self.connected = False
        self.name = ""
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="gamepad")
        self._thread.start()
        log.info("gamepad: sticks = x/y + pitch/roll, d-pad = z + gripper, O=success X=failure "
                 "/\\=stop []=start R1=discard L1=takeover")

    # ---------------------------------------------------------------- reader thread
    def _run(self):
        warned = False
        while not self._stop:
            dev = find_dualsense()
            if dev is None:
                if not warned:
                    log.warning("NO DualSense found -> buttons and sticks do nothing. Press the PS button "
                                "(light bar must stay on) or plug in USB; check: grep -i dualsense "
                                "/proc/bus/input/devices%s",
                                f"; {len(_denied)} input devices are not readable: if the gamepad is one of them, "
                                "sudo usermod -aG input $USER and log out / in" if _denied else "")
                    warned = True
                time.sleep(1.0)
                continue
            warned = False
            absinfo = {c: dev.absinfo(c) for c in STICKS}
            with self._lock:
                self.connected, self.name = True, dev.name
            log.info("gamepad connected: %s (%s)", dev.name, dev.path)
            try:
                for ev in dev.read_loop():
                    if self._stop:
                        break
                    self._handle(ev, absinfo)
            except OSError as e:
                log.warning("gamepad lost (%s): holding still, reconnecting...", e)
            finally:
                with self._lock:
                    self.connected = False
                    for k in self._raw:
                        self._raw[k] = 0
                try:
                    dev.close()
                except OSError:
                    pass

    def _handle(self, ev, absinfo):
        if ev.type == E.EV_KEY and ev.value == 1:  # press only, not release / repeat
            if ev.code in BUTTONS:
                log.info("button %s -> %s", NAMES[ev.code], BUTTONS[ev.code])
                with self._lock:
                    self._flags[BUTTONS[ev.code]] = True
            else:
                log.info("button code 0x%x (not mapped)", ev.code)
        elif ev.type == E.EV_ABS:
            if ev.code in STICKS:
                ai = absinfo[ev.code]
                mid = (ai.max + ai.min) / 2
                v = (ev.value - mid) / ((ai.max - ai.min) / 2)
                with self._lock:
                    self._raw[STICKS[ev.code]] = max(-1.0, min(1.0, v))
            elif ev.code == E.ABS_HAT0X:
                with self._lock:
                    self._raw["hx"] = int(ev.value)
            elif ev.code == E.ABS_HAT0Y:
                with self._lock:
                    self._raw["hy"] = -int(ev.value)  # evdev: -1 = up -> we use +1 = up

    # ---------------------------------------------------------------- public
    def _shape(self, v: float) -> float:
        a = abs(v)
        if a < self.deadzone:
            return 0.0
        a = (a - self.deadzone) / (1 - self.deadzone)
        return (a ** self.expo) * (1 if v > 0 else -1)

    def axes(self) -> dict:
        """Commands in [-1, 1], 0 inside the dead zone (all 0 when disconnected):
        x forward, y left, z up, pitch (right stick up = +), roll (right stick right = +), grip (+ = open)."""
        with self._lock:
            r = dict(self._raw)
        return {
            "x": self._shape(-r["ly"]),  # stick up = negative ABS_Y
            "y": self._shape(-r["lx"]),  # stick left = +y
            "z": float(r["hy"]),
            "pitch": self._shape(-r["ry"]),
            "roll": self._shape(r["rx"]),
            "grip": float(r["hx"]),  # d-pad right = open
        }

    def active(self) -> bool:
        """Any motion input outside the dead zone (used for gamepad takeover)."""
        return any(v != 0.0 for v in self.axes().values())

    def take(self, name: str) -> bool:
        """Read and clear one button flag (same names as keys.Keys)."""
        with self._lock:
            v, self._flags[name] = self._flags[name], False
        return v

    def peek(self, name: str) -> bool:
        with self._lock:
            return self._flags[name]

    def clear(self, *names: str):
        with self._lock:
            for n in names or self._flags:
                self._flags[n] = False

    def close(self):
        self._stop = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    gp = Gamepad()
    try:
        while True:
            a = gp.axes()
            pressed = [n for n in BUTTONS.values() if gp.take(n)]
            print(("OK  " if gp.connected else "--  ") + "  ".join(f"{k}={v:+.2f}" for k, v in a.items())
                  + (f"   buttons: {pressed}" if pressed else ""), flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
