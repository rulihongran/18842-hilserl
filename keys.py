"""Keyboard events for the residual HIL-SERL actor (pynput; works without terminal focus in a desktop session).

    s      end episode: SUCCESS (reward 1)
    esc    end episode: failure
    r      end episode and DISCARD its data (not sent to the learner)
    space  manual takeover / hand-back of the leader arm
    enter  confirm "scene reset, start next episode"
    q      quit after the current episode
    g      grasp phase: grasp done, start the RL episode now

`make_input("keyboard" | "ps5")` returns Keys or gamepad.Gamepad (same take / peek / clear / label interface);
scripts select it with `--control=ps5|keyboard`.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger("keys")

CONTROLS = ("keyboard", "ps5")
# what to press, per control device (used in the printed prompts)
LABELS = {
    "keyboard": {"success": "s", "failure": "esc", "discard": "r", "toggle": "space", "enter": "ENTER",
                 "quit": "q", "grasp": "g"},
    "ps5": {"success": "O(circle)", "failure": "X(cross)", "discard": "R1", "toggle": "L1", "enter": "SQUARE",
            "quit": "TRIANGLE", "grasp": "R2"},
}


def make_input(control: str = "keyboard"):
    """Episode-control input device: 'keyboard' (pynput) or 'ps5' (DualSense via evdev)."""
    if control == "keyboard":
        return Keys()
    if control == "ps5":
        from gamepad import Gamepad

        return Gamepad()
    raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")


def pop_control_arg(argv: list[str]) -> str | None:
    """Pop `--control=<keyboard|ps5>` from argv (for scripts whose argv goes to LeRobot's parser)."""
    for i, arg in enumerate(argv):
        if arg.startswith("--control="):
            v = argv.pop(i).split("=", 1)[1]
            if v not in CONTROLS:
                raise SystemExit(f"--control must be one of {CONTROLS}, got {v!r}")
            return v
    return None


class Keys:
    control = "keyboard"

    def label(self, name: str) -> str:
        return LABELS[self.control][name]

    def __init__(self):
        self._lock = threading.Lock()
        self._flags = {"success": False, "failure": False, "discard": False, "toggle": False, "enter": False,
                       "quit": False, "grasp": False}
        self.listener = None
        try:
            from pynput import keyboard

            def on_press(k):
                name = None
                if k == keyboard.Key.space:
                    name = "toggle"
                elif k == keyboard.Key.esc:
                    name = "failure"
                elif k == keyboard.Key.enter:
                    name = "enter"
                elif hasattr(k, "char") and k.char:
                    name = {"s": "success", "r": "discard", "q": "quit", "g": "grasp"}.get(k.char.lower())
                if name:
                    with self._lock:
                        self._flags[name] = True

            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()
            log.info("keys: s=success  esc=failure  r=discard episode  space=takeover/hand-back  "
                     "enter=start episode  q=quit")
        except Exception as e:  # noqa: BLE001
            log.warning("keyboard disabled (%s)", e)

    def take(self, name: str) -> bool:
        """Read and clear one flag."""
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
