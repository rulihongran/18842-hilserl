"""Keyboard events for the residual HIL-SERL actor (pynput; works without terminal focus in a desktop session).

    s      end episode: SUCCESS (reward 1)
    esc    end episode: failure
    r      end episode and DISCARD its data (not sent to the learner)
    space  manual takeover / hand-back of the leader arm
    enter  confirm "scene reset, start next episode"
    q      quit after the current episode
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger("keys")


class Keys:
    def __init__(self):
        self._lock = threading.Lock()
        self._flags = {"success": False, "failure": False, "discard": False, "toggle": False, "enter": False,
                       "quit": False}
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
                    name = {"s": "success", "r": "discard", "q": "quit"}.get(k.char.lower())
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
