"""Small initial exploration noise for the residual actor (shared by run_learner.py and run_actor.py).

LeRobot's gaussian_actor starts with log_std ~ 0 (std ~ 1 before tanh): the residual is then a random +-1.7 units
on the arm joints every 0.1 s, which makes the follower shake. Start instead at std INIT_STD (ResiP-style), so the
first episodes are close to the pure Diffusion policy. Only applied to a freshly built policy, never on resume.
"""

import logging
import math

import torch

INIT_STD: float | None = 0.1  # before tanh; mean |residual| ~ 0.08 -> +-0.24 units on the arm, +-0.5 on gripper
STAY_BIAS = 0.05  # hybrid SAC: initial Q margin of the gripper STAY action
# (None = keep LeRobot's init, std ~1: used for DSRL, where noise ~ N(0, 1) is the base policy itself)


def set_init_std_from_argv():
    """Pop `--init_std=<float|none>` from sys.argv (run_actor.py and run_learner.py must use the same value)."""
    import sys

    global INIT_STD
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--init_std="):
            v = sys.argv.pop(i).split("=", 1)[1]
            INIT_STD = None if v.lower() in ("none", "default", "") else float(v)
            return

log = logging.getLogger("residual_init")


def wrap_make_policy(make_policy):
    def wrapped(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        cfg = kwargs.get("cfg", args[0] if args else None)
        if getattr(cfg, "pretrained_path", None):
            return policy  # resumed / loaded weights: keep them
        dc = getattr(policy, "discrete_critic", None)
        if dc is not None:
            # hybrid SAC (place env): the discrete gripper action is argmax Q with no exploration, and a random
            # init can pick OPEN from the first step (vial dropped every episode). Start with STAY (index 1)
            # preferred by a small margin; the learner overrides it as soon as Q is learned.
            with torch.no_grad():
                dc.output_layer.bias[1] += STAY_BIAS
            log.info("discrete gripper critic: STAY bias +%.2f", STAY_BIAS)
        if INIT_STD is None:
            return policy  # LeRobot's own std init requested
        std_layer = getattr(getattr(policy, "actor", None), "std_layer", None)
        if std_layer is None:
            log.warning("no actor.std_layer: initial std not changed")
            return policy
        with torch.no_grad():
            std_layer.bias.fill_(math.log(INIT_STD))
        log.info("residual actor: initial std set to %.3g", INIT_STD)
        return policy

    return wrapped
