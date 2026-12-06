#!/usr/bin/env python
"""HIL-SERL learner for the residual env: LeRobot 0.6.1 `lerobot.rl.learner` with three small in-memory patches.

    python ~/18842-hilserl/run_learner.py --config_path=~/18842-hilserl/configs/train_residual_sac.json

Why the patches:
  * No offline demo dataset is needed: the "offline" buffer starts EMPTY and collects the human-intervention
    transitions sent by the actor (HIL-SERL's intervention buffer). It stores explicit next_state
    (optimize_memory=False), because intervention transitions are not contiguous in time.
    (`dataset.repo_id` in the config only names this buffer; nothing is downloaded.)
  * The batch mixer samples online-only until the intervention buffer has enough transitions, then 50/50.
  * Checkpoints skip saving the intervention buffer while it is empty (LeRobot raises on an empty buffer).
  * Saving the intervention buffer: LeRobot only writes an episode when it reaches a `done` transition, and
    intervention segments are cut out of the middle of episodes, so they were silently dropped from checkpoints.
    Each break in time (next_state of i != state of i+1) is marked as an episode boundary while saving.
  * --residual_l2=<lambda> (default 0 = off): actor loss + lambda * mean(sum_j a_j^2), a = the SAMPLED action
    tanh(mu + std * eps) that is really executed, so both the mean and the exploration noise are penalised. Keeps
    the residual near 0 (= trust the Diffusion) unless the critic's gain is larger: per joint a* ~ dQ/da / (2
    lambda). learner_5 without it saturated at |a| ~ 0.95-0.99; learner_8 with the penalty on tanh(mu) only kept
    the mean small but let the pre-tanh std grow 0.02 -> 4-6 (random +-1 actions = shaking). Logged every 200
    actor updates (penalty, Q, mean |tanh(mu)|, executed |a|, pre-tanh std). Also cap the std with
    policy_kwargs.std_max in the train config. Only for the residual env (in place_env / DSRL a = 0 is not
    "do nothing").
  * TensorBoard (sac_tensorboard.py): losses, Q (pred / target / max / min / TD error / ensemble spread / Q of the
    actor's actions), alpha, per-joint |tanh(mean)| / executed |a| / std, buffer sizes, and per-episode reward /
    intervention / success rate, in <output_dir>/tensorboard. Off with --tensorboard=false.
  * Ctrl+C (once): LeRobot only saves every `save_freq` steps; here a final checkpoint is saved on shutdown
    (the training loop's state is captured each iteration via its `process_transitions` call).
"""

from __future__ import annotations

import logging
import sys

# Learner and actor run on the same CPU: with torch's default (one thread per core) in both, the threads fight
# and Diffusion went from ~1 ms to 60-170 ms per tick. Must be set before torch is imported.
import os  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

# LeRobot's replay buffer torch.compile()s the DrQ image augmentation; inductor needs a C compiler, which this
# computer (rebuilt 2026-12-05) does not have -> InductorError at the first sample. Without one, run eager.
import shutil  # noqa: E402

if not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch  # noqa: E402

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

import lerobot.rl.learner as L
from lerobot.rl.buffer import ReplayBuffer, concatenate_batch_transitions
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer

import sac_tensorboard  # noqa: E402
from residual_init import set_init_std_from_argv, wrap_make_policy  # noqa: E402

set_init_std_from_argv()


def _pop_arg(name: str) -> str | None:
    for i, arg in enumerate(sys.argv):
        if arg.startswith(f"--{name}="):
            return str(os.path.expanduser(sys.argv.pop(i).split("=", 1)[1]))
    return None


DEMOS = _pop_arg("demos")  # place_demos.py output: preloaded into the human (intervention) buffer
RESIDUAL_L2 = float(_pop_arg("residual_l2") or 0.0)
# TensorBoard: <output_dir>/tensorboard unless --tensorboard=false; --tensorboard_every=N optimisation steps (10)
_TB_ON = (_pop_arg("tensorboard") or "true").lower() not in ("false", "0", "no")
TB_EVERY = int(_pop_arg("tensorboard_every") or 10)
_OUT = next((os.path.expanduser(x.split("=", 1)[1]) for x in sys.argv if x.startswith("--output_dir=")), None)
TB_DIR = os.path.join(_OUT, "tensorboard") if (_TB_ON and _OUT) else None

log = logging.getLogger("run_learner")

_orig_init_offline = L.initialize_offline_replay_buffer


class InterventionBuffer(ReplayBuffer):
    def to_lerobot_dataset(self, *args, **kwargs):
        import torch

        saved = self.truncateds.clone()
        try:
            n = self.size
            idx = [(self.position - n + i) % self.capacity for i in range(n)]
            key = "observation.state"
            for j in range(n):
                last = j == n - 1
                if last or not torch.equal(self.next_states[key][idx[j]], self.states[key][idx[j + 1]]):
                    self.truncateds[idx[j]] = True
            return super().to_lerobot_dataset(*args, **kwargs)
        finally:
            self.truncateds.copy_(saved)


def initialize_offline_replay_buffer(cfg, device, storage_device):
    if cfg.resume:
        return _orig_init_offline(cfg=cfg, device=device, storage_device=storage_device)
    buf = InterventionBuffer(
        capacity=cfg.policy.offline_buffer_capacity,
        device=device,
        state_keys=list(cfg.policy.input_features.keys()),
        storage_device=storage_device,
        optimize_memory=False,
    )
    if DEMOS:
        from place_demos import load_into

        load_into(buf, DEMOS)
    log.info("intervention buffer: %d transitions, capacity %d", len(buf), cfg.policy.offline_buffer_capacity)
    return buf


class InterventionAwareMixer(OnlineOfflineMixer):
    MIN_OFFLINE = 64

    def sample(self, batch_size):
        off = self.offline_buffer
        n_online = max(1, int(batch_size * self.online_ratio))
        n_offline = batch_size - n_online
        if off is None or len(off) < max(self.MIN_OFFLINE, n_offline) or n_offline == 0:
            return self.online_buffer.sample(batch_size)
        return concatenate_batch_transitions(self.online_buffer.sample(n_online), off.sample(n_offline))

    def get_iterator(self, batch_size, async_prefetch=True, queue_size=2):
        while True:  # re-check the intervention buffer size every batch
            yield self.sample(batch_size)


_orig_save = L.save_training_checkpoint
LAST_SAVED_STEP = None


def save_training_checkpoint(*args, **kwargs):
    global LAST_SAVED_STEP
    off = kwargs.get("offline_replay_buffer")
    if off is not None and len(off) == 0:
        kwargs["offline_replay_buffer"] = None
    out = _orig_save(*args, **kwargs)
    LAST_SAVED_STEP = kwargs.get("optimization_step")
    return out


# ---- final checkpoint on Ctrl+C -------------------------------------------------------------------------------
SAVE_KEYS = ("cfg", "optimization_step", "online_steps", "interaction_message", "policy", "optimizers",
             "replay_buffer", "algorithm", "offline_replay_buffer", "dataset_repo_id", "fps", "preprocessor",
             "postprocessor")
LOOP_STATE: dict = {}
_orig_process_transitions = L.process_transitions


def process_transitions(*args, **kwargs):
    # called once per iteration of the learner's main loop: remember what a checkpoint needs
    f = sys._getframe(1).f_locals
    if "optimization_step" in f:
        LOOP_STATE.clear()
        LOOP_STATE.update({k: f[k] for k in SAVE_KEYS if k in f})
    return _orig_process_transitions(*args, **kwargs)


_orig_train_loop = L.add_actor_information_and_train


def add_actor_information_and_train(*args, **kwargs):
    try:
        return _orig_train_loop(*args, **kwargs)
    finally:
        sac_tensorboard.TB.close()
        st = LOOP_STATE
        step = st.get("optimization_step", 0)
        if set(SAVE_KEYS) - set(st):
            log.warning("final checkpoint skipped: training loop state not captured (missing %s)",
                        sorted(set(SAVE_KEYS) - set(st)))
        elif not st["cfg"].save_checkpoint or step == 0 or step == LAST_SAVED_STEP or len(st["replay_buffer"]) == 0:
            log.info("final checkpoint not needed (step %s, last saved %s)", step, LAST_SAVED_STEP)
        else:
            log.warning("=== saving FINAL checkpoint at optimization step %d - do NOT press Ctrl+C again ===", step)
            save_training_checkpoint(**{k: st[k] for k in SAVE_KEYS})
            log.warning("=== final checkpoint saved (step %d) ===", step)


# ---- residual L2 penalty + TensorBoard (sac_tensorboard.py) -----------------------------------------------------
def _buffer_sizes():
    d = {}
    if LOOP_STATE.get("replay_buffer") is not None:
        d["online"] = len(LOOP_STATE["replay_buffer"])
    if LOOP_STATE.get("offline_replay_buffer") is not None:
        d["intervention"] = len(LOOP_STATE["offline_replay_buffer"])
    return d


sac_tensorboard.install(L, RESIDUAL_L2, TB_DIR, every=TB_EVERY, buffer_sizes=_buffer_sizes)

L.initialize_offline_replay_buffer = initialize_offline_replay_buffer
L.make_policy = wrap_make_policy(L.make_policy)
L.OnlineOfflineMixer = InterventionAwareMixer
L.save_training_checkpoint = save_training_checkpoint
L.process_transitions = process_transitions
L.add_actor_information_and_train = add_actor_information_and_train

if __name__ == "__main__":
    L.train_cli()
