"""TensorBoard logging + residual L2 penalty for the LeRobot 0.6.1 SAC learner (runtime patches, used by
run_learner.py; nothing in site-packages is changed).

Writes to <learner output_dir>/tensorboard:
  train/*    every `every` optimisation steps (x axis = optimisation step)
     loss_critic, loss_actor, loss_temperature, *_grad_norm, temperature (alpha)
     q/pred_mean, q/pred_max, q/pred_min       Q(s, a) of the replay actions, all critics
     q/target_mean, q/target_max, q/target_min TD target r + gamma * (1 - done) * min Q'(s', a')
     q/td_abs_mean                             |Q - target|
     q/ensemble_std                            disagreement between the critics
     q/pi_mean, q/pi_max                       min-critic Q of the actor's own (sampled) actions
     batch/reward_mean, batch/done_frac
     actor/log_prob_mean                       (= - entropy)
     actor/l2_penalty                          lambda * mean(sum a^2) (0 when off)
     actor/abs_tanh_mean/<joint>               |tanh(mu)|      deterministic residual
     actor/abs_action/<joint>                  |a| sampled     what is executed
     actor/std/<joint>                         pre-tanh std    (capped by policy_kwargs.std_max)
     buffer/online, buffer/intervention        replay buffer sizes
  episode/*  once per episode from the actor (x axis = episode number)
     reward, intervention, intervention_rate, success_rate_last10, interaction_step, policy_hz ...

    tensorboard --logdir ~/vials/outputs/hilserl_residual_v1            # all runs, open http://localhost:6006
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque

import einops
import torch
import torch.nn.functional as F

log = logging.getLogger("sac_tensorboard")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class _TB:
    def __init__(self, logdir: str | None, every: int):
        self.logdir, self.every = logdir, max(1, every)
        self.w = None
        self.stats: dict[str, float] = {}
        self.vecs: dict[str, list[float]] = {}
        self.n_episodes = 0
        self.last10: deque = deque(maxlen=10)
        self.buffer_sizes = lambda: {}

    def writer(self):
        if self.w is None and self.logdir:
            from torch.utils.tensorboard import SummaryWriter

            self.w = SummaryWriter(self.logdir, flush_secs=20)
            log.info("TensorBoard logging to %s", self.logdir)
        return self.w

    def scalars(self, d: dict, step: int, prefix: str):
        w = self.writer()
        if w is None:
            return
        for k, v in d.items():
            if isinstance(v, (bool, int, float)) and math.isfinite(float(v)):
                w.add_scalar(f"{prefix}/{k}", float(v), step)

    def close(self):
        if self.w is not None:
            self.w.flush()
            self.w.close()
            self.w = None


TB = _TB(None, 10)


def install(learner_module, lam: float, logdir: str | None, every: int = 10, buffer_sizes=None):
    """Patch SACAlgorithm (critic / actor loss with stats capture, update -> TensorBoard) and the learner's
    interaction-message handler (episode stats). lam > 0 adds the residual L2 penalty to the actor loss."""
    from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm

    TB.logdir, TB.every = logdir, max(1, every)
    if buffer_sizes is not None:
        TB.buffer_sizes = buffer_sizes
    n_calls = {"n": 0}

    # ---- critic loss: copy of LeRobot 0.6.1 SACAlgorithm._compute_loss_critic + stats capture ----------------
    def _compute_loss_critic(self, batch):
        observations = batch["state"]
        actions = batch["action"]
        observation_features = batch.get("observation_feature")
        rewards = batch["reward"]
        next_observations = batch["next_state"]
        done = batch["done"]
        next_observation_features = batch.get("next_observation_feature")
        with torch.no_grad():
            next_action_preds, next_log_probs, _ = self.policy.actor(next_observations, next_observation_features)
            q_targets = self._critic_forward(observations=next_observations, actions=next_action_preds,
                                             use_target=True, observation_features=next_observation_features)
            if self.config.num_subsample_critics is not None:
                indices = torch.randperm(self.config.num_critics)[: self.config.num_subsample_critics]
                q_targets = q_targets[indices]
            min_q, _ = q_targets.min(dim=0)
            if self.config.use_backup_entropy:
                min_q = min_q - (self.temperature * next_log_probs)
            td_target = rewards + (1 - done) * self.config.discount * min_q
        if self.policy_config.num_discrete_actions is not None:
            from lerobot.rl.algorithms.sac.sac_algorithm import DISCRETE_DIMENSION_INDEX

            actions = actions[:, :DISCRETE_DIMENSION_INDEX]
        q_preds = self._critic_forward(observations=observations, actions=actions, use_target=False,
                                       observation_features=observation_features)
        td_target_duplicate = einops.repeat(td_target, "b -> e b", e=q_preds.shape[0])
        critics_loss = F.mse_loss(input=q_preds, target=td_target_duplicate, reduction="none").mean(dim=1).sum()
        with torch.no_grad():
            q = q_preds.detach()
            TB.stats.update({
                "q/pred_mean": q.mean().item(), "q/pred_max": q.max().item(), "q/pred_min": q.min().item(),
                "q/target_mean": td_target.mean().item(), "q/target_max": td_target.max().item(),
                "q/target_min": td_target.min().item(),
                "q/td_abs_mean": (q - td_target_duplicate).abs().mean().item(),
                "q/ensemble_std": q.std(dim=0).mean().item() if q.shape[0] > 1 else 0.0,
                "batch/reward_mean": rewards.float().mean().item(), "batch/done_frac": done.float().mean().item(),
            })
        return critics_loss

    # ---- actor loss: LeRobot's + optional L2 on the executed action + stats capture --------------------------
    def _compute_loss_actor(self, batch):
        observations = batch["state"]
        observation_features = batch.get("observation_feature")
        actions_pi, log_probs, means = self.policy.actor(observations, observation_features)
        q_preds = self._critic_forward(observations=observations, actions=actions_pi, use_target=False,
                                       observation_features=observation_features)
        min_q_preds = q_preds.min(dim=0)[0]
        sac_loss = ((self.temperature * log_probs) - min_q_preds).mean()
        # penalise the executed (sampled, squashed) action: mean AND noise; on tanh(mean) only, the std exploded
        l2 = (actions_pi ** 2).sum(-1).mean()
        loss = sac_loss + lam * l2 if lam > 0 else sac_loss
        n_calls["n"] += 1
        want_tb = TB.logdir is not None and (self._optimization_step % TB.every == 0)
        want_log = lam > 0 and n_calls["n"] % 200 == 1
        if want_tb or want_log:
            with torch.no_grad():
                actor = self.policy.actor
                enc = actor.encoder(observations, cache=observation_features, detach=True)
                out = actor.network(enc)
                if actor.fixed_std is None:
                    std = torch.clamp(torch.exp(actor.std_layer(out)), actor.std_min, actor.std_max)
                else:
                    std = actor.fixed_std.expand_as(means)
                tm, aa, sd = torch.tanh(means).abs().mean(0), actions_pi.abs().mean(0), std.mean(0)
                TB.stats.update({"q/pi_mean": min_q_preds.mean().item(), "q/pi_max": min_q_preds.max().item(),
                                 "actor/log_prob_mean": log_probs.mean().item(),
                                 "actor/l2_penalty": (lam * l2).item()})
                names = JOINTS if tm.numel() == len(JOINTS) else [str(i) for i in range(tm.numel())]
                TB.vecs = {"actor/abs_tanh_mean": tm.tolist(), "actor/abs_action": aa.tolist(),
                           "actor/std": sd.tolist(), "_names": names}
            if want_log:
                def fmt(v):
                    return " ".join(f"{x:.2f}" for x in v.tolist())

                log.info("residual L2 (lambda %.3g): penalty %.4f  sac %.4f  Q %.3f  |tanh(mean)| [%s]  "
                         "executed |a| [%s]  std [%s]", lam, (lam * l2).item(), sac_loss.item(),
                         min_q_preds.mean().item(), fmt(tm), fmt(aa), fmt(sd))
        return loss

    # ---- update: write everything every `every` steps --------------------------------------------------------
    orig_update = SACAlgorithm.update

    def update(self, batch_iterator):
        step = self._optimization_step
        stats = orig_update(self, batch_iterator)
        if TB.logdir is not None and step % TB.every == 0:
            d = dict(stats.to_log_dict())
            d.update(TB.stats)
            d["log_alpha"] = self.log_alpha.item()
            try:
                d.update({f"buffer/{k}": v for k, v in TB.buffer_sizes().items()})
            except Exception:  # noqa: BLE001
                pass
            TB.scalars(d, step, "train")
            v = TB.vecs
            for key in ("actor/abs_tanh_mean", "actor/abs_action", "actor/std"):
                for name, x in zip(v.get("_names", []), v.get(key, [])):
                    TB.scalars({f"{key}/{name}": x}, step, "train")
        return stats

    SACAlgorithm._compute_loss_critic = _compute_loss_critic
    SACAlgorithm._compute_loss_actor = _compute_loss_actor
    SACAlgorithm.update = update

    # ---- episode stats from the actor's interaction messages -------------------------------------------------
    orig_msg = learner_module.process_interaction_message

    def process_interaction_message(message, interaction_step_shift, wandb_logger=None):
        out = orig_msg(message, interaction_step_shift, wandb_logger)
        if TB.logdir is not None and isinstance(out, dict):
            TB.n_episodes += 1
            r = float(out.get("Episodic reward", 0.0))
            TB.last10.append(1.0 if r > 0 else 0.0)
            d = {k.lower().replace(" ", "_").replace("[", "").replace("]", "").replace("-", "_"): v
                 for k, v in out.items()}
            d["success_rate_last10"] = sum(TB.last10) / len(TB.last10)
            d["wall_time_min"] = (time.time() - T0) / 60
            TB.scalars(d, TB.n_episodes, "episode")
        return out

    learner_module.process_interaction_message = process_interaction_message
    if lam > 0:
        log.warning("residual L2 penalty ON: lambda = %g", lam)
    if logdir:
        log.warning("TensorBoard: %s (every %d optimisation steps)", logdir, TB.every)


T0 = time.time()
