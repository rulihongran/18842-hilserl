"""DSRL env for HIL-SERL: SAC chooses the Diffusion policy's initial denoising noise (Wagenmaker et al., CoRL 2025,
"Steering Your Diffusion Policy with Latent Space RL"). The Diffusion weights stay frozen; every executed action
is a Diffusion output, so the arm never leaves the Diffusion's action distribution.

One RL step = one action chunk:
  * SAC action a in [-1, 1]^noise_dim (noise_dim = 24)
  * w = noise_bound * a  ->  x_T = Q w  (fixed orthonormal random basis Q, 384 x 24, scaled so that w ~ N(0, I)
    gives x_T with unit variance per entry; 64 x 6 = horizon x joints)
  * Diffusion (DDIM, deterministic given x_T) generates a chunk from x_T and the current observation,
  * the first `ticks_per_step` (16) actions run at 30 Hz  ->  ~1.9 RL steps per second.

Why this parameterisation (offline test on the vials dataset, error vs demo actions / jerk):
  iid noise 7.6 / 0.14 (normal Diffusion); the same 6-dim noise repeated over time (the paper's pi0 trick)
  27-57 / 0.2-0.8 (broken); 24-dim projection, bound 1.0, any value incl. the corners 6.5-7.0 / 0.13-0.19;
  bound 1.5 at the corners 11-14 / 8-10 (shaking). Hence noise_dim 24 and noise_bound 1.0.

Human takeover (space) = this episode FAILED for the policy (RLIF-style): the episode ends with reward
`takeover_reward`; the human then drives the follower with the leader (nothing is recorded) until s / esc / r.
No human actions go to the learner, so no wrong action labels.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leader_intervention import InterventionConfig
from residual_env import JOINTS, ResidualEnvConfig, ResidualSO101Env

log = logging.getLogger("dsrl_env")


@dataclass
class DSRLEnvConfig(ResidualEnvConfig):
    ticks_per_step: int = 16  # Diffusion actions executed per RL step (<= n_action_steps 32)
    noise_dim: int = 24
    noise_bound: float = 1.0
    projection_seed: int = 1234  # fixed: changing it changes what the learned policy means
    takeover_reward: float = 0.0  # reward of the step where the human took over (e.g. -0.5)
    episode_s: float = 60.0

    @classmethod
    def load(cls, path: str | None) -> "DSRLEnvConfig":
        if not path:
            return cls()
        d = json.loads(Path(path).read_text())
        icfg = InterventionConfig(**d.pop("intervention", {}))
        return cls(**d, intervention=icfg)


class DSRLSO101Env(ResidualSO101Env):
    VIZ_NAME = "hilserl_dsrl"
    def __init__(self, cfg: DSRLEnvConfig):
        super().__init__(cfg)
        self._last_obs = None
        self._noise = None
        self._last_w = np.zeros(cfg.noise_dim, dtype=np.float32)
        self._setup_noise()

    def _setup_noise(self):
        cfg = self.cfg
        pol = getattr(self.base, "policy", None)
        self._policy = pol
        if pol is not None:
            import torch

            h, a = pol.config.horizon, pol.config.action_feature.shape[0]
            if cfg.ticks_per_step > pol.config.n_action_steps:
                log.warning("ticks_per_step %d > n_action_steps %d: the rest of the step reuses the same noise",
                            cfg.ticks_per_step, pol.config.n_action_steps)
            g = torch.Generator().manual_seed(cfg.projection_seed)
            q, _ = torch.linalg.qr(torch.randn(h * a, cfg.noise_dim, generator=g))
            self._Q = (q * (h * a / cfg.noise_dim) ** 0.5).to(self.base.device)
            self._noise_shape = (1, h, a)
            orig = pol.select_action

            def select_action(batch, noise=None):
                return orig(batch, noise=self._noise if noise is None else noise)

            pol.select_action = select_action  # predict_action() calls select_action(batch) without noise
            log.info("DSRL: noise %d-dim -> %dx%d, bound %.2f, %d actions per RL step (%.1f Hz)",
                     cfg.noise_dim, h, a, cfg.noise_bound, cfg.ticks_per_step,
                     cfg.control_fps / cfg.ticks_per_step)

    # ------------------------------------------------------------------ observations
    def _begin_episode(self, obs):
        self._last_obs = obs  # the first chunk is generated at the first step, with the SAC's noise
        self.pending_base = None

    def _make_obs(self, obs, base_next=None) -> dict:
        return {"agent_pos": self._state(obs),
                "pixels": {k: self._small(obs[k]) for k in ("ego", "external_D455")}}

    # ------------------------------------------------------------------ step
    def _set_noise(self, w: np.ndarray):
        if self._policy is None:
            return
        import torch

        x = self._Q @ torch.as_tensor(w, dtype=torch.float32, device=self._Q.device)
        self._noise = x.view(*self._noise_shape)
        self._policy._queues["action"].clear()  # next select_action generates a new chunk from this noise

    def step(self, action):
        t_step = time.perf_counter()
        if self._last_step_end is not None:
            self._tm["actor outside env (SAC, processors, queues)"] += (t_step - self._last_step_end) * 1e3
        a = np.asarray(action.detach().cpu() if hasattr(action, "detach") else action, dtype=np.float32).reshape(-1)
        a = np.clip(a[: self.cfg.noise_dim], -1.0, 1.0)
        self._last_w = a * self.cfg.noise_bound
        self._set_noise(self._last_w)

        obs, base, sent, events, takeover = self._last_obs, None, None, [], False
        for tick in range(self.cfg.ticks_per_step):
            t0 = time.perf_counter()
            info = self._timed("leader read", self.li.pre_tick, manual_toggle=self.keys.take("toggle"))
            if info["event"]:
                events.append(info["event"])
            if info["state"] == "HUMAN":
                takeover = True
                break
            if tick > 0:
                obs = self._obs_raw()
            base = self._base(obs)  # tick 0: new chunk from the SAC noise; then the next actions of that chunk
            sent = self._send(base)
            self._timed("leader write", self.li.post_tick, dict(zip(JOINTS, sent.tolist())))
            busy = (time.perf_counter() - t0) * 1e3
            self._tm["tick overruns"] += busy > self.dt * 1e3
            self._timed("sleep (idle)", self._tick_wait)

        if takeover:
            self._human_until_end()
        obs = self._obs_raw()
        self._last_obs = obs

        success = self.keys.take("success")
        failure = self.keys.take("failure")
        discard = self.keys.take("discard")
        quit_ = self.keys.take("quit")
        timeout = time.perf_counter() - self.ep_start > self.cfg.episode_s
        if quit_:
            self.quit_requested = True
        terminated = takeover or success or failure or discard or timeout or quit_
        reward = self.cfg.takeover_reward if takeover else (1.0 if success else 0.0)
        if discard or quit_:
            self.discard_episode = True
        if terminated:
            why = ("DISCARD (r)" if discard else "quit (q), episode discarded" if quit_
                   else f"TAKEOVER -> failure for the policy (reward {reward:g})" if takeover
                   else "SUCCESS" if success else "failure (esc)" if failure else "timeout")
            log.info("episode %d end: %s", self.episode, why)
            self._log_timing()
        info = {"is_intervention": False,  # human actions are never sent to the learner
                "executed_action": a,
                "discard": self.discard_episode,
                "events": events,
                "success": success and not takeover,
                "takeover": takeover}
        self.last_info = info
        if sent is not None:
            self._timed("rerun display", self._display, obs, base=base, noise=self._last_w[:6], sent=sent,
                        intervention=float(takeover), reward=reward)
        out = self._timed("obs resize", self._make_obs, obs)
        self._tm["steps"] += 1
        self._tm["env step total"] += (time.perf_counter() - t_step) * 1e3
        self._last_step_end = None if terminated else time.perf_counter()
        return out, reward, terminated, False, info

    def _human_until_end(self):
        """Takeover: the follower follows the leader (not recorded) until s / esc / r / q."""
        k = self.keys.label
        print(f"\n=== TAKEOVER: this episode counts as a failure for the policy. Drive with the leader; "
              f"press {k('success')} / {k('failure')} / {k('discard')} when done ({k('discard')} = also drop "
              f"the policy part) ===", flush=True)
        self._deadline = None
        while not self.should_stop():
            if any(self.keys.peek(k) for k in ("success", "failure", "discard", "quit")):
                break
            t0 = time.perf_counter()
            info = self.li.pre_tick(manual_toggle=self.keys.take("toggle"))
            lp = info["leader_pos"]
            sent = self._send(np.array([lp[m] for m in JOINTS], dtype=np.float32))
            self.li.post_tick(dict(zip(JOINTS, sent.tolist())))
            self._sleep_rest(t0)
