"""
Model-based planner (Sutton & Barto, Ch. 8): learn a compact model of the environment from experience,
then plan with it, instead of learning a value for every state-action pair from noisy returns.

The agent knows the FORM of the fatigue mechanism but none of its numbers. It learns them from its own
training sessions (train users only):

  reward model   log r  ~  c0 + c1 * score_a - b * fatigue_a        (least squares on observed steps)
                 b plays the role of the fatigue strength (beta) in the agent's observation units
  exit model     P(leave) = p0 + (1 - p0) * kappa * (1 - exp(-b * fatigue_a))   (maximum likelihood, grid search)
  continuation   V = average reward still to come after a step where the user stayed

and acts by one-step lookahead with the learned model:

  a* = argmax_a  r_hat(a) + V * (1 - P_hat(leave | a))

This is the same decision rule as the reference "exit-aware lookahead" policy, but every quantity is learned
rather than handed over. A handful of parameters can be estimated from far fewer sessions than a full value
function, which is exactly the sample-efficiency argument for model-based RL.

All decisions use only the observation and the action mask (never info["raw_watch_ratio"] or "video_id").
"""
import numpy as np

from ..agent_api import Agent


class ModelBasedPlanner(Agent):
    def __init__(self, obs_slices, n_actions, warmup_episodes=200, refit_every=50,
                 eps_start=0.3, eps_end=0.02, seed=0):
        self.sl_s, self.sl_f = obs_slices["genre_scores"], obs_slices["fatigue"]
        self.n_actions = n_actions
        self.warmup_episodes, self.refit_every = warmup_episodes, refit_every
        self.eps_start, self.eps_end, self.epsilon = eps_start, eps_end, eps_start
        self.rng = np.random.default_rng(seed)
        self.training, self.episodes_seen = True, 0
        # experience: features of the chosen genre, outcomes
        self._score, self._fat, self._rew, self._left = [], [], [], []
        self._ep_rewards, self._ep_continued = [], []      # for the continuation value
        self._cont_sum, self._cont_n = 0.0, 0
        # learned model (sensible neutral defaults before the first fit)
        self.c0, self.c1, self.b, self.smear = 0.0, 1.0, 0.0, 1.0
        self.p0, self.kappa, self.V = 0.05, 0.0, 0.0
        self.name = "model-based planner"

    # ------------------------------------------------------------------ schedule
    def set_exploration(self, frac):
        self.epsilon = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, max(0.0, frac))

    def begin_episode(self, obs, info):
        self._ep_rewards, self._ep_continued = [], []

    # ------------------------------------------------------------------ acting
    def predicted_values(self, obs):
        """Learned one-step-lookahead value of every genre (higher is better)."""
        s, f = obs[self.sl_s], obs[self.sl_f]
        r_hat = self.smear * np.exp(self.c0 + self.c1 * s - self.b * f)
        p_leave = self.p0 + (1 - self.p0) * self.kappa * (1 - np.exp(-self.b * f))
        return r_hat + self.V * (1 - p_leave)

    def act(self, obs, info):
        mask = info["action_mask"]
        valid = np.flatnonzero(mask)
        if self.training and (self.episodes_seen < self.warmup_episodes or self.rng.random() < self.epsilon):
            return int(self.rng.choice(valid))
        v = np.where(mask, self.predicted_values(obs), -np.inf)
        return int(np.argmax(v))

    # ------------------------------------------------------------------ learning
    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        self._score.append(float(obs[self.sl_s][action]))
        self._fat.append(float(obs[self.sl_f][action]))
        self._rew.append(float(reward))
        left = bool(terminated) and not info.get("invalid_action", False)
        self._left.append(left)
        self._ep_rewards.append(float(reward))
        self._ep_continued.append(not (terminated or truncated))
        if terminated or truncated:
            # continuation value: reward still to come after each step where the user stayed
            r = np.asarray(self._ep_rewards)
            to_go = np.cumsum(r[::-1])[::-1]                 # reward from step t to the end
            after = np.append(to_go[1:], 0.0)                # reward after step t
            cont = np.asarray(self._ep_continued)
            self._cont_sum += float(after[cont].sum()); self._cont_n += int(cont.sum())
            self.episodes_seen += 1
            if self.episodes_seen >= self.warmup_episodes and self.episodes_seen % self.refit_every == 0:
                self.fit()

    def fit(self):
        s, f = np.asarray(self._score), np.asarray(self._fat)
        r, left = np.asarray(self._rew), np.asarray(self._left)
        ok = r > 1e-3                                         # log needs a positive reward
        if ok.sum() >= 20:
            X = np.column_stack([np.ones(ok.sum()), s[ok], -f[ok]])
            coef, *_ = np.linalg.lstsq(X, np.log(r[ok]), rcond=None)
            self.c0, self.c1, self.b = float(coef[0]), float(coef[1]), max(0.0, float(coef[2]))
            resid = np.log(r[ok]) - X @ coef
            self.smear = float(np.mean(np.exp(resid)))       # Duan smearing: E[r], not exp(E[log r])
        self.p0, self.kappa = self._fit_exit(1 - np.exp(-self.b * f), left)
        if self._cont_n:
            self.V = self._cont_sum / self._cont_n

    @staticmethod
    def _fit_exit(u, left, bins=40):
        """Maximum-likelihood (p0, kappa) for P(leave) = p0 + (1 - p0) * kappa * u, by grid search on binned u."""
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(u, edges) - 1, 0, bins - 1)
        n = np.bincount(idx, minlength=bins).astype(float)
        k = np.bincount(idx, weights=left.astype(float), minlength=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        p0s, kappas = np.linspace(0.002, 0.4, 100), np.linspace(0.0, 1.0, 101)
        P = p0s[:, None, None] + (1 - p0s[:, None, None]) * kappas[None, :, None] * centers[None, None, :]
        P = np.clip(P, 1e-6, 1 - 1e-6)
        ll = (k * np.log(P) + (n - k) * np.log(1 - P)).sum(axis=2)
        i, j = np.unravel_index(np.argmax(ll), ll.shape)
        return float(p0s[i]), float(kappas[j])

    def learned_model(self):
        return {"b_hat": self.b, "p0_hat": self.p0, "kappa_hat": self.kappa, "V_hat": self.V,
                "c0": self.c0, "c1": self.c1, "smear": self.smear, "n_steps": len(self._rew)}
