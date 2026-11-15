"""
Bandit agents (gamma = 0 learners) for KuaiRecFatigueEnv. They maximise the next reward only and ignore
next_obs / terminated / truncated in update(), so they are the myopic counterpart of DQN.

  EpsilonGreedy  one running mean reward per genre, shared across users (no context)
  UCB1           the same statistics plus an optimism bonus (Auer et al. 2002)
  LinUCB         disjoint LinUCB (Li et al. 2010): one ridge model per genre, context = [full obs, 1].
                 Gets exactly the observation DQN gets, fatigue included; only gamma differs.

Every agent respects info["action_mask"]. Like DQN, `agent.training = False` switches off learning and
exploration (pure exploitation) for evaluation. Decisions use only obs and the mask, never
raw_watch_ratio or video_id.
"""
import numpy as np

from ..agent_api import Agent


class _BanditBase(Agent):
    def __init__(self, n_actions, seed=0):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        self.training = True

    def set_exploration(self, frac):
        """Same hook as DQNAgent; only epsilon-greedy uses it."""

    def _argmax_valid(self, scores, mask):
        s = np.where(mask, scores, -np.inf)
        best = np.flatnonzero(s == s.max())
        return int(best[0] if len(best) == 1 else self.rng.choice(best))


class EpsilonGreedy(_BanditBase):
    def __init__(self, n_actions, eps_start=0.5, eps_end=0.05, seed=0):
        super().__init__(n_actions, seed)
        self.eps_start, self.eps_end, self.epsilon = eps_start, eps_end, eps_start
        self.n = np.zeros(n_actions)
        self.mean = np.zeros(n_actions)
        self.name = "epsilon-greedy"

    def set_exploration(self, frac):
        self.epsilon = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, max(0.0, frac))

    def act(self, obs, info):
        mask = info["action_mask"]
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self._argmax_valid(self.mean, mask)

    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        self.n[action] += 1
        self.mean[action] += (reward - self.mean[action]) / self.n[action]


class UCB1(_BanditBase):
    def __init__(self, n_actions, c=1.0, seed=0):
        super().__init__(n_actions, seed)
        self.c = c
        self.n = np.zeros(n_actions)
        self.mean = np.zeros(n_actions)
        self.t = 0
        self.name = f"UCB1 (c={c:g})"

    def act(self, obs, info):
        mask = info["action_mask"]
        if not self.training:
            return self._argmax_valid(self.mean, mask)
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = self.c * np.sqrt(2.0 * np.log(self.t + 1.0) / self.n)
        scores = np.where(self.n == 0, np.inf, self.mean + bonus)    # untried genres first
        return self._argmax_valid(scores, mask)

    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        self.t += 1
        self.n[action] += 1
        self.mean[action] += (reward - self.mean[action]) / self.n[action]


class LinUCB(_BanditBase):
    """Disjoint LinUCB. A_inv is maintained with Sherman-Morrison, so each update costs O(d^2)."""
    def __init__(self, obs_dim, n_actions, alpha=1.0, lam=1.0, seed=0):
        super().__init__(n_actions, seed)
        self.d, self.alpha, self.lam = obs_dim + 1, alpha, lam
        self.A_inv = np.tile(np.eye(self.d) / lam, (n_actions, 1, 1))
        self.b = np.zeros((n_actions, self.d))
        self.name = f"LinUCB (alpha={alpha:g})"

    def _x(self, obs):
        return np.append(np.asarray(obs, dtype=np.float64), 1.0)

    def _scores(self, x, explore):
        theta = np.einsum("gij,gj->gi", self.A_inv, self.b)
        mean = theta @ x
        if not explore:
            return mean
        var = np.einsum("gij,j->gi", self.A_inv, x) @ x
        return mean + self.alpha * np.sqrt(np.maximum(var, 0.0))

    def act(self, obs, info):
        return self._argmax_valid(self._scores(self._x(obs), self.training), info["action_mask"])

    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        x = self._x(obs)
        Ax = self.A_inv[action] @ x
        self.A_inv[action] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[action] += reward * x
