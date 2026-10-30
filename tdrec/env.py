"""
KuaiRecFatigueEnv: one episode = one user's viewing session.

  action      a genre g in {0..G-1}; the env serves the user's best *unseen* video in g,
              ranked by PREDICTED score (embeddings) -- never by the true watch ratio.
  reward      min(true watch ratio, cap) * exp(-beta * f_g)       (f_g: fatigue before this step)
  fatigue     f <- rho * f + onehot(g)                              (all genres decay, chosen one +1)
  exit        P(user leaves after this video) = p0 + (1 - p0) * kappa * (1 - exp(-beta * f_g))
  terminated  the user left (or the agent chose a masked genre: reward 0, user leaves)
  truncated   max_steps reached, or no unseen videos left in any genre

With beta = 0 there is no fatigue: rewards are the real watch ratios and sessions have a fixed
geometric length, so a myopic (gamma = 0) agent is optimal. beta is the one knob we sweep.

Observation (float32 vector, see `obs_slices`):
  [ user embedding, standardised (k) | fatigue * (1 - rho), in [0,1] (G) | predicted score of next video per genre, 0 if none (G) | step / max_steps (1) ]
"""
import numpy as np
import gymnasium as gym

from .config import EnvConfig


class KuaiRecFatigueEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, artifacts_path: str, split: str = "train", config: EnvConfig = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        art = np.load(artifacts_path)
        self.user_ids, self.video_ids = art["user_ids"], art["video_ids"]
        self.U, self.V, self.W = art["U"], art["V"], art["W"]
        self.item_bias = art["item_bias"]
        # Observation copy of the user embedding, standardised per dimension across users. The raw explicit-MF
        # embeddings have very uneven scale (user factors up to ~15 while video factors stay < 1), which would
        # swamp the fatigue features in any learner. Serving still uses the raw U, so scores are unchanged.
        self.U_obs = ((self.U - self.U.mean(0)) / (self.U.std(0) + 1e-6)).astype(np.float32)
        self.genre = art["genre"]
        self.G = int(art["n_genres"])
        if split not in ("train", "test", "all"):
            raise ValueError("split must be 'train', 'test' or 'all'")
        self.users = {"train": art["train_idx"], "test": art["test_idx"],
                      "all": np.arange(len(self.user_ids))}[split]
        self.split = split
        self.genre_videos = [np.flatnonzero(self.genre == g) for g in range(self.G)]
        self.genre_sizes = np.array([len(v) for v in self.genre_videos])
        if self.cfg.min_genre_size > 0:                       # drop tiny genres entirely
            self.genre_videos = [v if len(v) >= self.cfg.min_genre_size else v[:0]
                                 for v in self.genre_videos]

        k = self.U.shape[1]
        self.obs_slices = {"user": slice(0, k), "fatigue": slice(k, k + self.G),
                           "genre_scores": slice(k + self.G, k + 2 * self.G),
                           "step": slice(k + 2 * self.G, k + 2 * self.G + 1)}
        self.obs_dim = k + 2 * self.G + 1
        self.action_space = gym.spaces.Discrete(self.G)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,),
                                                dtype=np.float32)
        self._u = None

    # ------------------------------------------------------------------ helpers
    def _rank_pools(self, u):
        """Per genre: the user's observed videos, sorted by predicted score (best first)."""
        scores = self.U[u] @ self.V.T + self.item_bias
        observed = ~np.isnan(self.W[u])
        pools, pool_scores = [], []
        for vids in self.genre_videos:
            vids = vids[observed[vids]]                        # drop blocked/unobserved videos
            order = np.argsort(-scores[vids], kind="stable")
            pools.append(vids[order])
            pool_scores.append(scores[vids][order])
        return pools, pool_scores

    def action_mask(self):
        return np.array([self._ptr[g] < len(self._pools[g]) for g in range(self.G)], dtype=bool)

    def _obs(self):
        nxt = np.array([self._pool_scores[g][self._ptr[g]] if self._ptr[g] < len(self._pools[g]) else 0.0
                        for g in range(self.G)], dtype=np.float32)
        return np.concatenate([self.U_obs[self._u], self._f * (1 - self.cfg.fatigue_decay), nxt,
                               [self._t / self.cfg.max_steps]]).astype(np.float32)

    def _info(self, **extra):
        return {"action_mask": self.action_mask(), "user_id": int(self.user_ids[self._u]),
                "step": self._t, **extra}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "user_index" in options:                            # index into this split's user list
            self._u = int(self.users[options["user_index"]])
        else:
            self._u = int(self.np_random.choice(self.users))
        self._pools, self._pool_scores = self._rank_pools(self._u)
        self._ptr = np.zeros(self.G, dtype=np.int64)
        self._f = np.zeros(self.G, dtype=np.float64)
        self._t = 0
        return self._obs(), self._info()

    def step(self, action):
        if self._u is None:
            raise RuntimeError("call reset() before step()")
        g, c = int(action), self.cfg
        if not self.action_mask()[g]:                          # agent ignored the mask
            self._t += 1
            return self._obs(), 0.0, True, False, self._info(invalid_action=True)

        j = self._pools[g][self._ptr[g]]
        self._ptr[g] += 1
        raw = float(self.W[self._u, j])
        penalty = float(np.exp(-c.fatigue_strength * self._f[g]))
        reward = min(max(raw, 0.0), c.reward_cap) * penalty
        p_exit = c.base_exit_prob + (1 - c.base_exit_prob) * c.exit_sensitivity * (1 - penalty)

        self._f = c.fatigue_decay * self._f
        self._f[g] += 1.0
        self._t += 1

        terminated = bool(self.np_random.random() < p_exit)
        truncated = (not terminated) and (self._t >= c.max_steps or not self.action_mask().any())
        info = self._info(video_id=int(self.video_ids[j]), genre=g, raw_watch_ratio=raw,
                          fatigue_multiplier=penalty, p_exit=p_exit, invalid_action=False)
        return self._obs(), float(reward), terminated, truncated, info
