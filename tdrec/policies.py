"""
Hand-coded reference policies (no learning). Used for the week-2 checkpoint and as baselines.
Each is a callable  policy(obs, info) -> action  with reset() called at the start of an episode.
"""
import numpy as np


class RandomPolicy:
    name = "random"
    def __init__(self, env, seed=0): self.rng = np.random.default_rng(seed)
    def reset(self): pass
    def __call__(self, obs, info):
        return int(self.rng.choice(np.flatnonzero(info["action_mask"])))


class GreedyPredicted:
    """Myopic: always the genre whose next video has the highest predicted score. Ignores fatigue."""
    name = "greedy (myopic)"
    def __init__(self, env): self.sl = env.obs_slices["genre_scores"]
    def reset(self): pass
    def __call__(self, obs, info):
        s = np.where(info["action_mask"], obs[self.sl], -np.inf)
        return int(np.argmax(s))


class RotateTopK:
    """Round-robin over the user's top-k genres (by predicted score at session start)."""
    def __init__(self, env, k=5):
        self.sl, self.k = env.obs_slices["genre_scores"], k
        self.name = f"rotate top-{k}"
    def reset(self): self.order, self.i = None, 0
    def __call__(self, obs, info):
        mask = info["action_mask"]
        if self.order is None:
            s = np.where(mask, obs[self.sl], -np.inf)
            self.order = list(np.argsort(-s)[: self.k])
        for _ in range(len(self.order)):
            g = self.order[self.i % len(self.order)]; self.i += 1
            if mask[g]:
                return int(g)
        return int(np.flatnonzero(mask)[0])


def run_episodes(env, policy, n_episodes, seed=0):
    """Returns arrays of session return (undiscounted) and session length."""
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for e in range(n_episodes):
        obs, info = env.reset(seed=seed + e)
        policy.reset()
        done, G = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs, info))
            G += r; done = term or trunc
        returns[e], lengths[e] = G, info["step"]
    return returns, lengths


class FatigueAwareGreedy:
    """
    Myopic but fatigue-aware: maximise predicted IMMEDIATE reward including the fatigue penalty,
    using the true beta. A contextual bandit sees fatigue in its state, so this is roughly the best
    a gamma = 0 learner can reach. It ignores that fatigue also raises the chance the user leaves.
    Scores are predicted log watch ratios (explicit embeddings), so the penalty enters additively.
    """
    name = "fatigue-aware greedy"
    def __init__(self, env):
        self.env = env
        self.sl_s, self.sl_f = env.obs_slices["genre_scores"], env.obs_slices["fatigue"]
    def reset(self): pass
    def predicted_log_reward(self, obs):
        c = self.env.cfg
        f_raw = obs[self.sl_f] / (1 - c.fatigue_decay)
        return obs[self.sl_s] - c.fatigue_strength * f_raw
    def __call__(self, obs, info):
        return int(np.argmax(np.where(info["action_mask"], self.predicted_log_reward(obs), -np.inf)))


class ExitAwareLookahead(FatigueAwareGreedy):
    """
    One-step lookahead heuristic: predicted immediate reward + V * P(user stays), where V is a
    rough value of continuing the session. Unlike the myopic policies it accounts for the exit
    risk that fatigue causes. A cheap preview of what a long-horizon agent could gain.
    """
    def __init__(self, env, V=10.0):
        super().__init__(env); self.V = V
        self.name = f"exit-aware lookahead V={V:g}"
    def __call__(self, obs, info):
        c = self.env.cfg
        f_raw = obs[self.sl_f] / (1 - c.fatigue_decay)
        penalty = np.exp(-c.fatigue_strength * f_raw)
        r_hat = np.minimum(np.exp(obs[self.sl_s]), c.reward_cap) * penalty
        p_exit = c.base_exit_prob + (1 - c.base_exit_prob) * c.exit_sensitivity * (1 - penalty)
        value = r_hat + self.V * (1 - p_exit)
        return int(np.argmax(np.where(info["action_mask"], value, -np.inf)))


class RandomTopK:
    """Uniformly random among the user's top-k genres (by predicted score at session start)."""
    def __init__(self, env, k=10, seed=0):
        self.sl, self.k, self.rng = env.obs_slices["genre_scores"], k, np.random.default_rng(seed)
        self.name = f"random top-{k}"
    def reset(self): self.top = None
    def __call__(self, obs, info):
        mask = info["action_mask"]
        if self.top is None:
            self.top = np.argsort(-np.where(mask, obs[self.sl], -np.inf))[: self.k]
        ok = [g for g in self.top if mask[g]]
        return int(self.rng.choice(ok)) if ok else int(np.flatnonzero(mask)[0])
