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
