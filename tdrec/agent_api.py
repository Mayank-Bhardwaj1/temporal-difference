"""
The one contract every learning agent follows (bandits and DQN alike), plus the shared loop.
Keeping both teammates on the same loop is what makes the comparison fair.

    class MyAgent(Agent):
        def act(self, obs, info):            -> int     must respect info["action_mask"]
        def update(self, obs, action, reward, next_obs, terminated, truncated, info)
        def begin_episode(self, obs, info)   optional

Bandits simply ignore next_obs / terminated in update(); DQN uses them for the TD target
(bootstrap unless `terminated`; a `truncated` episode is cut off, not ended by the user).
"""
import numpy as np


class Agent:
    name = "agent"
    def begin_episode(self, obs, info): pass
    def act(self, obs, info) -> int: raise NotImplementedError
    def update(self, obs, action, reward, next_obs, terminated, truncated, info): pass


class UniformRandomAgent(Agent):
    """Template / smoke test. Replace with real agents in tdrec/agents/."""
    name = "uniform random"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def act(self, obs, info): return int(self.rng.choice(np.flatnonzero(info["action_mask"])))


def run(env, agent, n_episodes, seed=0, learn=True):
    """Play n_episodes; if learn, call agent.update after every step.
    Returns per-episode (undiscounted session return, session length)."""
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for e in range(n_episodes):
        obs, info = env.reset(seed=seed + e)
        agent.begin_episode(obs, info)
        done, G = False, 0.0
        while not done:
            a = agent.act(obs, info)
            next_obs, r, term, trunc, next_info = env.step(a)
            if learn:
                agent.update(obs, a, r, next_obs, term, trunc, next_info)
            obs, info, G, done = next_obs, next_info, G + r, term or trunc
        returns[e], lengths[e] = G, info["step"]
    return returns, lengths
