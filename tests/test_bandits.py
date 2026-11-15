"""Tests for the bandit agents. Uses the synthetic dataset (no downloads, no torch)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

from tdrec import make_env
from tdrec.agent_api import run
from tdrec.agents.bandits import EpsilonGreedy, UCB1, LinUCB


def _agents(env):
    G = env.action_space.n
    return [EpsilonGreedy(G), UCB1(G), LinUCB(env.obs_dim, G)]


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_bandits_respect_mask_and_stay_finite(idx):
    env = make_env("synthetic", fatigue_strength=0.4)
    agent = _agents(env)[idx]
    for ep in range(30):
        agent.set_exploration(ep / 30)
        obs, info = env.reset(seed=ep)
        done = False
        while not done:
            a = agent.act(obs, info)
            assert info["action_mask"][a]
            nxt, r, term, trunc, nxt_info = env.step(a)
            assert not nxt_info["invalid_action"]
            agent.update(obs, a, r, nxt, term, trunc, nxt_info)
            obs, info, done = nxt, nxt_info, term or trunc
    if idx == 2:
        assert np.all(np.isfinite(agent.A_inv)) and np.all(np.isfinite(agent.b))
    else:
        assert np.all(np.isfinite(agent.mean))


def test_frozen_agent_does_not_learn_or_explore():
    env = make_env("synthetic")
    agent = LinUCB(env.obs_dim, env.action_space.n)
    agent.training = False
    run(env, agent, 3, seed=0, learn=True)
    assert np.all(agent.b == 0)
    obs, info = env.reset(seed=1)
    assert info["action_mask"][agent.act(obs, info)]


def test_sherman_morrison_matches_direct_inverse():
    rng = np.random.default_rng(0)
    d, G, lam = 6, 3, 2.0
    agent = LinUCB(d - 1, G, lam=lam)
    A = np.tile(np.eye(d) * lam, (G, 1, 1))
    for _ in range(25):
        g, x = int(rng.integers(G)), rng.normal(size=d - 1)
        agent.update(x, g, float(rng.normal()), x, False, False, {})
        xb = np.append(x, 1.0)
        A[g] += np.outer(xb, xb)
    for g in range(G):
        assert np.allclose(agent.A_inv[g], np.linalg.inv(A[g]), atol=1e-8)


def test_linucb_learns_a_linear_bandit():
    rng = np.random.default_rng(1)
    d, G = 4, 3
    W = rng.normal(size=(G, d))
    agent = LinUCB(d - 1, G, alpha=0.5, seed=0)
    info = {"action_mask": np.ones(G, bool)}
    for _ in range(3000):
        x = rng.normal(size=d - 1)
        a = agent.act(x, info)
        r = W[a] @ np.append(x, 1.0) + rng.normal(0, 0.1)
        agent.update(x, a, r, x, False, False, info)
    agent.training = False
    hits = 0
    for _ in range(500):
        x = rng.normal(size=d - 1)
        hits += agent.act(x, info) == int(np.argmax(W @ np.append(x, 1.0)))
    assert hits / 500 > 0.9


def test_ucb_tries_every_valid_genre_first():
    G = 5
    agent = UCB1(G)
    info = {"action_mask": np.array([True, True, False, True, True])}
    seen = set()
    for _ in range(4):
        a = agent.act(None, info)
        seen.add(a)
        agent.update(None, a, 1.0, None, False, False, info)
    assert seen == {0, 1, 3, 4}
