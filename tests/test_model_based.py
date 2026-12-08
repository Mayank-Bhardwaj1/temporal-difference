"""Tests for the model-based planner (numpy only, no torch needed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec import make_env
from tdrec.agent_api import run
from tdrec.agents.model_based import ModelBasedPlanner


def _train(beta, episodes=300, **env_kw):
    env = make_env("synthetic", fatigue_strength=beta, **env_kw)
    agent = ModelBasedPlanner(env.obs_slices, env.action_space.n, warmup_episodes=100, refit_every=25, seed=0)
    for ep in range(episodes):
        agent.set_exploration(ep / (0.5 * episodes))
        run(env, agent, 1, seed=50_000 + ep, learn=True)
    agent.fit()
    return env, agent


def test_learns_that_fatigue_hurts_and_users_leave():
    env, agent = _train(beta=0.4)
    m = agent.learned_model()
    assert m["b_hat"] > 0.3                      # repeats clearly lower the reward
    assert 0.0 < m["p0_hat"] < 0.15              # base exit rate near the true 0.05
    assert m["V_hat"] > 1.0                      # continuing a session is worth something


def test_no_fatigue_means_no_fatigue_effect():
    env, agent = _train(beta=0.0)
    assert agent.learned_model()["b_hat"] < 0.2


def test_respects_mask_and_is_deterministic_when_frozen():
    env, agent = _train(beta=0.4, episodes=150)
    agent.training = False
    obs, info = env.reset(seed=7)
    for _ in range(30):
        a1, a2 = agent.act(obs, info), agent.act(obs, info)
        assert a1 == a2 and info["action_mask"][a1]
        obs, r, term, trunc, info = env.step(a1)
        if term or trunc:
            break


def test_exit_model_fit_recovers_known_parameters():
    rng = np.random.default_rng(0)
    u = rng.random(50_000)
    left = rng.random(50_000) < 0.05 + 0.95 * 0.3 * u
    p0, kappa = ModelBasedPlanner._fit_exit(u, left)
    assert abs(p0 - 0.05) < 0.02 and abs(kappa - 0.3) < 0.05


def test_never_uses_hidden_info():
    env, agent = _train(beta=0.4, episodes=120)
    agent.training = False
    obs, info = env.reset(seed=3)
    poisoned = dict(info, raw_watch_ratio=1e9, video_id=-1)
    assert agent.act(obs, info) == agent.act(obs, poisoned)
