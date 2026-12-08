"""Smoke tests for the DQN agent (skipped automatically if torch is not installed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from tdrec import make_env
from tdrec.agent_api import run
from tdrec.agents.dqn import DQNAgent, SharedQNet, DuelingSharedQNet, DecomposedQNet


def _train(gamma, arch="shared", episodes=40, **kw):
    env = make_env("synthetic", fatigue_strength=0.4)
    agent = DQNAgent(env.obs_dim, env.action_space.n, obs_slices=env.obs_slices, arch=arch, gamma=gamma,
                     learn_start=64, batch_size=32, buffer_size=5_000, seed=0, **kw)
    for ep in range(episodes):
        agent.set_exploration(ep / episodes)
        run(env, agent, 1, seed=ep, learn=True)
    return env, agent


@pytest.mark.parametrize("arch", ["shared", "standard", "dueling", "decomposed"])
def test_dqn_learns_without_nans_and_respects_mask(arch):
    env, agent = _train(gamma=0.99, arch=arch)
    assert agent.losses and np.all(np.isfinite(agent.losses))
    agent.training = False
    obs, info = env.reset(seed=123)
    assert np.isfinite(agent.value(obs, info))
    for _ in range(30):
        a = agent.act(obs, info)
        assert info["action_mask"][a]
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break


@pytest.mark.parametrize("n_step", [5, 100])
def test_n_step_and_value_cap_train_cleanly(n_step):
    env, agent = _train(gamma=0.99, n_step=n_step, value_max=300.0)
    assert agent.losses and np.all(np.isfinite(agent.losses))
    filled = agent.buf.size
    assert filled > 0 and np.all(agent.buf.disc[:filled] <= 0.99 ** n_step + 1e-6)
    assert np.all(agent.buf.disc[:filled][agent.buf.done[:filled] == 1] == 0)   # no bootstrap after the end


def test_gamma_zero_is_supported():
    _, agent = _train(gamma=0.0, episodes=20)
    assert agent.losses and np.all(np.isfinite(agent.losses))


@pytest.mark.parametrize("cls", [SharedQNet, DuelingSharedQNet, DecomposedQNet])
def test_net_output_shape(cls):
    env = make_env("synthetic")
    net = cls(env.obs_slices, env.action_space.n, hidden=16)
    x = torch.randn(5, env.obs_dim)
    assert net(x).shape == (5, env.action_space.n)


def test_dueling_advantages_have_zero_mean():
    env = make_env("synthetic")
    net = DuelingSharedQNet(env.obs_slices, env.action_space.n, hidden=16)
    x = torch.randn(4, env.obs_dim)
    v = net.v(net._ctx(x)).squeeze(1)
    assert torch.allclose(net(x).mean(dim=1), v, atol=1e-5)      # Q averages to V: advantages sum to 0


def test_decomposed_parts_add_up():
    env = make_env("synthetic")
    net = DecomposedQNet(env.obs_slices, env.action_space.n, hidden=16)
    x = torch.randn(3, env.obs_dim)
    r, c = net(x, parts=True)
    assert torch.allclose(net(x), r + c)


def test_decomposed_immediate_head_learns_rewards_at_gamma_zero():
    # at gamma = 0 the continuation target is 0, so all of Q must come from the immediate head
    env, agent = _train(gamma=0.0, arch="decomposed", episodes=60)
    o = torch.as_tensor(agent.buf.obs[:256])
    with torch.no_grad():
        r, c = agent.q(o, parts=True)
    assert c.abs().mean().item() < r.abs().mean().item()     # continuation shrinks toward 0, rewards don't


def test_epsilon_schedule():
    env = make_env("synthetic")
    agent = DQNAgent(env.obs_dim, env.action_space.n, obs_slices=env.obs_slices)
    agent.set_exploration(0.0); assert agent.epsilon == 1.0
    agent.set_exploration(1.0); assert np.isclose(agent.epsilon, 0.05)
    agent.set_exploration(5.0); assert np.isclose(agent.epsilon, 0.05)
