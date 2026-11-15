"""Tests for n-step returns (no torch needed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec.agents.nstep import NStepBuffer

MASK = np.ones(3, bool)


def _episode(buf, rewards):
    """Push one episode of states 0..T-1 with the given rewards; returns all emitted transitions."""
    out, T = [], len(rewards)
    for t, r in enumerate(rewards):
        out += buf.push(obs=t, action=0, reward=r, next_obs=t + 1, done=(t == T - 1), next_mask=MASK)
    return out


def test_one_step_matches_plain_dqn():
    out = _episode(NStepBuffer(1, 0.9), [1.0, 2.0, 3.0])
    assert [(o, R, nxt, d, disc) for o, _, R, nxt, d, _, disc in out] == \
        [(0, 1.0, 1, False, 0.9), (1, 2.0, 2, False, 0.9), (2, 3.0, 3, True, 0.0)]


def test_n_step_return_and_bootstrap_discount():
    g = 0.9
    out = _episode(NStepBuffer(3, g), [1.0, 2.0, 3.0, 4.0, 5.0])
    first = out[0]
    assert first[0] == 0 and np.isclose(first[2], 1 + g * 2 + g * g * 3)
    assert first[3] == 3 and first[4] is False and np.isclose(first[6], g ** 3)


def test_episode_end_flushes_every_start_state_without_bootstrap():
    g = 0.5
    out = _episode(NStepBuffer(3, g), [1.0, 2.0, 3.0, 4.0])
    assert [o for o, *_ in out] == [0, 1, 2, 3]                 # every state gets exactly one target
    tail = out[1:]                                               # emitted at the end of the episode
    assert all(t[4] is True and t[6] == 0.0 for t in tail)   # done, no bootstrap
    assert np.isclose(out[1][2], 2 + g * 3 + g * g * 4)         # state 1: three real rewards, then the end
    assert np.isclose(out[3][2], 4.0)                            # last state: just its reward


def test_large_n_is_monte_carlo():
    g, rewards = 0.9, [1.0, 0.5, 2.0, 1.5]
    out = _episode(NStepBuffer(100, g), rewards)
    for o, _, R, _, d, _, disc in out:
        expected = sum(g ** k * r for k, r in enumerate(rewards[o:]))
        assert d and disc == 0.0 and np.isclose(R, expected)


def test_gamma_zero_is_the_immediate_reward():
    out = _episode(NStepBuffer(5, 0.0), [1.0, 2.0, 3.0])
    assert [R for _, _, R, *_ in out] == [1.0, 2.0, 3.0]


def test_reset_drops_pending_transitions():
    buf = NStepBuffer(3, 0.9)
    buf.push(0, 0, 1.0, 1, False, MASK)
    buf.reset()
    assert buf.push(5, 0, 2.0, 6, True, MASK)[0][0] == 5
