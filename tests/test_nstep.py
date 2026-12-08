"""Tests for n-step returns (no torch needed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec.agents.nstep import NStepBuffer

MASK = np.ones(3, bool)
OBS, ACT, RET, NEXT, DONE, NMASK, DISC, R0 = range(8)   # fields of an emitted transition


def _episode(buf, rewards):
    """Push one episode of states 0..T-1 with the given rewards; returns all emitted transitions."""
    out, T = [], len(rewards)
    for t, r in enumerate(rewards):
        out += buf.push(obs=t, action=0, reward=r, next_obs=t + 1, done=(t == T - 1), next_mask=MASK)
    return out


def test_one_step_matches_plain_dqn():
    out = _episode(NStepBuffer(1, 0.9), [1.0, 2.0, 3.0])
    assert [(t[OBS], t[RET], t[NEXT], t[DONE], t[DISC]) for t in out] == \
        [(0, 1.0, 1, False, 0.9), (1, 2.0, 2, False, 0.9), (2, 3.0, 3, True, 0.0)]


def test_n_step_return_and_bootstrap_discount():
    g = 0.9
    first = _episode(NStepBuffer(3, g), [1.0, 2.0, 3.0, 4.0, 5.0])[0]
    assert first[OBS] == 0 and np.isclose(first[RET], 1 + g * 2 + g * g * 3)
    assert first[NEXT] == 3 and first[DONE] is False and np.isclose(first[DISC], g ** 3)


def test_episode_end_flushes_every_start_state_without_bootstrap():
    g = 0.5
    out = _episode(NStepBuffer(3, g), [1.0, 2.0, 3.0, 4.0])
    assert [t[OBS] for t in out] == [0, 1, 2, 3]                # every state gets exactly one target
    assert all(t[DONE] is True and t[DISC] == 0.0 for t in out[1:])   # emitted at the end: no bootstrap
    assert np.isclose(out[1][RET], 2 + g * 3 + g * g * 4)       # state 1: three real rewards, then the end
    assert np.isclose(out[3][RET], 4.0)                          # last state: just its reward


def test_large_n_is_monte_carlo():
    g, rewards = 0.9, [1.0, 0.5, 2.0, 1.5]
    for t in _episode(NStepBuffer(100, g), rewards):
        expected = sum(g ** k * r for k, r in enumerate(rewards[t[OBS]:]))
        assert t[DONE] and t[DISC] == 0.0 and np.isclose(t[RET], expected)


def test_first_reward_is_the_immediate_reward():
    rewards = [1.0, 0.5, 2.0, 1.5, 3.0]
    for n in (1, 3, 100):
        for t in _episode(NStepBuffer(n, 0.9), rewards):
            assert t[R0] == rewards[t[OBS]]


def test_gamma_zero_is_the_immediate_reward():
    out = _episode(NStepBuffer(5, 0.0), [1.0, 2.0, 3.0])
    assert [t[RET] for t in out] == [1.0, 2.0, 3.0]


def test_reset_drops_pending_transitions():
    buf = NStepBuffer(3, 0.9)
    buf.push(0, 0, 1.0, 1, False, MASK)
    buf.reset()
    assert buf.push(5, 0, 2.0, 6, True, MASK)[0][OBS] == 5
