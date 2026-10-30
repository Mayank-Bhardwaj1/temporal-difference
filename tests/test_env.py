"""
Run:  python -m pytest tests -q        (or: python tests/test_env.py)
Uses the synthetic dataset, so it needs no downloads.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec import make_env, ARTIFACTS
from tdrec.data import load_raw, remove_overlap
from tdrec.policies import GreedyPredicted, RandomPolicy, run_episodes


def _rollout(env, policy, seed):
    obs, info = env.reset(seed=seed); policy.reset()
    traj, done = [], False
    while not done:
        a = policy(obs, info)
        obs, r, term, trunc, info = env.step(a)
        traj.append((a, r, info)); done = term or trunc
    return traj


def test_spaces_and_reset():
    env = make_env("synthetic")
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
    assert info["action_mask"].shape == (env.action_space.n,) and info["action_mask"].dtype == bool
    sl = env.obs_slices
    assert np.all(obs[sl["fatigue"]] == 0) and obs[sl["step"]][0] == 0


def test_no_video_repeats_within_a_session():
    env = make_env("synthetic", fatigue_strength=0.0, base_exit_prob=0.0, max_steps=100)
    vids = [i["video_id"] for *_, i in _rollout(env, RandomPolicy(env, seed=1), seed=3)]
    assert len(vids) == len(set(vids))


def test_zero_fatigue_reward_is_true_watch_ratio():
    env = make_env("synthetic", fatigue_strength=0.0)
    for a, r, info in _rollout(env, RandomPolicy(env), seed=5):
        assert info["fatigue_multiplier"] == 1.0
        assert np.isclose(r, min(max(info["raw_watch_ratio"], 0), env.cfg.reward_cap))
        assert np.isclose(info["p_exit"], env.cfg.base_exit_prob)


def test_fatigue_lowers_reward_on_repeats():
    env = make_env("synthetic", fatigue_strength=0.5, base_exit_prob=0.0, exit_sensitivity=0.0)
    _, info = env.reset(seed=7)
    g = int(np.flatnonzero(info["action_mask"])[0])
    mults = [env.step(g)[4]["fatigue_multiplier"] for _ in range(5)]   # same genre 5 times in a row
    assert mults[0] == 1.0 and all(b < a for a, b in zip(mults, mults[1:]))


def test_served_video_is_best_predicted_unseen_in_genre():
    env = make_env("synthetic")
    obs, info = env.reset(seed=11)
    g = int(np.argmax(np.where(info["action_mask"], obs[env.obs_slices["genre_scores"]], -np.inf)))
    _, _, _, _, info2 = env.step(g)
    u = env._u
    scores = env.U[u] @ env.V.T + env.item_bias
    cand = np.flatnonzero((env.genre == g) & ~np.isnan(env.W[u]))
    assert info2["video_id"] == env.video_ids[cand[np.argmax(scores[cand])]]


def test_masked_action_ends_episode_with_zero_reward():
    env = make_env("synthetic")
    env.reset(seed=0)
    env._ptr[0] = len(env._pools[0])                     # exhaust genre 0
    _, r, term, _, info = env.step(0)
    assert r == 0.0 and term and info["invalid_action"]


def test_seeding_is_reproducible():
    env = make_env("synthetic", fatigue_strength=0.3)
    R1, _ = run_episodes(env, RandomPolicy(env, seed=0), 20, seed=123)
    R2, _ = run_episodes(env, RandomPolicy(env, seed=0), 20, seed=123)
    assert np.array_equal(R1, R2)


def test_leakage_guard_removes_all_small_matrix_pairs():
    make_env("synthetic")                                 # ensures synthetic data exists
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic")
    big, small, _ = load_raw(data_dir)
    cleaned, n = remove_overlap(big, small)
    assert n > 0
    pairs = set(zip(small.user_id, small.video_id))
    assert not any(p in pairs for p in zip(cleaned.user_id, cleaned.video_id))


def test_min_genre_size_masks_small_genres():
    base = make_env("synthetic")
    cutoff = int(np.sort(base.genre_sizes)[2]) + 1        # removes at least the 3 smallest genres
    env = make_env("synthetic", min_genre_size=cutoff)
    _, info = env.reset(seed=0)
    small = env.genre_sizes < cutoff
    assert small.sum() >= 3 and not info["action_mask"][small].any()


def test_user_features_are_standardised_but_serving_uses_raw_embeddings():
    env = make_env("synthetic")
    assert np.allclose(env.U_obs.mean(0), 0, atol=1e-4) and np.allclose(env.U_obs.std(0), 1, atol=1e-2)
    obs, _ = env.reset(seed=0)
    assert np.allclose(obs[env.obs_slices["user"]], env.U_obs[env._u])


def test_train_and_test_users_are_disjoint():
    art = np.load(ARTIFACTS["synthetic"])
    assert len(np.intersect1d(art["train_idx"], art["test_idx"])) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
