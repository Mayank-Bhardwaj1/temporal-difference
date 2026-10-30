"""
Write a small dataset in EXACTLY KuaiRec's file format (same file names and columns), so the
whole pipeline can run before the real data is downloaded. Numbers from it mean nothing;
it exists to exercise the code path.

Ground truth: watch_ratio = exp(taste for the genre + latent match + video quality + noise).
The big matrix deliberately includes some pairs that are also in the small matrix, so the
leakage guard in data.py has something to remove.
"""
import os
import numpy as np
import pandas as pd


def make_synthetic_kuairec(out_dir, n_users=400, n_videos=900, n_small_users=120,
                           n_small_videos=300, n_genres=8, factors=6, big_density=0.15,
                           overlap_pairs=500, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    genre = rng.integers(0, n_genres, n_videos)
    second = rng.integers(0, n_genres, n_videos)
    taste = np.log(rng.dirichlet(np.full(n_genres, 0.7), n_users) * n_genres + 1e-3)  # genre affinity
    zu = rng.normal(0, 0.5, (n_users, factors))
    zv = rng.normal(0, 0.5, (n_videos, factors))
    quality = rng.normal(0, 0.3, n_videos)

    def watch_ratio(u, v):
        logit = 0.5 * taste[u, genre[v]] + (zu[u] * zv[v]).sum(-1) + quality[v] - 0.3
        return np.exp(logit + rng.normal(0, 0.4, np.shape(u)))

    small_users = np.sort(rng.choice(n_users, n_small_users, replace=False))
    small_videos = np.sort(rng.choice(n_videos, n_small_videos, replace=False))
    su, sv = np.meshgrid(small_users, small_videos, indexing="ij")
    su, sv = su.ravel(), sv.ravel()
    keep = rng.random(su.size) > 0.004                       # ~0.4% blocked, like KuaiRec
    su, sv = su[keep], sv[keep]
    small = pd.DataFrame({"user_id": su, "video_id": sv, "watch_ratio": watch_ratio(su, sv)})

    n_big = int(big_density * n_users * n_videos)
    bu, bv = rng.integers(0, n_users, n_big), rng.integers(0, n_videos, n_big)
    pick = rng.choice(len(small), overlap_pairs, replace=False)
    bu = np.concatenate([bu, small.user_id.to_numpy()[pick]])
    bv = np.concatenate([bv, small.video_id.to_numpy()[pick]])
    big = pd.DataFrame({"user_id": bu, "video_id": bv, "watch_ratio": watch_ratio(bu, bv)})

    for df in (small, big):                                   # mimic the remaining KuaiRec columns
        df["video_duration"] = 10000
        df["play_duration"] = (df.watch_ratio * 10000).astype(np.int64)
        df["time"], df["date"], df["timestamp"] = "2020-07-05 00:00:00.000", 20200705, 1593878400.0
    order = ["user_id", "video_id", "play_duration", "video_duration", "time", "date", "timestamp", "watch_ratio"]
    small[order].to_csv(os.path.join(out_dir, "small_matrix.csv"), index=False)
    big[order].to_csv(os.path.join(out_dir, "big_matrix.csv"), index=False)

    feats = [f"[{g}]" if rng.random() < 0.7 else f"[{g}, {s}]" for g, s in zip(genre, second)]
    pd.DataFrame({"video_id": np.arange(n_videos), "feat": feats}).to_csv(
        os.path.join(out_dir, "item_categories.csv"), index=False)
    return out_dir
