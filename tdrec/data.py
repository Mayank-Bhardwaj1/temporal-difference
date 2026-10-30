"""
Turn raw KuaiRec CSVs into one compact artifact file the environment loads in milliseconds.

Pipeline (build_artifacts):
  1. load big_matrix, small_matrix, item_categories
  2. LEAKAGE GUARD: drop every big-matrix row whose (user, video) pair also appears in the
     small matrix. The small matrix is our ground-truth reward table; the embeddings must
     never have seen it.
  3. fit embeddings on what remains of the big matrix ("implicit" and/or "explicit", see als.py)
  4. split small-matrix users into train/test; if mode="auto", keep the embedding with the higher
     Spearman(predicted score, true watch ratio) on TRAIN users. Test users are only reported.
  5. save embeddings for small-matrix users/videos, the dense true watch-ratio table
     (NaN = blocked by the user), each video's primary genre (first tag), and the split
"""
import ast
import json
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .als import fit_embeddings
from .config import ALSConfig

COLS = ["user_id", "video_id", "watch_ratio"]
DTYPES = {"user_id": np.int64, "video_id": np.int64, "watch_ratio": np.float64}


def load_raw(data_dir):
    big = pd.read_csv(os.path.join(data_dir, "big_matrix.csv"), usecols=COLS, dtype=DTYPES)
    small = pd.read_csv(os.path.join(data_dir, "small_matrix.csv"), usecols=COLS, dtype=DTYPES)
    cats = pd.read_csv(os.path.join(data_dir, "item_categories.csv"))
    return big, small, cats


def primary_genre(cats: pd.DataFrame) -> dict:
    """video_id -> first tag in its `feat` list (e.g. "[27, 9]" -> 27)."""
    out = {}
    for vid, feat in zip(cats["video_id"], cats["feat"]):
        tags = ast.literal_eval(feat) if isinstance(feat, str) else list(feat)
        if len(tags):
            out[int(vid)] = int(tags[0])
    return out


def remove_overlap(big: pd.DataFrame, small: pd.DataFrame):
    """Drop big-matrix rows whose (user, video) pair is in the small matrix."""
    M = int(max(big.video_id.max(), small.video_id.max())) + 1
    key_big = big.user_id.to_numpy() * M + big.video_id.to_numpy()
    key_small = np.unique(small.user_id.to_numpy() * M + small.video_id.to_numpy())
    overlap = np.isin(key_big, key_small)
    return big.loc[~overlap].reset_index(drop=True), int(overlap.sum())


def mean_spearman(S, W, rows):
    """Mean over users of Spearman(predicted scores, true watch ratios) on observed videos."""
    vals = []
    for i in rows:
        obs = ~np.isnan(W[i])
        vals.append(spearmanr(S[i, obs], W[i, obs]).statistic)
    return float(np.nanmean(vals))


def build_artifacts(data_dir, out_path, als_cfg: ALSConfig = ALSConfig(), test_frac=0.2,
                    split_seed=0, verbose=True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    big, small, cats = load_raw(data_dir)
    log(f"loaded big {len(big):,} rows, small {len(small):,} rows, {len(cats):,} videos with tags")

    big, n_removed = remove_overlap(big, small)
    log(f"leakage guard: removed {n_removed:,} big-matrix rows that overlap the small matrix")
    big = big.groupby(["user_id", "video_id"], as_index=False).watch_ratio.mean()   # merge repeat views
    shape = (int(max(big.user_id.max(), small.user_id.max())) + 1,
             int(max(big.video_id.max(), small.video_id.max())) + 1)

    # ground-truth table on the small matrix
    users = np.sort(small.user_id.unique())
    videos = np.sort(small.video_id.unique())
    u_index = {u: i for i, u in enumerate(users)}
    v_index = {v: j for j, v in enumerate(videos)}
    W = np.full((len(users), len(videos)), np.nan, dtype=np.float32)
    W[small.user_id.map(u_index).to_numpy(), small.video_id.map(v_index).to_numpy()] = \
        small.watch_ratio.to_numpy(dtype=np.float32)

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(users))
    n_test = int(round(test_frac * len(users)))
    test_idx, train_idx = np.sort(perm[:n_test]), np.sort(perm[n_test:])

    # embeddings
    modes = ["implicit", "explicit"] if als_cfg.mode == "auto" else [als_cfg.mode]
    fits, report = {}, {}
    bu, bv, bw = big.user_id.to_numpy(), big.video_id.to_numpy(), big.watch_ratio.to_numpy()
    for mode in modes:
        log(f"fitting {mode} embeddings on {len(big):,} pairs ({shape[0]:,} x {shape[1]:,}, {als_cfg.factors} factors)")
        U_all, V_all, b_all = fit_embeddings(bu, bv, bw, shape, mode, als_cfg, verbose)
        U, V, b = U_all[users], V_all[videos], b_all[videos]
        S = U @ V.T + b
        report[mode] = {"spearman_train_users": mean_spearman(S, W, train_idx),
                        "spearman_test_users": mean_spearman(S, W, test_idx)}
        fits[mode] = (U, V, b)
        log(f"  {mode}: Spearman with true watch ratio  train users {report[mode]['spearman_train_users']:.3f}"
            f"  |  test users {report[mode]['spearman_test_users']:.3f}")
    chosen = max(fits, key=lambda m: report[m]["spearman_train_users"])
    U, V, item_bias = fits[chosen]

    pop = np.nanmean(W[train_idx], axis=0)                          # popularity reference
    report["popularity"] = {"spearman_train_users": mean_spearman(np.tile(pop, (len(users), 1)), W, train_idx),
                            "spearman_test_users": mean_spearman(np.tile(pop, (len(users), 1)), W, test_idx)}

    genre_of = primary_genre(cats)
    genre = np.array([genre_of.get(int(v), -1) for v in videos], dtype=np.int64)
    n_genres = int(max(genre_of.values())) + 1
    metrics = {
        "chosen_embedding": chosen, "ranking_quality": report,
        "overlap_rows_removed": n_removed,
        "small_users": int(len(users)), "small_videos": int(len(videos)), "n_genres": n_genres,
        "videos_per_genre": np.bincount(genre[genre >= 0], minlength=n_genres).tolist(),
        "untagged_videos": int((genre < 0).sum()),
        "observed_fraction": float(np.mean(~np.isnan(W))),
        "users_without_history": int((np.abs(U).sum(1) == 0).sum()),
        "videos_without_history": int((np.abs(V).sum(1) == 0).sum()),
        "build_seconds": round(time.time() - t0, 1),
    }
    np.savez_compressed(out_path, user_ids=users, video_ids=videos, U=U, V=V, item_bias=item_bias,
                        W=W, genre=genre, n_genres=n_genres, train_idx=train_idx, test_idx=test_idx)
    with open(os.path.splitext(out_path)[0] + "_meta.json", "w") as fh:
        json.dump({"als": als_cfg.to_dict(), "metrics": metrics}, fh, indent=2)
    log(f"chose '{chosen}' embeddings (popularity reference: test Spearman "
        f"{report['popularity']['spearman_test_users']:.3f})")
    log(f"wrote {out_path}  ({metrics['build_seconds']}s)")
    return metrics
