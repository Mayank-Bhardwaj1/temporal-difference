"""
Two ways to learn user/video embeddings from the big matrix, sharing one weighted-ALS solver
(Hu, Koren & Volinsky, ICDM 2008):

    minimise  sum_{u,i} c_ui (p_ui - x_u . y_i)^2 + reg (|X|^2 + |Y|^2)
    unobserved entries: p = 0, c = 1

  implicit  p_ui = 1[watch_ratio > threshold],  c_ui = 1 + alpha on observed entries.
            (Pure Hu et al. would use p = 1 for every observed row; in KuaiRec every row is an
             exposure chosen by the platform, so "observed" alone says little. Thresholding
             turns low watch ratios into confident negatives.)
  explicit  p_ui = log(watch_ratio) - item_bias_i,  c_ui = 1 + weight on observed entries,
            i.e. weighted matrix factorisation of log watch ratio; unobserved entries act as a
            weak pull toward the item mean.

Predicted score for (u, i) = x_u . y_i + item_bias_i (item_bias is 0 in implicit mode).
Each half-step is an exact least-squares solve per row using  Y^T C_u Y = Y^T Y + Y_u^T (C_u - I) Y_u,
so cost scales with the number of observed entries, not the full matrix.
"""
import time
import numpy as np
import scipy.sparse as sp


def _solve_rows(Cm1, CP, Y, reg):
    """x_u = (Y^T C_u Y + reg I)^-1 Y^T C_u p_u for every row (Cm1 = c-1, CP = c*p, same sparsity)."""
    n, f = Cm1.shape[0], Y.shape[1]
    YtY_reg = Y.T @ Y + reg * np.eye(f)
    X = np.zeros((n, f))
    for u in range(n):
        s, e = Cm1.indptr[u], Cm1.indptr[u + 1]
        if s == e:
            continue                                     # no history -> zero vector
        Yu = Y[Cm1.indices[s:e]]
        X[u] = np.linalg.solve(YtY_reg + (Yu.T * Cm1.data[s:e]) @ Yu, Yu.T @ CP.data[s:e])
    return X


def weighted_als(rows, cols, c, p, shape, factors=32, reg=0.1, iterations=15, seed=0,
                 verbose=True, label="ALS"):
    Cm1 = sp.csr_matrix((c - 1.0, (rows, cols)), shape=shape)
    CP = sp.csr_matrix((c * p, (rows, cols)), shape=shape)
    Cm1_t, CP_t = Cm1.T.tocsr(), CP.T.tocsr()
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.01, (shape[0], factors))
    Y = rng.normal(0, 0.01, (shape[1], factors))
    for it in range(iterations):
        t0 = time.time()
        X = _solve_rows(Cm1, CP, Y, reg)
        Y = _solve_rows(Cm1_t, CP_t, X, reg)
        if verbose:
            print(f"  {label} iteration {it + 1}/{iterations}  ({time.time() - t0:.1f}s)")
    return X.astype(np.float32), Y.astype(np.float32)


def fit_embeddings(users, videos, watch_ratio, shape, mode, cfg, verbose=True):
    """users/videos/watch_ratio: one entry per observed (u, i) pair. Returns (U, V, item_bias)."""
    if mode == "implicit":
        p = (watch_ratio > cfg.threshold).astype(np.float64)
        c = np.full_like(p, 1.0 + cfg.alpha)
        U, V = weighted_als(users, videos, c, p, shape, cfg.factors, cfg.regularization,
                            cfg.iterations, cfg.seed, verbose, "implicit ALS")
        return U, V, np.zeros(shape[1], dtype=np.float32)
    if mode == "explicit":
        lw = np.log(np.clip(watch_ratio, cfg.min_watch_ratio, None))
        sums = np.bincount(videos, lw, minlength=shape[1])
        counts = np.bincount(videos, minlength=shape[1])
        global_mean = lw.mean()
        bias = (sums + 5 * global_mean) / (counts + 5)            # item mean, shrunk toward global
        p = lw - bias[videos]
        c = np.full_like(p, 1.0 + cfg.explicit_weight)
        U, V = weighted_als(users, videos, c, p, shape, cfg.factors, cfg.explicit_reg,
                            cfg.iterations, cfg.seed, verbose, "explicit MF")
        return U, V, bias.astype(np.float32)
    raise ValueError(f"unknown mode {mode!r}")
