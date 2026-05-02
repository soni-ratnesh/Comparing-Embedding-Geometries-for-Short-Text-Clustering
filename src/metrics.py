"""Evaluation metrics.

Clustering metrics (NMI, ARI, macro-F1) wrap sklearn so we get well-tested
implementations. Macro-F1 uses Hungarian assignment between predicted clusters
and ground-truth classes since clusters are unlabeled.

Distortion stats compare reference pairwise distances (in original SBERT
space) to manifold pairwise distances. The three reported numbers per the
JSONL schema are:

  - distortion mean abs rel err: mean over pairs of |d_M - d_R| / d_R
  - distortion log-ratio mean:   mean over pairs of log(d_M / d_R)
  - distortion log-ratio std:    std  over pairs of log(d_M / d_R)

The log-ratio mean captures global scale bias (manifold distances
systematically larger or smaller than reference); the std captures relative
distortion. The mean abs rel err is the main number that ties to the
classical embedding-distortion literature.

For tractability on large n we subsample pairs uniformly. Default 10000 pairs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)

from src.geometries.base import Manifold


def nmi(labels_true: NDArray, labels_pred: NDArray) -> float:
    """Normalized Mutual Information (arithmetic average normalization)."""
    return float(
        normalized_mutual_info_score(labels_true, labels_pred, average_method="arithmetic")
    )


def ari(labels_true: NDArray, labels_pred: NDArray) -> float:
    """Adjusted Rand Index."""
    return float(adjusted_rand_score(labels_true, labels_pred))


def macro_f1_with_hungarian(
    labels_true: NDArray, labels_pred: NDArray
) -> float:
    """Macro-F1 after Hungarian-matching predicted clusters to true classes.

    Predicted clusters are unlabeled, so we find the optimal cluster-to-class
    permutation that maximizes total agreement (using a confusion matrix and
    the Hungarian algorithm), then compute macro-F1 under that mapping.
    """
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    # confusion matrix: rows = clusters, cols = classes
    conf = np.zeros((len(clusters), len(classes)), dtype=np.int64)
    cluster_to_idx = {c: i for i, c in enumerate(clusters)}
    class_to_idx = {c: i for i, c in enumerate(classes)}
    for t, p in zip(labels_true, labels_pred):
        conf[cluster_to_idx[p], class_to_idx[t]] += 1
    # Hungarian maximizes total agreement -> minimize negative
    row_ind, col_ind = linear_sum_assignment(-conf)
    mapping = {clusters[r]: classes[c] for r, c in zip(row_ind, col_ind)}
    # any cluster left unmapped (when k_pred > k_true) maps to its argmax class
    for c in clusters:
        if c not in mapping:
            row = conf[cluster_to_idx[c]]
            mapping[c] = classes[int(np.argmax(row))] if row.sum() > 0 else classes[0]
    mapped_pred = np.array([mapping[p] for p in labels_pred])
    return float(f1_score(labels_true, mapped_pred, average="macro"))


def distortion_stats(
    reference_dists: NDArray[np.float64],
    manifold_dists: NDArray[np.float64],
    eps: float = 1e-9,
) -> dict[str, float]:
    """Three distortion numbers from two flat distance vectors of equal length."""
    if reference_dists.shape != manifold_dists.shape:
        raise ValueError(
            f"shapes don't match: {reference_dists.shape} vs {manifold_dists.shape}"
        )
    # Drop pairs where either distance is ~zero (numerical, would explode ratios)
    mask = (reference_dists > eps) & (manifold_dists > eps)
    if mask.sum() < 1:
        return {
            "distortion_mean_abs_rel_err": float("nan"),
            "distortion_log_ratio_mean": float("nan"),
            "distortion_log_ratio_std": float("nan"),
        }
    r = reference_dists[mask]
    m = manifold_dists[mask]
    abs_rel = np.abs(m - r) / r
    log_ratio = np.log(m) - np.log(r)
    return {
        "distortion_mean_abs_rel_err": float(abs_rel.mean()),
        "distortion_log_ratio_mean": float(log_ratio.mean()),
        "distortion_log_ratio_std": float(log_ratio.std()),
    }


def compute_distortion(
    reference_points: NDArray[np.float64],
    manifold_points: NDArray[np.float64],
    manifold: Manifold,
    n_pairs: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Sample n_pairs random index pairs, compute reference (Euclidean) and
    manifold geodesic distances on those pairs, return distortion stats.

    Reference is always Euclidean distance in the original encoder space.
    """
    n = reference_points.shape[0]
    if manifold_points.shape[0] != n:
        raise ValueError("reference and manifold point counts disagree")
    if n < 2:
        return {
            "distortion_mean_abs_rel_err": float("nan"),
            "distortion_log_ratio_mean": float("nan"),
            "distortion_log_ratio_std": float("nan"),
        }
    rng = np.random.default_rng(seed)
    max_pairs = n * (n - 1) // 2
    n_pairs = min(n_pairs, max_pairs)
    # sample i < j without replacement by sampling unique flat-tri indices
    flat_indices = rng.choice(max_pairs, size=n_pairs, replace=False)
    # convert flat upper-tri indices to (i, j). Use closed-form via ceil/floor:
    # For flat index f among i<j pairs with i in [0..n-2], the row is the
    # largest i such that i*(2n - i - 1)/2 <= f.
    # Simpler: precompute cumulative sizes per row. n is at most a few thousand
    # in our experiments so this is cheap.
    row_sizes = np.arange(n - 1, 0, -1)  # row 0 has n-1 pairs, row 1 has n-2, ...
    cum = np.concatenate([[0], np.cumsum(row_sizes)])
    rows = np.searchsorted(cum, flat_indices, side="right") - 1
    cols = flat_indices - cum[rows] + rows + 1
    a = reference_points[rows]
    b = reference_points[cols]
    ref_d = np.linalg.norm(a - b, axis=1)
    pa = manifold_points[rows]
    pb = manifold_points[cols]
    man_d = manifold.distance(pa, pb)
    return distortion_stats(ref_d, man_d)
