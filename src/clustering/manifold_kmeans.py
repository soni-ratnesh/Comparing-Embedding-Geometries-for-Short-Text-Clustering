"""K-means on a manifold.

Generic Lloyd's algorithm using the manifold's geodesic distance for
assignment and Frechet mean for the update step. Works for any geometry that
implements the `Manifold` interface.

Initialization: k-means++ in the ambient space, using the manifold's distance
function (so for Poincare we get points spread on the ball, not in R^d).

Convergence: stop when no labels change OR when relative inertia improvement
drops below `tol` OR after `max_iter` iterations. Run `n_init` times with
different seeds and keep the best inertia.

Empty clusters: if a cluster ends up with zero points after assignment, that
cluster's centroid is reseeded to the point furthest from its current
centroid. This matches sklearn's behavior closely enough for our purposes.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from src.geometries.base import Manifold

log = logging.getLogger(__name__)


def _kmeans_pp_init(
    manifold: Manifold,
    points: NDArray[np.float64],
    k: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """k-means++ seeding using manifold geodesic distances."""
    n = points.shape[0]
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    centers = np.empty((k, points.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = points[first]
    closest_sq = manifold.distance(points, centers[0:1]).ravel() ** 2
    for i in range(1, k):
        total = closest_sq.sum()
        if total <= 0:
            # all remaining points coincide with chosen centers; pick uniformly
            idx = int(rng.integers(0, n))
        else:
            probs = closest_sq / total
            idx = int(rng.choice(n, p=probs))
        centers[i] = points[idx]
        new_d_sq = manifold.distance(points, centers[i : i + 1]).ravel() ** 2
        closest_sq = np.minimum(closest_sq, new_d_sq)
    return centers


def _assign(
    manifold: Manifold,
    points: NDArray[np.float64],
    centers: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Assign each point to its nearest center. Returns (labels, dists_to_chosen)."""
    d = manifold.distance(points, centers)  # (n, k)
    labels = np.argmin(d, axis=1).astype(np.int64)
    chosen = d[np.arange(points.shape[0]), labels]
    return labels, chosen


def _update(
    manifold: Manifold,
    points: NDArray[np.float64],
    labels: NDArray[np.int64],
    k: int,
    prev_centers: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Recompute centers as Frechet means; reseed empty clusters."""
    new_centers = np.empty_like(prev_centers)
    for c in range(k):
        mask = labels == c
        if not mask.any():
            # empty cluster: reseed to the point furthest from any current center
            d_to_any = manifold.distance(points, prev_centers).min(axis=1)
            far_idx = int(np.argmax(d_to_any))
            new_centers[c] = points[far_idx]
            log.debug("empty cluster %d reseeded to point %d", c, far_idx)
        else:
            new_centers[c] = manifold.frechet_mean(points[mask])
    return new_centers


def _run_one(
    manifold: Manifold,
    points: NDArray[np.float64],
    k: int,
    max_iter: int,
    tol: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.float64], float, int]:
    centers = _kmeans_pp_init(manifold, points, k, rng)
    labels, chosen = _assign(manifold, points, centers)
    inertia = float((chosen ** 2).sum())
    for it in range(max_iter):
        centers = _update(manifold, points, labels, k, centers, rng)
        new_labels, chosen = _assign(manifold, points, centers)
        new_inertia = float((chosen ** 2).sum())
        if (new_labels == labels).all():
            labels = new_labels
            inertia = new_inertia
            return labels, centers, inertia, it + 1
        rel_improvement = (inertia - new_inertia) / max(inertia, 1e-12)
        labels = new_labels
        inertia = new_inertia
        if rel_improvement < tol:
            return labels, centers, inertia, it + 1
    return labels, centers, inertia, max_iter


def manifold_kmeans(
    manifold: Manifold,
    points: NDArray[np.float64],
    k: int,
    n_init: int = 5,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 0,
) -> dict:
    """Run k-means with multiple restarts, return the best run.

    Returns a dict with: labels, centers, inertia, n_iter, n_init.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if points.ndim != 2:
        raise ValueError(f"points must be 2D, got shape {points.shape}")

    base_rng = np.random.default_rng(seed)
    best = None
    for init in range(n_init):
        run_seed = int(base_rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(run_seed)
        labels, centers, inertia, n_iter = _run_one(
            manifold, points, k, max_iter, tol, rng
        )
        if best is None or inertia < best["inertia"]:
            best = {
                "labels": labels,
                "centers": centers,
                "inertia": inertia,
                "n_iter": n_iter,
                "n_init": n_init,
            }
    assert best is not None
    return best
