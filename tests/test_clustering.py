"""Tests for manifold-aware k-means.

Main check: on Euclidean, with the same data and k, our k-means should
recover the same clustering as sklearn.cluster.KMeans (up to label permutation
and tie-breaking under ties). We measure equivalence via NMI ~= 1.0 between
the two solutions on well-separated synthetic data.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import normalized_mutual_info_score

from src.clustering.manifold_kmeans import manifold_kmeans
from src.geometries.euclidean import EuclideanManifold


def test_kmeans_on_well_separated_blobs_matches_sklearn() -> None:
    X, y = make_blobs(
        n_samples=300,
        n_features=4,
        centers=5,
        cluster_std=0.5,
        random_state=0,
    )
    m = EuclideanManifold(dim=4)
    ours = manifold_kmeans(m, X, k=5, seed=0, n_init=10, max_iter=200)
    theirs = KMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
    # Both should perfectly recover the blobs
    assert normalized_mutual_info_score(y, ours["labels"]) > 0.99
    assert normalized_mutual_info_score(y, theirs.labels_) > 0.99
    # And they should agree with each other
    assert normalized_mutual_info_score(ours["labels"], theirs.labels_) > 0.99


def test_kmeans_inertia_close_to_sklearn() -> None:
    X, _ = make_blobs(
        n_samples=200,
        n_features=3,
        centers=4,
        cluster_std=0.7,
        random_state=42,
    )
    m = EuclideanManifold(dim=3)
    ours = manifold_kmeans(m, X, k=4, seed=42, n_init=10, max_iter=200)
    theirs = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    # Inertia should be within 5% (init randomness, tie breaking)
    rel_diff = abs(ours["inertia"] - theirs.inertia_) / theirs.inertia_
    assert rel_diff < 0.05, (
        f"inertia diff too large: ours={ours['inertia']:.3f} "
        f"sklearn={theirs.inertia_:.3f}"
    )


def test_kmeans_returns_correct_shapes() -> None:
    X, _ = make_blobs(n_samples=100, n_features=5, centers=3, random_state=0)
    m = EuclideanManifold(dim=5)
    out = manifold_kmeans(m, X, k=3, seed=0)
    assert out["labels"].shape == (100,)
    assert out["centers"].shape == (3, 5)
    assert out["labels"].dtype == np.int64
    assert 0 <= out["labels"].min() and out["labels"].max() < 3
    assert out["inertia"] >= 0


def test_kmeans_deterministic_under_same_seed() -> None:
    X, _ = make_blobs(n_samples=80, n_features=3, centers=3, random_state=1)
    m = EuclideanManifold(dim=3)
    a = manifold_kmeans(m, X, k=3, seed=7, n_init=3)
    b = manifold_kmeans(m, X, k=3, seed=7, n_init=3)
    np.testing.assert_array_equal(a["labels"], b["labels"])
    np.testing.assert_allclose(a["inertia"], b["inertia"])


def test_kmeans_different_seeds_can_differ() -> None:
    # With overlapping clusters, different seeds should sometimes find
    # different local minima. We just check the function doesn't crash and
    # returns valid output.
    X, _ = make_blobs(
        n_samples=100, n_features=2, centers=4, cluster_std=2.5, random_state=0
    )
    m = EuclideanManifold(dim=2)
    a = manifold_kmeans(m, X, k=4, seed=0, n_init=1)
    b = manifold_kmeans(m, X, k=4, seed=99, n_init=1)
    assert a["labels"].shape == b["labels"].shape


def test_kmeans_handles_empty_cluster_via_reseed() -> None:
    # Place all points near 2 centers but ask for k=5. Empty clusters should
    # be reseeded without crashing.
    rng = np.random.default_rng(0)
    X = np.vstack(
        [
            rng.normal(loc=[0, 0], scale=0.1, size=(50, 2)),
            rng.normal(loc=[10, 10], scale=0.1, size=(50, 2)),
        ]
    )
    m = EuclideanManifold(dim=2)
    out = manifold_kmeans(m, X, k=5, seed=0, n_init=2, max_iter=50)
    assert set(out["labels"]).issubset(set(range(5)))


def test_kmeans_rejects_bad_args() -> None:
    X = np.zeros((10, 3))
    m = EuclideanManifold(dim=3)
    with pytest.raises(ValueError):
        manifold_kmeans(m, X, k=0)
    with pytest.raises(ValueError):
        manifold_kmeans(m, X.ravel(), k=2)


def test_kmeans_k_larger_than_n_raises() -> None:
    X, _ = make_blobs(n_samples=5, n_features=2, centers=2, random_state=0)
    m = EuclideanManifold(dim=2)
    with pytest.raises(ValueError):
        manifold_kmeans(m, X, k=10)
