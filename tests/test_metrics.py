"""Tests for metrics module.

Main checks:
  - NMI matches sklearn on known label arrays
  - Distortion is ~zero when manifold = Euclidean and reference points = manifold points
  - Hungarian-mapped macro-F1 returns 1.0 on a perfect-up-to-permutation clustering
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import normalized_mutual_info_score

from src.geometries.euclidean import EuclideanManifold
from src.metrics import (
    ari,
    compute_distortion,
    distortion_stats,
    macro_f1_with_hungarian,
    nmi,
)


# ---------- NMI ----------


def test_nmi_perfect() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    assert nmi(y, y) == pytest.approx(1.0, abs=1e-12)


def test_nmi_random_is_low() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, size=200)
    y_pred = rng.integers(0, 5, size=200)
    val = nmi(y_true, y_pred)
    assert 0.0 <= val < 0.2


def test_nmi_label_invariant_to_relabel() -> None:
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([2, 2, 0, 0, 1, 1])  # same partition, different labels
    assert nmi(a, b) == pytest.approx(1.0)


def test_nmi_matches_sklearn_arithmetic() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, size=100)
    b = rng.integers(0, 4, size=100)
    expected = normalized_mutual_info_score(a, b, average_method="arithmetic")
    assert nmi(a, b) == pytest.approx(expected)


# ---------- ARI ----------


def test_ari_perfect_and_random() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    assert ari(y, y) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, size=300)
    b = rng.integers(0, 5, size=300)
    assert abs(ari(a, b)) < 0.1


# ---------- Hungarian macro-F1 ----------


def test_macro_f1_perfect_up_to_permutation() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([5, 5, 9, 9, 3, 3])  # right partition, weird labels
    assert macro_f1_with_hungarian(y_true, y_pred) == pytest.approx(1.0)


def test_macro_f1_partial_credit() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 1])  # one mistake
    val = macro_f1_with_hungarian(y_true, y_pred)
    assert 0.5 < val < 1.0


def test_macro_f1_more_clusters_than_classes() -> None:
    # Over-clustering: 3 classes but 5 clusters
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 3, 4, 4, 4])
    val = macro_f1_with_hungarian(y_true, y_pred)
    assert 0.0 <= val <= 1.0  # mainly: doesn't crash


# ---------- distortion ----------


class TestDistortion:
    def test_identity_distortion_is_zero(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 8))
        m = EuclideanManifold(dim=8)
        # When manifold points equal reference points and manifold is Euclidean,
        # distortion should be ~0
        out = compute_distortion(X, X, m, n_pairs=200, seed=0)
        assert out["distortion_mean_abs_rel_err"] < 1e-10
        assert abs(out["distortion_log_ratio_mean"]) < 1e-10
        assert out["distortion_log_ratio_std"] < 1e-10

    def test_uniform_scale_shows_in_log_ratio_mean(self) -> None:
        # Manifold distances 2x reference -> log-ratio mean = log(2)
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        man = ref * 2.0
        s = distortion_stats(ref, man)
        assert s["distortion_log_ratio_mean"] == pytest.approx(np.log(2.0))
        assert s["distortion_log_ratio_std"] == pytest.approx(0.0, abs=1e-12)
        # mean abs rel err: |2r - r| / r = 1 for every pair
        assert s["distortion_mean_abs_rel_err"] == pytest.approx(1.0)

    def test_distortion_handles_few_valid_pairs(self) -> None:
        ref = np.array([0.0, 0.0, 0.0])
        man = np.array([0.0, 0.0, 0.0])
        s = distortion_stats(ref, man)
        # all pairs filtered out -> nans
        assert np.isnan(s["distortion_mean_abs_rel_err"])

    def test_compute_distortion_returns_three_keys(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.standard_normal((30, 4))
        Y = X + 0.1 * rng.standard_normal((30, 4))  # noisy version
        m = EuclideanManifold(dim=4)
        out = compute_distortion(X, Y, m, n_pairs=100, seed=0)
        assert set(out) == {
            "distortion_mean_abs_rel_err",
            "distortion_log_ratio_mean",
            "distortion_log_ratio_std",
        }
        # noisy embedding has nonzero distortion
        assert out["distortion_mean_abs_rel_err"] > 0

    def test_compute_distortion_pair_indices_valid(self) -> None:
        # Stress: small n where the flat-index inversion could go wrong
        rng = np.random.default_rng(0)
        for n in [3, 5, 10, 25]:
            X = rng.standard_normal((n, 3))
            m = EuclideanManifold(dim=3)
            out = compute_distortion(X, X, m, n_pairs=n * (n - 1), seed=0)
            assert out["distortion_mean_abs_rel_err"] < 1e-10
