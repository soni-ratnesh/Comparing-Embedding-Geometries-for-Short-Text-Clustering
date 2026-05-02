"""Tests for the geometry layer.

Currently covers Euclidean. As geometries are added, each gets its own test
class in this file checking:
  - project() output is on the manifold (membership predicate per geometry)
  - distance() symmetry, non-negativity, identity
  - distance() shape contracts (elementwise vs pairwise)
  - frechet_mean() reduces to known closed forms where applicable
"""

from __future__ import annotations

import numpy as np
import pytest

from src.geometries import available, make_manifold
from src.geometries.euclidean import EuclideanManifold


# ---------- factory / registry ----------


def test_registry_lists_euclidean() -> None:
    assert "euclidean" in available()


def test_factory_returns_concrete_class() -> None:
    m = make_manifold("euclidean", dim=8)
    assert isinstance(m, EuclideanManifold)
    assert m.dim == 8
    assert m.name == "euclidean"


def test_factory_unknown_geometry_raises() -> None:
    with pytest.raises(KeyError, match="unknown geometry"):
        make_manifold("hyperbolic_donut", dim=3)


def test_dim_must_be_positive() -> None:
    with pytest.raises(ValueError):
        EuclideanManifold(dim=0)
    with pytest.raises(ValueError):
        EuclideanManifold(dim=-1)


# ---------- Euclidean ----------


class TestEuclidean:
    def setup_method(self) -> None:
        self.m = EuclideanManifold(dim=4)
        self.rng = np.random.default_rng(0)

    def test_project_is_identity(self) -> None:
        x = self.rng.standard_normal((5, 4))
        out = self.m.project(x)
        np.testing.assert_array_equal(out, x)

    def test_project_rejects_wrong_dim(self) -> None:
        with pytest.raises(ValueError):
            self.m.project(self.rng.standard_normal((5, 7)))

    def test_distance_elementwise_shape(self) -> None:
        x = self.rng.standard_normal((10, 4))
        y = self.rng.standard_normal((10, 4))
        d = self.m.distance(x, y)
        assert d.shape == (10,)

    def test_distance_pairwise_shape(self) -> None:
        x = self.rng.standard_normal((6, 4))
        y = self.rng.standard_normal((9, 4))
        d = self.m.distance(x, y)
        assert d.shape == (6, 9)

    def test_distance_matches_l2_norm(self) -> None:
        x = self.rng.standard_normal((10, 4))
        y = self.rng.standard_normal((10, 4))
        d = self.m.distance(x, y)
        np.testing.assert_allclose(d, np.linalg.norm(x - y, axis=1))

    def test_distance_pairwise_matches_brute_force(self) -> None:
        x = self.rng.standard_normal((6, 4))
        y = self.rng.standard_normal((9, 4))
        got = self.m.distance(x, y)
        expected = np.zeros((6, 9))
        for i in range(6):
            for j in range(9):
                expected[i, j] = np.linalg.norm(x[i] - y[j])
        # vectorized form has more fp error than the loop, so atol > default
        np.testing.assert_allclose(got, expected, atol=1e-10)

    def test_distance_symmetric(self) -> None:
        x = self.rng.standard_normal((5, 4))
        y = self.rng.standard_normal((5, 4))
        np.testing.assert_allclose(
            self.m.distance(x, y), self.m.distance(y, x)
        )

    def test_distance_self_is_zero(self) -> None:
        x = self.rng.standard_normal((5, 4))
        d = self.m.distance(x, x)
        np.testing.assert_allclose(d, np.zeros(5), atol=1e-12)

    def test_distance_non_negative(self) -> None:
        x = self.rng.standard_normal((20, 4))
        y = self.rng.standard_normal((20, 4))
        assert (self.m.distance(x, y) >= 0).all()

    def test_distance_incompatible_shapes_raises(self) -> None:
        x = self.rng.standard_normal((5, 4))
        y = self.rng.standard_normal((5, 7))
        with pytest.raises(ValueError):
            self.m.distance(x, y)

    # frechet mean of euclidean = arithmetic mean
    def test_frechet_mean_equals_arithmetic_mean(self) -> None:
        points = self.rng.standard_normal((50, 4))
        got = self.m.frechet_mean(points)
        expected = points.mean(axis=0)
        np.testing.assert_allclose(got, expected)

    def test_frechet_mean_weighted_matches_weighted_average(self) -> None:
        points = self.rng.standard_normal((20, 4))
        weights = self.rng.uniform(0.1, 5.0, size=20)
        got = self.m.frechet_mean(points, weights)
        expected = (weights[:, None] * points).sum(axis=0) / weights.sum()
        np.testing.assert_allclose(got, expected)

    def test_frechet_mean_uniform_weights_equals_unweighted(self) -> None:
        points = self.rng.standard_normal((20, 4))
        unweighted = self.m.frechet_mean(points)
        weighted = self.m.frechet_mean(points, np.ones(20))
        np.testing.assert_allclose(unweighted, weighted)

    def test_frechet_mean_rejects_bad_weights(self) -> None:
        points = self.rng.standard_normal((10, 4))
        with pytest.raises(ValueError):
            self.m.frechet_mean(points, np.ones(7))
        with pytest.raises(ValueError):
            self.m.frechet_mean(points, np.zeros(10))

    def test_frechet_mean_rejects_1d_points(self) -> None:
        with pytest.raises(ValueError):
            self.m.frechet_mean(np.array([1.0, 2.0, 3.0, 4.0]))
