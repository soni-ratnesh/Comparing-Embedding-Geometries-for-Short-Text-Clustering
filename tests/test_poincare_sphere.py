"""Tests for Poincare ball and Sphere geometries.

Headline checks per spec:
  - project() output lies on the manifold (membership predicate)
  - distance is symmetric, non-negative, zero on identical points
  - distance triangle inequality holds on random triples (probabilistic)
  - frechet mean of identical points returns that point
  - frechet mean is invariant under uniform vs unit weights
"""

from __future__ import annotations

import numpy as np
import pytest

from src.geometries import make_manifold
from src.geometries.poincare import (
    PoincareManifold,
    is_on_manifold as poincare_on_manifold,
)
from src.geometries.sphere import (
    SphericalManifold,
    is_on_manifold as sphere_on_manifold,
)


def _check_metric_axioms(manifold, points: np.ndarray, atol: float = 1e-7):
    """Check d(x,x)=0, d(x,y)=d(y,x), d(x,y)>=0 on the given points."""
    n = points.shape[0]
    # self distance ~ 0 (elementwise dispatch since shapes match)
    self_d = manifold.distance(points, points)
    assert self_d.shape == (n,)
    assert np.all(self_d < 1e-6), f"self distance not zero: max={self_d.max()}"
    # symmetry on a few random pairs (use single-row slices to force elementwise)
    for i in range(min(n, 5)):
        for j in range(min(n, 5)):
            d_ij = manifold.distance(points[i:i + 1], points[j:j + 1])[0]
            d_ji = manifold.distance(points[j:j + 1], points[i:i + 1])[0]
            assert abs(d_ij - d_ji) < atol, (
                f"asymmetric: d({i},{j})={d_ij} d({j},{i})={d_ji}"
            )
    # non-negative on a pairwise (different sizes -> (n, m) shape)
    pairwise = manifold.distance(points, points[:n // 2])
    assert pairwise.shape == (n, n // 2)
    assert (pairwise >= -1e-9).all()


def _check_triangle_inequality(manifold, points: np.ndarray, n_triples: int = 100,
                                slack: float = 1e-6):
    """d(a,c) <= d(a,b) + d(b,c) on random triples."""
    n = points.shape[0]
    rng = np.random.default_rng(0)
    for _ in range(n_triples):
        i, j, k = rng.choice(n, 3, replace=False)
        a, b, c = points[i:i + 1], points[j:j + 1], points[k:k + 1]
        d_ac = manifold.distance(a, c)[0]
        d_ab = manifold.distance(a, b)[0]
        d_bc = manifold.distance(b, c)[0]
        assert d_ac <= d_ab + d_bc + slack, (
            f"triangle violated: d({i},{k})={d_ac} > "
            f"d({i},{j})+d({j},{k})={d_ab + d_bc}"
        )


# ============== Poincare ==============


class TestPoincare:
    def setup_method(self) -> None:
        self.m = PoincareManifold(dim=8)
        self.rng = np.random.default_rng(0)

    def test_factory(self) -> None:
        m = make_manifold("poincare", dim=4)
        assert m.name == "poincare"
        assert m.dim == 4

    def test_dim_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            PoincareManifold(dim=0)

    def test_project_outputs_inside_unit_ball(self) -> None:
        v = self.rng.standard_normal((50, 8)) * 5.0  # large tangent vectors
        x = self.m.project(v)
        norms = np.linalg.norm(x, axis=1)
        assert (norms < 1.0).all(), f"max norm {norms.max()} >= 1"
        assert poincare_on_manifold(x)

    def test_project_handles_zero_tangent(self) -> None:
        z = np.zeros((3, 8))
        x = self.m.project(z)
        np.testing.assert_allclose(x, np.zeros((3, 8)), atol=1e-10)

    def test_project_preserves_direction_at_origin(self) -> None:
        # exp_0(v) is along v's direction
        v = np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        x = self.m.project(v)
        # tanh(0.5) ~= 0.4621 along x-axis
        np.testing.assert_allclose(x[0, 0], np.tanh(0.5), atol=1e-9)
        np.testing.assert_allclose(x[0, 1:], 0.0, atol=1e-12)

    def test_project_rejects_wrong_dim(self) -> None:
        with pytest.raises(ValueError):
            self.m.project(self.rng.standard_normal((5, 7)))

    def test_distance_self_is_zero(self) -> None:
        v = self.rng.standard_normal((20, 8)) * 0.5
        x = self.m.project(v)
        d = self.m.distance(x, x)
        assert np.all(d < 1e-6)

    def test_distance_grows_near_boundary(self) -> None:
        # Two points at the same Euclidean distance but different distances
        # from origin: the one near the boundary should have larger geodesic distance
        x_near_origin = np.array([[0.0, 0.0]])
        y_near_origin = np.array([[0.1, 0.0]])
        x_near_bdy = np.array([[0.85, 0.0]])
        y_near_bdy = np.array([[0.95, 0.0]])
        m2 = PoincareManifold(dim=2)
        d_origin = m2.distance(x_near_origin, y_near_origin)[0]
        d_bdy = m2.distance(x_near_bdy, y_near_bdy)[0]
        assert d_bdy > d_origin * 5, (
            f"boundary effect missing: d_origin={d_origin} d_bdy={d_bdy}"
        )

    def test_distance_metric_axioms_on_random_points(self) -> None:
        v = self.rng.standard_normal((30, 8))
        x = self.m.project(v)
        _check_metric_axioms(self.m, x)
        _check_triangle_inequality(self.m, x, n_triples=100, slack=1e-5)

    def test_distance_pairwise_matches_elementwise(self) -> None:
        # Pairwise (different shapes) should agree with elementwise indexing
        v_x = self.rng.standard_normal((10, 8))
        v_y = self.rng.standard_normal((7, 8))
        x = self.m.project(v_x)
        y = self.m.project(v_y)
        pairwise = self.m.distance(x, y)  # (10, 7)
        assert pairwise.shape == (10, 7)
        for i in range(10):
            for j in range(7):
                d_elem = self.m.distance(x[i:i + 1], y[j:j + 1])[0]
                assert abs(pairwise[i, j] - d_elem) < 1e-7

    def test_distance_pairwise_shape(self) -> None:
        x = self.m.project(self.rng.standard_normal((5, 8)))
        y = self.m.project(self.rng.standard_normal((7, 8)))
        d = self.m.distance(x, y)
        assert d.shape == (5, 7)

    def test_frechet_mean_of_identical_points(self) -> None:
        p = self.m.project(np.array([[0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
        repeated = np.tile(p, (10, 1))
        mean = self.m.frechet_mean(repeated)
        np.testing.assert_allclose(mean, p[0], atol=1e-6)

    def test_frechet_mean_lies_on_manifold(self) -> None:
        v = self.rng.standard_normal((20, 8)) * 0.3
        x = self.m.project(v)
        mean = self.m.frechet_mean(x)
        assert poincare_on_manifold(mean[None, :])

    def test_frechet_mean_uniform_vs_unit_weights(self) -> None:
        v = self.rng.standard_normal((15, 8)) * 0.4
        x = self.m.project(v)
        a = self.m.frechet_mean(x)
        b = self.m.frechet_mean(x, np.ones(15))
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_frechet_mean_at_origin_for_symmetric_points(self) -> None:
        # Two antipodal points across the origin should have Frechet mean ~ 0
        m2 = PoincareManifold(dim=2)
        pts = np.array([[0.5, 0.0], [-0.5, 0.0]])
        mean = m2.frechet_mean(pts)
        np.testing.assert_allclose(mean, np.zeros(2), atol=1e-5)

    def test_frechet_mean_rejects_bad_weights(self) -> None:
        v = self.rng.standard_normal((10, 8)) * 0.3
        x = self.m.project(v)
        with pytest.raises(ValueError):
            self.m.frechet_mean(x, np.ones(7))


# ============== Sphere ==============


class TestSphere:
    def setup_method(self) -> None:
        self.m = SphericalManifold(dim=8)
        self.rng = np.random.default_rng(0)

    def test_factory(self) -> None:
        m = make_manifold("sphere", dim=4)
        assert m.name == "sphere"
        assert m.dim == 4

    def test_dim_must_be_at_least_2(self) -> None:
        with pytest.raises(ValueError):
            SphericalManifold(dim=1)

    def test_project_outputs_unit_norm(self) -> None:
        v = self.rng.standard_normal((50, 8))
        x = self.m.project(v)
        norms = np.linalg.norm(x, axis=1)
        np.testing.assert_allclose(norms, np.ones(50), atol=1e-10)
        assert sphere_on_manifold(x)

    def test_project_zero_tangent_returns_e0(self) -> None:
        z = np.zeros((3, 8))
        x = self.m.project(z)
        e0 = np.zeros(8); e0[0] = 1
        for row in x:
            np.testing.assert_allclose(row, e0, atol=1e-10)

    def test_project_rejects_wrong_dim(self) -> None:
        with pytest.raises(ValueError):
            self.m.project(self.rng.standard_normal((5, 7)))

    def test_distance_self_is_zero(self) -> None:
        x = self.m.project(self.rng.standard_normal((10, 8)))
        d = self.m.distance(x, x)
        assert np.all(d < 1e-6)

    def test_distance_antipodal_is_pi(self) -> None:
        d = 4
        m4 = SphericalManifold(dim=d)
        e0 = np.zeros((1, d)); e0[0, 0] = 1
        anti = np.zeros((1, d)); anti[0, 0] = -1
        dist = m4.distance(e0, anti)
        np.testing.assert_allclose(dist, np.pi, atol=1e-9)

    def test_distance_orthogonal_is_pi_over_2(self) -> None:
        d = 4
        m4 = SphericalManifold(dim=d)
        a = np.zeros((1, d)); a[0, 0] = 1
        b = np.zeros((1, d)); b[0, 1] = 1
        dist = m4.distance(a, b)
        np.testing.assert_allclose(dist, np.pi / 2, atol=1e-9)

    def test_distance_metric_axioms(self) -> None:
        x = self.m.project(self.rng.standard_normal((25, 8)))
        _check_metric_axioms(self.m, x)
        _check_triangle_inequality(self.m, x, n_triples=100)

    def test_distance_pairwise_matches_elementwise(self) -> None:
        x = self.m.project(self.rng.standard_normal((8, 8)))
        y = self.m.project(self.rng.standard_normal((5, 8)))
        pairwise = self.m.distance(x, y)
        assert pairwise.shape == (8, 5)
        for i in range(8):
            for j in range(5):
                d_elem = self.m.distance(x[i:i + 1], y[j:j + 1])[0]
                assert abs(pairwise[i, j] - d_elem) < 1e-7

    def test_distance_pairwise_shape(self) -> None:
        x = self.m.project(self.rng.standard_normal((6, 8)))
        y = self.m.project(self.rng.standard_normal((4, 8)))
        d = self.m.distance(x, y)
        assert d.shape == (6, 4)

    def test_frechet_mean_of_identical_points(self) -> None:
        p = self.m.project(np.array([[1.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]]))
        repeated = np.tile(p, (10, 1))
        mean = self.m.frechet_mean(repeated)
        np.testing.assert_allclose(mean, p[0], atol=1e-6)

    def test_frechet_mean_on_manifold(self) -> None:
        x = self.m.project(self.rng.standard_normal((20, 8)))
        mean = self.m.frechet_mean(x)
        assert sphere_on_manifold(mean[None, :])

    def test_frechet_mean_of_two_close_points(self) -> None:
        d = 4
        m4 = SphericalManifold(dim=d)
        a = np.zeros((1, d)); a[0, 0] = 1
        b = np.array([[np.cos(0.1), np.sin(0.1), 0.0, 0.0]])
        pts = np.vstack([a, b])
        mean = m4.frechet_mean(pts)
        # Should be on the great circle between them, approximately at angle 0.05
        expected = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])
        np.testing.assert_allclose(mean, expected, atol=1e-4)


# ============== integration with k-means ==============


def test_kmeans_runs_on_poincare() -> None:
    """k-means should run end-to-end on Poincare without crashing and
    produce labels that are at least somewhat structured (better than random)."""
    from src.clustering.manifold_kmeans import manifold_kmeans
    from sklearn.metrics import normalized_mutual_info_score

    m = PoincareManifold(dim=8)
    rng = np.random.default_rng(0)
    # Three well-separated blobs in tangent space, then mapped to ball
    centers = np.array([[2.0, 0, 0, 0, 0, 0, 0, 0],
                        [-1.0, 1.7, 0, 0, 0, 0, 0, 0],
                        [-1.0, -1.7, 0, 0, 0, 0, 0, 0]])
    n_per = 50
    tangent = np.repeat(centers, n_per, axis=0) + 0.3 * rng.standard_normal((150, 8))
    points = m.project(tangent)
    y_true = np.repeat(np.arange(3), n_per)
    out = manifold_kmeans(m, points, k=3, seed=0, n_init=5)
    # Should recover the structure well
    nmi_val = normalized_mutual_info_score(y_true, out["labels"])
    assert nmi_val > 0.7, f"poincare k-means NMI too low: {nmi_val}"


def test_kmeans_runs_on_sphere() -> None:
    from src.clustering.manifold_kmeans import manifold_kmeans
    from sklearn.metrics import normalized_mutual_info_score

    m = SphericalManifold(dim=8)
    rng = np.random.default_rng(0)
    # Three clusters in tangent space at e_0, mapped to sphere
    centers = np.array([[0, 1.0, 0, 0, 0, 0, 0, 0],
                        [0, -1.0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 1.0, 0, 0, 0, 0, 0]])
    n_per = 50
    tangent = np.repeat(centers, n_per, axis=0) + 0.15 * rng.standard_normal((150, 8))
    points = m.project(tangent)
    y_true = np.repeat(np.arange(3), n_per)
    out = manifold_kmeans(m, points, k=3, seed=0, n_init=5)
    nmi_val = normalized_mutual_info_score(y_true, out["labels"])
    assert nmi_val > 0.7, f"sphere k-means NMI too low: {nmi_val}"
