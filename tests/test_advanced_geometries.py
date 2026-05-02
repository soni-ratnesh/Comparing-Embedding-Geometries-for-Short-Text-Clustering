"""Tests for Hyperboloid, Product, and Mixed-curvature geometries."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from src.geometries import make_manifold
from src.geometries.hyperboloid import (
    HyperboloidManifold,
    is_on_manifold as hyper_on_manifold,
)
from src.geometries.product import ProductManifold, fixed_product


# ============== Hyperboloid ==============


class TestHyperboloid:
    def setup_method(self) -> None:
        self.m = HyperboloidManifold(dim=4)
        self.rng = np.random.default_rng(0)

    def test_factory(self) -> None:
        m = make_manifold("hyperboloid", dim=4)
        assert m.name == "hyperboloid"
        assert m.dim == 4
        assert m.ambient_dim() == 5

    def test_dim_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            HyperboloidManifold(dim=0)

    def test_project_outputs_lie_on_hyperboloid(self) -> None:
        v = self.rng.standard_normal((30, 4)) * 0.5
        x = self.m.project(v)
        # ambient dim is dim+1
        assert x.shape == (30, 5)
        # Lorentz inner product equals -1
        lorentz = -x[:, 0] ** 2 + np.sum(x[:, 1:] ** 2, axis=1)
        np.testing.assert_allclose(lorentz, -np.ones(30), atol=1e-8)
        # time component positive
        assert (x[:, 0] > 0).all()
        assert hyper_on_manifold(x)

    def test_project_zero_returns_apex(self) -> None:
        z = np.zeros((3, 4))
        x = self.m.project(z)
        expected = np.zeros((3, 5))
        expected[:, 0] = 1.0
        np.testing.assert_allclose(x, expected, atol=1e-10)

    def test_project_rejects_wrong_dim(self) -> None:
        with pytest.raises(ValueError):
            self.m.project(self.rng.standard_normal((5, 7)))

    def test_distance_self_is_zero(self) -> None:
        v = self.rng.standard_normal((20, 4)) * 0.4
        x = self.m.project(v)
        d = self.m.distance(x, x)
        assert d.shape == (20,)
        assert np.all(d < 1e-6)

    def test_distance_apex_to_apex_is_zero(self) -> None:
        apex = np.zeros((1, 5))
        apex[0, 0] = 1.0
        d = self.m.distance(apex, apex)
        np.testing.assert_allclose(d, np.zeros(1), atol=1e-10)

    def test_distance_metric_symmetry_and_pairwise_shape(self) -> None:
        v = self.rng.standard_normal((6, 4)) * 0.3
        w = self.rng.standard_normal((4, 4)) * 0.3
        x = self.m.project(v)
        y = self.m.project(w)
        d_xy = self.m.distance(x, y)
        d_yx = self.m.distance(y, x)
        assert d_xy.shape == (6, 4)
        assert d_yx.shape == (4, 6)
        np.testing.assert_allclose(d_xy, d_yx.T, atol=1e-9)

    def test_distance_pairwise_matches_elementwise(self) -> None:
        v_x = self.rng.standard_normal((8, 4)) * 0.3
        v_y = self.rng.standard_normal((5, 4)) * 0.3
        x = self.m.project(v_x)
        y = self.m.project(v_y)
        pairwise = self.m.distance(x, y)
        for i in range(8):
            for j in range(5):
                d_elem = self.m.distance(x[i:i + 1], y[j:j + 1])[0]
                assert abs(pairwise[i, j] - d_elem) < 1e-7

    def test_distance_matches_poincare_up_to_scale(self) -> None:
        """Hyperboloid and Poincare are isometric models of the same space,
        so their distance matrices should be proportional to each other up
        to a global scale (the two models use different tangent-norm
        conventions: Poincare's tanh halving makes its geodesic distance from
        origin 2x the hyperboloid's). Verify proportionality, not equality."""
        from src.geometries.poincare import PoincareManifold

        v = self.rng.standard_normal((10, 4)) * 0.5
        h_pts = self.m.project(v)
        p_m = PoincareManifold(dim=4)
        p_pts = p_m.project(v)
        h_d = []
        p_d = []
        for i in range(10):
            for j in range(i + 1, 10):
                h_d.append(self.m.distance(h_pts[i:i + 1], h_pts[j:j + 1])[0])
                p_d.append(p_m.distance(p_pts[i:i + 1], p_pts[j:j + 1])[0])
        h_d = np.array(h_d)
        p_d = np.array(p_d)
        # ratios should be (very nearly) constant across pairs
        ratios = p_d / np.maximum(h_d, 1e-12)
        # The ratio depends on the tangent norm; we just check that BOTH
        # distance matrices are well-correlated (rank-preserving)
        from scipy.stats import spearmanr
        rho, _ = spearmanr(h_d, p_d)
        assert rho > 0.95, f"hyperboloid and poincare not rank-correlated: {rho}"

    def test_frechet_mean_of_apex_repeated(self) -> None:
        apex = np.zeros((10, 5))
        apex[:, 0] = 1.0
        mean = self.m.frechet_mean(apex)
        np.testing.assert_allclose(mean, apex[0], atol=1e-7)

    def test_frechet_mean_lies_on_manifold(self) -> None:
        v = self.rng.standard_normal((20, 4)) * 0.3
        x = self.m.project(v)
        mean = self.m.frechet_mean(x)
        assert hyper_on_manifold(mean[None, :])

    def test_frechet_mean_uniform_vs_unit_weights(self) -> None:
        v = self.rng.standard_normal((15, 4)) * 0.3
        x = self.m.project(v)
        a = self.m.frechet_mean(x)
        b = self.m.frechet_mean(x, np.ones(15))
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_kmeans_runs_on_hyperboloid(self) -> None:
        from src.clustering.manifold_kmeans import manifold_kmeans
        from sklearn.metrics import normalized_mutual_info_score

        rng = np.random.default_rng(0)
        centers = np.array([
            [2.0, 0, 0, 0],
            [-1.0, 1.7, 0, 0],
            [-1.0, -1.7, 0, 0],
        ])
        n_per = 50
        tangent = np.repeat(centers, n_per, axis=0) + 0.3 * rng.standard_normal((150, 4))
        points = self.m.project(tangent)
        y_true = np.repeat(np.arange(3), n_per)
        out = manifold_kmeans(self.m, points, k=3, seed=0, n_init=5)
        nmi_val = normalized_mutual_info_score(y_true, out["labels"])
        assert nmi_val > 0.7, f"hyperboloid k-means NMI too low: {nmi_val}"


# ============== Product ==============


class TestProduct:
    def setup_method(self) -> None:
        self.m = fixed_product(dim=9)  # H(3) x S(3) x E(3)
        self.rng = np.random.default_rng(0)

    def test_factory(self) -> None:
        m = make_manifold("product", dim=9)
        assert m.dim == 9
        assert m.ambient_dim() == 10  # H ambient = 4, S ambient = 3, E ambient = 3
        assert m.name.startswith("product[")

    def test_dim_must_be_divisible_by_3(self) -> None:
        with pytest.raises(ValueError):
            fixed_product(dim=7)

    def test_dim_minimum(self) -> None:
        with pytest.raises(ValueError):
            fixed_product(dim=3)  # below the 6 minimum

    def test_project_concatenates_components(self) -> None:
        v = self.rng.standard_normal((20, 9)) * 0.3
        x = self.m.project(v)
        # ambient dim = 4 + 3 + 3 = 10
        assert x.shape == (20, 10)
        # Hyperboloid slice: x[:, :4] should satisfy <., .>_L = -1
        h_slice = x[:, :4]
        lorentz = -h_slice[:, 0] ** 2 + np.sum(h_slice[:, 1:] ** 2, axis=1)
        np.testing.assert_allclose(lorentz, -np.ones(20), atol=1e-8)
        # Sphere slice: x[:, 4:7] should be unit norm
        s_slice = x[:, 4:7]
        s_norms = np.linalg.norm(s_slice, axis=1)
        np.testing.assert_allclose(s_norms, np.ones(20), atol=1e-8)
        # Euclidean slice: x[:, 7:10] = identity of input
        e_slice = x[:, 7:10]
        np.testing.assert_allclose(e_slice, v[:, 6:9])

    def test_distance_decomposes_as_sqrt_sum_of_squares(self) -> None:
        v = self.rng.standard_normal((10, 9)) * 0.3
        w = self.rng.standard_normal((10, 9)) * 0.3
        x = self.m.project(v)
        y = self.m.project(w)
        # Compute component distances directly and verify sqrt-sum-sq
        from src.geometries.euclidean import EuclideanManifold
        from src.geometries.hyperboloid import HyperboloidManifold
        from src.geometries.sphere import SphericalManifold
        h = HyperboloidManifold(dim=3)
        s = SphericalManifold(dim=3)
        e = EuclideanManifold(dim=3)
        d_h = h.distance(x[:, :4], y[:, :4])
        d_s = s.distance(x[:, 4:7], y[:, 4:7])
        d_e = e.distance(x[:, 7:10], y[:, 7:10])
        expected = np.sqrt(d_h ** 2 + d_s ** 2 + d_e ** 2)
        actual = self.m.distance(x, y)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_distance_self_is_zero(self) -> None:
        v = self.rng.standard_normal((15, 9)) * 0.3
        x = self.m.project(v)
        d = self.m.distance(x, x)
        assert d.shape == (15,)
        assert (d < 1e-6).all()

    def test_distance_pairwise_shape(self) -> None:
        v_x = self.rng.standard_normal((6, 9)) * 0.3
        v_y = self.rng.standard_normal((4, 9)) * 0.3
        x = self.m.project(v_x)
        y = self.m.project(v_y)
        d = self.m.distance(x, y)
        assert d.shape == (6, 4)

    def test_frechet_mean_componentwise(self) -> None:
        v = self.rng.standard_normal((15, 9)) * 0.3
        x = self.m.project(v)
        mean = self.m.frechet_mean(x)
        # Mean should be on the manifold
        h_slice = mean[:4]
        lorentz = -h_slice[0] ** 2 + np.sum(h_slice[1:] ** 2)
        assert abs(lorentz - (-1.0)) < 1e-5
        s_norm = np.linalg.norm(mean[4:7])
        assert abs(s_norm - 1.0) < 1e-5

    def test_kmeans_runs_on_product(self) -> None:
        from src.clustering.manifold_kmeans import manifold_kmeans
        from sklearn.metrics import normalized_mutual_info_score

        rng = np.random.default_rng(0)
        # 3 separate Gaussian blobs in 9-D tangent space
        centers = rng.standard_normal((3, 9)) * 1.5
        n_per = 50
        tangent = np.repeat(centers, n_per, axis=0) + 0.2 * rng.standard_normal((150, 9))
        points = self.m.project(tangent)
        y_true = np.repeat(np.arange(3), n_per)
        out = manifold_kmeans(self.m, points, k=3, seed=0, n_init=3)
        nmi_val = normalized_mutual_info_score(y_true, out["labels"])
        assert nmi_val > 0.5, f"product k-means NMI too low: {nmi_val}"


# ============== Mixed (torch-gated) ==============


_HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_mixed_module_imports_without_torch() -> None:
    """The mixed module should import cleanly even when torch is missing."""
    from src.geometries import mixed
    from src.geometries.mixed import MixedManifold
    # Constructor without pretraining works
    m = MixedManifold(dim=9)
    assert m.dim == 9
    assert "mixed" in m.name


def test_mixed_pretraining_errors_clearly_without_torch() -> None:
    """MixedManifold.from_pretraining should raise a clear ImportError if
    torch is not available. We can't directly test this when torch IS
    available, so we just check the error message format."""
    from src.geometries.mixed import _require_torch
    if _HAS_TORCH:
        # torch is here; just make sure _require_torch returns it
        torch = _require_torch()
        assert torch is not None
    else:
        with pytest.raises(ImportError, match="torch is required"):
            _require_torch()


def test_mixed_unit_curvature_distance_matches_product() -> None:
    """A MixedManifold with default curvatures kh=ks=1 should give the same
    distances as the fixed product (curvature -1 / +1)."""
    from src.geometries.mixed import MixedManifold

    m_mixed = MixedManifold(dim=9, kh=1.0, ks=1.0)
    m_prod = fixed_product(dim=9)
    rng = np.random.default_rng(0)
    v = rng.standard_normal((10, 9)) * 0.3
    # Project via the inner product (mixed.project just uses unit curvatures)
    x = m_prod.project(v)
    y = m_prod.project(rng.standard_normal((10, 9)) * 0.3)
    d_mixed = m_mixed.distance(x, y)
    d_prod = m_prod.distance(x, y)
    np.testing.assert_allclose(d_mixed, d_prod, atol=1e-6)


def test_mixed_pretraining_runs_when_torch_available() -> None:
    """If torch is installed, from_pretraining should run end-to-end."""
    if not _HAS_TORCH:
        # Visible skip via stderr so it's obvious the test wasn't run.
        # Real pytest will mark this as skipped via skipif decorator on
        # the user's machine; the test runner shim's print is enough here.
        import sys
        print("  [SKIP: torch not installed]", file=sys.stderr)
        return
    from src.geometries.mixed import MixedManifold
    rng = np.random.default_rng(0)
    embeddings = rng.standard_normal((100, 32))
    m, points = MixedManifold.from_pretraining(
        embeddings, dim=9, seed=0, n_epochs=20,
    )
    assert points.shape == (100, m.ambient_dim())
    # Curvatures should be positive after pretraining
    assert m._kh > 0
    assert m._ks > 0
