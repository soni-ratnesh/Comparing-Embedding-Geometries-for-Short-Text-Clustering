"""Hyperboloid (Lorentz) model of hyperbolic space, curvature -1.

Points live on the upper sheet of {x in R^{d+1} : <x, x>_L = -1, x_0 > 0}
where <a, b>_L = -a_0 b_0 + sum(a_i b_i) is the Minkowski/Lorentz inner
product.

The intrinsic dimension is `dim`. The ambient (storage) dimension is
`dim + 1` because the time coordinate is carried explicitly. We override
`ambient_dim()` to reflect this.

Convention for project(): input is a (n, dim) tangent vector at the origin
(0, 0, ..., 0) on the hyperboloid would be... actually we use the
"tangent at the apex" convention. The apex is `o = (1, 0, 0, ..., 0)`.
project(v) treats v as a `dim`-dimensional vector representing the spatial
component of a tangent vector at o, then exp-maps it onto the hyperboloid.

  v in R^d (input)
  V = (0, v) in R^{d+1}  (zero-padded time component)
  exp_o(V) = cosh(||v||) * o + sinh(||v||) * V / ||v||

Distance: d(x, y) = arcosh(-<x, y>_L), with -<x, y>_L always >= 1 on the
upper sheet (clipped for numerical safety).

Frechet mean: Riemannian mean via gradient descent in the tangent space
(log-mean-exp), same idea as Poincare.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Manifold

EPS = 1e-9


def _lorentz_inner(x, y):
    """Minkowski inner product, last-axis batched."""
    return -x[..., 0] * y[..., 0] + np.sum(x[..., 1:] * y[..., 1:], axis=-1)


def _project_to_hyperboloid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Adjust the time component so that <x, x>_L = -1 strictly. Numerical
    safety: if the spatial part has norm >= 1e8 we still produce a valid
    point but lose precision; that doesn't happen in our pipeline."""
    spatial = x[..., 1:]
    space_norm_sq = np.sum(spatial * spatial, axis=-1)
    time = np.sqrt(1.0 + space_norm_sq)
    out = np.empty_like(x)
    out[..., 0] = time
    out[..., 1:] = spatial
    return out


def _exp_at_apex(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """exp at o = (1, 0, ..., 0). Input v has shape (..., dim) - the spatial
    tangent component. Output has shape (..., dim + 1)."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe_norm = np.where(norm > EPS, norm, 1.0)
    spatial = np.sinh(norm) * v / safe_norm  # (..., dim)
    time = np.cosh(norm)                     # (..., 1)
    out = np.concatenate([time, spatial], axis=-1)
    # When norm == 0, exp returns the apex
    apex_shape = list(v.shape[:-1]) + [v.shape[-1] + 1]
    apex = np.zeros(apex_shape)
    apex[..., 0] = 1.0
    near_zero = (norm.squeeze(-1) <= EPS)
    out[near_zero] = apex[near_zero]
    return out


def _log_at(base: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log_base(x) for two ambient-dim points on the hyperboloid.

    log_base(x) = theta * (x + cosh(theta) * base) / sinh(theta)
       where theta = arcosh(-<base, x>_L)

    Returns ambient-dim tangent at base.
    """
    inner = -_lorentz_inner(base, x)
    inner = np.maximum(inner, 1.0 + EPS)
    theta = np.arccosh(inner)[..., None]   # (..., 1)
    sinh_theta = np.sinh(theta)
    safe_sinh = np.where(sinh_theta > EPS, sinh_theta, 1.0)
    cosh_theta = np.cosh(theta)
    tangent = theta * (x - cosh_theta * base) / safe_sinh
    # Where theta == 0, log returns 0
    near_zero = (theta.squeeze(-1) <= EPS)
    tangent = np.where(near_zero[..., None], np.zeros_like(tangent), tangent)
    return tangent


def _exp_at(base: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """exp_base(v). v is ambient-dim tangent at base (orthogonal to base
    under Lorentz inner product); we tolerate small numerical drift."""
    norm_sq = _lorentz_inner(v, v)        # tangent has positive Lorentz norm
    norm_sq = np.maximum(norm_sq, 0.0)
    norm = np.sqrt(norm_sq)[..., None]    # (..., 1)
    safe_norm = np.where(norm > EPS, norm, 1.0)
    out = np.cosh(norm) * base + np.sinh(norm) * v / safe_norm
    near_zero = (norm.squeeze(-1) <= EPS)
    out = np.where(near_zero[..., None], base, out)
    return _project_to_hyperboloid(out)


class HyperboloidManifold(Manifold):
    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return "hyperboloid"

    def ambient_dim(self) -> int:
        return self._dim + 1

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        # x is shape (n, dim) - spatial tangent at apex
        if x.shape[-1] != self._dim:
            raise ValueError(
                f"expected last dim {self._dim}, got {x.shape[-1]}"
            )
        x = np.asarray(x, dtype=np.float64)
        return _exp_at_apex(x)

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape == y.shape:
            inner = -_lorentz_inner(x, y)
            inner = np.maximum(inner, 1.0)
            return np.arccosh(inner)
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError(
                f"incompatible shapes {x.shape} and {y.shape}"
            )
        # pairwise: -<x_i, y_j>_L = x_i_0 y_j_0 - sum(x_i_k y_j_k for k>=1)
        time_outer = np.outer(x[:, 0], y[:, 0])  # (n, m)
        spatial_inner = x[:, 1:] @ y[:, 1:].T    # (n, m)
        inner = time_outer - spatial_inner
        inner = np.maximum(inner, 1.0)
        return np.arccosh(inner)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
        max_iter: int = 50,
        tol: float = 1e-7,
    ) -> NDArray[np.float64]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"points must be 2D, got {points.shape}")
        # Verify ambient dim
        if points.shape[1] != self._dim + 1:
            raise ValueError(
                f"hyperboloid points need ambient dim {self._dim + 1}, "
                f"got {points.shape[1]}"
            )
        n = points.shape[0]
        if weights is None:
            weights = np.ones(n, dtype=np.float64)
        else:
            weights = np.asarray(weights, dtype=np.float64)
            if weights.shape != (n,):
                raise ValueError(f"weights shape {weights.shape} != ({n},)")
        total = weights.sum()
        if total <= 0:
            raise ValueError("weights must sum to positive")
        # Init: weighted Euclidean mean of ambient coords, projected
        m = (weights[:, None] * points).sum(axis=0) / total
        # Make sure spatial part is reasonable, then re-project
        x = _project_to_hyperboloid(m[None, :])[0]
        for _ in range(max_iter):
            tangents = _log_at(x[None, :], points)
            mean_tan = (weights[:, None] * tangents).sum(axis=0) / total
            # tangent norm under Lorentz inner product
            mt_norm_sq = max(_lorentz_inner(mean_tan, mean_tan), 0.0)
            step = np.sqrt(mt_norm_sq)
            x_new = _exp_at(x[None, :], mean_tan[None, :])[0]
            if step < tol:
                return x_new
            x = x_new
        return x


def is_on_manifold(x: NDArray[np.float64], atol: float = 1e-5) -> bool:
    """Test helper: are points on the hyperboloid (<x, x>_L ~= -1, x_0 > 0)?"""
    inner = _lorentz_inner(x, x)
    return bool(np.all(np.abs(inner + 1.0) < atol) and np.all(x[..., 0] > 0))
