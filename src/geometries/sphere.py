"""Spherical manifold S^{d-1} embedded in R^d, curvature +1, radius 1.

Convention: `dim` here is the AMBIENT dimension. Points in R^d with norm 1.
The intrinsic dimension is dim - 1, but the project / distance / Frechet-mean
operations are written in ambient coordinates so the rest of the pipeline
treats it like every other geometry.

The "exp at origin" interpretation: there's no "origin" on a sphere, but we
fix a base point e_0 = (1, 0, ..., 0). project(v) treats v as a tangent
vector at e_0 (we strip the e_0 component and exp-map the rest). This
matches what the pipeline does: a linear map produces tangent vectors,
project() puts them on the manifold.

  exp_{e_0}(v) = cos(||v||) e_0 + sin(||v||) v / ||v||

Geodesic distance is angular: arccos(<x, y>).

Frechet mean: project the Euclidean mean back to the sphere by L2
normalizing. This is the projected mean / "spherical centroid" used in most
clustering work; it's not the true Riemannian Frechet mean but it converges
to it under iteration. We refine with a few Riemannian-mean iterations.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Manifold

EPS = 1e-9


def _normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, EPS)


def _exp_from_e0(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """exp at e_0 = (1, 0, ..., 0). Input v is a (n, d) tangent vector with
    arbitrary first coordinate (it gets ignored / projected out).
    """
    d = v.shape[-1]
    e0 = np.zeros(d)
    e0[0] = 1.0
    # project v to be orthogonal to e_0: zero its first component
    v_t = v.copy()
    v_t[..., 0] = 0.0
    norm = np.linalg.norm(v_t, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0, norm, 1.0)
    return np.cos(norm) * e0 + np.sin(norm) * v_t / safe_norm


def _log_at(base: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log_base(x) = theta * (x - cos(theta) base) / sin(theta).

    base, x both unit vectors of shape (..., d). Returns tangent at base.
    """
    cos_theta = np.clip(np.sum(base * x, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    sin_theta = np.sin(theta)
    safe_sin = np.where(sin_theta > EPS, sin_theta, 1.0)
    tangent = theta * (x - cos_theta * base) / safe_sin
    # When theta -> 0, log -> 0 (point coincides with base)
    tangent = np.where(sin_theta > EPS, tangent, np.zeros_like(tangent))
    return tangent


def _exp_at(base: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """exp_base(v) for unit base and tangent v at base."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0, norm, 1.0)
    out = np.cos(norm) * base + np.sin(norm) * v / safe_norm
    out = np.where(norm > EPS, out, base)
    return _normalize(out)


class SphericalManifold(Manifold):
    def __init__(self, dim: int) -> None:
        if dim < 2:
            raise ValueError(f"sphere needs ambient dim >= 2, got {dim}")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return "sphere"

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if x.shape[-1] != self._dim:
            raise ValueError(
                f"expected last dim {self._dim}, got {x.shape[-1]}"
            )
        x = np.asarray(x, dtype=np.float64)
        return _exp_from_e0(x)

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape == y.shape:
            cos_t = np.clip(np.sum(x * y, axis=-1), -1.0, 1.0)
            return np.arccos(cos_t)
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError(
                f"incompatible shapes {x.shape} and {y.shape}"
            )
        cos_t = np.clip(x @ y.T, -1.0, 1.0)
        return np.arccos(cos_t)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
        max_iter: int = 30,
        tol: float = 1e-7,
    ) -> NDArray[np.float64]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"points must be 2D, got {points.shape}")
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
        # Init: weighted Euclidean mean, normalized
        m = (weights[:, None] * points).sum(axis=0) / total
        x = _normalize(m[None, :])[0]
        # Refine via Riemannian iteration. Skip degenerate cases where
        # all points are antipodal or at a single point.
        for _ in range(max_iter):
            tangents = _log_at(x[None, :], points)
            mean_tan = (weights[:, None] * tangents).sum(axis=0) / total
            step = np.linalg.norm(mean_tan)
            x_new = _exp_at(x, mean_tan)
            x_new = _normalize(x_new[None, :])[0] if x_new.ndim == 1 else x_new
            x = x_new if x_new.ndim == 1 else x_new[0]
            if step < tol:
                break
        return x


def is_on_manifold(x: NDArray[np.float64], atol: float = 1e-6) -> bool:
    """Test helper: are points unit norm?"""
    norms = np.linalg.norm(x, axis=-1)
    return bool(np.all(np.abs(norms - 1.0) < atol))
