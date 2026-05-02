"""Poincare ball model of hyperbolic space, curvature -1.

Points live in the open unit ball {x in R^d : ||x|| < 1}. The metric blows
up near the boundary, which is what makes the model good at embedding tree
structure: many "leaves" can sit near the boundary far from each other in
geodesic distance while staying close in Euclidean ambient distance.

Numerical notes:
  - All operations clamp the squared norm strictly below 1 by `BOUNDARY_EPS`
    to avoid the metric singularity. The clamp is applied once on output of
    `project` and again defensively inside `distance` and `frechet_mean`.
  - `arcosh(1 + 2 z)` is computed as `arcosh1p(2z)` via the identity
    arcosh(1 + u) = log(1 + u + sqrt(u (u + 2))) which is stable for small u.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Manifold

# Distance from boundary kept >= this in squared norm
BOUNDARY_EPS = 1e-5


def _clamp(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project points strictly inside the open unit ball."""
    n2 = np.sum(x * x, axis=-1, keepdims=True)
    max_n2 = 1.0 - BOUNDARY_EPS
    scale = np.where(n2 >= max_n2, np.sqrt(max_n2 / np.maximum(n2, 1e-30)), 1.0)
    return x * scale


def _arcosh1p(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable arcosh(1 + u) for u >= 0."""
    u = np.maximum(u, 0.0)
    return np.log1p(u + np.sqrt(u * (u + 2.0)))


def _exp_at_origin(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exponential map at the origin in the Poincare ball.

    exp_0(v) = tanh(||v||) * v / ||v||
    """
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0, norm, 1.0)
    return np.tanh(norm) * v / safe_norm


def _log_at_origin(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logarithmic map at the origin: log_0(x) = arctanh(||x||) * x / ||x||."""
    x = _clamp(x)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0, norm, 1.0)
    return np.arctanh(np.minimum(norm, 1.0 - BOUNDARY_EPS)) * x / safe_norm


def _mobius_add(x, y):
    """Mobius addition x +_M y for Poincare ball, curvature -1.

    Used to translate the origin to x. Result: (1 + 2<x,y> + ||y||^2) x +
    (1 - ||x||^2) y, all divided by 1 + 2<x,y> + ||x||^2 ||y||^2.
    """
    x_dot_y = np.sum(x * y, axis=-1, keepdims=True)
    x_n2 = np.sum(x * x, axis=-1, keepdims=True)
    y_n2 = np.sum(y * y, axis=-1, keepdims=True)
    num = (1.0 + 2.0 * x_dot_y + y_n2) * x + (1.0 - x_n2) * y
    den = 1.0 + 2.0 * x_dot_y + x_n2 * y_n2
    return num / np.maximum(den, 1e-15)


def _log_at(base: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log_base(x) = log_0(-base +_M x), with proper conformal scaling.

    This returns a tangent vector at `base` in the AMBIENT representation.
    The standard Poincare formula:
      log_x(y) = (1 - ||x||^2) * arctanh(||v||) * v / ||v||
      where v = -x +_M y
    """
    minus_base = -base
    v = _mobius_add(minus_base, x)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    base_n2 = np.sum(base * base, axis=-1, keepdims=True)
    safe_norm = np.where(v_norm > 0, v_norm, 1.0)
    coef = (1.0 - base_n2) * np.arctanh(np.minimum(v_norm, 1.0 - BOUNDARY_EPS))
    return coef * v / safe_norm


def _exp_at(base: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """exp_base(v) using the analogous formula.

    exp_x(v) = x +_M (tanh( ||v|| / (1 - ||x||^2) ) * v / ||v||)
    """
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    base_n2 = np.sum(base * base, axis=-1, keepdims=True)
    safe_norm = np.where(v_norm > 0, v_norm, 1.0)
    second = np.tanh(v_norm / np.maximum(1.0 - base_n2, 1e-15)) * v / safe_norm
    return _mobius_add(base, second)


class PoincareManifold(Manifold):
    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return "poincare"

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if x.shape[-1] != self._dim:
            raise ValueError(
                f"expected last dim {self._dim}, got {x.shape[-1]}"
            )
        x = np.asarray(x, dtype=np.float64)
        return _clamp(_exp_at_origin(x))

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = _clamp(np.asarray(x, dtype=np.float64))
        y = _clamp(np.asarray(y, dtype=np.float64))
        if x.shape == y.shape:
            diff_sq = np.sum((x - y) ** 2, axis=-1)
            x_n2 = np.sum(x * x, axis=-1)
            y_n2 = np.sum(y * y, axis=-1)
            den = (1.0 - x_n2) * (1.0 - y_n2)
            arg = 2.0 * diff_sq / np.maximum(den, 1e-15)
            return _arcosh1p(arg)
        # pairwise (n, d) vs (m, d)
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError(
                f"incompatible shapes {x.shape} and {y.shape} for distance"
            )
        # ||x_i - y_j||^2 broadcast
        diff_sq = (
            np.sum(x * x, axis=1, keepdims=True)
            + np.sum(y * y, axis=1, keepdims=True).T
            - 2.0 * x @ y.T
        )
        diff_sq = np.maximum(diff_sq, 0.0)
        x_n2 = np.sum(x * x, axis=1, keepdims=True)        # (n, 1)
        y_n2 = np.sum(y * y, axis=1, keepdims=True).T      # (1, m)
        den = (1.0 - x_n2) * (1.0 - y_n2)                  # (n, m)
        arg = 2.0 * diff_sq / np.maximum(den, 1e-15)
        return _arcosh1p(arg)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
        max_iter: int = 50,
        tol: float = 1e-7,
    ) -> NDArray[np.float64]:
        """Riemannian gradient descent / Karcher iteration.

        Repeat: log_x(p_i) for all p_i, take weighted mean tangent vector,
        exp it back. Converges in a handful of iterations for clustered data.
        """
        points = _clamp(np.asarray(points, dtype=np.float64))
        if points.ndim != 2:
            raise ValueError(f"points must be (n, d), got {points.shape}")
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
        # Initialize at the Euclidean weighted mean, projected back to the ball
        x = _clamp(((weights[:, None] * points).sum(axis=0) / total)[None, :])[0]
        for _ in range(max_iter):
            # log map of each point relative to current estimate
            tangents = _log_at(x[None, :], points)        # (n, d) tangent at x
            mean_tan = (weights[:, None] * tangents).sum(axis=0) / total
            step = np.linalg.norm(mean_tan)
            x_new = _exp_at(x[None, :], mean_tan[None, :])[0]
            x_new = _clamp(x_new[None, :])[0]
            if step < tol:
                return x_new
            x = x_new
        return x


def is_on_manifold(x: NDArray[np.float64]) -> bool:
    """Test helper: is x strictly inside the open unit ball?"""
    return bool(np.all(np.sum(x * x, axis=-1) < 1.0))
