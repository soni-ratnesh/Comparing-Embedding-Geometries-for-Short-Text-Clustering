"""Flat Euclidean R^d. The trivial baseline.

project:        identity
distance:       L2 norm of difference
frechet_mean:   weighted arithmetic mean (closed form)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Manifold


class EuclideanManifold(Manifold):
    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return "euclidean"

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if x.shape[-1] != self._dim:
            raise ValueError(
                f"expected last dim {self._dim}, got {x.shape[-1]}"
            )
        return np.ascontiguousarray(x, dtype=np.float64)

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape == y.shape:
            return np.linalg.norm(x - y, axis=-1)
        # pairwise (n, d) vs (m, d)
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError(
                f"incompatible shapes {x.shape} and {y.shape} for distance"
            )
        # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y, clipped against fp noise
        x_sq = np.sum(x * x, axis=1, keepdims=True)         # (n, 1)
        y_sq = np.sum(y * y, axis=1, keepdims=True).T       # (1, m)
        cross = x @ y.T                                     # (n, m)
        d2 = np.maximum(x_sq + y_sq - 2.0 * cross, 0.0)
        return np.sqrt(d2)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"points must be (n, d), got {points.shape}")
        if weights is None:
            return points.mean(axis=0)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (points.shape[0],):
            raise ValueError(
                f"weights shape {weights.shape} doesn't match points {points.shape}"
            )
        total = weights.sum()
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        return (weights[:, None] * points).sum(axis=0) / total
