"""Abstract base for all manifold geometries.

Every concrete geometry implements:
  - dim:                          intrinsic dimension
  - name:                         identifier used in JSONL output
  - project(x):                   tangent-at-origin -> manifold
  - distance(x, y):                geodesic distance, batched
  - frechet_mean(points, weights): weighted Frechet mean

Conventions:
  - Inputs are float64 ndarrays unless noted.
  - `distance` accepts either two (n, d) arrays of matching shape, returning
    (n,), or one (n, d) and one (m, d), returning (n, m). The "matching shape"
    case is the hot path inside k-means assignment; the pairwise case is for
    distortion measurement.
  - `frechet_mean` accepts (n, d) points with optional (n,) weights and returns
    a single (d,) point.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class Manifold(ABC):
    """Abstract Riemannian manifold with the operations the pipeline needs."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Intrinsic dimension of the manifold."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'euclidean', 'poincare'."""

    @abstractmethod
    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map tangent vectors at the origin onto the manifold.

        Input shape: (n, ambient_dim). Output shape: (n, ambient_dim).
        For Euclidean this is identity; for Poincare it's the exponential map
        from the origin (which equals scaled tanh in the ball model).
        """

    @abstractmethod
    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Batched geodesic distance.

        Dispatch is by shape:
          - x has shape (n, d) and y has shape (n, d): elementwise, returns (n,).
            This is the hot path inside k-means assignment.
          - x has shape (n, d) and y has shape (m, d) with n != m: pairwise,
            returns (n, m).

        NOTE: the same-shape case is ALWAYS elementwise. To get an (n, n)
        pairwise distance matrix on identical sets, callers must arrange the
        shapes to differ (e.g. compute pairs by indexing) or use the metric
        module's distortion helpers which sample index pairs directly.
        """

    @abstractmethod
    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Weighted Frechet mean of `points` (n, d). Returns shape (d,)."""

    def ambient_dim(self) -> int:
        """Dimension of the ambient space points are stored in.

        For Euclidean / Poincare / Sphere, this equals `dim`. For Hyperboloid
        it's `dim + 1`. Product geometries override this with the sum across
        components.
        """
        return self.dim

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dim={self.dim})"
