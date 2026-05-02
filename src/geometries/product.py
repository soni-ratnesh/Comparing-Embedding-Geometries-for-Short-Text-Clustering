"""Product manifold M = M_1 x M_2 x ... x M_k.

A point on M is the concatenation of points on each M_i in their AMBIENT
representations. Tangent vectors at the origin are concatenated in the
INTRINSIC dim (each piece is a (d_i,) tangent at the origin of M_i).

  project((v_1, ..., v_k)) = (M_1.project(v_1), ..., M_k.project(v_k))
  distance(x, y) = sqrt(sum_i d_i(x_i, y_i)^2)
  frechet_mean = per-component Frechet mean

The "fixed" Product H x S x E in this experiment uses three equal slices.
We expose Product as a generic manifold class; the registry exposes a
`fixed_product` factory that builds the H x S x E variant with curvature -1
and +1.

Slicing convention:
  - Each component i has intrinsic_dim d_i and ambient_dim a_i.
  - Tangent input has total shape (n, sum_i d_i). Sliced as
    [v_i for i] where v_i = input[:, sum_{j<i} d_j : sum_{j<=i} d_j].
  - Manifold output has total shape (n, sum_i a_i). Sliced analogously.
  - Distance acts on ambient slices.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Manifold


class ProductManifold(Manifold):
    def __init__(self, components: list[Manifold]) -> None:
        if not components:
            raise ValueError("product manifold needs at least one component")
        self._components = list(components)
        self._intrinsic_dims = [c.dim for c in components]
        self._ambient_dims = [c.ambient_dim() for c in components]

    @property
    def dim(self) -> int:
        return sum(self._intrinsic_dims)

    @property
    def name(self) -> str:
        return "product[" + "+".join(c.name for c in self._components) + "]"

    def ambient_dim(self) -> int:
        return sum(self._ambient_dims)

    def _intrinsic_slices(self):
        offsets = np.cumsum([0] + self._intrinsic_dims)
        return [(int(offsets[i]), int(offsets[i + 1]))
                for i in range(len(self._components))]

    def _ambient_slices(self):
        offsets = np.cumsum([0] + self._ambient_dims)
        return [(int(offsets[i]), int(offsets[i + 1]))
                for i in range(len(self._components))]

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"expected last dim {self.dim} (sum of intrinsic), got {x.shape[-1]}"
            )
        x = np.asarray(x, dtype=np.float64)
        parts = []
        for (s, e), comp in zip(self._intrinsic_slices(), self._components):
            parts.append(comp.project(x[..., s:e]))
        return np.concatenate(parts, axis=-1)

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        same_shape = (x.shape == y.shape)
        if not same_shape and (
            x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
        ):
            raise ValueError(
                f"incompatible shapes {x.shape} and {y.shape}"
            )
        if x.shape[-1] != self.ambient_dim():
            raise ValueError(
                f"product expects ambient dim {self.ambient_dim()}, "
                f"got {x.shape[-1]}"
            )
        d_sq = None
        for (s, e), comp in zip(self._ambient_slices(), self._components):
            d_i = comp.distance(x[..., s:e], y[..., s:e])
            if d_sq is None:
                d_sq = d_i ** 2
            else:
                d_sq = d_sq + d_i ** 2
        return np.sqrt(d_sq)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"points must be 2D, got {points.shape}")
        if points.shape[1] != self.ambient_dim():
            raise ValueError(
                f"points ambient dim {points.shape[1]} != "
                f"expected {self.ambient_dim()}"
            )
        means = []
        for (s, e), comp in zip(self._ambient_slices(), self._components):
            means.append(comp.frechet_mean(points[:, s:e], weights))
        return np.concatenate(means, axis=-1)


def fixed_product(dim: int) -> ProductManifold:
    """The fixed H x S x E product with equal-sized slices.

    `dim` is the total INTRINSIC dimension; it must be divisible by 3.
    Each component gets `dim // 3` intrinsic dimensions.
    """
    from .euclidean import EuclideanManifold
    from .hyperboloid import HyperboloidManifold
    from .sphere import SphericalManifold

    if dim % 3 != 0:
        raise ValueError(f"fixed_product needs dim divisible by 3, got {dim}")
    if dim < 6:
        # Sphere needs at least ambient 2, hyperboloid intrinsic 1, etc.
        # 6 / 3 = 2 each is the practical minimum.
        raise ValueError(f"fixed_product needs dim >= 6, got {dim}")
    per = dim // 3
    return ProductManifold([
        HyperboloidManifold(dim=per),
        SphericalManifold(dim=per),
        EuclideanManifold(dim=per),
    ])
