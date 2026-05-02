"""Registry and factory for the geometry abstraction.

Concrete geometries register themselves here. The pipeline only ever calls
`make_manifold(name, dim, **kwargs)` and gets back a `Manifold`.

Failed imports are NOT silent. If a geometry needs a missing optional
dependency, importing that module will raise, and the caller will see exactly
which dependency is missing.
"""

from __future__ import annotations

from typing import Any, Callable

from .base import Manifold
from .euclidean import EuclideanManifold
from .hyperboloid import HyperboloidManifold
from .mixed import make_mixed
from .poincare import PoincareManifold
from .product import fixed_product
from .sphere import SphericalManifold

_REGISTRY: dict[str, Callable[..., Manifold]] = {
    "euclidean": EuclideanManifold,
    "poincare": PoincareManifold,
    "sphere": SphericalManifold,
    "hyperboloid": HyperboloidManifold,
    "product": fixed_product,
    "mixed": make_mixed,
}


def register(name: str, factory: Callable[..., Manifold]) -> None:
    if name in _REGISTRY:
        raise ValueError(f"geometry '{name}' already registered")
    _REGISTRY[name] = factory


def make_manifold(name: str, dim: int, **kwargs: Any) -> Manifold:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown geometry '{name}'. registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](dim=dim, **kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["Manifold", "make_manifold", "register", "available"]
