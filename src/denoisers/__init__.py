"""Denoisers: text -> cleaner text. Registry pattern matching geometries.

Two denoisers, identity (no-op) and rule_based (the real cleanup pass).
Inner loop calls `denoise(texts, name)`.
"""

from __future__ import annotations

from typing import Callable

from . import identity, rule_based

_REGISTRY: dict[str, Callable[[list[str]], list[str]]] = {
    "identity": identity.denoise,
    "rule_based": rule_based.denoise,
}


def denoise(texts: list[str], name: str = "identity") -> list[str]:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown denoiser {name!r}. options: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](texts)


def available() -> list[str]:
    return sorted(_REGISTRY)
