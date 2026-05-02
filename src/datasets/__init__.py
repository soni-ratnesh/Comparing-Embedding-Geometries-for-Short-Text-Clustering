"""Registry of datasets.

Each dataset module exposes:
  - load(cache_dir, max_n=None) -> (texts, labels, n_classes)
  - load_mock(seed, n=None)     -> (texts, labels, n_classes)

The registry maps a name to a DatasetSpec. Family is one of:
hierarchical, directional, multi_class, flat. Family drives mock generation
strategy and figure grouping.

Modules are imported lazily so partially-built repos still work.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

LoaderFn = Callable[..., tuple[list[str], list[int], int]]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    family: str
    real_loader: LoaderFn | None
    mock_loader: LoaderFn


_REGISTRY: dict[str, DatasetSpec] = {}

# Map of name -> module path. Modules register on import.
_MODULES: dict[str, str] = {
    "ag_news": "src.datasets.ag_news",
    "events2012": "src.datasets.events2012",
    "events2018": "src.datasets.events2018",
    "pheme": "src.datasets.pheme",
    "newsgroups20": "src.datasets.newsgroups20",
    "clinc150": "src.datasets.clinc150",
    "tweet_sentiment": "src.datasets.tweet_sentiment",
    "tweet_irony": "src.datasets.tweet_irony",
}


def register(spec: DatasetSpec) -> None:
    if spec.name in _REGISTRY:
        return  # idempotent: re-import is fine
    _REGISTRY[spec.name] = spec


def _ensure_loaded(name: str) -> None:
    if name in _REGISTRY:
        return
    if name not in _MODULES:
        return
    try:
        importlib.import_module(_MODULES[name])
    except ModuleNotFoundError:
        # Dataset module not yet implemented; skip silently here. The
        # consumer (`get`, `names`) will surface the absence.
        pass


def _ensure_all_loaded() -> None:
    for name in _MODULES:
        _ensure_loaded(name)


def get(name: str) -> DatasetSpec:
    _ensure_loaded(name)
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown dataset {name!r}. registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def names() -> list[str]:
    _ensure_all_loaded()
    return sorted(_REGISTRY)


def all_specs() -> list[DatasetSpec]:
    _ensure_all_loaded()
    return [_REGISTRY[n] for n in sorted(_REGISTRY)]
