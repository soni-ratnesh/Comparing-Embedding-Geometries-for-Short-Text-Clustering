"""PHEME: rumor verification dataset, organized by event then by rumor thread.

Family: hierarchical (shallow tree, depth 2 in practice, but we use depth 3
with smaller branching to keep the structure distinct from Events2012).
"""

from __future__ import annotations

from pathlib import Path

from . import DatasetSpec, register
from ._hierarchical_mock import generate_hierarchical_mock


def load_mock(seed, n=None):
    return generate_hierarchical_mock(
        seed=seed,
        depth=3,
        branching_min=3,
        branching_max=5,
        per_leaf_min=25,
        per_leaf_max=70,
        target_n=n,
        ratio_leaf=0.55,  # rumors are tightly themed
        ratio_parent=0.3,
        ratio_global=0.15,
    )


def load(cache_dir, max_n=None):
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "pheme.jsonl", "pheme", max_n=max_n
    )


register(DatasetSpec(
    name="pheme",
    family="hierarchical",
    real_loader=load,
    mock_loader=load_mock,
))
