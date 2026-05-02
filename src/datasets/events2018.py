"""Events2018: hierarchical event categories, larger and noisier than 2012.

Family: hierarchical. Mock uses the same generator as Events2012 but with
slightly more branching to give more leaf classes.
"""

from __future__ import annotations

from pathlib import Path

from . import DatasetSpec, register
from ._hierarchical_mock import generate_hierarchical_mock


def load_mock(seed, n=None):
    return generate_hierarchical_mock(
        seed=seed,
        depth=3,
        branching_min=5,
        branching_max=7,
        per_leaf_min=20,
        per_leaf_max=60,
        target_n=n,
        ratio_leaf=0.45,  # slightly noisier than 2012
        ratio_parent=0.3,
        ratio_global=0.25,
    )


def load(cache_dir, max_n=None):
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "events2018.jsonl", "events2018", max_n=max_n
    )


register(DatasetSpec(
    name="events2018",
    family="hierarchical",
    real_loader=load,
    mock_loader=load_mock,
))
