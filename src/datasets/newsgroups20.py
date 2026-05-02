"""20 Newsgroups: 20 topic newsgroups organized into 6 top-level categories
(comp, rec, sci, talk, misc, soc). Naturally hierarchical.

Family: hierarchical. We use depth 2 (top-level x sub-topic) for the mock,
giving roughly 20 leaves split across 5-7 parents.
"""

from __future__ import annotations

from pathlib import Path

from . import DatasetSpec, register
from ._hierarchical_mock import generate_hierarchical_mock


def load_mock(seed, n=None):
    return generate_hierarchical_mock(
        seed=seed,
        depth=2,
        branching_min=4,
        branching_max=6,
        per_leaf_min=20,
        per_leaf_max=50,
        target_n=n,
        ratio_leaf=0.5,
        ratio_parent=0.3,
        ratio_global=0.2,
    )


def load(cache_dir, max_n=None):
    """Real 20 Newsgroups loader. Reads from cache_dir/newsgroups20.jsonl,
    populated by `python -m experiments.prepare_data --datasets newsgroups20`.

    The prepare step is what calls sklearn's fetch_20newsgroups (which
    downloads). The loader itself never touches the network."""
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "newsgroups20.jsonl", "newsgroups20", max_n=max_n,
    )


register(DatasetSpec(
    name="newsgroups20",
    family="hierarchical",
    real_loader=load,
    mock_loader=load_mock,
))
