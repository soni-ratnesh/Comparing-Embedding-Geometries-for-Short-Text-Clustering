"""Events2012: hierarchically organized event categories (e.g. Sports >
Football > FIFA World Cup). Real loader uses the public Events2012 corpus;
mock generates a synthetic tree with depth 3 and branching 4-6.

Family: hierarchical. Poincare is expected to win on the mock variant.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import DatasetSpec, register
from ._hierarchical_mock import generate_hierarchical_mock


def load_mock(
    seed: int, n: int | None = None
) -> tuple[list[str], list[int], int]:
    """Hierarchical mock: depth-3 tree, branching 4-6, ~30-100 docs per leaf."""
    return generate_hierarchical_mock(
        seed=seed,
        depth=3,
        branching_min=4,
        branching_max=6,
        per_leaf_min=30,
        per_leaf_max=100,
        target_n=n,
        # Mixing ratios: 50% leaf-specific, 30% parent-shared, 20% global.
        # This is the structural property that makes the hierarchy recoverable
        # in dense embedding space but harder for bag-of-words. Lower
        # leaf-specific weight = harder; we picked 0.5 to land in the
        # NMI=0.5-0.7 range you specified for Euclidean.
        ratio_leaf=0.5,
        ratio_parent=0.3,
        ratio_global=0.2,
    )


def load(
    cache_dir: str | Path, max_n: int | None = None
) -> tuple[list[str], list[int], int]:
    """Real Events2012 loader. The Events2012 corpus is gated; the user
    must stage the JSONL at <cache_dir>/events2012.jsonl manually. See
    experiments/prepare_data.py for instructions."""
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "events2012.jsonl", "events2012", max_n=max_n
    )


register(DatasetSpec(
    name="events2012",
    family="hierarchical",
    real_loader=load,
    mock_loader=load_mock,
))
