"""Shared helpers for real dataset loaders.

All real loaders read a JSONL file with one {"text": str, "label": int}
record per line, written by experiments.prepare_data. Choosing JSONL over
parquet keeps dependencies stdlib-only at load time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl_dataset(
    cached: Path,
    name: str,
    max_n: int | None = None,
) -> tuple[list[str], list[int], int]:
    """Read a {text, label} JSONL and return (texts, labels, n_classes).

    Raises FileNotFoundError with a clear message if the cache is missing.
    """
    if not cached.exists():
        raise FileNotFoundError(
            f"{name} cache not found at {cached}. "
            f"run `python -m experiments.prepare_data --datasets {name}` first."
        )
    rows = []
    with cached.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_n is not None and len(rows) > max_n:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(rows), size=max_n, replace=False)
        rows = [rows[i] for i in idx]
    texts = [str(r["text"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    n_classes = max(labels) + 1 if labels else 0
    return texts, labels, n_classes
