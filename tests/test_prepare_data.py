"""Tests for experiments/prepare_data.py.

We can't test the actual HuggingFace fetch without network access,
but we can verify:
  - Argument parsing
  - Unknown dataset name reports an error
  - Manual dataset check correctly identifies a staged parquet
  - Manual dataset check correctly fails when file is missing or malformed
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from experiments import prepare_data as pd_mod


@contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def test_unknown_dataset_returns_nonzero() -> None:
    with _tmp() as tmp:
        rc = pd_mod.main([
            "--datasets", "no_such_dataset",
            "--data-dir", str(tmp),
            "--quiet",
        ])
        assert rc != 0


def test_manual_dataset_missing_returns_nonzero() -> None:
    with _tmp() as tmp:
        rc = pd_mod.main([
            "--datasets", "events2012",
            "--data-dir", str(tmp),
            "--quiet",
        ])
        assert rc != 0


def test_manual_dataset_present_returns_zero() -> None:
    """Stage a fake JSONL with the right schema and verify the check passes."""
    import json
    with _tmp() as tmp:
        with (tmp / "events2012.jsonl").open("w") as f:
            for i in range(3):
                f.write(json.dumps({"text": f"sample {i}", "label": i % 2}) + "\n")
        rc = pd_mod.main([
            "--datasets", "events2012",
            "--data-dir", str(tmp),
            "--quiet",
        ])
        assert rc == 0


def test_manual_dataset_with_wrong_schema_fails() -> None:
    import json
    with _tmp() as tmp:
        with (tmp / "events2012.jsonl").open("w") as f:
            f.write(json.dumps({"foo": "a", "bar": 1}) + "\n")
        rc = pd_mod.main([
            "--datasets", "events2012",
            "--data-dir", str(tmp),
            "--quiet",
        ])
        assert rc != 0


def test_manual_dataset_empty_file_fails() -> None:
    with _tmp() as tmp:
        (tmp / "events2012.jsonl").write_text("")
        rc = pd_mod.main([
            "--datasets", "events2012",
            "--data-dir", str(tmp),
            "--quiet",
        ])
        assert rc != 0


def test_default_targets_auto_only() -> None:
    """Without --datasets, only auto-fetchable datasets are targeted (none of
    the manual ones get spuriously reported as missing)."""
    args = pd_mod.parse_args([])
    assert args.datasets is None  # signals "all auto"
    # Verify the AUTO list is what we expect
    assert "ag_news" in pd_mod.AUTO_DATASETS
    assert "events2012" not in pd_mod.AUTO_DATASETS
    assert "events2012" in pd_mod.MANUAL_DATASETS


def test_csv_dataset_parsing() -> None:
    args = pd_mod.parse_args(["--datasets", "ag_news, clinc150 ,events2012"])
    assert args.datasets == ["ag_news", "clinc150", "events2012"]
