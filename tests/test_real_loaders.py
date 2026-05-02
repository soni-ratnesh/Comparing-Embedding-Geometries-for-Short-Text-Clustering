"""Tests for the real-loader codepath (JSONL files).

We can't fetch real datasets without network access, but we can stage
synthetic JSONL files with the expected schema and verify the loaders
read them correctly.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from src.datasets import get


@contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _stage(path: Path, n: int, n_classes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i in range(n):
            f.write(json.dumps({
                "text": f"sample text {i}",
                "label": i % n_classes,
            }))
            f.write("\n")


# ---------- contracts ----------


def test_real_ag_news_loads_from_staged_jsonl() -> None:
    with _tmp() as data:
        _stage(data / "ag_news.jsonl", n=20, n_classes=4)
        spec = get("ag_news")
        texts, labels, n_classes = spec.real_loader(cache_dir=str(data))
        assert len(texts) == 20
        assert len(labels) == 20
        assert n_classes == 4
        assert all(isinstance(t, str) for t in texts)
        assert all(0 <= lab < 4 for lab in labels)


def test_real_loader_max_n_subsamples() -> None:
    with _tmp() as data:
        _stage(data / "ag_news.jsonl", n=100, n_classes=4)
        spec = get("ag_news")
        texts, labels, _ = spec.real_loader(cache_dir=str(data), max_n=30)
        assert len(texts) == 30
        assert len(labels) == 30


def test_real_loader_max_n_above_total_returns_all() -> None:
    with _tmp() as data:
        _stage(data / "ag_news.jsonl", n=10, n_classes=4)
        spec = get("ag_news")
        texts, _, _ = spec.real_loader(cache_dir=str(data), max_n=1000)
        assert len(texts) == 10


def test_real_loader_missing_file_raises() -> None:
    with _tmp() as data:
        spec = get("ag_news")
        with pytest.raises(FileNotFoundError, match="run.*prepare_data"):
            spec.real_loader(cache_dir=str(data))


def test_real_events2012_loads_from_staged_jsonl() -> None:
    with _tmp() as data:
        _stage(data / "events2012.jsonl", n=15, n_classes=5)
        spec = get("events2012")
        texts, labels, n_classes = spec.real_loader(cache_dir=str(data))
        assert len(texts) == 15
        assert n_classes == 5


@pytest.mark.parametrize("name", [
    "ag_news", "events2012", "events2018", "pheme",
    "clinc150", "tweet_sentiment", "tweet_irony",
])
def test_all_jsonl_loaders_read_staged_data(name: str) -> None:
    """Every JSONL-based loader should read a staged file with the same shape."""
    with _tmp() as data:
        _stage(data / f"{name}.jsonl", n=20, n_classes=3)
        spec = get(name)
        if spec.real_loader is None:
            pytest.skip(f"{name} has no real loader")
        texts, labels, n_classes = spec.real_loader(cache_dir=str(data))
        assert len(texts) == 20
        assert len(labels) == 20


def test_real_loader_max_n_is_seeded() -> None:
    """Subsampling should be deterministic so different runs see the same subset."""
    with _tmp() as data:
        _stage(data / "ag_news.jsonl", n=200, n_classes=4)
        spec = get("ag_news")
        a = spec.real_loader(cache_dir=str(data), max_n=50)
        b = spec.real_loader(cache_dir=str(data), max_n=50)
        assert a == b


def test_real_loader_skips_blank_lines() -> None:
    with _tmp() as data:
        path = data / "ag_news.jsonl"
        path.write_text(
            json.dumps({"text": "a", "label": 0}) + "\n"
            "\n"  # blank line
            + json.dumps({"text": "b", "label": 1}) + "\n"
        )
        spec = get("ag_news")
        texts, _, _ = spec.real_loader(cache_dir=str(data))
        assert len(texts) == 2
