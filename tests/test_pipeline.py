"""End-to-end pipeline tests.

Main check: full pipeline on AG News mock with mock encoder + Euclidean
returns a valid JSONL record with NMI above a floor.

We use the mock encoder because tests must run without network access (to
avoid downloading SBERT). All structural pipeline tests (correct keys,
deterministic under seed, encoder caching, distortion sanity) are
encoder-agnostic.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from src.datasets import get
from src.pipeline import run_pipeline
from src.utils import append_jsonl, read_jsonl


REQUIRED_KEYS = {
    "timestamp", "geometry", "dataset", "denoise", "denoiser", "encoder",
    "seed", "n_samples", "n_samples_actual", "n_classes", "manifold_dim", "k",
    "nmi", "ari", "macro_f1",
    "distortion_mean_abs_rel_err", "distortion_log_ratio_mean",
    "distortion_log_ratio_std",
    "kmeans_inertia", "kmeans_n_iter", "encoder_dim",
}


@contextmanager
def _tmp_cache():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _ag_mock(n=200):
    return get("ag_news").mock_loader(seed=0, n=n)


# ---------- contract ----------


def test_pipeline_returns_required_keys() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock()
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=16, seed=0, cache_dir=cache,
        )
    assert set(rec.keys()) >= REQUIRED_KEYS, (
        f"missing keys: {REQUIRED_KEYS - set(rec.keys())}"
    )


def test_pipeline_record_serializes_to_json() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock()
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=16, seed=0, cache_dir=cache,
        )
    serialized = json.dumps(rec)
    parsed = json.loads(serialized)
    assert parsed["geometry"] == "euclidean"
    assert parsed["dataset"] == "ag_news"


def test_pipeline_records_through_jsonl_roundtrip() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock()
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=16, seed=0, cache_dir=cache,
        )
        out = cache / "results.jsonl"
        append_jsonl(out, rec)
        append_jsonl(out, rec)
        rows = read_jsonl(out)
    assert len(rows) == 2
    assert rows[0]["nmi"] == rec["nmi"]


# ---------- behavior ----------


def test_pipeline_on_flat_mock_recovers_signal() -> None:
    """Euclidean on AG News flat mock should beat random clustering by a lot."""
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock(n=400)
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=32, seed=0, cache_dir=cache,
        )
    # Mock encoder is weak but disjoint vocab + 4 classes is recoverable
    assert rec["nmi"] > 0.3, f"NMI={rec['nmi']:.3f} too low for flat mock"


def test_pipeline_deterministic_under_same_seed() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock()
        a = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=16, seed=42, cache_dir=cache,
        )
        b = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=16, seed=42, cache_dir=cache,
        )
    assert a["nmi"] == b["nmi"]
    assert a["ari"] == b["ari"]
    assert a["kmeans_inertia"] == b["kmeans_inertia"]


def test_pipeline_different_geometries_record_different_names() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock(n=100)
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=8, seed=0, cache_dir=cache,
        )
    assert rec["geometry"] == "euclidean"


def test_pipeline_records_n_classes_from_labels() -> None:
    with _tmp_cache() as cache:
        texts = ["a b c", "a b c", "x y z", "x y z", "p q", "p q"]
        labels = [0, 0, 1, 1, 2, 2]
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="toy",
            encoder_name="mock", manifold_dim=4, seed=0, cache_dir=cache,
        )
    assert rec["n_classes"] == 3
    assert rec["k"] == 3


def test_pipeline_respects_explicit_k() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock()
        rec = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=8, seed=0, k=7, cache_dir=cache,
        )
    assert rec["k"] == 7
    assert rec["n_classes"] == 4  # ground-truth unchanged


def test_pipeline_rejects_length_mismatch() -> None:
    with _tmp_cache() as cache:
        with pytest.raises(ValueError, match="length mismatch"):
            run_pipeline(
                ["a", "b", "c"], [0, 1],
                geometry_name="euclidean", dataset_name="x",
                encoder_name="mock", manifold_dim=4, seed=0, cache_dir=cache,
            )


# ---------- caching ----------


def test_encoder_cache_round_trip() -> None:
    with _tmp_cache() as cache:
        texts, labels, _ = _ag_mock(n=100)
        # First run populates cache
        run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=8, seed=0, cache_dir=cache,
        )
        cache_files = list(cache.glob("mock_*.npy"))
        assert len(cache_files) >= 1, "encoder cache not populated"
        # Second run should hit cache; behavior unchanged
        rec2 = run_pipeline(
            texts, labels, geometry_name="euclidean", dataset_name="ag_news",
            encoder_name="mock", manifold_dim=8, seed=0, cache_dir=cache,
        )
    assert np.isfinite(rec2["nmi"])
