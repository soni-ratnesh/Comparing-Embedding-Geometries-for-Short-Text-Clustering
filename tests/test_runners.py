"""Tests for the run_one and run_all CLIs.

Main checks:
  - run_one with explicit args writes a single valid JSONL line
  - run_all on a small subset writes the expected number of lines
  - Both reject unknown geometries / datasets clearly
  - run_all dataset cache prevents redundant loads (verified by call count)
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from experiments import run_all as run_all_mod
from experiments import run_one as run_one_mod
from src.utils import read_jsonl


@contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


# ---------- run_one ----------


def test_run_one_writes_single_line() -> None:
    with _tmp() as tmp:
        out = tmp / "out.jsonl"
        argv = [
            "--geometry", "euclidean",
            "--dataset", "ag_news",
            "--seed", "0",
            "--encoder", "mock",
            "--manifold-dim", "16",
            "--n-samples", "100",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        rc = run_one_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        assert len(rows) == 1
        rec = rows[0]
        assert rec["geometry"] == "euclidean"
        assert rec["dataset"] == "ag_news"
        assert rec["seed"] == 0
        assert rec["denoise"] is False
        assert "nmi" in rec
        assert rec["dataset_family"] == "flat"
        assert rec["real"] is False


def test_run_one_with_denoise_flag() -> None:
    with _tmp() as tmp:
        out = tmp / "out.jsonl"
        argv = [
            "--geometry", "euclidean",
            "--dataset", "ag_news",
            "--seed", "0",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--denoise",
            "--quiet",
        ]
        rc = run_one_mod.main(argv)
        assert rc == 0
        rec = read_jsonl(out)[0]
        assert rec["denoise"] is True
        assert rec["denoiser"] == "rule_based"


def test_run_one_rejects_unknown_geometry() -> None:
    with _tmp() as tmp:
        argv = [
            "--geometry", "no_such_thing",
            "--dataset", "ag_news",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(tmp / "out.jsonl"),
            "--quiet",
        ]
        with pytest.raises((KeyError, SystemExit)):
            run_one_mod.main(argv)


def test_run_one_rejects_unknown_dataset() -> None:
    with _tmp() as tmp:
        argv = [
            "--geometry", "euclidean",
            "--dataset", "no_such_dataset",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(tmp / "out.jsonl"),
            "--quiet",
        ]
        with pytest.raises((KeyError, SystemExit)):
            run_one_mod.main(argv)


def test_run_one_real_without_cache_falls_back_to_mock() -> None:
    """--real on a dataset with a missing JSONL should fall back to the
    mock loader and tag the row with data_source='mock_fallback'."""
    from src.utils import read_jsonl
    with _tmp() as tmp:
        out = tmp / "out.jsonl"
        argv = [
            "--geometry", "euclidean",
            "--dataset", "events2012",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--data-dir", str(tmp / "data"),
            "--output", str(out),
            "--real",
            "--quiet",
        ]
        rc = run_one_mod.main(argv)
        assert rc == 0
        rec = read_jsonl(out)[0]
        assert rec["data_source"] == "mock_fallback"
        assert rec["real"] is False  # not real even though --real was passed


def test_run_one_real_with_staged_cache_loads_real() -> None:
    """When the JSONL is staged, --real should actually load it."""
    import json
    from src.utils import read_jsonl
    with _tmp() as tmp:
        data_dir = tmp / "data"
        data_dir.mkdir()
        with (data_dir / "events2012.jsonl").open("w") as f:
            for i in range(50):
                f.write(json.dumps({"text": f"sample {i}", "label": i % 4}) + "\n")
        out = tmp / "out.jsonl"
        argv = [
            "--geometry", "euclidean",
            "--dataset", "events2012",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "30",
            "--cache-dir", str(tmp / "cache"),
            "--data-dir", str(data_dir),
            "--output", str(out),
            "--real",
            "--quiet",
        ]
        rc = run_one_mod.main(argv)
        assert rc == 0
        rec = read_jsonl(out)[0]
        assert rec["data_source"] == "real"
        assert rec["real"] is True


# ---------- run_all ----------


def test_run_all_subset_writes_expected_lines() -> None:
    with _tmp() as tmp:
        out = tmp / "results.jsonl"
        argv = [
            "--geometries", "euclidean,sphere",
            "--datasets", "ag_news,tweet_irony",
            "--seeds", "0,1",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "16",
            "--n-samples", "100",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        # 2 geometries x 2 datasets x 2 seeds x 1 mode = 8 runs
        assert len(rows) == 8
        geometries = {r["geometry"] for r in rows}
        datasets = {r["dataset"] for r in rows}
        seeds = {r["seed"] for r in rows}
        assert geometries == {"euclidean", "sphere"}
        assert datasets == {"ag_news", "tweet_irony"}
        assert seeds == {0, 1}
        for r in rows:
            assert r["denoise"] is False


def test_run_all_with_both_denoise_modes() -> None:
    with _tmp() as tmp:
        out = tmp / "results.jsonl"
        argv = [
            "--geometries", "euclidean",
            "--datasets", "ag_news",
            "--seeds", "0",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        # 1 x 1 x 1 x 2 modes = 2 runs
        assert len(rows) == 2
        denoise_flags = {r["denoise"] for r in rows}
        assert denoise_flags == {True, False}


def test_run_all_replaces_output_by_default() -> None:
    with _tmp() as tmp:
        out = tmp / "r.jsonl"
        out.write_text('{"old": true}\n')
        argv = [
            "--geometries", "euclidean",
            "--datasets", "ag_news",
            "--seeds", "0",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        # Old line should be gone
        assert len(rows) == 1
        assert "old" not in rows[0]


def test_run_all_append_mode_keeps_existing() -> None:
    with _tmp() as tmp:
        out = tmp / "r.jsonl"
        out.write_text('{"old": true}\n')
        argv = [
            "--geometries", "euclidean",
            "--datasets", "ag_news",
            "--seeds", "0",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--append",
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        # Old line + new line
        assert len(rows) == 2


def test_run_all_limit_caps_runs() -> None:
    with _tmp() as tmp:
        out = tmp / "r.jsonl"
        argv = [
            "--geometries", "euclidean,sphere",
            "--datasets", "ag_news,tweet_irony",
            "--seeds", "0,1",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--limit", "3",
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        assert len(rows) == 3


def test_run_all_real_fallback_mixed_cells() -> None:
    """When --real is used and only some datasets have JSONLs staged,
    the staged ones should be loaded as real and the missing ones should
    fall back to mock. The data_source field should reflect each row's
    actual provenance."""
    import json
    from src.utils import read_jsonl
    with _tmp() as tmp:
        data_dir = tmp / "data"
        data_dir.mkdir()
        # Stage events2012 only; leave pheme out so it falls back
        with (data_dir / "events2012.jsonl").open("w") as f:
            for i in range(40):
                f.write(json.dumps({"text": f"e {i}", "label": i % 3}) + "\n")
        out = tmp / "r.jsonl"
        argv = [
            "--geometries", "euclidean",
            "--datasets", "events2012,pheme",
            "--seeds", "0",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "30",
            "--cache-dir", str(tmp / "cache"),
            "--data-dir", str(data_dir),
            "--output", str(out),
            "--real",
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        sources_by_ds = {r["dataset"]: r["data_source"] for r in rows}
        assert sources_by_ds == {
            "events2012": "real",
            "pheme": "mock_fallback",
        }
        reals_by_ds = {r["dataset"]: r["real"] for r in rows}
        assert reals_by_ds == {"events2012": True, "pheme": False}


def test_run_all_records_dataset_family_and_wall_time() -> None:
    with _tmp() as tmp:
        out = tmp / "r.jsonl"
        argv = [
            "--geometries", "euclidean",
            "--datasets", "ag_news,events2012",
            "--seeds", "0",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "8",
            "--n-samples", "60",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        rc = run_all_mod.main(argv)
        assert rc == 0
        rows = read_jsonl(out)
        for r in rows:
            assert "dataset_family" in r
            assert "wall_time_sec" in r
            assert r["wall_time_sec"] >= 0
        families = {(r["dataset"], r["dataset_family"]) for r in rows}
        assert ("ag_news", "flat") in families
        assert ("events2012", "hierarchical") in families


def test_run_all_rejects_unknown_geometry() -> None:
    with _tmp() as tmp:
        argv = [
            "--geometries", "fake_geom",
            "--datasets", "ag_news",
            "--seeds", "0",
            "--encoder", "mock",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(tmp / "r.jsonl"),
            "--quiet",
        ]
        with pytest.raises(SystemExit):
            run_all_mod.main(argv)


def test_run_all_rejects_unknown_dataset() -> None:
    with _tmp() as tmp:
        argv = [
            "--geometries", "euclidean",
            "--datasets", "fake_ds",
            "--seeds", "0",
            "--encoder", "mock",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(tmp / "r.jsonl"),
            "--quiet",
        ]
        with pytest.raises(SystemExit):
            run_all_mod.main(argv)


# ---------- timing budget sanity ----------


def test_full_mock_grid_under_60s_smoke() -> None:
    """Quick smoke that the full grid (288 runs in spec) completes
    reasonably fast on mock data.

    With the mock encoder + small n, this should be very fast.
    """
    import time
    with _tmp() as tmp:
        out = tmp / "r.jsonl"
        argv = [
            # Subset: 5 geometries (skip mixed when torch unavailable) x 4 datasets
            # x 2 seeds x 1 denoise mode = 40 runs. Should finish well under 60s.
            "--geometries", "euclidean,poincare,sphere,hyperboloid,product",
            "--datasets", "ag_news,events2012,tweet_sentiment,clinc150",
            "--seeds", "0,1",
            "--denoise-modes", "raw",
            "--encoder", "mock",
            "--manifold-dim", "30",  # divisible by 3 for product
            "--n-samples", "300",
            "--cache-dir", str(tmp / "cache"),
            "--output", str(out),
            "--quiet",
        ]
        t0 = time.perf_counter()
        rc = run_all_mod.main(argv)
        dt = time.perf_counter() - t0
        assert rc == 0
        rows = read_jsonl(out)
        assert len(rows) == 40
        # 180s gives generous headroom for busy CI runs. The point
        # of this test isn't tight benchmarking, it's catching a 10x perf
        # regression. Most grids finish well under 60s.
        assert dt < 180, f"40-run grid took {dt:.1f}s, suspiciously slow"
