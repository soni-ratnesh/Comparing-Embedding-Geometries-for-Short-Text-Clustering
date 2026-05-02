"""Tests for stats.py.

Main checks:
  - aggregate() correctly groups by (geometry, dataset, denoise) and computes
    seed-paired statistics.
  - paired_ttests() picks the right "best other" geometry and computes a
    t-stat that matches scipy.stats.ttest_rel directly.
  - average_ranks() handles ties correctly and produces ranks summing to
    N*(N+1)/2 per cell as expected.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sp_stats

from experiments import stats as stats_mod
from src.utils import append_jsonl


@contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _make_row(geom, dataset, seed, nmi_val, denoise=False, ari=None, f1=None):
    return {
        "timestamp": "2026-01-01T00:00:00",
        "geometry": geom,
        "dataset": dataset,
        "denoise": denoise,
        "denoiser": "rule_based" if denoise else "identity",
        "encoder": "mock",
        "seed": seed,
        "n_samples": 100,
        "n_samples_actual": 100,
        "n_classes": 4,
        "manifold_dim": 16,
        "k": 4,
        "nmi": nmi_val,
        "ari": ari if ari is not None else nmi_val * 0.8,
        "macro_f1": f1 if f1 is not None else nmi_val * 0.9,
        "distortion_mean_abs_rel_err": 0.1,
        "distortion_log_ratio_mean": 0.0,
        "distortion_log_ratio_std": 0.05,
        "kmeans_inertia": 1.0,
        "kmeans_n_iter": 10,
        "encoder_dim": 128,
        "dataset_family": "flat",
        "real": False,
    }


# ---------- aggregate ----------


def test_aggregate_groups_by_cell() -> None:
    rows = [
        _make_row("euclidean", "ag_news", 0, 0.5),
        _make_row("euclidean", "ag_news", 1, 0.6),
        _make_row("euclidean", "ag_news", 2, 0.55),
        _make_row("poincare", "ag_news", 0, 0.4),
        _make_row("poincare", "ag_news", 1, 0.5),
        _make_row("poincare", "ag_news", 2, 0.45),
        _make_row("euclidean", "events2012", 0, 0.7),
    ]
    agg = stats_mod.aggregate(rows)
    # 3 cells: (eucl, ag_news, F), (poincare, ag_news, F), (eucl, events2012, F)
    assert len(agg) == 3
    cell = agg[("euclidean", "ag_news", False)]
    assert cell["n"] == 3
    assert abs(cell["mean"] - 0.55) < 1e-9
    assert cell["seeds"] == [0, 1, 2]
    assert cell["scores"] == [0.5, 0.6, 0.55]


def test_aggregate_strips_geometry_param_suffix() -> None:
    rows = [
        _make_row("mixed[kh=1.234,ks=0.567]", "ag_news", 0, 0.5),
        _make_row("mixed[kh=1.500,ks=0.300]", "ag_news", 1, 0.6),
    ]
    agg = stats_mod.aggregate(rows)
    # both should aggregate under "mixed"
    assert ("mixed", "ag_news", False) in agg
    assert agg[("mixed", "ag_news", False)]["n"] == 2


def test_aggregate_skips_nan_metric() -> None:
    rows = [
        _make_row("euclidean", "ag_news", 0, 0.5),
        _make_row("euclidean", "ag_news", 1, float("nan")),
        _make_row("euclidean", "ag_news", 2, 0.6),
    ]
    agg = stats_mod.aggregate(rows)
    cell = agg[("euclidean", "ag_news", False)]
    assert cell["n"] == 2
    assert cell["seeds"] == [0, 2]


def test_aggregate_separate_denoise_modes() -> None:
    rows = [
        _make_row("euclidean", "ag_news", 0, 0.5, denoise=False),
        _make_row("euclidean", "ag_news", 0, 0.6, denoise=True),
    ]
    agg = stats_mod.aggregate(rows)
    assert ("euclidean", "ag_news", False) in agg
    assert ("euclidean", "ag_news", True) in agg
    assert agg[("euclidean", "ag_news", False)]["mean"] == 0.5
    assert agg[("euclidean", "ag_news", True)]["mean"] == 0.6


# ---------- paired t-tests ----------


def test_ttest_picks_best_non_baseline() -> None:
    # On ag_news: poincare mean 0.6, sphere mean 0.55. poincare should win.
    rows = []
    for seed in range(3):
        rows.append(_make_row("euclidean", "ag_news", seed, 0.5))
        rows.append(_make_row("poincare", "ag_news", seed, 0.6))
        rows.append(_make_row("sphere", "ag_news", seed, 0.55))
    tts = stats_mod.paired_ttests(rows)
    assert len(tts) == 1
    t = tts[0]
    assert t["dataset"] == "ag_news"
    assert t["best_other"] == "poincare"
    assert t["baseline_mean"] == 0.5
    assert abs(t["other_mean"] - 0.6) < 1e-9
    assert abs(t["mean_delta"] - 0.1) < 1e-9


def test_ttest_matches_scipy_directly() -> None:
    eucl_scores = [0.50, 0.55, 0.60, 0.45, 0.52]
    poin_scores = [0.62, 0.65, 0.70, 0.58, 0.61]
    rows = []
    for s, (e, p) in enumerate(zip(eucl_scores, poin_scores)):
        rows.append(_make_row("euclidean", "ag_news", s, e))
        rows.append(_make_row("poincare", "ag_news", s, p))
    tts = stats_mod.paired_ttests(rows)
    assert len(tts) == 1
    expected = sp_stats.ttest_rel(poin_scores, eucl_scores)
    assert abs(tts[0]["t_stat"] - expected.statistic) < 1e-9
    assert abs(tts[0]["p_value"] - expected.pvalue) < 1e-9


def test_ttest_skips_when_too_few_common_seeds() -> None:
    rows = [
        _make_row("euclidean", "ag_news", 0, 0.5),
        _make_row("poincare", "ag_news", 5, 0.6),  # different seed
    ]
    tts = stats_mod.paired_ttests(rows)
    # Common seeds = empty, so test is skipped
    assert tts == []


def test_ttest_uses_only_common_seeds() -> None:
    # Euclidean has seeds 0, 1, 2; poincare has seeds 1, 2, 3
    # Common = {1, 2}
    rows = []
    rows.append(_make_row("euclidean", "ag_news", 0, 0.50))
    rows.append(_make_row("euclidean", "ag_news", 1, 0.55))
    rows.append(_make_row("euclidean", "ag_news", 2, 0.60))
    rows.append(_make_row("poincare", "ag_news", 1, 0.62))
    rows.append(_make_row("poincare", "ag_news", 2, 0.75))
    rows.append(_make_row("poincare", "ag_news", 3, 0.78))
    tts = stats_mod.paired_ttests(rows)
    assert tts[0]["n_seeds"] == 2
    expected = sp_stats.ttest_rel([0.62, 0.75], [0.55, 0.60])
    assert abs(tts[0]["t_stat"] - expected.statistic) < 1e-9


def test_ttest_per_dataset_per_denoise() -> None:
    rows = []
    for ds in ["ag_news", "events2012"]:
        for den in [False, True]:
            for seed in range(3):
                rows.append(_make_row("euclidean", ds, seed, 0.5, denoise=den))
                rows.append(_make_row("poincare", ds, seed, 0.6, denoise=den))
    tts = stats_mod.paired_ttests(rows)
    # 2 datasets x 2 denoise = 4 cells
    assert len(tts) == 4
    cells = {(t["dataset"], t["denoise"]) for t in tts}
    assert cells == {
        ("ag_news", False), ("ag_news", True),
        ("events2012", False), ("events2012", True),
    }


# ---------- average ranks ----------


def test_ranks_basic() -> None:
    # 3 geoms on 1 cell. Ranks should be 1, 2, 3.
    rows = []
    for seed in range(2):
        rows.append(_make_row("euclidean", "ag_news", seed, 0.5))   # rank 3
        rows.append(_make_row("poincare", "ag_news", seed, 0.7))    # rank 1
        rows.append(_make_row("sphere", "ag_news", seed, 0.6))      # rank 2
    ranks = stats_mod.average_ranks(rows)
    assert ranks["poincare"]["avg_rank"] == 1.0
    assert ranks["sphere"]["avg_rank"] == 2.0
    assert ranks["euclidean"]["avg_rank"] == 3.0


def test_ranks_with_ties() -> None:
    # euclidean and poincare both 0.5, sphere 0.7. Tie gets average rank.
    rows = []
    for seed in range(2):
        rows.append(_make_row("euclidean", "ag_news", seed, 0.5))
        rows.append(_make_row("poincare", "ag_news", seed, 0.5))
        rows.append(_make_row("sphere", "ag_news", seed, 0.7))
    ranks = stats_mod.average_ranks(rows)
    # sphere is rank 1; euclidean and poincare tie for 2nd and 3rd -> both 2.5
    assert ranks["sphere"]["avg_rank"] == 1.0
    assert ranks["euclidean"]["avg_rank"] == 2.5
    assert ranks["poincare"]["avg_rank"] == 2.5


def test_ranks_average_across_cells() -> None:
    # Geom A: rank 1 in cell X, rank 3 in cell Y -> avg 2
    # Geom B: rank 3 in cell X, rank 1 in cell Y -> avg 2
    # Geom C: rank 2 in both -> avg 2
    rows = []
    for seed in range(2):
        rows.append(_make_row("a", "X", seed, 0.7))   # rank 1 in X
        rows.append(_make_row("a", "Y", seed, 0.3))   # rank 3 in Y
        rows.append(_make_row("b", "X", seed, 0.3))
        rows.append(_make_row("b", "Y", seed, 0.7))
        rows.append(_make_row("c", "X", seed, 0.5))
        rows.append(_make_row("c", "Y", seed, 0.5))
    ranks = stats_mod.average_ranks(rows)
    assert ranks["a"]["avg_rank"] == 2.0
    assert ranks["b"]["avg_rank"] == 2.0
    assert ranks["c"]["avg_rank"] == 2.0


def test_ranks_sum_per_cell_equals_triangular() -> None:
    # In any cell with n geometries, the ranks should sum to n*(n+1)/2.
    rows = []
    for seed in range(2):
        for i, g in enumerate(["a", "b", "c", "d"]):
            rows.append(_make_row(g, "X", seed, 0.1 + 0.2 * i))
    ranks = stats_mod.average_ranks(rows)
    total = sum(r["ranks_by_cell"]["X|denoise=False"] for r in ranks.values())
    assert abs(total - (4 * 5) / 2) < 1e-9


# ---------- CLI ----------


def test_main_runs_end_to_end_on_jsonl_file() -> None:
    with _tmp() as tmp:
        path = tmp / "results.jsonl"
        # Build a small synthetic result set
        for ds in ["ag_news", "events2012"]:
            for geom in ["euclidean", "poincare", "sphere"]:
                for seed in range(3):
                    nmi_val = 0.5 + 0.05 * (geom == "poincare") - 0.02 * (ds == "events2012")
                    nmi_val += 0.01 * seed
                    append_jsonl(path, _make_row(geom, ds, seed, nmi_val))
        out_path = tmp / "stats.json"
        rc = stats_mod.main([
            "--input", str(path),
            "--output", str(out_path),
            "--quiet",
        ])
        assert rc == 0
        assert out_path.exists()
        dump = json.loads(out_path.read_text())
        assert "aggregate" in dump
        assert "paired_ttests" in dump
        assert "average_ranks" in dump


def test_main_errors_on_empty_input() -> None:
    with _tmp() as tmp:
        path = tmp / "empty.jsonl"
        path.write_text("")
        with pytest.raises(SystemExit):
            stats_mod.main(["--input", str(path), "--quiet"])


def test_main_with_different_metric() -> None:
    with _tmp() as tmp:
        path = tmp / "r.jsonl"
        for seed in range(3):
            append_jsonl(path, _make_row("euclidean", "ag_news", seed, 0.5))
            append_jsonl(path, _make_row("poincare", "ag_news", seed, 0.6))
        rc = stats_mod.main([
            "--input", str(path),
            "--metric", "ari",
            "--quiet",
        ])
        assert rc == 0


# ---------- filter_by_source ----------


def test_filter_by_source_real_only() -> None:
    rows = [
        {**_make_row("euclidean", "ds1", 0, 0.5), "data_source": "real"},
        {**_make_row("euclidean", "ds2", 0, 0.5), "data_source": "mock"},
        {**_make_row("euclidean", "ds3", 0, 0.5), "data_source": "mock_fallback"},
    ]
    out = stats_mod.filter_by_source(rows, "real_only")
    assert [r["dataset"] for r in out] == ["ds1"]


def test_filter_by_source_mock_only_includes_fallback() -> None:
    rows = [
        {**_make_row("euclidean", "ds1", 0, 0.5), "data_source": "real"},
        {**_make_row("euclidean", "ds2", 0, 0.5), "data_source": "mock"},
        {**_make_row("euclidean", "ds3", 0, 0.5), "data_source": "mock_fallback"},
    ]
    out = stats_mod.filter_by_source(rows, "mock_only")
    assert sorted(r["dataset"] for r in out) == ["ds2", "ds3"]


def test_filter_by_source_exact_label() -> None:
    rows = [
        {**_make_row("euclidean", "ds1", 0, 0.5), "data_source": "real"},
        {**_make_row("euclidean", "ds2", 0, 0.5), "data_source": "mock_fallback"},
    ]
    assert len(stats_mod.filter_by_source(rows, "real")) == 1
    assert len(stats_mod.filter_by_source(rows, "mock_fallback")) == 1
    assert len(stats_mod.filter_by_source(rows, "mock")) == 0


def test_filter_by_source_passthrough_when_none() -> None:
    rows = [_make_row("euclidean", "ds1", 0, 0.5)]
    assert stats_mod.filter_by_source(rows, None) is rows


def test_filter_by_source_treats_missing_field_as_real() -> None:
    """Older JSONLs without data_source should default to 'real' (since
    pre-fallback runs were always real when --real was used)."""
    rows = [_make_row("euclidean", "ds1", 0, 0.5)]  # no data_source field
    out = stats_mod.filter_by_source(rows, "real_only")
    assert len(out) == 1
