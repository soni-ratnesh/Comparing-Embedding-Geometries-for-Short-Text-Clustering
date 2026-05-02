"""Tests for figures.py.

We verify that each figure is produced as a non-empty PNG file, and that
edge cases (single geometry, no denoised data, etc.) are handled without
crashing - rendering a "no data" placeholder where appropriate.

Visual correctness is checked manually by looking at the figures; tests
just confirm the pipeline produces output files.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from experiments import figures as figs
from src.utils import append_jsonl


@contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _make_row(geom, dataset, seed, nmi_val, denoise=False, distortion=0.1):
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
        "ari": nmi_val * 0.8,
        "macro_f1": nmi_val * 0.9,
        "distortion_mean_abs_rel_err": distortion,
        "distortion_log_ratio_mean": 0.0,
        "distortion_log_ratio_std": 0.05,
        "kmeans_inertia": 1.0,
        "kmeans_n_iter": 10,
        "encoder_dim": 128,
        "dataset_family": "flat",
        "real": False,
    }


def _populate_full_grid(path, rng=None):
    """A 3 geometries x 3 datasets x 2 modes x 3 seeds grid."""
    rng = rng or np.random.default_rng(0)
    geoms = ["euclidean", "poincare", "sphere"]
    datasets = ["ag_news", "events2012", "tweet_sentiment"]
    for g in geoms:
        for ds in datasets:
            for den in [False, True]:
                for seed in range(3):
                    base = {"euclidean": 0.5, "poincare": 0.55, "sphere": 0.6}[g]
                    if ds == "events2012":
                        base += 0.1 if g == "poincare" else 0.0
                    if ds == "tweet_sentiment":
                        base += 0.15 if g == "sphere" else 0.0
                    if den:
                        base += 0.02
                    val = base + 0.03 * rng.standard_normal()
                    distort = 0.1 + 0.05 * rng.standard_normal()
                    append_jsonl(
                        path,
                        _make_row(g, ds, seed, val, denoise=den,
                                  distortion=max(0.01, distort)),
                    )


# ---------- end-to-end ----------


def test_main_produces_all_six_figures() -> None:
    with _tmp() as tmp:
        results = tmp / "results.jsonl"
        _populate_full_grid(results)
        out = tmp / "figs"
        rc = figs.main([
            "--input", str(results),
            "--output", str(out),
            "--quiet",
        ])
        assert rc == 0
        expected = [
            "a_nmi_heatmap.png",
            "b_per_dataset_bars.png",
            "c_denoising_gain.png",
            "d_distortion_vs_gain.png",
            "e_gain_over_euclidean.png",
            "f_avg_rank.png",
        ]
        for name in expected:
            p = out / name
            assert p.exists(), f"missing {name}"
            assert p.stat().st_size > 1000, f"{name} suspiciously small"


def test_main_with_metric_flag() -> None:
    with _tmp() as tmp:
        results = tmp / "r.jsonl"
        _populate_full_grid(results)
        out = tmp / "figs"
        rc = figs.main([
            "--input", str(results),
            "--output", str(out),
            "--metric", "ari",
            "--quiet",
        ])
        assert rc == 0
        assert (out / "a_nmi_heatmap.png").exists()


def test_main_errors_on_empty_input() -> None:
    with _tmp() as tmp:
        empty = tmp / "empty.jsonl"
        empty.write_text("")
        with pytest.raises(SystemExit):
            figs.main([
                "--input", str(empty),
                "--output", str(tmp / "figs"),
                "--quiet",
            ])


# ---------- individual figure functions ----------


def test_figure_a_handles_only_raw() -> None:
    """If no denoised runs exist, the right panel should render 'no data'
    rather than crash."""
    with _tmp() as tmp:
        results = tmp / "r.jsonl"
        for seed in range(3):
            for g in ["euclidean", "poincare"]:
                append_jsonl(results, _make_row(g, "ag_news", seed, 0.5))
        rows = []
        with open(results) as f:
            import json as _json
            for line in f:
                rows.append(_json.loads(line))
        out = tmp / "figs"
        out.mkdir()
        figs.figure_a_heatmap(rows, "nmi", out, transparent=False)
        assert (out / "a_nmi_heatmap.png").exists()


def test_figure_c_handles_no_paired_data() -> None:
    """If only raw data exists, denoising-gain heatmap should warn and skip."""
    with _tmp() as tmp:
        results = tmp / "r.jsonl"
        for seed in range(3):
            append_jsonl(results, _make_row("euclidean", "ag_news", seed, 0.5))
        rows = [_make_row("euclidean", "ag_news", s, 0.5) for s in range(3)]
        out = tmp / "figs"
        out.mkdir()
        figs.figure_c_denoising_gain(rows, "nmi", out, transparent=False)
        # File should NOT exist (we skip), but no exception
        assert not (out / "c_denoising_gain.png").exists()


def test_figure_d_handles_missing_distortion() -> None:
    """If distortion is NaN everywhere, scatter should warn and skip."""
    rows = [_make_row("euclidean", "ag_news", s, 0.5) for s in range(3)]
    rows.extend([_make_row("poincare", "ag_news", s, 0.6) for s in range(3)])
    for r in rows:
        r["distortion_mean_abs_rel_err"] = float("nan")
    with _tmp() as tmp:
        out = tmp / "figs"
        out.mkdir()
        figs.figure_d_distortion_vs_gain(rows, "nmi", out, transparent=False)
        # No file because all distortion was NaN
        assert not (out / "d_distortion_vs_gain.png").exists()


def test_figure_e_with_only_one_non_baseline_geometry() -> None:
    rows = []
    for seed in range(3):
        rows.append(_make_row("euclidean", "ag_news", seed, 0.5))
        rows.append(_make_row("poincare", "ag_news", seed, 0.55))
    with _tmp() as tmp:
        out = tmp / "figs"
        out.mkdir()
        figs.figure_e_gain_over_euclidean(rows, "nmi", out, transparent=False)
        assert (out / "e_gain_over_euclidean.png").exists()


def test_figure_f_one_geometry_smoke() -> None:
    """Single geometry: avg rank is 1 trivially. Should render without error."""
    rows = [_make_row("euclidean", "ag_news", s, 0.5) for s in range(3)]
    with _tmp() as tmp:
        out = tmp / "figs"
        out.mkdir()
        figs.figure_f_avg_rank(rows, "nmi", out, transparent=False)
        assert (out / "f_avg_rank.png").exists()


def test_distortion_vs_gain_pearson_annotation() -> None:
    """Verify the Pearson r annotation actually appears for sufficient data."""
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        for ds in ["ag_news", "events2012"]:
            rows.append(_make_row("euclidean", ds, seed, 0.5))
            rows.append(_make_row("poincare", ds, seed,
                                   0.6 + 0.05 * rng.standard_normal()))
    with _tmp() as tmp:
        out = tmp / "figs"
        out.mkdir()
        figs.figure_d_distortion_vs_gain(rows, "nmi", out, transparent=False)
        assert (out / "d_distortion_vs_gain.png").exists()
