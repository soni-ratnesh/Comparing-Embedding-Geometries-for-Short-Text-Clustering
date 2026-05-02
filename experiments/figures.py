"""Generate all six figures from the JSONL results.

Six figures per spec:
  a. nmi_heatmap.png        : NMI by geometry x dataset, raw and denoised
  b. per_dataset_bars.png   : per-dataset bar chart with seed-level error bars
  c. denoising_gain.png     : (denoised - raw) NMI heatmap
  d. distortion_vs_gain.png : distortion vs gain-over-Euclidean scatter
  e. gain_over_eucl.png     : per-geometry gain over Euclidean, summed
  f. avg_rank.png           : average rank across (dataset, denoise) cells

Backend: matplotlib only, no seaborn. Default style, transparent backgrounds
optional via --transparent.

Usage:
    python -m experiments.figures --input runs/results.jsonl --output figures/
    python -m experiments.figures --input runs/results.jsonl --output figures/ --metric ari
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from experiments.stats import (
    EUCLIDEAN,
    aggregate,
    average_ranks,
)
from src.utils import read_jsonl, setup_logging

log = logging.getLogger("figures")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save(fig, path: Path, transparent: bool = False, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", transparent=transparent)
    plt.close(fig)
    log.info("wrote %s", path)


# ---------- helpers ----------


def _means_grid(rows, metric: str, denoise: bool) -> tuple[list[str], list[str], np.ndarray]:
    """Build a (geometries x datasets) matrix of mean metric values."""
    agg = aggregate(rows, metric=metric)
    geometries = sorted({g for (g, _, d) in agg if d == denoise})
    datasets = sorted({ds for (_, ds, d) in agg if d == denoise})
    grid = np.full((len(geometries), len(datasets)), np.nan)
    for i, g in enumerate(geometries):
        for j, ds in enumerate(datasets):
            entry = agg.get((g, ds, denoise))
            if entry is not None:
                grid[i, j] = entry["mean"]
    return geometries, datasets, grid


def _annotate_heatmap(ax, grid, fmt="{:.2f}"):
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if v < grid[np.isfinite(grid)].mean() else "black",
                        fontsize=8)


# ---------- figures ----------


def figure_a_heatmap(rows, metric: str, output: Path, transparent: bool) -> None:
    geometries_r, datasets_r, raw_grid = _means_grid(rows, metric, denoise=False)
    geometries_d, datasets_d, den_grid = _means_grid(rows, metric, denoise=True)

    if raw_grid.size == 0 and den_grid.size == 0:
        log.warning("no data for figure A")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cmap = "viridis"
    vmin = np.nanmin([raw_grid.min() if raw_grid.size else 0,
                      den_grid.min() if den_grid.size else 0])
    vmax = np.nanmax([raw_grid.max() if raw_grid.size else 1,
                      den_grid.max() if den_grid.size else 1])

    for ax, (geos, dsets, grid, title) in zip(
        axes,
        [
            (geometries_r, datasets_r, raw_grid, f"{metric.upper()} - raw"),
            (geometries_d, datasets_d, den_grid, f"{metric.upper()} - denoised"),
        ],
    ):
        if grid.size == 0:
            ax.set_title(title + " (no data)")
            ax.axis("off")
            continue
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(dsets)))
        ax.set_xticklabels(dsets, rotation=45, ha="right")
        ax.set_yticks(range(len(geos)))
        ax.set_yticklabels(geos)
        ax.set_title(title)
        _annotate_heatmap(ax, grid)
        plt.colorbar(im, ax=ax, fraction=0.04)

    fig.suptitle(f"{metric.upper()} by geometry x dataset")
    fig.tight_layout()
    _save(fig, output / "a_nmi_heatmap.png", transparent=transparent)


def figure_b_per_dataset_bars(rows, metric: str, output: Path, transparent: bool) -> None:
    agg = aggregate(rows, metric=metric)
    # Just the raw condition for clarity
    cells = {(g, ds): e for (g, ds, d), e in agg.items() if d is False}
    geometries = sorted({g for g, _ in cells})
    datasets = sorted({ds for _, ds in cells})

    if not datasets or not geometries:
        log.warning("no data for figure B")
        return

    n_cols = 3
    n_rows = (len(datasets) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5 * n_cols, 3.5 * n_rows),
                              squeeze=False)
    for idx, ds in enumerate(datasets):
        ax = axes[idx // n_cols][idx % n_cols]
        means = []
        stds = []
        present = []
        for g in geometries:
            entry = cells.get((g, ds))
            if entry is None:
                continue
            present.append(g)
            means.append(entry["mean"])
            stds.append(entry["std"])
        x = np.arange(len(present))
        ax.bar(x, means, yerr=stds, capsize=3, color="steelblue", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(present, rotation=30, ha="right")
        ax.set_title(ds)
        ax.set_ylabel(metric.upper())
        ax.grid(axis="y", alpha=0.3)
    # blank unused panels
    for idx in range(len(datasets), n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")

    fig.suptitle(f"Per-dataset {metric.upper()} (raw condition, error bars = seed std)")
    fig.tight_layout()
    _save(fig, output / "b_per_dataset_bars.png", transparent=transparent)


def figure_c_denoising_gain(rows, metric: str, output: Path, transparent: bool) -> None:
    agg = aggregate(rows, metric=metric)
    geometries = sorted({g for (g, _, _) in agg})
    datasets = sorted({ds for (_, ds, _) in agg})
    grid = np.full((len(geometries), len(datasets)), np.nan)
    for i, g in enumerate(geometries):
        for j, ds in enumerate(datasets):
            raw = agg.get((g, ds, False))
            den = agg.get((g, ds, True))
            if raw is not None and den is not None:
                grid[i, j] = den["mean"] - raw["mean"]

    if not np.any(np.isfinite(grid)):
        log.warning("no data for figure C (no paired raw+denoised cells)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    abs_max = np.nanmax(np.abs(grid))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max, aspect="auto")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=45, ha="right")
    ax.set_yticks(range(len(geometries)))
    ax.set_yticklabels(geometries)
    ax.set_title(f"Denoising gain (denoised - raw) on {metric.upper()}")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=8, color="black")
    plt.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    _save(fig, output / "c_denoising_gain.png", transparent=transparent)


def figure_d_distortion_vs_gain(rows, metric: str, output: Path, transparent: bool) -> None:
    """Scatter: x = distortion (mean abs rel err), y = gain over Euclidean
    on the same (dataset, denoise, seed). One point per non-Euclidean run."""
    # Index Euclidean baselines by (dataset, denoise, seed)
    eucl_lookup = {}
    for r in rows:
        from experiments.stats import _filter_geometry
        if _filter_geometry(r["geometry"]) == EUCLIDEAN:
            eucl_lookup[(r["dataset"], bool(r["denoise"]), r["seed"])] = r[metric]
    xs, ys, colors_by_geom = [], [], {}
    cmap = plt.get_cmap("tab10")
    geom_order = []
    for r in rows:
        from experiments.stats import _filter_geometry
        g = _filter_geometry(r["geometry"])
        if g == EUCLIDEAN:
            continue
        key = (r["dataset"], bool(r["denoise"]), r["seed"])
        if key not in eucl_lookup:
            continue
        gain = r[metric] - eucl_lookup[key]
        d = r.get("distortion_mean_abs_rel_err")
        if d is None or not np.isfinite(d):
            continue
        if g not in colors_by_geom:
            colors_by_geom[g] = cmap(len(geom_order) % 10)
            geom_order.append(g)
        xs.append(d)
        ys.append(gain)

    if not xs:
        log.warning("no data for figure D")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    # Plot per-geometry so the legend works
    for g in geom_order:
        gx, gy = [], []
        for r in rows:
            from experiments.stats import _filter_geometry
            if _filter_geometry(r["geometry"]) != g:
                continue
            key = (r["dataset"], bool(r["denoise"]), r["seed"])
            if key not in eucl_lookup:
                continue
            d = r.get("distortion_mean_abs_rel_err")
            if d is None or not np.isfinite(d):
                continue
            gx.append(d)
            gy.append(r[metric] - eucl_lookup[key])
        ax.scatter(gx, gy, label=g, alpha=0.7, s=30, color=colors_by_geom[g])
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("distortion (mean abs rel err)")
    ax.set_ylabel(f"{metric.upper()} gain over Euclidean")
    ax.set_title("Distortion vs gain over Euclidean")
    ax.grid(alpha=0.3)
    ax.legend()
    # Add Pearson r in the corner
    if len(xs) > 2:
        r_val = np.corrcoef(xs, ys)[0, 1]
        ax.text(0.02, 0.98, f"Pearson r = {r_val:.2f}",
                transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    fig.tight_layout()
    _save(fig, output / "d_distortion_vs_gain.png", transparent=transparent)


def figure_e_gain_over_euclidean(rows, metric: str, output: Path, transparent: bool) -> None:
    """Per-geometry mean gain over Euclidean, averaged across all
    (dataset, denoise) cells."""
    eucl_means_by_cell = {}
    geom_means_by_cell = {}
    agg = aggregate(rows, metric=metric)
    for (g, ds, den), entry in agg.items():
        if g == EUCLIDEAN:
            eucl_means_by_cell[(ds, den)] = entry["mean"]
        else:
            geom_means_by_cell.setdefault(g, {})[(ds, den)] = entry["mean"]

    if not geom_means_by_cell or not eucl_means_by_cell:
        log.warning("no data for figure E")
        return

    geoms = sorted(geom_means_by_cell)
    means = []
    stds = []
    for g in geoms:
        cells = geom_means_by_cell[g]
        deltas = []
        for cell, val in cells.items():
            if cell in eucl_means_by_cell:
                deltas.append(val - eucl_means_by_cell[cell])
        if deltas:
            means.append(np.mean(deltas))
            stds.append(np.std(deltas, ddof=1) if len(deltas) > 1 else 0.0)
        else:
            means.append(0)
            stds.append(0)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(geoms))
    colors = ["steelblue" if m >= 0 else "indianred" for m in means]
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(geoms, rotation=30, ha="right")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel(f"{metric.upper()} - {metric.upper()}(euclidean)")
    ax.set_title(f"Mean gain over Euclidean, averaged across (dataset, denoise) cells")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, output / "e_gain_over_euclidean.png", transparent=transparent)


def figure_f_avg_rank(rows, metric: str, output: Path, transparent: bool) -> None:
    ranks = average_ranks(rows, metric=metric)
    if not ranks:
        log.warning("no data for figure F")
        return
    sorted_ranks = sorted(ranks.items(), key=lambda kv: kv[1]["avg_rank"])
    geoms = [g for g, _ in sorted_ranks]
    avg = [info["avg_rank"] for _, info in sorted_ranks]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(geoms))
    ax.bar(x, avg, color="steelblue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(geoms, rotation=30, ha="right")
    ax.set_ylabel("Average rank (lower = better)")
    ax.set_title(f"Average rank across (dataset, denoise) cells, metric={metric.upper()}")
    ax.grid(axis="y", alpha=0.3)
    for xi, v in zip(x, avg):
        ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    _save(fig, output / "f_avg_rank.png", transparent=transparent)


# ---------- main ----------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all six figures.")
    p.add_argument("--input", default="runs/results.jsonl")
    p.add_argument("--output", default="figures/")
    p.add_argument("--metric", default="nmi", choices=["nmi", "ari", "macro_f1"])
    p.add_argument(
        "--source", default=None,
        choices=["real", "mock", "mock_fallback", "real_only", "mock_only"],
        help="filter rows by data_source. See `python -m experiments.stats --help`",
    )
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)
    rows = read_jsonl(Path(args.input))
    log.info("loaded %d rows from %s", len(rows), args.input)
    if args.source is not None:
        from experiments.stats import filter_by_source
        before = len(rows)
        rows = filter_by_source(rows, args.source)
        log.info("source filter %s: kept %d/%d rows",
                 args.source, len(rows), before)
    if not rows:
        raise SystemExit(f"no rows in {args.input}")
    out = Path(args.output)
    _ensure_dir(out)
    figure_a_heatmap(rows, args.metric, out, args.transparent)
    figure_b_per_dataset_bars(rows, args.metric, out, args.transparent)
    figure_c_denoising_gain(rows, args.metric, out, args.transparent)
    figure_d_distortion_vs_gain(rows, args.metric, out, args.transparent)
    figure_e_gain_over_euclidean(rows, args.metric, out, args.transparent)
    figure_f_avg_rank(rows, args.metric, out, args.transparent)
    log.info("done; figures in %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
