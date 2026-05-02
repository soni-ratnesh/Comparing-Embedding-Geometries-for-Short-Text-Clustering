"""Statistics over the JSONL results.

Three kinds of summary, all keyed off seed-pairing:

1. Aggregate table: for each (geometry, dataset, denoise) cell, mean and std
   of NMI / ARI / macro-F1 across seeds. Same for distortion stats.

2. Paired t-tests: for each (dataset, denoise) cell, find the best
   non-Euclidean geometry by mean NMI, then run a paired t-test (across
   seeds) vs Euclidean. Output: t-stat, p-value, mean delta, n_seeds.

3. Average rank: for each geometry, compute its average rank across (dataset,
   denoise) cells. Lower rank = better. Single number summary for "which
   geometry wins overall".

Usage:
    python -m experiments.stats --input runs/results.jsonl
    python -m experiments.stats --input runs/results.jsonl --metric ari
    python -m experiments.stats --input runs/results.jsonl --output runs/stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from src.utils import read_jsonl, setup_logging

log = logging.getLogger("stats")

DEFAULT_METRIC = "nmi"
EUCLIDEAN = "euclidean"


def _filter_geometry(name: str) -> str:
    """Strip parameter suffixes off geometry names for grouping.

    'mixed[kh=1.234,ks=0.567]' -> 'mixed'
    'product[hyperboloid+sphere+euclidean]' -> 'product'
    """
    if "[" in name:
        return name.split("[", 1)[0]
    return name


def aggregate(
    rows: list[dict], metric: str = DEFAULT_METRIC
) -> dict[tuple[str, str, bool], dict[str, Any]]:
    """For each (geometry, dataset, denoise), aggregate seeds.

    Returns dict keyed by (geometry, dataset, denoise) where each value is
    {mean, std, scores (per-seed), seeds, n}.
    """
    grouped: dict[tuple, list[tuple[int, float]]] = {}
    for r in rows:
        if metric not in r:
            continue
        v = r[metric]
        if v is None or not np.isfinite(v):
            continue
        key = (_filter_geometry(r["geometry"]), r["dataset"], bool(r["denoise"]))
        grouped.setdefault(key, []).append((r["seed"], float(v)))
    out = {}
    for key, pairs in grouped.items():
        # Sort by seed for deterministic ordering
        pairs.sort()
        seeds = [s for s, _ in pairs]
        scores = np.array([v for _, v in pairs])
        out[key] = {
            "mean": float(scores.mean()),
            "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
            "scores": scores.tolist(),
            "seeds": seeds,
            "n": len(scores),
        }
    return out


def paired_ttests(
    rows: list[dict], metric: str = DEFAULT_METRIC, baseline: str = EUCLIDEAN
) -> list[dict]:
    """For each (dataset, denoise), find the best non-baseline geometry by
    mean metric, then paired t-test vs baseline across seeds.

    Returns list of dicts: {dataset, denoise, baseline, best_other,
    baseline_mean, other_mean, mean_delta, t_stat, p_value, n_seeds}.
    """
    agg = aggregate(rows, metric=metric)
    # Group by (dataset, denoise)
    by_cell: dict[tuple[str, bool], dict[str, dict]] = {}
    for (geom, ds, den), entry in agg.items():
        by_cell.setdefault((ds, den), {})[geom] = entry
    results = []
    for (ds, den), geom_map in sorted(by_cell.items()):
        if baseline not in geom_map:
            log.warning("no baseline %s for %s denoise=%s; skipping",
                        baseline, ds, den)
            continue
        non_baseline = {g: e for g, e in geom_map.items() if g != baseline}
        if not non_baseline:
            continue
        # Best by mean metric
        best_geom = max(non_baseline, key=lambda g: non_baseline[g]["mean"])
        # Paired across seeds: only seeds present in BOTH baseline and best
        b_entries = dict(zip(geom_map[baseline]["seeds"], geom_map[baseline]["scores"]))
        o_entries = dict(zip(non_baseline[best_geom]["seeds"],
                             non_baseline[best_geom]["scores"]))
        common = sorted(set(b_entries) & set(o_entries))
        if len(common) < 2:
            log.warning("only %d common seeds for %s/%s vs %s; skipping t-test",
                        len(common), ds, baseline, best_geom)
            continue
        b = np.array([b_entries[s] for s in common])
        o = np.array([o_entries[s] for s in common])
        delta = o - b
        # Paired t-test
        t_res = sp_stats.ttest_rel(o, b)
        results.append({
            "dataset": ds,
            "denoise": den,
            "baseline": baseline,
            "best_other": best_geom,
            "baseline_mean": float(b.mean()),
            "other_mean": float(o.mean()),
            "mean_delta": float(delta.mean()),
            "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
            "t_stat": float(t_res.statistic),
            "p_value": float(t_res.pvalue),
            "n_seeds": len(common),
        })
    return results


def average_ranks(
    rows: list[dict], metric: str = DEFAULT_METRIC
) -> dict[str, dict[str, Any]]:
    """For each geometry, compute mean rank across (dataset, denoise) cells.

    Higher metric = better, so rank 1 = best. Ties get the average rank.

    Returns dict mapping geometry -> {avg_rank, ranks_by_cell, n_cells}.
    """
    agg = aggregate(rows, metric=metric)
    by_cell: dict[tuple[str, bool], dict[str, float]] = {}
    for (geom, ds, den), entry in agg.items():
        by_cell.setdefault((ds, den), {})[geom] = entry["mean"]
    geom_ranks: dict[str, list[tuple[tuple[str, bool], float]]] = {}
    for cell, geom_map in by_cell.items():
        geoms = list(geom_map.keys())
        means = np.array([geom_map[g] for g in geoms])
        # rankdata with method='average' gives ties the average rank.
        # rankdata ranks ASCENDING (smallest = rank 1), but we want largest = rank 1.
        ranks_asc = sp_stats.rankdata(means, method="average")
        ranks_desc = len(geoms) + 1 - ranks_asc
        for g, r in zip(geoms, ranks_desc):
            geom_ranks.setdefault(g, []).append((cell, float(r)))
    out = {}
    for g, lst in geom_ranks.items():
        ranks = np.array([r for _, r in lst])
        out[g] = {
            "avg_rank": float(ranks.mean()),
            "ranks_by_cell": {
                f"{ds}|denoise={den}": r for (ds, den), r in lst
            },
            "n_cells": len(lst),
        }
    return out


def summary_table(rows: list[dict], metric: str = DEFAULT_METRIC) -> str:
    """Build a printable summary table: rows = geometries, cols = datasets,
    cells = mean(metric) +/- std for the raw (non-denoised) condition."""
    agg = aggregate(rows, metric=metric)
    geometries = sorted({g for (g, _, _) in agg})
    datasets = sorted({ds for (_, ds, _) in agg})
    lines = []
    header = f"{'geometry':16s}" + "".join(f"{ds:>14s}" for ds in datasets)
    lines.append(header)
    lines.append("-" * len(header))
    for g in geometries:
        row = f"{g:16s}"
        for ds in datasets:
            entry = agg.get((g, ds, False))
            if entry is None:
                row += f"{'':>14s}"
            else:
                row += f"{entry['mean']:7.3f}+/-{entry['std']:.3f} "[:14]
        lines.append(row)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stats over JSONL results.")
    p.add_argument("--input", default="runs/results.jsonl")
    p.add_argument("--metric", default=DEFAULT_METRIC,
                   choices=["nmi", "ari", "macro_f1"])
    p.add_argument("--baseline", default=EUCLIDEAN)
    p.add_argument(
        "--source", default=None,
        choices=["real", "mock", "mock_fallback", "real_only", "mock_only"],
        help="filter rows by data_source. 'real_only' = real; "
             "'mock_only' = mock or mock_fallback. Default: keep everything.",
    )
    p.add_argument("--output", default=None,
                   help="optional JSON output for the full stats dump")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def filter_by_source(rows: list[dict], source: str | None) -> list[dict]:
    """Filter rows by data_source. Rows without data_source (older runs)
    are kept regardless. Returns a new list."""
    if source is None:
        return rows
    if source == "real_only":
        keep = {"real"}
    elif source == "mock_only":
        keep = {"mock", "mock_fallback"}
    else:
        keep = {source}
    return [r for r in rows if r.get("data_source", "real") in keep]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)
    rows = read_jsonl(Path(args.input))
    log.info("loaded %d rows from %s", len(rows), args.input)
    if args.source is not None:
        before = len(rows)
        rows = filter_by_source(rows, args.source)
        log.info("source filter %s: kept %d/%d rows", args.source, len(rows), before)
    if not rows:
        raise SystemExit(f"no rows in {args.input}")

    print(f"\n=== Summary table (metric={args.metric}, raw condition) ===\n")
    print(summary_table(rows, metric=args.metric))

    print(f"\n=== Paired t-tests (best non-{args.baseline} vs {args.baseline}) ===\n")
    tts = paired_ttests(rows, metric=args.metric, baseline=args.baseline)
    print(f"{'dataset':18s} {'denoise':>8s} {'baseline':>10s} "
          f"{'best_other':>14s} {'delta':>8s} {'t':>7s} {'p':>8s} {'n':>3s}")
    print("-" * 90)
    for r in tts:
        print(f"{r['dataset']:18s} {str(r['denoise']):>8s} "
              f"{r['baseline_mean']:10.3f} "
              f"{r['best_other'][:14]:>14s} "
              f"{r['mean_delta']:+8.3f} {r['t_stat']:7.2f} "
              f"{r['p_value']:8.4f} {r['n_seeds']:3d}")

    print(f"\n=== Average rank ({args.metric}, lower = better) ===\n")
    ranks = average_ranks(rows, metric=args.metric)
    sorted_ranks = sorted(ranks.items(), key=lambda kv: kv[1]["avg_rank"])
    print(f"{'geometry':16s} {'avg_rank':>10s} {'n_cells':>8s}")
    print("-" * 40)
    for g, info in sorted_ranks:
        print(f"{g:16s} {info['avg_rank']:10.3f} {info['n_cells']:8d}")

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump({
                "metric": args.metric,
                "baseline": args.baseline,
                "n_rows": len(rows),
                "aggregate": {
                    f"{g}|{ds}|denoise={den}": v
                    for (g, ds, den), v in aggregate(rows, args.metric).items()
                },
                "paired_ttests": tts,
                "average_ranks": ranks,
            }, f, indent=2)
        log.info("wrote stats dump to %s", out_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
