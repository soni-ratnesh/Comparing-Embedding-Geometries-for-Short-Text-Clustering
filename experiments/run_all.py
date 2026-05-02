"""Run the full experiment grid: geometries x datasets x denoise x seeds.

Usage:
    python -m experiments.run_all                   # full grid on mock
    python -m experiments.run_all --real            # full grid on real data
    python -m experiments.run_all \\
        --geometries poincare,euclidean \\
        --datasets events2012,pheme \\
        --seeds 0,1,2

Writes one JSONL line per run to --output (default runs/results.jsonl).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from src.datasets import get as get_dataset
from src.datasets import names as dataset_names
from src.geometries import available as available_geometries
from src.pipeline import run_pipeline
from src.utils import append_jsonl, setup_logging

log = logging.getLogger("run_all")


DEFAULT_GEOMETRIES = ["euclidean", "poincare", "hyperboloid",
                      "sphere", "product", "mixed"]
DEFAULT_DATASETS = ["ag_news", "events2012", "events2018", "pheme",
                    "newsgroups20", "clinc150", "tweet_sentiment", "tweet_irony"]
DEFAULT_SEEDS = [0, 1, 2]


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _csv_int(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the full geometry x dataset x denoise x seed grid."
    )
    p.add_argument("--geometries", type=_csv, default=None,
                   help=f"comma-separated. default: all {len(DEFAULT_GEOMETRIES)}")
    p.add_argument("--datasets", type=_csv, default=None,
                   help=f"comma-separated. default: all {len(DEFAULT_DATASETS)}")
    p.add_argument("--seeds", type=_csv_int, default=None,
                   help=f"comma-separated ints. default: {DEFAULT_SEEDS}")
    p.add_argument("--denoise-modes", type=_csv, default=None,
                   help="raw,denoised (default: both)")
    p.add_argument("--encoder", default="sbert",
                   help="sbert | mock (default sbert)")
    p.add_argument("--manifold-dim", type=int, default=30)
    p.add_argument("--n-samples", type=int, default=500,
                   help="cap; for mock: target n. For real: max_n.")
    p.add_argument("--real", action="store_true")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output", default="runs/results.jsonl")
    p.add_argument("--append", action="store_true",
                   help="append to existing output instead of starting fresh")
    p.add_argument("--limit", type=int, default=None,
                   help="cap on total runs (for smoke testing)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--continue-on-error", action="store_true",
                   help="log errors and keep going (default: bail on first failure)")
    return p.parse_args(argv)


def _resolve_args(args: argparse.Namespace) -> dict:
    geometries = args.geometries or DEFAULT_GEOMETRIES
    datasets = args.datasets or DEFAULT_DATASETS
    seeds = args.seeds if args.seeds is not None else DEFAULT_SEEDS

    if args.denoise_modes is None:
        denoise_modes = ["raw", "denoised"]
    else:
        denoise_modes = args.denoise_modes
    for mode in denoise_modes:
        if mode not in ("raw", "denoised"):
            raise SystemExit(f"unknown denoise mode {mode!r}")

    avail_geo = set(available_geometries())
    for g in geometries:
        if g not in avail_geo:
            raise SystemExit(
                f"unknown geometry {g!r}. options: {sorted(avail_geo)}"
            )
    avail_ds = set(dataset_names())
    for d in datasets:
        if d not in avail_ds:
            raise SystemExit(
                f"unknown dataset {d!r}. options: {sorted(avail_ds)}"
            )
    return {
        "geometries": geometries,
        "datasets": datasets,
        "seeds": seeds,
        "denoise_modes": denoise_modes,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)
    cfg = _resolve_args(args)

    out = Path(args.output)
    if not args.append and out.exists():
        log.info("removing existing %s (use --append to keep)", out)
        out.unlink()

    grid = [
        (geom, ds, mode, seed)
        for geom in cfg["geometries"]
        for ds in cfg["datasets"]
        for mode in cfg["denoise_modes"]
        for seed in cfg["seeds"]
    ]
    if args.limit is not None:
        grid = grid[:args.limit]
    n_total = len(grid)
    log.info("grid size: %d runs", n_total)

    # Cache datasets in memory keyed by (name, source, seed) so we don't
    # re-load the same data once per geometry x denoise. We also remember
    # which datasets fell back from real to mock so we only warn once.
    dataset_cache: dict[tuple, tuple] = {}
    fallback_warned: set[str] = set()

    def get_data(name: str, seed: int) -> tuple:
        """Load (texts, labels, n_classes) and return (spec, data, source).

        source is "real" if loaded from cache_dir, "mock" if loaded from the
        mock generator, or "mock_fallback" if --real was requested but the
        real cache was missing and we substituted mock for that dataset.
        """
        spec = get_dataset(name)
        if args.real:
            key = (name, "real", None)
            if key in dataset_cache:
                return spec, dataset_cache[key], "real"
            if spec.real_loader is None:
                raise SystemExit(f"{name!r} has no real loader")
            try:
                data = spec.real_loader(
                    cache_dir=args.data_dir, max_n=args.n_samples
                )
                dataset_cache[key] = data
                return spec, data, "real"
            except FileNotFoundError as e:
                # Real cache missing -> fall back to mock for this dataset.
                if name not in fallback_warned:
                    log.warning(
                        "%s real cache missing; falling back to MOCK data. "
                        "(%s)", name, e,
                    )
                    fallback_warned.add(name)
                # Drop through to mock loading below
        # mock path: each seed gives different data, so key includes seed
        source = "mock_fallback" if args.real else "mock"
        key = (name, source, seed)
        if key not in dataset_cache:
            dataset_cache[key] = spec.mock_loader(
                seed=seed, n=args.n_samples
            )
        return spec, dataset_cache[key], source

    n_done = 0
    n_failed = 0
    t_start = time.perf_counter()
    for i, (geom, ds, mode, seed) in enumerate(grid):
        spec, (texts, labels, _), source = get_data(ds, seed)
        denoise_flag = mode == "denoised"
        try:
            t0 = time.perf_counter()
            rec = run_pipeline(
                texts=texts,
                labels=labels,
                geometry_name=geom,
                dataset_name=ds,
                encoder_name=args.encoder,
                denoiser_name="rule_based" if denoise_flag else "identity",
                manifold_dim=args.manifold_dim,
                seed=seed,
                cache_dir=args.cache_dir,
            )
            dt = time.perf_counter() - t0
            rec["dataset_family"] = spec.family
            # Record the actual data source per row, not just the flag the
            # user passed at the CLI. This makes mock/real comparisons
            # filterable downstream.
            rec["data_source"] = source       # "real" | "mock" | "mock_fallback"
            rec["real"] = (source == "real")  # backward-compat boolean
            rec["wall_time_sec"] = dt
            append_jsonl(out, rec)
            n_done += 1
            log.info(
                "[%d/%d] %s/%s/%s/seed=%d source=%s -> nmi=%.3f t=%.1fs",
                i + 1, n_total, geom, ds, mode, seed, source, rec["nmi"], dt,
            )
        except Exception as e:
            n_failed += 1
            if args.continue_on_error:
                log.error("[%d/%d] %s/%s/%s/seed=%d FAILED: %s",
                          i + 1, n_total, geom, ds, mode, seed, e)
            else:
                log.error("[%d/%d] %s/%s/%s/seed=%d FAILED: %s",
                          i + 1, n_total, geom, ds, mode, seed, e)
                raise

    dt_total = time.perf_counter() - t_start
    log.info("done: %d/%d successful, %d failed, %.1fs total",
             n_done, n_total, n_failed, dt_total)
    if n_failed > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
