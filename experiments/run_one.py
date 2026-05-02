"""Run a single (geometry, dataset, seed, denoise) configuration.

Usage:
    python -m experiments.run_one --geometry poincare --dataset events2012 --seed 0
    python -m experiments.run_one --geometry euclidean --dataset ag_news --seed 0 --real
    python -m experiments.run_one --geometry sphere --dataset tweet_sentiment \\
        --seed 1 --denoise --encoder sbert --manifold-dim 32

Writes the result as a single line to runs/results.jsonl by default.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.datasets import get as get_dataset
from src.pipeline import run_pipeline
from src.utils import append_jsonl, setup_logging, timed

log = logging.getLogger("run_one")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run one (geometry, dataset, seed) configuration."
    )
    p.add_argument("--geometry", required=True,
                   help="euclidean | poincare | hyperboloid | sphere | product | mixed")
    p.add_argument("--dataset", required=True,
                   help="dataset name (see src.datasets registry)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--denoise", action="store_true",
                   help="use rule_based denoiser instead of identity")
    p.add_argument("--real", action="store_true",
                   help="use real dataset (default: mock). Real datasets "
                        "require running prepare_data first.")
    p.add_argument("--encoder", default="sbert",
                   help="sbert | mock (default: sbert)")
    p.add_argument("--manifold-dim", type=int, default=30,
                   help="intrinsic dim. Must divide 3 for product/mixed.")
    p.add_argument("--n-samples", type=int, default=500,
                   help="dataset size cap (mock: target_n; real: max_n)")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output", default="runs/results.jsonl",
                   help="where to append the result line")
    p.add_argument("--no-write", action="store_true",
                   help="don't write to JSONL, just print result")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)

    spec = get_dataset(args.dataset)
    source = "mock"
    if args.real:
        if spec.real_loader is None:
            raise SystemExit(
                f"dataset {args.dataset!r} has no real loader registered"
            )
        with timed(f"loading real {args.dataset}", log):
            try:
                texts, labels, n_classes = spec.real_loader(
                    cache_dir=args.data_dir, max_n=args.n_samples
                )
                source = "real"
            except FileNotFoundError as e:
                log.warning(
                    "%s real cache missing; falling back to MOCK data. (%s)",
                    args.dataset, e,
                )
                texts, labels, n_classes = spec.mock_loader(
                    seed=args.seed, n=args.n_samples
                )
                source = "mock_fallback"
    else:
        with timed(f"loading mock {args.dataset}", log):
            texts, labels, n_classes = spec.mock_loader(
                seed=args.seed, n=args.n_samples
            )
            source = "mock"

    log.info("dataset=%s  family=%s  n=%d  classes=%d  source=%s",
             args.dataset, spec.family, len(texts), n_classes, source)

    with timed(f"pipeline {args.geometry}/{args.dataset}/seed={args.seed}", log):
        rec = run_pipeline(
            texts=texts,
            labels=labels,
            geometry_name=args.geometry,
            dataset_name=args.dataset,
            encoder_name=args.encoder,
            denoiser_name="rule_based" if args.denoise else "identity",
            manifold_dim=args.manifold_dim,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
    rec["dataset_family"] = spec.family
    rec["data_source"] = source
    rec["real"] = (source == "real")

    log.info(
        "result: %s/%s seed=%d nmi=%.4f ari=%.4f f1=%.4f",
        rec["geometry"], rec["dataset"], rec["seed"],
        rec["nmi"], rec["ari"], rec["macro_f1"],
    )

    if not args.no_write:
        out_path = Path(args.output)
        append_jsonl(out_path, rec)
        log.info("appended to %s", out_path)
    else:
        # Print one-line JSON to stdout for piping
        import json
        print(json.dumps(rec))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
