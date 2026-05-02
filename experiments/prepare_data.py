"""Prepare real datasets for the experiment.

Run this once to download and cache all real datasets. After this, the
inner experiment loop (run_all --real) does not need internet access.

Usage:
    python -m experiments.prepare_data                       # fetch all auto
    python -m experiments.prepare_data --datasets ag_news,clinc150
    python -m experiments.prepare_data --data-dir data

Datasets fetched automatically (require internet + the `datasets` package):
    - ag_news           : HuggingFace `ag_news`
    - clinc150          : HuggingFace `clinc_oos` (plus split, OOS class dropped)
    - tweet_sentiment   : HuggingFace `tweet_eval` config=sentiment
    - tweet_irony       : HuggingFace `tweet_eval` config=irony
    - newsgroups20      : sklearn (no `datasets` package needed)

Datasets that require manual download (gated or large):
    - events2012        : Stage data/events2012.jsonl manually.
                          Citation: McMinn, Moshfeghi & Jose (2013),
                          "Building a large-scale corpus for evaluating event
                          detection on Twitter", CIKM '13.
                          The original distribution requires emailing the
                          authors and hydrating tweet IDs against the Twitter
                          API (subject to Twitter ToS).
                          Each line: {"text": str, "label": int}
    - events2018        : Same shape, file data/events2018.jsonl.
                          Citation: Mazoyer et al. (2020), "A French Corpus
                          for Event Detection on Twitter", LREC 2020.
    - pheme             : Source: https://figshare.com/articles/dataset/PHEME_dataset_of_rumours_and_non-rumours/4010619
                          Stage as data/pheme.jsonl with same schema.

Cache format: JSONL (one {"text": str, "label": int} object per line). Chosen
over parquet because it has zero dependencies at load time and the cache size
is small enough that columnar storage isn't needed.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.utils import setup_logging

log = logging.getLogger("prepare_data")


# Datasets fetchable directly from public sources
AUTO_DATASETS = ["ag_news", "clinc150", "tweet_sentiment", "tweet_irony", "newsgroups20"]
# Datasets requiring manual staging
MANUAL_DATASETS = ["events2012", "events2018", "pheme"]


def _write_jsonl(rows, path: Path) -> None:
    """Write a list of {text, label} dicts as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps({"text": str(r["text"]), "label": int(r["label"])}))
            f.write("\n")


def _prepare_ag_news(data_dir: Path) -> None:
    out = data_dir / "ag_news.jsonl"
    if out.exists():
        log.info("ag_news already cached at %s", out)
        return
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "ag_news requires the `datasets` package. "
            "install with: pip install datasets"
        ) from e
    log.info("fetching ag_news from HuggingFace...")
    ds = load_dataset("ag_news", split="train")
    rows = [{"text": r["text"], "label": r["label"]} for r in ds]
    _write_jsonl(rows, out)
    log.info("wrote %d rows to %s", len(rows), out)


def _prepare_clinc150(data_dir: Path) -> None:
    out = data_dir / "clinc150.jsonl"
    if out.exists():
        log.info("clinc150 already cached at %s", out)
        return
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("clinc150 requires the `datasets` package.") from e
    log.info("fetching clinc150 from HuggingFace (clinc_oos/plus)...")
    ds = load_dataset("clinc_oos", "plus", split="train")
    # OOS class is label 42 in clinc_oos/plus; drop it for cluster eval.
    raw = [{"text": r["text"], "label": r["intent"]} for r in ds if r["intent"] != 42]
    # Re-index labels to be contiguous 0..149
    label_map = {old: new for new, old in enumerate(sorted({r["label"] for r in raw}))}
    rows = [{"text": r["text"], "label": label_map[r["label"]]} for r in raw]
    _write_jsonl(rows, out)
    log.info("wrote %d rows, %d classes to %s",
             len(rows), len(label_map), out)


def _prepare_tweet_eval(data_dir: Path, config: str, name: str) -> None:
    out = data_dir / f"{name}.jsonl"
    if out.exists():
        log.info("%s already cached at %s", name, out)
        return
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(f"{name} requires the `datasets` package.") from e
    log.info("fetching tweet_eval/%s from HuggingFace...", config)
    ds = load_dataset("tweet_eval", config, split="train")
    rows = [{"text": r["text"], "label": r["label"]} for r in ds]
    _write_jsonl(rows, out)
    n_classes = len({r["label"] for r in rows})
    log.info("wrote %d rows, %d classes to %s", len(rows), n_classes, out)


def _prepare_newsgroups20(data_dir: Path) -> None:
    """20 Newsgroups via sklearn. Fetches once and writes JSONL so the loader
    can be network-free."""
    out = data_dir / "newsgroups20.jsonl"
    if out.exists():
        log.info("newsgroups20 already cached at %s", out)
        return
    try:
        from sklearn.datasets import fetch_20newsgroups
    except ImportError as e:
        raise SystemExit("sklearn is required") from e
    log.info("fetching 20newsgroups via sklearn...")
    bunch = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes"),
        data_home=str(data_dir / "_sklearn_cache"),
    )
    # Truncate to short-text setting (matches what the mock generates)
    rows = [
        {"text": str(t)[:500], "label": int(lab)}
        for t, lab in zip(bunch.data, bunch.target.tolist())
    ]
    _write_jsonl(rows, out)
    log.info("wrote %d rows, %d classes to %s",
             len(rows), len(set(r["label"] for r in rows)), out)


def _check_manual(data_dir: Path, name: str) -> bool:
    """Verify that a manually-staged dataset is in place."""
    expected = data_dir / f"{name}.jsonl"
    if not expected.exists():
        log.warning(
            "%s NOT staged at %s. See `python -m experiments.prepare_data --help` "
            "for source URLs.", name, expected,
        )
        return False
    # Spot check that the file has the right schema on the first line.
    try:
        with expected.open() as f:
            first = f.readline().strip()
            if not first:
                log.error("%s exists but is empty", expected)
                return False
            obj = json.loads(first)
            if "text" not in obj or "label" not in obj:
                log.error("%s exists but first row is missing text/label "
                          "(got: %s)", expected, list(obj.keys()))
                return False
        # Count rows quickly
        with expected.open() as f:
            n = sum(1 for line in f if line.strip())
        log.info("%s ready: %d rows", name, n)
        return True
    except Exception as e:
        log.error("could not validate %s: %s", expected, e)
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare real datasets.")
    p.add_argument(
        "--datasets",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        help=(
            "comma-separated names. Default: all auto-fetchable. "
            f"Auto: {','.join(AUTO_DATASETS)}. "
            f"Manual: {','.join(MANUAL_DATASETS)}."
        ),
    )
    p.add_argument("--data-dir", default="data")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    targets = args.datasets if args.datasets else AUTO_DATASETS
    n_failed = 0
    for name in targets:
        try:
            if name == "ag_news":
                _prepare_ag_news(data_dir)
            elif name == "clinc150":
                _prepare_clinc150(data_dir)
            elif name == "tweet_sentiment":
                _prepare_tweet_eval(data_dir, "sentiment", "tweet_sentiment")
            elif name == "tweet_irony":
                _prepare_tweet_eval(data_dir, "irony", "tweet_irony")
            elif name == "newsgroups20":
                _prepare_newsgroups20(data_dir)
            elif name in MANUAL_DATASETS:
                if not _check_manual(data_dir, name):
                    n_failed += 1
            else:
                log.error("unknown dataset %r", name)
                n_failed += 1
        except SystemExit:
            raise
        except Exception as e:
            log.error("preparing %s failed: %s", name, e)
            n_failed += 1

    if n_failed > 0:
        log.warning("%d dataset(s) not ready. The pipeline will skip these "
                    "when run with --real.", n_failed)
    else:
        log.info("all datasets ready under %s", data_dir)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
