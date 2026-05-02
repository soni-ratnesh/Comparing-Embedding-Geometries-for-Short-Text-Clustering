"""Shared utilities."""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger once. Safe to call multiple times."""
    root = logging.getLogger()
    if root.handlers:
        return  # already configured
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single record to a JSONL file. Creates parent dir if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


@contextmanager
def timed(name: str, log: logging.Logger | None = None):
    """Log how long a block takes."""
    log = log or logging.getLogger(__name__)
    start = time.perf_counter()
    yield
    log.info("%s took %.2fs", name, time.perf_counter() - start)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
