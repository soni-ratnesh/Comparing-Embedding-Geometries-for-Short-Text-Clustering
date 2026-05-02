"""AG News: 4 broad news categories. Real loader uses the public dataset;
mock generates 4 classes with mostly-disjoint synthetic vocabularies and no
hierarchy or polarity.

Family: flat. Euclidean is expected to win on the mock variant.

The mock uses synthetic tag-style tokens (`flat<class>_<id>`) like the other
mocks rather than English words. This keeps the experiment testing structural
properties across datasets in a comparable way; surface English isn't what
the geometry comparison is about.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import DatasetSpec, register


def _make_vocab(rng, n, prefix):
    return [f"{prefix}{i}" for i in range(n)]


def load_mock(
    seed: int, n: int | None = None
) -> tuple[list[str], list[int], int]:
    """Generate a flat 4-class mock AG-News-like dataset.

    Each class has its own disjoint vocabulary plus a small shared global
    vocabulary. No hierarchy, no polarity. Euclidean should win here.
    """
    rng = np.random.default_rng(seed)
    n_classes = 4
    per_class_vocab_size = 30
    global_vocab_size = 15
    words_per_doc = 10
    class_vocabs = [
        _make_vocab(rng, per_class_vocab_size, prefix=f"flat{c}_")
        for c in range(n_classes)
    ]
    global_vocab = _make_vocab(rng, global_vocab_size, prefix="g_")
    per_class = (n // n_classes) if n is not None else 125
    # Class-specific words dominate (75%) since this is the easy/flat case
    ratio_class = 0.75
    texts: list[str] = []
    labels: list[int] = []
    for cls in range(n_classes):
        for _ in range(per_class):
            words = []
            for _ in range(words_per_doc):
                if rng.random() < ratio_class:
                    words.append(rng.choice(class_vocabs[cls]))
                else:
                    words.append(rng.choice(global_vocab))
            texts.append(" ".join(words))
            labels.append(cls)
    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    labels = [labels[i] for i in perm]
    return texts, labels, n_classes


def load(
    cache_dir: str | Path, max_n: int | None = None
) -> tuple[list[str], list[int], int]:
    """Real AG News loader. Caches a jsonl in cache_dir."""
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "ag_news.jsonl", "ag_news", max_n=max_n
    )


register(DatasetSpec(
    name="ag_news",
    family="flat",
    real_loader=load,
    mock_loader=load_mock,
))
