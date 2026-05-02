"""Shared directional (polar) mock generator.

For sentiment / irony / stance datasets where classes form an antipodal
structure: the embeddings of texts in opposite classes should sit roughly
on opposite sides of a meaningful direction.

We model this by giving each class a set of "polar" words shared with no
other class, plus a much larger "neutral" vocabulary shared across all
classes. The polar-to-neutral ratio controls separability. With ratio=0.4,
SBERT should embed positive and negative texts on roughly opposite sides
of the principal sentiment axis, which Sphere can exploit better than
Euclidean.
"""

from __future__ import annotations

import numpy as np


def _make_vocab(rng, n_words, prefix):
    return [f"{prefix}{i}" for i in range(n_words)]


def generate_directional_mock(
    seed: int,
    n_classes: int = 3,
    target_n: int | None = None,
    polar_ratio: float = 0.4,
    polar_vocab_size: int = 25,
    neutral_vocab_size: int = 80,
    words_per_doc: int = 10,
) -> tuple[list[str], list[int], int]:
    rng = np.random.default_rng(seed)
    polar_vocabs = [
        _make_vocab(rng, polar_vocab_size, prefix=f"pol{c}_")
        for c in range(n_classes)
    ]
    neutral_vocab = _make_vocab(rng, neutral_vocab_size, prefix="neu_")
    per_class = (target_n // n_classes) if target_n is not None else 150
    texts: list[str] = []
    labels: list[int] = []
    for cls in range(n_classes):
        for _ in range(per_class):
            words = []
            for _ in range(words_per_doc):
                if rng.random() < polar_ratio:
                    words.append(rng.choice(polar_vocabs[cls]))
                else:
                    words.append(rng.choice(neutral_vocab))
            texts.append(" ".join(words))
            labels.append(cls)
    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    labels = [labels[i] for i in perm]
    return texts, labels, n_classes
