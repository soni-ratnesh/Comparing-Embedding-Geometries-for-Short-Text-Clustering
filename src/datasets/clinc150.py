"""CLINC150: 150 intent classes (we use 50 in mock for speed). Mostly flat,
but some intents share verbs or nouns, creating mixed/partial structure.

Family: multi_class. Product geometry is expected to win on the mock.

The mock generates intents like "{verb} my {noun}" where verb and noun pools
have controlled overlap: each intent has its own preferred (verb, noun)
combinations, but verbs are sampled from groups (so several intents share a
verb-group). This is the "mostly flat with some shared components" structure
that the Product geometry should handle better than fixed-curvature ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import DatasetSpec, register


_TEMPLATES = [
    "{verb} my {noun}",
    "please {verb} the {noun}",
    "can you {verb} {noun}",
    "i need to {verb} a {noun}",
    "{verb} {noun} now",
    "how do i {verb} {noun}",
    "would you {verb} my {noun}",
    "let me {verb} the {noun}",
]


def _make_words(rng, n, prefix):
    return [f"{prefix}{i}" for i in range(n)]


def load_mock(seed, n=None):
    rng = np.random.default_rng(seed)
    n_classes = 50
    # Verb groups: 10 groups of 5 verbs each. Each intent picks a primary
    # verb group; nearby intents share groups, creating soft clusters.
    n_verb_groups = 10
    verb_groups = [
        _make_words(rng, 5, prefix=f"vg{g}_v")
        for g in range(n_verb_groups)
    ]
    # Noun groups: same idea, but smaller (5 groups of 8 nouns)
    n_noun_groups = 5
    noun_groups = [
        _make_words(rng, 8, prefix=f"ng{g}_n")
        for g in range(n_noun_groups)
    ]
    # Per-intent identifiers (very small pool, 3 unique tokens per intent)
    intent_specific = [
        _make_words(rng, 3, prefix=f"i{c}_x")
        for c in range(n_classes)
    ]

    # Assign each intent to a (verb_group, noun_group) combination
    intent_vg = [int(rng.integers(0, n_verb_groups)) for _ in range(n_classes)]
    intent_ng = [int(rng.integers(0, n_noun_groups)) for _ in range(n_classes)]

    per_class = (n // n_classes) if n is not None else 10  # default 500 total
    texts: list[str] = []
    labels: list[int] = []
    for cls in range(n_classes):
        verbs = verb_groups[intent_vg[cls]]
        nouns = noun_groups[intent_ng[cls]]
        specific = intent_specific[cls]
        for _ in range(per_class):
            template = rng.choice(_TEMPLATES)
            verb = rng.choice(verbs)
            noun = rng.choice(nouns)
            text = template.format(verb=verb, noun=noun)
            # Sprinkle in 1-2 intent-specific tokens to make the leaf
            # recoverable (otherwise intents sharing both groups are
            # indistinguishable)
            n_specific = int(rng.integers(1, 3))
            for _ in range(n_specific):
                text = text + " " + rng.choice(specific)
            texts.append(text)
            labels.append(cls)
    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    labels = [labels[i] for i in perm]
    return texts, labels, n_classes


def load(cache_dir, max_n=None):
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "clinc150.jsonl", "clinc150", max_n=max_n
    )


register(DatasetSpec(
    name="clinc150",
    family="multi_class",
    real_loader=load,
    mock_loader=load_mock,
))
