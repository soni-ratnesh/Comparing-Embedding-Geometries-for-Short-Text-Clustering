"""Shared hierarchical mock generator.

Generates a synthetic tree-structured dataset: a tree of fixed depth with
random branching, where each leaf is a class. Each leaf has its own
vocabulary, each internal node has a vocabulary shared across its subtree,
and there is a global vocabulary shared across everything. Texts are
sampled by mixing words from these three pools at configurable ratios.

The structural shape (not the surface form) is what matters for the
experiment. With ratio_leaf=0.5 and good sentence embeddings:
  - bag-of-words clustering struggles (diluted leaf-specific signal)
  - dense embeddings cluster correctly (semantic similarity dominates)
  - hyperbolic geometries do better still (tree structure)

Vocabulary is generated synthetically as `tag_<id>` rather than English words
so the mock is language-independent and reproducible. SBERT will still produce
useful embeddings of these short tag-based texts because the order and
co-occurrence structure carries the signal.
"""

from __future__ import annotations

import numpy as np


def _make_vocab(rng: np.random.Generator, n_words: int, prefix: str) -> list[str]:
    return [f"{prefix}{i}" for i in range(n_words)]


def _build_tree(
    rng: np.random.Generator,
    depth: int,
    branching_min: int,
    branching_max: int,
) -> list[list[int]]:
    """Build a tree as a list of paths from root to leaf.

    Each path is a list of node ids (one per level). Node ids are unique
    across the whole tree.
    """
    next_id = [0]

    def fresh_id() -> int:
        i = next_id[0]
        next_id[0] += 1
        return i

    def expand(level: int, prefix: list[int]) -> list[list[int]]:
        if level == depth:
            return [prefix]
        b = int(rng.integers(branching_min, branching_max + 1))
        out: list[list[int]] = []
        for _ in range(b):
            child_id = fresh_id()
            out.extend(expand(level + 1, prefix + [child_id]))
        return out

    root = fresh_id()
    return expand(1, [root])


def generate_hierarchical_mock(
    seed: int,
    depth: int = 3,
    branching_min: int = 4,
    branching_max: int = 6,
    per_leaf_min: int = 30,
    per_leaf_max: int = 100,
    target_n: int | None = None,
    ratio_leaf: float = 0.5,
    ratio_parent: float = 0.3,
    ratio_global: float = 0.2,
    words_per_doc: int = 12,
    leaf_vocab_size: int = 20,
    parent_vocab_size: int = 15,
    global_vocab_size: int = 30,
) -> tuple[list[str], list[int], int]:
    """Generate hierarchical mock dataset. Returns (texts, labels, n_classes)."""
    if not np.isclose(ratio_leaf + ratio_parent + ratio_global, 1.0):
        raise ValueError(
            f"ratios must sum to 1, got {ratio_leaf + ratio_parent + ratio_global}"
        )
    rng = np.random.default_rng(seed)
    paths = _build_tree(rng, depth, branching_min, branching_max)
    n_classes = len(paths)

    # Build vocabularies. Every node id gets its own vocab. Global vocab is shared.
    all_node_ids = set()
    for p in paths:
        all_node_ids.update(p)
    node_vocabs: dict[int, list[str]] = {}
    for node_id in all_node_ids:
        # Leaves get larger vocabularies than parents
        size = leaf_vocab_size if any(p[-1] == node_id for p in paths) else parent_vocab_size
        node_vocabs[node_id] = _make_vocab(rng, size, prefix=f"n{node_id}_")
    global_vocab = _make_vocab(rng, global_vocab_size, prefix="g_")

    # If target_n given, scale per-leaf docs to land near it
    if target_n is not None:
        per_leaf = max(5, target_n // n_classes)
        per_leaf_min = per_leaf_max = per_leaf

    texts: list[str] = []
    labels: list[int] = []
    for leaf_idx, path in enumerate(paths):
        leaf_id = path[-1]
        # Ancestor ids contributing to "parent" pool: all of path except the leaf
        ancestor_ids = path[:-1]
        leaf_vocab = node_vocabs[leaf_id]
        parent_pool: list[str] = []
        for aid in ancestor_ids:
            parent_pool.extend(node_vocabs[aid])
        n_docs = int(rng.integers(per_leaf_min, per_leaf_max + 1))
        for _ in range(n_docs):
            words: list[str] = []
            for _ in range(words_per_doc):
                u = rng.random()
                if u < ratio_leaf:
                    words.append(rng.choice(leaf_vocab))
                elif u < ratio_leaf + ratio_parent:
                    if parent_pool:
                        words.append(rng.choice(parent_pool))
                    else:
                        words.append(rng.choice(leaf_vocab))
                else:
                    words.append(rng.choice(global_vocab))
            texts.append(" ".join(words))
            labels.append(leaf_idx)

    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    labels = [labels[i] for i in perm]
    return texts, labels, n_classes
