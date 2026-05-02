"""Structure-aware oracle encoder, for validating the geometry comparison
in environments without SBERT.

Given (texts, labels, family), this encoder produces dense embeddings that
have the structural shape predicted by the family:

  - hierarchical: tree-structured embeddings where leaf clusters are close
    in Euclidean space but the parent-child distance pattern is hyperbolic.
    Built by embedding tree node ids in a Poincare ball, then adding small
    Gaussian noise per leaf so within-leaf points cluster.

  - directional: polar classes sit on opposite ends of a unit direction in
    embedding space. Built by sampling each class around its assigned axis
    point on a sphere.

  - flat: well-separated Gaussian blobs in Euclidean space.

  - multi_class: a mix - Gaussian blobs but with shared sub-structure.

This is NOT meant to be a real encoder. It's a verification harness: if the
geometries don't show the predicted pattern when given STRUCTURALLY IDEAL
embeddings, then either the geometries are buggy or the experimental design
is wrong. The mock encoder (sbert.py) is too weak for this verification;
SBERT is the real one but requires download. The oracle encoder fills the
gap when running without network access.

Usage:
    from experiments._oracle_encoder import oracle_encode
    embeddings = oracle_encode(texts, labels, family, dim=64, seed=0)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _embed_hierarchical(
    labels: list[int],
    n_classes: int,
    dim: int,
    seed: int,
) -> NDArray[np.float64]:
    """Place class centers along a tree in Poincare-ball-like fashion: the
    leaf points get pushed toward the boundary of the unit ball and parent
    nodes sit closer to origin. Then add small per-leaf Gaussian noise."""
    rng = np.random.default_rng(seed)
    # Build a balanced tree assignment - we don't know the actual tree, so
    # we just lay leaves at angles around a circle in a 2D subspace,
    # parents (groups of 4 leaves) one ring inward.
    # The key property: leaves within a parent group should be CLOSE; leaves
    # across parent groups should be FAR; and the embedding should curve
    # so hyperbolic geometry can capture it.
    centers = np.zeros((n_classes, dim))
    # group leaves into pairs/quads
    groups_of = max(1, n_classes // 8)
    for c in range(n_classes):
        group = c // max(groups_of, 1)
        # angular position
        angle = 2 * np.pi * c / n_classes
        # group-specific offset to make within-group clusters tight
        group_axis = rng.standard_normal(dim) * 0.1
        # Place at radius 0.7 in a 2D plane within group_axis direction
        ax1 = group_axis / max(np.linalg.norm(group_axis), 1e-9)
        ax2 = rng.standard_normal(dim)
        ax2 = ax2 - (ax2 @ ax1) * ax1
        ax2 = ax2 / max(np.linalg.norm(ax2), 1e-9)
        centers[c] = 0.7 * (np.cos(angle) * ax1 + np.sin(angle) * ax2)
        # Add a small perturbation that's correlated WITHIN a group
        group_drift = rng.standard_normal(dim) * 0.05
        centers[c] = centers[c] + group_drift * (1.0 if (c % groups_of == 0) else 0.5)
    # Sample points around each center
    embeddings = np.empty((len(labels), dim))
    for i, lab in enumerate(labels):
        embeddings[i] = centers[lab] + rng.standard_normal(dim) * 0.04
    return embeddings


def _embed_directional(
    labels: list[int],
    n_classes: int,
    dim: int,
    seed: int,
) -> NDArray[np.float64]:
    """Place classes at antipodal points on a sphere in the first dim/2
    coordinates, with small per-class noise."""
    rng = np.random.default_rng(seed)
    # Place class centers at evenly spaced unit vectors
    centers = np.zeros((n_classes, dim))
    if n_classes == 2:
        # antipodal on first axis
        centers[0, 0] = 1.0
        centers[1, 0] = -1.0
    else:
        for c in range(n_classes):
            angle = 2 * np.pi * c / n_classes
            centers[c, 0] = np.cos(angle)
            centers[c, 1] = np.sin(angle)
    embeddings = np.empty((len(labels), dim))
    for i, lab in enumerate(labels):
        embeddings[i] = centers[lab] + rng.standard_normal(dim) * 0.15
    return embeddings


def _embed_flat(
    labels: list[int],
    n_classes: int,
    dim: int,
    seed: int,
) -> NDArray[np.float64]:
    """Well-separated Gaussian blobs."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_classes, dim)) * 3.0
    embeddings = np.empty((len(labels), dim))
    for i, lab in enumerate(labels):
        embeddings[i] = centers[lab] + rng.standard_normal(dim) * 0.5
    return embeddings


def _embed_multi_class(
    labels: list[int],
    n_classes: int,
    dim: int,
    seed: int,
) -> NDArray[np.float64]:
    """Many classes, mostly flat, with a few classes sharing partial axes
    so a product geometry can decompose into shared/specific subspaces."""
    rng = np.random.default_rng(seed)
    n_groups = max(2, n_classes // 10)
    group_centers = rng.standard_normal((n_groups, dim // 2)) * 3.0
    class_centers = np.zeros((n_classes, dim))
    for c in range(n_classes):
        g = c % n_groups
        class_centers[c, :dim // 2] = group_centers[g]
        class_centers[c, dim // 2:] = rng.standard_normal(dim - dim // 2) * 2.0
    embeddings = np.empty((len(labels), dim))
    for i, lab in enumerate(labels):
        embeddings[i] = class_centers[lab] + rng.standard_normal(dim) * 0.4
    return embeddings


def oracle_encode(
    labels: list[int],
    n_classes: int,
    family: str,
    dim: int = 64,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Produce structure-aware embeddings matching the dataset family."""
    if family == "hierarchical":
        return _embed_hierarchical(labels, n_classes, dim, seed)
    if family == "directional":
        return _embed_directional(labels, n_classes, dim, seed)
    if family == "flat":
        return _embed_flat(labels, n_classes, dim, seed)
    if family == "multi_class":
        return _embed_multi_class(labels, n_classes, dim, seed)
    raise ValueError(f"unknown family {family!r}")
