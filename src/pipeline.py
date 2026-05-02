"""The five-stage clustering pipeline.

  1. denoise  : raw texts -> cleaned texts
  2. encode   : cleaned texts -> dense embeddings (cached)
  3. project  : dense embeddings -> tangent vectors -> manifold points
  4. cluster  : manifold k-means with geodesic distance + Frechet means
  5. evaluate : NMI, ARI, macro-F1, distortion stats

run_pipeline returns a flat dict matching the JSONL schema.

Design notes:
  - The projection is a fixed Gaussian random map (seeded), not learned.
    This keeps the experiment about geometry. The Mixed-kappa geometry
    learns its own projection during a pretraining pass that overrides
    stage 3.
  - The exponential map is folded into manifold.project(): the linear map
    produces a tangent vector at the origin, then project() puts it on the
    manifold. For Euclidean these are the same operation; for Poincare the
    project() step applies the exp map.
  - All randomness is deterministic given (encoder hash, seed). Encoder is
    cached separately, so repeated runs only re-do steps 3-5.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.clustering.manifold_kmeans import manifold_kmeans
from src.denoisers import denoise as denoise_texts
from src.encoders import encode as encode_texts
from src.encoders import encoder_dim
from src.geometries import make_manifold
from src.geometries.base import Manifold
from src.metrics import ari, compute_distortion, macro_f1_with_hungarian, nmi
from src.utils import now_iso

log = logging.getLogger(__name__)


def _project(
    embeddings: NDArray[np.float64],
    manifold: Manifold,
    seed: int,
    scale: float = 1.0,
) -> NDArray[np.float64]:
    """Linear random projection from encoder space to manifold ambient space,
    then exponential map onto manifold via manifold.project().

    The scale factor controls how far from the origin the projected points
    land. Different geometries prefer different scales; for now we use 1.0
    after centering and L2-normalizing the linear-map output so downstream
    geometries work in a sensible regime.
    """
    rng = np.random.default_rng(seed)
    encoder_d = embeddings.shape[1]
    target_d = manifold.dim
    # JL-style Gaussian projection, normalized
    W = rng.standard_normal((encoder_d, target_d)) / np.sqrt(encoder_d)
    tangent = embeddings @ W  # (n, target_d)
    # Center and rescale so points sit in a reasonable neighborhood of origin
    tangent = tangent - tangent.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(tangent, axis=1, keepdims=True)
    median_norm = float(np.median(norms))
    if median_norm > 0:
        tangent = tangent / median_norm * scale
    return manifold.project(tangent)


def run_pipeline(
    texts: list[str],
    labels: list[int],
    geometry_name: str,
    dataset_name: str,
    encoder_name: str = "sbert",
    denoiser_name: str = "identity",
    manifold_dim: int = 32,
    k: int | None = None,
    seed: int = 0,
    cache_dir: str | Path | None = "cache",
    n_distortion_pairs: int = 5000,
) -> dict:
    """Run the five-stage pipeline. Returns a JSONL-ready record.

    `k` defaults to the number of distinct classes in `labels` (ground-truth
    k, per project decision 6).
    """
    if len(texts) != len(labels):
        raise ValueError(
            f"texts ({len(texts)}) and labels ({len(labels)}) length mismatch"
        )
    cache_path = Path(cache_dir) if cache_dir is not None else None

    # 1. denoise
    denoised = denoise_texts(texts, denoiser_name)

    # 2. encode
    embeddings = encode_texts(denoised, encoder_name, cache_dir=cache_path)
    if embeddings.shape[0] != len(denoised):
        raise RuntimeError(
            f"encoder returned {embeddings.shape[0]} rows for {len(denoised)} texts"
        )

    # 3. project. mixed has its own pretraining-based projection; all others
    # use the fixed Gaussian random projection then exponential map.
    if geometry_name == "mixed":
        from src.geometries.mixed import MixedManifold
        manifold, points = MixedManifold.from_pretraining(
            embeddings, dim=manifold_dim, seed=seed,
        )
    else:
        manifold = make_manifold(geometry_name, dim=manifold_dim)
        points = _project(embeddings, manifold, seed=seed)

    # 4. cluster
    labels_arr = np.asarray(labels, dtype=np.int64)
    n_classes = int(labels_arr.max()) + 1
    k_eff = k if k is not None else n_classes
    out = manifold_kmeans(manifold, points, k=k_eff, seed=seed)
    pred = out["labels"]

    # 5. evaluate
    nmi_val = nmi(labels_arr, pred)
    ari_val = ari(labels_arr, pred)
    f1_val = macro_f1_with_hungarian(labels_arr, pred)
    distortion = compute_distortion(
        embeddings, points, manifold, n_pairs=n_distortion_pairs, seed=seed
    )

    return {
        "timestamp": now_iso(),
        "geometry": manifold.name,
        "dataset": dataset_name,
        "denoise": denoiser_name != "identity",
        "denoiser": denoiser_name,
        "encoder": encoder_name,
        "seed": seed,
        "n_samples": len(texts),
        "n_samples_actual": int(len(texts)),
        "n_classes": n_classes,
        "manifold_dim": manifold_dim,
        "k": k_eff,
        "nmi": nmi_val,
        "ari": ari_val,
        "macro_f1": f1_val,
        "distortion_mean_abs_rel_err": distortion["distortion_mean_abs_rel_err"],
        "distortion_log_ratio_mean": distortion["distortion_log_ratio_mean"],
        "distortion_log_ratio_std": distortion["distortion_log_ratio_std"],
        "kmeans_inertia": float(out["inertia"]),
        "kmeans_n_iter": int(out["n_iter"]),
        # encoder dim recorded for downstream filtering
        "encoder_dim": int(encoder_dim(encoder_name)),
    }
