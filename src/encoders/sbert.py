"""Sentence embedding encoders.

Two implementations, sharing a tiny interface:

  encode(texts: list[str], cache_dir: Path | None) -> ndarray (n, d)

  - sbert: loads `all-MiniLM-L6-v2` and encodes. Caches outputs by SHA-256 of
    (encoder_name, texts) under cache_dir. Fails clearly if the
    `sentence_transformers` package is missing.

  - mock: deterministic hashed-bag-of-words projection to a fixed-dimensional
    Gaussian space. No model download, no GPU, no internet. Useful for
    testing in restricted environments and for quick iteration. Following
    the no-silent-fallbacks rule, this is selected explicitly via
    `encoder='mock'` and never as a fallback.

Each encoder advertises a name and embedding dim. The pipeline records the
name in JSONL so results from different encoders are distinguishable.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_DIM = 384
MOCK_DIM = 128


def _texts_hash(encoder_name: str, texts: list[str]) -> str:
    h = hashlib.sha256()
    h.update(encoder_name.encode("utf-8"))
    h.update(b"\x00")
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


# ---------- SBERT encoder ----------


_sbert_model = None  # lazy-loaded singleton


def _get_sbert():
    global _sbert_model
    if _sbert_model is not None:
        return _sbert_model
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "sentence_transformers is required for the SBERT encoder. "
            "install with: pip install sentence-transformers. "
            "alternatively, use encoder='mock' for testing."
        ) from e
    log.info("loading SBERT model %s", SBERT_MODEL_NAME)
    _sbert_model = SentenceTransformer(SBERT_MODEL_NAME)
    return _sbert_model


def encode_sbert(
    texts: list[str], cache_dir: Path | None = None
) -> NDArray[np.float64]:
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _texts_hash("sbert", texts)
        cache_path = cache_dir / f"sbert_{key}.npy"
        if cache_path.exists():
            log.info("loading cached SBERT embeddings from %s", cache_path)
            return np.load(cache_path)
    model = _get_sbert()
    arr = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float64)
    if cache_dir is not None:
        np.save(cache_path, arr)
    return arr


# ---------- mock encoder ----------


def encode_mock(
    texts: list[str], cache_dir: Path | None = None, dim: int = MOCK_DIM
) -> NDArray[np.float64]:
    """Deterministic hashed-bag-of-words encoder.

    For each token, hash to a Gaussian vector via a fixed PRNG seeded by the
    token's hash, then sum and L2-normalize. Same text -> same embedding,
    always.

    This isn't a good encoder. It's a placeholder so the pipeline runs in
    environments without sentence-transformers. Real geometry comparisons
    require SBERT.
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _texts_hash(f"mock_{dim}", texts)
        cache_path = cache_dir / f"mock_{key}.npy"
        if cache_path.exists():
            return np.load(cache_path)
    out = np.zeros((len(texts), dim), dtype=np.float64)
    for i, text in enumerate(texts):
        for tok in text.split():
            # Stable per-token seed via blake2b
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            seed = int.from_bytes(h, "big") & 0x7FFFFFFF
            rng = np.random.default_rng(seed)
            out[i] += rng.standard_normal(dim)
        norm = np.linalg.norm(out[i])
        if norm > 0:
            out[i] /= norm
    if cache_dir is not None:
        np.save(cache_path, out)
    return out


# ---------- registry ----------


_ENCODERS = {
    "sbert": (encode_sbert, SBERT_DIM),
    "mock": (encode_mock, MOCK_DIM),
}


def encode(
    texts: list[str],
    encoder_name: str = "sbert",
    cache_dir: Path | None = None,
) -> NDArray[np.float64]:
    if encoder_name not in _ENCODERS:
        raise KeyError(
            f"unknown encoder {encoder_name!r}. options: {sorted(_ENCODERS)}"
        )
    fn, _ = _ENCODERS[encoder_name]
    return fn(texts, cache_dir=cache_dir)


def encoder_dim(encoder_name: str) -> int:
    if encoder_name not in _ENCODERS:
        raise KeyError(f"unknown encoder {encoder_name!r}")
    return _ENCODERS[encoder_name][1]


def available_encoders() -> list[str]:
    return sorted(_ENCODERS)
