"""Identity denoiser: pass texts through unchanged."""

from __future__ import annotations


def denoise(texts: list[str]) -> list[str]:
    return list(texts)
