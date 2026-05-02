"""Rule-based denoiser.

Pipeline (applied in order to each text):
  1. Unicode NFKC normalization (compatibility canonicalization)
  2. URL stripping (http://, https://, www.)
  3. @mention stripping
  4. Hashtag # stripping (keep the word)
  5. Repeated character collapse (sooooo -> soo, !!!! -> !!)
  6. Lowercase
  7. Whitespace collapse

No spelling correction (slow, language-dependent, noisy).
No stopword removal (SBERT handles function words fine).

These are pure-Python regex operations. No external dependencies.
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
# Collapse runs of length >= 3 down to 2 of the same character.
# We keep 2 not 1 because doubled letters in English are common (need, soon).
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_WS_RE = re.compile(r"\s+")


def _denoise_one(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(r"\1", text)  # keep the word, drop the #
    text = _REPEAT_RE.sub(r"\1\1", text)
    text = text.lower()
    text = _WS_RE.sub(" ", text).strip()
    return text


def denoise(texts: list[str]) -> list[str]:
    return [_denoise_one(t) for t in texts]
