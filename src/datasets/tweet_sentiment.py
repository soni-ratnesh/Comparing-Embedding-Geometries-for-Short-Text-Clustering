"""TweetEval Sentiment: 3-class polarity (positive, neutral, negative).
Family: directional. Sphere is expected to win on the mock.
"""

from __future__ import annotations

from pathlib import Path

from . import DatasetSpec, register
from ._directional_mock import generate_directional_mock


def load_mock(seed, n=None):
    return generate_directional_mock(
        seed=seed,
        n_classes=3,
        target_n=n,
        polar_ratio=0.4,
    )


def load(cache_dir, max_n=None):
    from ._real_loader import load_jsonl_dataset
    return load_jsonl_dataset(
        Path(cache_dir) / "tweet_sentiment.jsonl", "tweet_sentiment", max_n=max_n
    )


register(DatasetSpec(
    name="tweet_sentiment",
    family="directional",
    real_loader=load,
    mock_loader=load_mock,
))
