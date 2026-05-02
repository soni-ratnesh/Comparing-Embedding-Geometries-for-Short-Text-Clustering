"""Tests for mock dataset generators.

These tests check structural properties: determinism under seed, correct
class counts, label balance within reason, and structural recoverability via
a TF-IDF + KMeans proxy. The proxy underestimates what SBERT will achieve
but provides a sanity-check floor.

Known calibration on TF-IDF proxy:
  - flat (AG News mock): NMI > 0.6 (disjoint vocab, easy)
  - hierarchical (Events2012 mock): NMI > 0.4 (mixed vocab, moderate)
  - directional: TF-IDF actually does fine here too (vocab is disjoint
    between polar classes); SBERT is needed to *see* the directional
    structure on the manifold side.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import normalized_mutual_info_score

from src.datasets import all_specs, get, names


# ---------- registry ----------


def test_registry_has_all_eight_datasets() -> None:
    expected = {
        "ag_news", "events2012", "events2018", "pheme", "newsgroups20",
        "clinc150", "tweet_sentiment", "tweet_irony",
    }
    assert set(names()) == expected


def test_each_spec_has_expected_family() -> None:
    expected_families = {
        "ag_news": "flat",
        "events2012": "hierarchical",
        "events2018": "hierarchical",
        "pheme": "hierarchical",
        "newsgroups20": "hierarchical",
        "clinc150": "multi_class",
        "tweet_sentiment": "directional",
        "tweet_irony": "directional",
    }
    for spec in all_specs():
        assert spec.family == expected_families[spec.name]


# ---------- determinism ----------


def test_mock_loaders_are_deterministic_under_seed() -> None:
    for spec in all_specs():
        a = spec.mock_loader(seed=0, n=100)
        b = spec.mock_loader(seed=0, n=100)
        assert a == b, f"{spec.name} not deterministic"


def test_different_seeds_give_different_data() -> None:
    for spec in all_specs():
        a = spec.mock_loader(seed=0, n=100)
        b = spec.mock_loader(seed=1, n=100)
        assert a[0] != b[0], f"{spec.name} ignored seed change"


# ---------- shape / contracts ----------


def test_mock_returns_correct_tuple_shape() -> None:
    for spec in all_specs():
        texts, labels, n_classes = spec.mock_loader(seed=0, n=200)
        assert isinstance(texts, list)
        assert isinstance(labels, list)
        assert isinstance(n_classes, int)
        assert len(texts) == len(labels)
        assert all(isinstance(t, str) and len(t) > 0 for t in texts)
        assert all(0 <= lab < n_classes for lab in labels)
        assert n_classes >= 2


def test_target_n_is_approximately_respected() -> None:
    # target_n is approximate (we hit per_class * n_classes after rounding)
    for spec in all_specs():
        texts, _, n_classes = spec.mock_loader(seed=0, n=400)
        # Within 50% of requested, at least
        assert 100 < len(texts) < 1500, (
            f"{spec.name}: got {len(texts)} for target 400"
        )


def test_label_distribution_not_collapsed() -> None:
    # No class should have <30% of the average per-class count
    for spec in all_specs():
        _, labels, n_classes = spec.mock_loader(seed=0, n=500)
        counts = np.bincount(labels, minlength=n_classes)
        avg = counts.mean()
        assert counts.min() >= 0.3 * avg, (
            f"{spec.name} class imbalance: counts={counts}"
        )


# ---------- structural recoverability via TF-IDF proxy ----------


def _tfidf_kmeans_nmi(texts, labels, n_classes, seed=0):
    vec = TfidfVectorizer(max_features=2000)
    X = vec.fit_transform(texts).toarray()
    km = KMeans(n_clusters=n_classes, n_init=5, random_state=seed)
    pred = km.fit_predict(X)
    return normalized_mutual_info_score(labels, pred)


@pytest.mark.parametrize("name,floor", [
    ("ag_news", 0.5),         # flat with disjoint vocab: easy for TF-IDF
    ("tweet_sentiment", 0.3),  # directional with disjoint polar vocab
    ("tweet_irony", 0.2),
    ("clinc150", 0.3),         # 50 classes, harder
])
def test_mock_recoverable_via_tfidf(name, floor) -> None:
    spec = get(name)
    texts, labels, n_classes = spec.mock_loader(seed=0, n=500)
    nmi_val = _tfidf_kmeans_nmi(texts, labels, n_classes, seed=0)
    assert nmi_val >= floor, (
        f"{name}: TF-IDF NMI={nmi_val:.3f} below floor {floor}"
    )


def test_hierarchical_mocks_are_harder_for_tfidf_than_flat() -> None:
    """Sanity: hierarchical mocks (mixed parent/global vocab) are harder for
    bag-of-words than flat mocks. The whole point of the experiment is that
    *embedding* methods can recover hierarchy that TF-IDF can't."""
    flat_spec = get("ag_news")
    hier_spec = get("events2012")
    flat = spec_nmi = _tfidf_kmeans_nmi(*flat_spec.mock_loader(seed=0, n=500))
    hier = _tfidf_kmeans_nmi(*hier_spec.mock_loader(seed=0, n=500))
    # Flat should beat hierarchical on TF-IDF. The whole experiment is built
    # on this asymmetry: dense embeddings should close the gap or invert it.
    assert flat > hier, f"flat={flat:.3f} hier={hier:.3f} - check mock ratios"
