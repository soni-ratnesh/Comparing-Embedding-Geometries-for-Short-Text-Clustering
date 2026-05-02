"""Tests for the rule-based denoiser.

Each rule has its own focused test. Plus a few interaction tests for the
full pipeline applied in order.
"""

from __future__ import annotations

from src.denoisers import available, denoise


def test_registry_lists_both_denoisers() -> None:
    assert set(available()) == {"identity", "rule_based"}


def test_identity_passes_through() -> None:
    texts = ["Hello WORLD", "URL: http://example.com"]
    out = denoise(texts, "identity")
    assert out == texts


# ---------- individual rules ----------


def test_strips_http_urls() -> None:
    out = denoise(["check this http://example.com/foo today"], "rule_based")
    assert "http" not in out[0]
    assert "example.com" not in out[0]
    assert "check" in out[0] and "today" in out[0]


def test_strips_https_urls() -> None:
    out = denoise(["see https://docs.example.com/path?q=1 ok"], "rule_based")
    assert "https" not in out[0]
    assert "docs.example.com" not in out[0]


def test_strips_www_urls() -> None:
    out = denoise(["go to www.example.com now"], "rule_based")
    assert "www.example.com" not in out[0]


def test_strips_mentions_keeps_surrounding_text() -> None:
    out = denoise(["thanks @alice and @bob_smith for help"], "rule_based")
    assert "@alice" not in out[0]
    assert "@bob_smith" not in out[0]
    assert "alice" not in out[0]
    assert "thanks" in out[0] and "help" in out[0]


def test_strips_hashtag_symbol_but_keeps_word() -> None:
    out = denoise(["loved the #ChicagoMarathon today"], "rule_based")
    assert "#" not in out[0]
    # hashtag word is preserved (lowercased)
    assert "chicagomarathon" in out[0]


def test_collapses_repeated_characters() -> None:
    out = denoise(["sooooo cooool!!!!"], "rule_based")
    # sooooo -> soo, cooool -> cool (oo collapsed to oo, oo not extended), !!!! -> !!
    assert "soo " in out[0]
    assert "cool" in out[0]
    assert "!!" in out[0]
    assert "!!!" not in out[0]


def test_collapses_runs_to_double_not_single() -> None:
    # "need" should NOT lose a letter; only runs of >= 3 are collapsed
    out = denoise(["need to feel good"], "rule_based")
    assert "need" in out[0]
    assert "feel" in out[0]
    assert "good" in out[0]


def test_lowercases() -> None:
    out = denoise(["The QUICK Brown Fox"], "rule_based")
    assert out[0] == "the quick brown fox"


def test_unicode_normalization() -> None:
    # NFKC turns half-width to full-width and similar
    weird = "caf\u00e9"  # NFC composed e with acute
    decomposed = "cafe\u0301"  # NFD decomposed
    a = denoise([weird], "rule_based")
    b = denoise([decomposed], "rule_based")
    assert a == b


def test_collapses_whitespace() -> None:
    out = denoise(["hello    world\n\t  there"], "rule_based")
    assert out[0] == "hello world there"


def test_strips_leading_trailing_whitespace() -> None:
    out = denoise(["   hello world   "], "rule_based")
    assert out[0] == "hello world"


# ---------- interaction tests ----------


def test_full_pipeline_on_realistic_tweet() -> None:
    raw = "OMGGGG @nyt just posted https://nyti.ms/abc123 about #ClimateChange!!!! check it out"
    out = denoise([raw], "rule_based")[0]
    # No URLs, no mentions, no hashtag #, no excessive repeats, all lower
    assert "http" not in out
    assert "nyti.ms" not in out
    assert "@nyt" not in out
    assert "nyt" not in out  # mention stripped entirely
    assert "#" not in out
    assert "climatechange" in out
    assert "omgg" in out  # OMGGGG -> omgg (collapsed and lowered)
    assert "!!!!" not in out
    assert "!!" in out


def test_handles_empty_string() -> None:
    out = denoise([""], "rule_based")
    assert out == [""]


def test_handles_only_url() -> None:
    out = denoise(["https://example.com"], "rule_based")
    assert out[0] == ""


def test_handles_only_mention() -> None:
    out = denoise(["@alice"], "rule_based")
    assert out[0] == ""


def test_idempotent_when_already_clean() -> None:
    clean = "the quick brown fox jumps"
    a = denoise([clean], "rule_based")
    b = denoise(a, "rule_based")
    assert a == b


def test_preserves_text_count() -> None:
    texts = ["one", "two", "three", "four"]
    assert len(denoise(texts, "rule_based")) == 4


def test_unknown_denoiser_raises() -> None:
    import pytest
    with pytest.raises(KeyError):
        denoise(["x"], "no_such_denoiser")
