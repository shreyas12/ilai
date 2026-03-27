"""Tests for analyzer."""

from ilai.core.analyzer import analyze_rag_optimization, analyze_text_optimization


def test_text_zero_reduction_identical() -> None:
    s = "hello world"
    r = analyze_text_optimization("system", s, s)
    assert r.token_reduction == 0
    assert r.token_reduction_pct == 0.0


def test_text_reduction() -> None:
    r = analyze_text_optimization("system", "a " * 50, "a")
    assert r.token_reduction >= 0


def test_rag_chunk_removal() -> None:
    r = analyze_rag_optimization(
        "rag",
        "p",
        "p",
        ["a", "b", "c"],
        ["a"],
        duplicate_items_removed=2,
    )
    assert r.chunks_removed == 2
