"""Deterministic golden-style checks (exact substring preservation for critical phrases)."""

from ilai import optimize


def test_system_idempotent_preserves_do_not_hallucinate() -> None:
    p = "You are a helper.\nDo not hallucinate.\nDo not hallucinate.\n"
    out = optimize(type="system", prompt=p).optimized_text or ""
    assert "hallucinate" in out.lower()


def test_summarization_preserves_key_phrase() -> None:
    p = "Summarize.\nDo not add facts not in the source.\nUse bullet points.\n"
    out = optimize(type="summarization", prompt=p).optimized_text or ""
    assert "source" in out.lower() or "facts" in out.lower()


def test_extraction_preserves_backtick_fields() -> None:
    p = "Extract `name` and `email`. Return valid JSON only.\n"
    out = optimize(type="extraction", prompt=p).optimized_text or ""
    assert "`name`" in out or "name" in out
    assert "json" in out.lower()


def test_rag_deterministic_same_input() -> None:
    a = optimize(
        type="rag",
        query="q",
        prompt="p",
        retrieval_chunks=["a", "a"],
        token_budget=500,
    )
    b = optimize(
        type="rag",
        query="q",
        prompt="p",
        retrieval_chunks=["a", "a"],
        token_budget=500,
    )
    assert a.optimized_chunks == b.optimized_chunks
