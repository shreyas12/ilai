"""Tests for summarization optimizer."""

from ilai.optimizers.summarization import optimize_summarization


def test_duplicate_concise() -> None:
    p = "Summarize concisely.\nKeep it brief.\nSummarize the text."
    out, meta = optimize_summarization(p)
    assert meta["duplicate_items_removed"] >= 0
    assert len(out) <= len(p) + 10


def test_single_line_duplicate_sentences_deduped() -> None:
    p = "Stay faithful to the source. Stay faithful to the source."
    out, meta = optimize_summarization(p)
    assert meta["duplicate_items_removed"] >= 1
    assert "faithful" in out.lower() or "source" in out.lower()


def test_preserve_key_points() -> None:
    p = "Do not omit important details. Keep key points."
    out, _ = optimize_summarization(p)
    assert "key" in out.lower() or "important" in out.lower()


def test_preserve_no_hallucination() -> None:
    p = "Do not add facts. Summarize faithfully."
    out, _ = optimize_summarization(p)
    assert "fact" in out.lower() or "faithful" in out.lower() or "not" in out.lower()


def test_preserve_bullet_format() -> None:
    p = "Use bullet points.\n- one per idea"
    out, _ = optimize_summarization(p)
    assert "bullet" in out.lower() or "-" in out


def test_summarization_canonical_semantic_merge() -> None:
    p = (
        "Summarize the document.\n"
        "Summarize concisely.\n"
        "Keep it brief.\n"
        "Do not add facts.\n"
        "Do not hallucinate.\n"
        "Keep key points.\n"
        "Do not omit important details.\n"
    )
    out, meta = optimize_summarization(p)
    low = out.lower()
    assert "summarize the source text" in low
    assert "stay faithful to the source; do not add facts" in low
    assert "keep key points and important details" in low
    assert meta["duplicate_items_removed"] >= 2
