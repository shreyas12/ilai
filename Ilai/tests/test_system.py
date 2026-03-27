"""Tests for system optimizer."""

from ilai.optimizers.system import extract_system_constraints, optimize_system


def test_duplicate_style_removed() -> None:
    p = "Be concise.\nDo not be verbose.\nYou are a helper."
    out, meta = optimize_system(p)
    assert meta["duplicate_items_removed"] >= 1
    assert "concise" in out.lower() or "verbose" in out.lower() or "helper" in out.lower()


def test_single_line_duplicate_sentences_deduped() -> None:
    """Same instruction twice on one line should dedupe (sentence splitting → units)."""
    p = "Be concise. Be concise."
    out, meta = optimize_system(p)
    assert meta["duplicate_items_removed"] >= 1
    assert "concise" in out.lower()
    assert "be clear and concise" in out.lower()


def test_system_canonical_semantic_merge() -> None:
    p = (
        "Please be clear and concise.\n"
        "Ensure your answers are clear and concise.\n"
        "Do not be verbose.\n"
        "Do not make things up.\n"
        "Never hallucinate.\n"
        "If unsure, say you do not know.\n"
        "If you do not know, say so.\n"
    )
    out, meta = optimize_system(p)
    low = out.lower()
    assert "be clear and concise" in low
    assert "do not hallucinate or invent facts" in low
    assert "say when you are unsure" in low
    assert meta["duplicate_items_removed"] >= 3


def test_hallucination_preserved() -> None:
    p = "Do not hallucinate. Answer truthfully."
    out, _ = optimize_system(p)
    assert "hallucinate" in out.lower() or "do not" in out.lower()


def test_uncertainty_preserved() -> None:
    p = "If unsure, say you do not know."
    out, _ = optimize_system(p)
    assert "unsure" in out.lower() or "do not know" in out.lower()


def test_json_block_preserved() -> None:
    p = 'Return JSON.\n```json\n{"a":1}\n```'
    out, _ = optimize_system(p)
    assert '"a"' in out or "```" in out


def test_extract_constraints() -> None:
    d = extract_system_constraints("Never lie. If uncertain, admit it.")
    assert d["prohibitions"] or d["uncertainty"]
