"""Tests for extraction optimizer."""

from ilai.optimizers.extraction import optimize_extraction


def test_field_list_preserved() -> None:
    p = 'Extract `name` and `email`. Return valid JSON.'
    out, _ = optimize_extraction(p)
    assert "name" in out
    assert "email" in out


def test_valid_json_instruction() -> None:
    p = "Return valid JSON only. No prose."
    out, _ = optimize_extraction(p)
    assert "json" in out.lower()


def test_no_guessing() -> None:
    p = "Do not guess. Do not infer missing values."
    out, _ = optimize_extraction(p)
    assert "guess" in out.lower() or "infer" in out.lower()


def test_duplicate_task_wording() -> None:
    p = "Extract fields.\nExtract the fields from the text.\n"
    out, meta = optimize_extraction(p)
    assert len(out) <= len(p) + 5


def test_single_line_duplicate_sentences_deduped() -> None:
    p = "Extract fields. Extract fields. Return valid JSON."
    out, meta = optimize_extraction(p)
    assert meta["duplicate_items_removed"] >= 1
    assert "json" in out.lower()
    assert "extract" in out.lower()


def test_extraction_canonical_semantic_merge() -> None:
    p = (
        "Extract fields: `name`, `email`.\n"
        "Return valid JSON.\n"
        "Output JSON only.\n"
        "Do not infer missing values.\n"
        "Do not guess.\n"
        "If missing, use null.\n"
    )
    out, meta = optimize_extraction(p)
    low = out.lower()
    assert "extract fields: `name`, `email`." in low
    assert "return valid json only" in low
    assert "do not infer or guess missing values" in low
    assert "if a required field is missing, return null" in low
    assert meta["duplicate_items_removed"] >= 2
