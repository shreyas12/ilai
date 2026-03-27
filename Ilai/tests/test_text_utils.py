"""Tests for ilai.core.text_utils."""

import pytest

from ilai.core import text_utils as tu


def test_normalize_whitespace() -> None:
    assert tu.normalize_whitespace("  a   b  \n  c  ") == "a b\nc"


def test_dedupe_preserve_order() -> None:
    assert tu.dedupe_preserve_order(["a", "b", "a", "c"]) == ["a", "b", "c"]


def test_canonicalize_for_match() -> None:
    assert tu.canonicalize_for_match("Hello, World!") == "hello world"


def test_keyword_overlap_score() -> None:
    assert tu.keyword_overlap_score("foo bar", "foo baz bar") > 0
    assert tu.keyword_overlap_score("", "x") == 0.0


def test_has_negation() -> None:
    assert tu.has_negation("Do not lie.")
    assert not tu.has_negation("Always be helpful.")


def test_is_probably_json_or_schema_block() -> None:
    assert tu.is_probably_json_or_schema_block('{"a": 1}')
    assert tu.is_probably_json_or_schema_block("```json\n{}\n```")
    assert not tu.is_probably_json_or_schema_block("plain text")


def test_split_preserves_fence() -> None:
    t = "Intro line.\n```json\n{\"x\":1}\n```\nTail."
    units = tu.split_instruction_units(t)
    assert any("```" in u for u in units) or any("{" in u for u in units)


def test_split_single_line_duplicate_sentences_are_separate_units() -> None:
    """Same-line sentences become separate units so optimizers can dedupe them."""
    units = tu.split_instruction_units("Be concise. Be concise.")
    assert len(units) >= 2
    assert "Be concise" in units[0] or "concise" in units[0].lower()
