"""Tests for tokenizer."""

from ilai.core.tokenizer import count_tokens


def test_count_tokens_empty() -> None:
    assert count_tokens("") == 0


def test_count_tokens_nonempty() -> None:
    assert count_tokens("hello world") >= 1
