"""Token counting: tiktoken when available, else whitespace-based estimate."""

from __future__ import annotations

import re

_encoding = None
_encoding_error: str | None = None


def _get_encoding():
    global _encoding, _encoding_error
    if _encoding is not None or _encoding_error is not None:
        return _encoding
    try:
        import tiktoken

        _encoding = tiktoken.get_encoding("cl100k_base")
    except Exception as e:  # noqa: BLE001 — fallback for any import/lookup failure
        _encoding_error = str(e)
        _encoding = None
    return _encoding


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base; fallback to ~words + punctuation estimate."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    # Approximate: whitespace-separated words + extra for non-space chars (roughly GPT-like)
    words = len(re.findall(r"\S+", text))
    extra = len(re.findall(r"[^\s\w]", text)) // 2
    return max(1, words + extra) if text.strip() else 0


def count_tokens_chunks(chunks: list[str]) -> int:
    return sum(count_tokens(c) for c in chunks)
