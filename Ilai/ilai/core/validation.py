"""Shared validation helpers for CLI and API boundaries."""

from __future__ import annotations


def validate_list_str(name: str, value: object) -> list[str]:
    """
    Require a list of strings (e.g. JSON array of strings).

    Rejects a bare str so ``list(str)`` cannot be mistaken for a list of chunks.
    """
    if isinstance(value, str):
        raise ValueError(
            f'{name} must be a JSON array of strings, not a string (use ["chunk1", "chunk2"])'
        )
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array, not {type(value).__name__}")
    out: list[str] = []
    for i, x in enumerate(value):
        if not isinstance(x, str):
            raise ValueError(f"{name}[{i}] must be a string, not {type(x).__name__}")
        out.append(x)
    return out
