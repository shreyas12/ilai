"""Shared deterministic helpers for optimizer constraint/dedupe flows."""

from __future__ import annotations

from ilai.core.text_utils import canonicalize_for_match


def dedupe_exact_and_normalized(units: list[str]) -> tuple[list[str], int]:
    """Remove exact and normalized duplicates while preserving first occurrence order."""
    seen_norm: set[str] = set()
    seen_exact: set[str] = set()
    out: list[str] = []
    removed = 0
    for u in units:
        if u in seen_exact:
            removed += 1
            continue
        seen_exact.add(u)
        n = canonicalize_for_match(u)
        if n in seen_norm and n:
            removed += 1
            continue
        seen_norm.add(n)
        out.append(u)
    return out, removed

