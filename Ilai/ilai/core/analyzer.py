"""Build AnalysisReport from original vs optimized text or chunks."""

from __future__ import annotations

from ilai.core.models import AnalysisReport
from ilai.core.tokenizer import count_tokens, count_tokens_chunks


def _pct_reduction(original: int, optimized: int) -> tuple[int, float]:
    red = max(0, original - optimized)
    pct = (red / original * 100.0) if original > 0 else 0.0
    return red, pct


def analyze_text_optimization(
    type: str,
    original: str,
    optimized: str,
    duplicate_items_removed: int = 0,
    notes: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> AnalysisReport:
    """Token analysis for single-string optimizations (system, summarization, extraction)."""
    o_tok = count_tokens(original)
    p_tok = count_tokens(optimized)
    red, pct = _pct_reduction(o_tok, p_tok)
    return AnalysisReport(
        type=type,
        original_tokens=o_tok,
        optimized_tokens=p_tok,
        token_reduction=red,
        token_reduction_pct=round(pct, 4),
        chunks_removed=None,
        duplicate_items_removed=duplicate_items_removed,
        notes=list(notes or []),
        metadata=dict(metadata or {}),
    )


def analyze_rag_optimization(
    type: str,
    original_prompt: str,
    optimized_prompt: str,
    original_chunks: list[str],
    optimized_chunks: list[str],
    duplicate_items_removed: int = 0,
    notes: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> AnalysisReport:
    """Token analysis including prompt + all chunks."""
    orig_total = count_tokens(original_prompt) + count_tokens_chunks(original_chunks)
    opt_total = count_tokens(optimized_prompt) + count_tokens_chunks(optimized_chunks)
    red, pct = _pct_reduction(orig_total, opt_total)
    chunks_removed = max(0, len(original_chunks) - len(optimized_chunks))
    return AnalysisReport(
        type=type,
        original_tokens=orig_total,
        optimized_tokens=opt_total,
        token_reduction=red,
        token_reduction_pct=round(pct, 4),
        chunks_removed=chunks_removed,
        duplicate_items_removed=duplicate_items_removed,
        notes=list(notes or []),
        metadata=dict(metadata or {}),
    )
