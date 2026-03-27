"""Shared result models for optimization, analysis, and verification."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AnalysisReport:
    """Token and chunk statistics for an optimization run."""

    type: str
    original_tokens: int
    optimized_tokens: int
    token_reduction: int
    token_reduction_pct: float
    chunks_removed: int | None
    duplicate_items_removed: int
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class VerificationReport:
    """Rule-based safety check result (no LLM)."""

    verdict: str  # SAFE, WARNING, RISKY
    missing_constraints: list[str] = field(default_factory=list)
    preserved_constraints: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    warning_categories: list[str] = field(default_factory=list)


@dataclass
class OptimizationResult:
    """Full outcome of optimize(...)."""

    type: str
    original_text: str | None
    optimized_text: str | None
    original_chunks: list[str] | None
    optimized_chunks: list[str] | None
    analysis: AnalysisReport
    verification: VerificationReport
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
