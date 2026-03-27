"""Public API: optimize, analyze, verify."""

from __future__ import annotations

from typing import Any

from ilai.core.analyzer import analyze_rag_optimization, analyze_text_optimization
from ilai.core.models import AnalysisReport, OptimizationResult, VerificationReport
from ilai.core.verifier import (
    verify_extraction,
    verify_rag,
    verify_summarization,
    verify_system,
)
from ilai.optimizers.extraction import optimize_extraction
from ilai.optimizers.rag import optimize_rag
from ilai.optimizers.summarization import optimize_summarization
from ilai.optimizers.system import optimize_system

SUPPORTED_TYPES = frozenset({"system", "rag", "summarization", "extraction"})

_TOKEN_BUDGET_MAX = 1_000_000_000


def _require(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def _expect_str(v: object, name: str) -> str:
    if not isinstance(v, str):
        raise TypeError(f"{name} must be str, not {type(v).__name__}")
    return v


def _expect_opt_int_budget(v: object, name: str) -> int | None:
    if v is None:
        return None
    if type(v) is bool:
        raise TypeError(f"{name} must be int or None, not bool")
    if not isinstance(v, int):
        raise TypeError(f"{name} must be int or None, not {type(v).__name__}")
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    if v > _TOKEN_BUDGET_MAX:
        raise ValueError(f"{name} exceeds maximum allowed value ({_TOKEN_BUDGET_MAX})")
    return v


def _expect_list_str(v: object, name: str) -> list[str]:
    if isinstance(v, str):
        raise TypeError(
            f"{name} must be a list of strings, not str (use a list, not a single string)"
        )
    if not isinstance(v, list):
        raise TypeError(f"{name} must be a list, not {type(v).__name__}")
    out: list[str] = []
    for i, x in enumerate(v):
        if not isinstance(x, str):
            raise TypeError(f"{name}[{i}] must be str, not {type(x).__name__}")
        out.append(x)
    return out


def _pop_str(kwargs: dict[str, Any], key: str, *, required: bool = True) -> str | None:
    if key not in kwargs:
        if required:
            raise ValueError(f"missing required argument: {key!r}")
        return None
    v = kwargs.pop(key)
    if v is None and required:
        raise ValueError(f"argument {key!r} must not be None")
    if required:
        return _expect_str(v, key)
    return None if v is None else _expect_str(v, key)


def _pop_list_str(kwargs: dict[str, Any], key: str, *, required: bool = True) -> list[str] | None:
    if key not in kwargs:
        if required:
            raise ValueError(f"missing required argument: {key!r}")
        return None
    v = kwargs.pop(key)
    if v is None and required:
        raise ValueError(f"argument {key!r} must not be None")
    if required:
        return _expect_list_str(v, key)
    return None if v is None else _expect_list_str(v, key)


def _pop_opt_int_budget(kwargs: dict[str, Any], key: str) -> int | None:
    v = kwargs.pop(key, None)
    return _expect_opt_int_budget(v, key)


def _pop_opt_bool(kwargs: dict[str, Any], key: str, *, default: bool = False) -> bool:
    v = kwargs.pop(key, default)
    if v is None:
        return default
    if type(v) is bool:
        return v
    raise TypeError(f"{key} must be bool, not {type(v).__name__}")


def _ensure_empty(kwargs: dict[str, Any]) -> None:
    if kwargs:
        raise ValueError(f"unexpected keyword arguments: {', '.join(sorted(kwargs))}")


def optimize(type: str, **kwargs: Any) -> OptimizationResult:
    """
    Optimize prompt text or RAG inputs.

    * ``system`` / ``summarization`` / ``extraction``: ``prompt=...``
    * ``rag``: ``query=...``, ``prompt=...``, ``retrieval_chunks=...``, optional ``token_budget=...``,
      optional ``allow_budget_overflow=False`` (strict: optimized prompt must fit the budget before
      chunks are added; if the optimized prompt alone exceeds ``token_budget``, raises ``ValueError``;
      soft mode may keep one best chunk over the cap),
      optional ``drop_substring_chunks=False`` (remove strict substring duplicates; default off)
    """
    t = type
    if not isinstance(t, str):
        raise TypeError(f"type must be str, not {t.__class__.__name__}")
    _require(t in SUPPORTED_TYPES, f"unsupported type: {t!r}; expected one of {sorted(SUPPORTED_TYPES)}")

    if t in {"system", "summarization", "extraction"}:
        prompt = _pop_str(kwargs, "prompt")
        _ensure_empty(kwargs)
        _require(prompt is not None, "prompt is required")
        notes: list[str] = []
        if t == "system":
            opt, meta = optimize_system(prompt)
            dup = int(meta.get("duplicate_items_removed", 0))
            notes.extend(str(x) for x in meta.get("notes", []))
            ver = verify_system(prompt, opt)
            analysis = analyze_text_optimization(t, prompt, opt, duplicate_items_removed=dup, notes=notes)
        elif t == "summarization":
            opt, meta = optimize_summarization(prompt)
            dup = int(meta.get("duplicate_items_removed", 0))
            notes.extend(str(x) for x in meta.get("notes", []))
            ver = verify_summarization(prompt, opt)
            analysis = analyze_text_optimization(t, prompt, opt, duplicate_items_removed=dup, notes=notes)
        else:
            opt, meta = optimize_extraction(prompt)
            dup = int(meta.get("duplicate_items_removed", 0))
            notes.extend(str(x) for x in meta.get("notes", []))
            ver = verify_extraction(prompt, opt)
            analysis = analyze_text_optimization(t, prompt, opt, duplicate_items_removed=dup, notes=notes)

        return OptimizationResult(
            type=t,
            original_text=prompt,
            optimized_text=opt,
            original_chunks=None,
            optimized_chunks=None,
            analysis=analysis,
            verification=ver,
            notes=notes,
            metadata={},
        )

    query = _pop_str(kwargs, "query")
    prompt = _pop_str(kwargs, "prompt")
    chunks = _pop_list_str(kwargs, "retrieval_chunks")
    token_budget = _pop_opt_int_budget(kwargs, "token_budget")
    allow_budget_overflow = _pop_opt_bool(kwargs, "allow_budget_overflow", default=False)
    drop_substring_chunks = _pop_opt_bool(kwargs, "drop_substring_chunks", default=False)
    _ensure_empty(kwargs)
    _require(query is not None and prompt is not None and chunks is not None, "query, prompt, retrieval_chunks required")

    opt_prompt, opt_chunks, meta = optimize_rag(
        query,
        prompt,
        chunks,
        token_budget=token_budget,
        allow_budget_overflow=allow_budget_overflow,
        drop_substring_chunks=drop_substring_chunks,
    )
    dup = int(meta.get("duplicate_items_removed", 0))
    notes = [str(x) for x in meta.get("notes", [])]
    ver = verify_rag(prompt, opt_prompt, chunks, opt_chunks, query)
    analysis = analyze_rag_optimization(
        t,
        prompt,
        opt_prompt,
        chunks,
        opt_chunks,
        duplicate_items_removed=dup,
        notes=notes,
        metadata={
            "kept_chunk_indices": list(meta.get("kept_chunk_indices", [])),
            "kept_chunks": int(meta.get("kept_chunks", len(opt_chunks))),
            "removed_chunks": int(meta.get("removed_chunks", max(0, len(chunks) - len(opt_chunks)))),
            "removal_reasons": dict(meta.get("removal_reasons", {})),
            "ordering_policy": str(meta.get("ordering_policy", "")),
        },
    )
    return OptimizationResult(
        type=t,
        original_text=prompt,
        optimized_text=opt_prompt,
        original_chunks=list(chunks),
        optimized_chunks=list(opt_chunks),
        analysis=analysis,
        verification=ver,
        notes=notes,
        metadata={
            "kept_chunk_indices": list(meta.get("kept_chunk_indices", [])),
            "kept_chunks": int(meta.get("kept_chunks", len(opt_chunks))),
            "removed_chunks": int(meta.get("removed_chunks", max(0, len(chunks) - len(opt_chunks)))),
            "removal_reasons": dict(meta.get("removal_reasons", {})),
            "ordering_policy": str(meta.get("ordering_policy", "")),
        },
    )


def analyze(type: str, **kwargs: Any) -> AnalysisReport:
    """Compute token statistics for an optimization."""
    t = type
    if not isinstance(t, str):
        raise TypeError(f"type must be str, not {t.__class__.__name__}")
    _require(t in SUPPORTED_TYPES, f"unsupported type: {t!r}; expected one of {sorted(SUPPORTED_TYPES)}")

    if t == "rag":
        _ = _pop_str(kwargs, "query", required=False)
        prompt = _pop_str(kwargs, "prompt")
        orig_chunks = _pop_list_str(kwargs, "retrieval_chunks")
        opt_text = _pop_str(kwargs, "optimized_text")
        opt_chunks = _pop_list_str(kwargs, "optimized_chunks")
        metadata = kwargs.pop("metadata", None)
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(f"metadata must be dict if provided, not {metadata.__class__.__name__}")
        _ensure_empty(kwargs)
        return analyze_rag_optimization(
            t,
            prompt or "",
            opt_text or "",
            orig_chunks or [],
            opt_chunks or [],
            duplicate_items_removed=0,
            notes=[],
            metadata=dict(metadata or {"recomputed_only": True}),
        )

    prompt = _pop_str(kwargs, "prompt")
    opt_text = _pop_str(kwargs, "optimized_text")
    _ensure_empty(kwargs)
    return analyze_text_optimization(t, prompt or "", opt_text or "", duplicate_items_removed=0, notes=[])


def verify(type: str, **kwargs: Any) -> VerificationReport:
    """Run pattern checks on original vs optimized (SAFE/WARNING/RISKY lint outcomes, not semantic safety)."""
    t = type
    if not isinstance(t, str):
        raise TypeError(f"type must be str, not {t.__class__.__name__}")
    _require(t in SUPPORTED_TYPES, f"unsupported type: {t!r}; expected one of {sorted(SUPPORTED_TYPES)}")

    if t == "system":
        original = _pop_str(kwargs, "original")
        optimized = _pop_str(kwargs, "optimized")
        _ensure_empty(kwargs)
        return verify_system(original or "", optimized or "")

    if t == "summarization":
        original = _pop_str(kwargs, "original")
        optimized = _pop_str(kwargs, "optimized")
        _ensure_empty(kwargs)
        return verify_summarization(original or "", optimized or "")

    if t == "extraction":
        original = _pop_str(kwargs, "original")
        optimized = _pop_str(kwargs, "optimized")
        _ensure_empty(kwargs)
        return verify_extraction(original or "", optimized or "")

    original_prompt = _pop_str(kwargs, "original_prompt")
    optimized_prompt = _pop_str(kwargs, "optimized_prompt")
    original_chunks = _pop_list_str(kwargs, "original_chunks")
    optimized_chunks = _pop_list_str(kwargs, "optimized_chunks")
    query = _pop_str(kwargs, "query")
    _ensure_empty(kwargs)
    return verify_rag(
        original_prompt or "",
        optimized_prompt or "",
        original_chunks or [],
        optimized_chunks or [],
        query or "",
    )
