"""Conservative RAG prompt and chunk optimization."""

from __future__ import annotations

from ilai.core.text_utils import keyword_overlap_score
from ilai.core.tokenizer import count_tokens
from ilai.optimizers.system import optimize_system


def _normalize_chunk(c: str) -> str:
    return c.strip()


def _remove_substring_chunks(chunks: list[str]) -> tuple[list[str], int]:
    """Remove chunks that are strict substrings of another chunk (same normalized text)."""
    n = len(chunks)
    removed_idx: set[int] = set()
    for i in range(n):
        if i in removed_idx:
            continue
        for j in range(n):
            if i == j or j in removed_idx:
                continue
            a, b = chunks[i], chunks[j]
            if len(a) < len(b) and a and a in b:
                removed_idx.add(i)
                break
    out = [chunks[i] for i in range(n) if i not in removed_idx]
    return out, len(removed_idx)


def optimize_rag(
    query: str,
    prompt: str,
    retrieval_chunks: list[str],
    token_budget: int | None = None,
    *,
    allow_budget_overflow: bool = False,
    drop_substring_chunks: bool = False,
) -> tuple[str, list[str], dict]:
    """
    Optimize RAG prompt and retrieval chunks.

    ``token_budget`` (when set) is **strict** by default: the optimized prompt must fit
    within the budget, then kept chunks are added without exceeding the budget. If the
    optimized prompt alone exceeds ``token_budget`` and ``allow_budget_overflow`` is
    false, raises ``ValueError``. Set ``allow_budget_overflow=True`` for legacy behavior
    that may keep one best-scoring chunk even when it exceeds the budget.

    Returns:
        (optimized_prompt, optimized_chunks, metadata)

    Raises:
        ValueError: If ``token_budget`` is set, ``allow_budget_overflow`` is false, and the
        optimized prompt alone exceeds the budget (strict mode cannot admit chunks).
    """
    opt_prompt, meta_p = optimize_system(prompt)
    prompt_tokens = count_tokens(opt_prompt)
    if token_budget is not None and not allow_budget_overflow and prompt_tokens > token_budget:
        raise ValueError(
            f"optimized prompt uses {prompt_tokens} tokens, which exceeds token_budget ({token_budget}) "
            "with allow_budget_overflow=False; increase token_budget or set allow_budget_overflow=True"
        )
    notes: list[str] = list(meta_p.get("notes", []))
    dup_items = int(meta_p.get("duplicate_items_removed", 0))
    removal_reasons: dict[str, int] = {
        "duplicate_chunk": 0,
        "substring_removed": 0,
        "budget_exceeded": 0,
        "low_relevance": 0,
    }

    indexed_raw: list[tuple[int, str]] = []
    for orig_i, c in enumerate(retrieval_chunks):
        norm = _normalize_chunk(c)
        if norm:
            indexed_raw.append((orig_i, norm))

    seen_exact: set[str] = set()
    indexed_deduped: list[tuple[int, str]] = []
    for orig_i, ch in indexed_raw:
        if ch in seen_exact:
            removal_reasons["duplicate_chunk"] += 1
            continue
        seen_exact.add(ch)
        indexed_deduped.append((orig_i, ch))
    dup_items += max(0, len(indexed_raw) - len(indexed_deduped))

    if drop_substring_chunks:
        dedup_texts = [ch for _, ch in indexed_deduped]
        pruned_texts, sub_removed = _remove_substring_chunks(dedup_texts)
        if sub_removed:
            notes.append(f"removed {sub_removed} substring-dominated chunks")
            removal_reasons["substring_removed"] += sub_removed
        keep_set = set(pruned_texts)
        indexed_pruned = [(orig_i, ch) for orig_i, ch in indexed_deduped if ch in keep_set]
    else:
        indexed_pruned = indexed_deduped
        sub_removed = 0

    # Score by keyword overlap; tie-break by original input index (lower index first)
    scored: list[tuple[float, int, str]] = []
    for orig_i, ch in indexed_pruned:
        s = keyword_overlap_score(query, ch)
        scored.append((s, orig_i, ch))
    scored.sort(key=lambda x: (-x[0], x[1]))

    ordered = [t[2] for t in scored]
    kept_indices: list[int] = [t[1] for t in scored]

    if token_budget is not None and ordered:
        used = count_tokens(opt_prompt)
        selected: list[str] = []
        selected_idx: list[int] = []
        by_score = sorted(scored, key=lambda x: (-x[0], x[1]))
        for _, orig_i, ch in by_score:
            ct = count_tokens(ch)
            if used + ct <= token_budget:
                selected.append(ch)
                selected_idx.append(orig_i)
                used += ct
            else:
                removal_reasons["budget_exceeded"] += 1
                if keyword_overlap_score(query, ch) <= 0:
                    removal_reasons["low_relevance"] += 1
        if not selected and by_score and allow_budget_overflow:
            _s, oi, ch = by_score[0]
            selected = [ch]
            selected_idx = [oi]
            notes.append("token_budget overflow: kept single best chunk (allow_budget_overflow=True)")
        elif not selected and by_score:
            notes.append("strict token_budget: no chunk fit; dropped all chunks")
        ordered = selected
        kept_indices = selected_idx
        notes.append(f"token_budget={token_budget} (strict={not allow_budget_overflow})")

    total_chunks_removed = max(0, len(retrieval_chunks) - len(ordered))
    meta = {
        "duplicate_items_removed": dup_items,
        "chunks_removed": total_chunks_removed,
        "notes": notes,
        "kept_chunk_indices": kept_indices,
        "kept_chunks": len(ordered),
        "removed_chunks": total_chunks_removed,
        "removal_reasons": removal_reasons,
        "ordering_policy": "score_desc_then_original_index_asc",
    }
    return opt_prompt, ordered, meta
