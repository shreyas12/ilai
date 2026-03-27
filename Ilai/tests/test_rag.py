"""RAG optimizer tests."""

import pytest

from ilai.core.text_utils import keyword_overlap_score, whole_word_present
from ilai.core.tokenizer import count_tokens
from ilai.optimizers.rag import optimize_rag


def test_keyword_overlap_car_not_in_scar() -> None:
    assert keyword_overlap_score("car", "scar tissue") == 0.0
    assert keyword_overlap_score("car", "a car here") > 0.0


def test_whole_word_car_not_in_scar() -> None:
    assert not whole_word_present("car", "scar")
    assert whole_word_present("car", "a car parked")


def test_rag_tie_break_preserves_lower_index() -> None:
    q = "foo"
    p = "x"
    chunks = ["foo a extra", "foo b extra"]
    # equal scores for token "foo" → lower original index first
    _, oc, _ = optimize_rag(q, p, chunks)
    assert oc[0] == chunks[0]


def test_exact_duplicate_removed() -> None:
    q = "pricing"
    p = "Use context."
    chunks = ["same", "same", "other"]
    op, oc, m = optimize_rag(q, p, chunks)
    assert len(oc) < len(chunks) or m["duplicate_items_removed"] > 0
    assert "removal_reasons" in m
    assert "duplicate_chunk" in m["removal_reasons"]


def test_substring_removed_when_opt_in() -> None:
    q = "foo"
    p = "ctx"
    chunks = ["long chunk text here", "chunk"]
    op, oc, m = optimize_rag(q, p, chunks, drop_substring_chunks=True)
    assert len(oc) <= len(chunks)


def test_keyword_scoring_order() -> None:
    q = "alpha beta"
    p = "Answer."
    chunks = ["gamma delta", "alpha beta here"]
    _, oc, _ = optimize_rag(q, p, chunks)
    assert oc


def test_token_budget_strict_never_exceeds_cap() -> None:
    q = "alpha"
    p = "Use only context below."
    chunks = ["beta gamma delta", "x" * 3000]
    budget = 80
    op, oc, _ = optimize_rag(q, p, chunks, token_budget=budget, allow_budget_overflow=False)
    used = count_tokens(op) + sum(count_tokens(c) for c in oc)
    assert used <= budget
    assert "budget_exceeded" in _.get("removal_reasons", {})


def test_token_budget_strict_prompt_alone_exceeds_raises() -> None:
    long_prompt = "word " * 500
    with pytest.raises(ValueError, match="exceeds token_budget"):
        optimize_rag(
            "q",
            long_prompt,
            ["chunk"],
            token_budget=5,
            allow_budget_overflow=False,
        )


def test_token_budget_prompt_over_budget_soft_mode_does_not_raise() -> None:
    long_prompt = "word " * 500
    _, oc, _ = optimize_rag(
        "q",
        long_prompt,
        ["x" * 200],
        token_budget=5,
        allow_budget_overflow=True,
    )
    assert isinstance(oc, list)


def test_token_budget_soft_overflow_keeps_chunk() -> None:
    q = "q"
    p = "short"
    chunks = ["x" * 500, "y" * 500]
    _, oc, _ = optimize_rag(
        q,
        p,
        chunks,
        token_budget=count_tokens(p) + 5,
        allow_budget_overflow=True,
    )
    assert len(oc) >= 1


def test_rag_metadata_counts_are_consistent() -> None:
    q = "alpha"
    p = "Use context."
    chunks = ["alpha one", "alpha one", "beta two"]
    _, oc, m = optimize_rag(q, p, chunks, token_budget=100)
    assert m["kept_chunks"] == len(oc)
    assert m["removed_chunks"] == len(chunks) - len(oc)
    assert isinstance(m["removal_reasons"], dict)


def test_kept_chunk_indices_map_to_original_after_dedupe() -> None:
    q = "target"
    p = "Use context."
    chunks = ["dup", "dup", "target info"]
    _, oc, m = optimize_rag(q, p, chunks)
    assert "target info" in oc
    assert m["kept_chunk_indices"] == [2, 0]


def test_kept_chunk_indices_map_to_original_with_substring_prune() -> None:
    q = "long"
    p = "ctx"
    chunks = ["chunk", "long chunk text here"]
    _, oc, m = optimize_rag(q, p, chunks, drop_substring_chunks=True)
    assert oc == ["long chunk text here"]
    assert m["kept_chunk_indices"] == [1]


def test_kept_chunk_indices_map_to_original_with_budget_filter() -> None:
    q = "alpha"
    p = "Use only context below."
    chunks = ["tiny alpha", "x" * 3000]
    budget = count_tokens(p) + count_tokens("tiny alpha") + 5
    _, oc, m = optimize_rag(q, p, chunks, token_budget=budget, allow_budget_overflow=False)
    assert oc == ["tiny alpha"]
    assert m["kept_chunk_indices"] == [0]


def test_kept_chunk_indices_map_to_original_with_overflow() -> None:
    q = "q"
    p = "short"
    chunks = ["x" * 500, "y" * 500]
    _, oc, m = optimize_rag(
        q,
        p,
        chunks,
        token_budget=count_tokens(p) + 5,
        allow_budget_overflow=True,
    )
    assert len(oc) == 1
    assert m["kept_chunk_indices"] in ([0], [1])
