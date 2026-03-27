"""Public API: types and validation."""

import pytest

from ilai import api


def test_unsupported_type() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        api.optimize(type="other", prompt="x")


def test_prompt_must_be_str() -> None:
    with pytest.raises(TypeError, match="prompt"):
        api.optimize(type="system", prompt=123)  # type: ignore[arg-type]


def test_retrieval_chunks_must_be_list_of_str() -> None:
    with pytest.raises(TypeError, match="retrieval_chunks"):
        api.optimize(
            type="rag",
            query="q",
            prompt="p",
            retrieval_chunks=[1, 2],  # type: ignore[list-item]
        )


def test_retrieval_chunks_must_not_be_plain_string() -> None:
    with pytest.raises(TypeError, match="list"):
        api.optimize(
            type="rag",
            query="q",
            prompt="p",
            retrieval_chunks="single string",  # type: ignore[arg-type]
        )


def test_token_budget_invalid() -> None:
    with pytest.raises(TypeError, match="token_budget"):
        api.optimize(type="rag", query="q", prompt="p", retrieval_chunks=["a"], token_budget="800")  # type: ignore[arg-type]


def test_token_budget_bool_rejected() -> None:
    with pytest.raises(TypeError, match="token_budget"):
        api.optimize(type="rag", query="q", prompt="p", retrieval_chunks=["a"], token_budget=True)  # type: ignore[arg-type]


def test_token_budget_negative() -> None:
    with pytest.raises(ValueError, match="token_budget"):
        api.optimize(type="rag", query="q", prompt="p", retrieval_chunks=["a"], token_budget=-1)


def test_unexpected_kwarg() -> None:
    with pytest.raises(ValueError, match="unexpected"):
        api.optimize(type="system", prompt="x", extra=1)  # type: ignore[call-arg]


def test_type_parameter_must_be_str() -> None:
    with pytest.raises(TypeError, match="type"):
        api.optimize(type=1, prompt="x")  # type: ignore[arg-type]


def test_system_optimize() -> None:
    r = api.optimize(type="system", prompt="You are a bot.\nBe concise.\nBe concise.")
    assert r.optimized_text
    assert r.analysis.original_tokens >= 0
    assert r.verification.verdict in {"SAFE", "WARNING", "RISKY"}


def test_analyze_system() -> None:
    r = api.analyze(type="system", prompt="aa", optimized_text="a")
    assert r.optimized_tokens <= r.original_tokens + 1


def test_rag_allow_budget_overflow_kwarg() -> None:
    r = api.optimize(
        type="rag",
        query="q",
        prompt="p",
        retrieval_chunks=["a"],
        token_budget=1,
        allow_budget_overflow=True,
    )
    assert r.optimized_chunks is not None
    assert "kept_chunk_indices" in r.metadata
    assert "removal_reasons" in r.metadata


def test_verify_rag() -> None:
    v = api.verify(
        type="rag",
        original_prompt="Use context",
        optimized_prompt="Use context",
        original_chunks=["x"],
        optimized_chunks=["x"],
        query="x",
    )
    assert v.verdict == "SAFE"
    assert any("heuristic" in w.lower() for w in v.warnings)


def test_analyze_rag_without_query_allowed() -> None:
    r = api.analyze(
        type="rag",
        prompt="Use context",
        retrieval_chunks=["alpha"],
        optimized_text="Use context",
        optimized_chunks=["alpha"],
    )
    assert r.original_tokens >= 0
    assert r.optimized_tokens >= 0
    assert r.metadata.get("recomputed_only") is True


def test_analyze_rag_metadata_type_checked() -> None:
    with pytest.raises(TypeError, match="metadata"):
        api.analyze(  # type: ignore[arg-type]
            type="rag",
            prompt="p",
            retrieval_chunks=["x"],
            optimized_text="p",
            optimized_chunks=["x"],
            metadata="bad",
        )
