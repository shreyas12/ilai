"""Golden-style checks using tests/fixtures examples."""

from pathlib import Path

from ilai import api

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_fixture_system() -> None:
    text = (FIXTURES / "example_system.txt").read_text(encoding="utf-8")
    r = api.optimize(type="system", prompt=text)
    assert r.analysis.token_reduction >= 0
    assert "hallucinate" in r.optimized_text.lower() or "do not" in r.optimized_text.lower()


def test_fixture_rag() -> None:
    import json

    raw = json.loads((FIXTURES / "example_rag.json").read_text(encoding="utf-8"))
    r = api.optimize(
        type="rag",
        query=raw["query"],
        prompt=raw["prompt"],
        retrieval_chunks=raw["retrieval_chunks"],
        token_budget=raw.get("token_budget"),
    )
    assert r.optimized_chunks
    assert r.analysis.original_tokens >= r.analysis.optimized_tokens
