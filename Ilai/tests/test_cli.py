"""CLI smoke and regression tests."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_cli_help() -> None:
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 0
    assert "optimize" in r.stdout


def test_optimize_system_tmp(tmp_path: Path) -> None:
    p = tmp_path / "p.txt"
    p.write_text("Be concise.\nBe concise.\n", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "system", "--input", str(p)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 0
    assert "heuristic lint" in r.stdout.lower() or "lint" in r.stdout.lower()


def test_rag_json_string_chunks_rejected(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps(
            {
                "query": "q",
                "prompt": "p",
                "retrieval_chunks": "not a list",
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "array" in r.stderr.lower() or "retrieval_chunks" in r.stderr.lower()


def test_rag_invalid_json_exits_cleanly(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text("{not json", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "invalid JSON" in r.stderr or "json" in r.stderr.lower()


def test_verify_nonrag_missing_key(tmp_path: Path) -> None:
    j = tmp_path / "v.json"
    j.write_text("{}", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "verify", "--type", "system", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1


def test_analyze_rag_requires_optimized_fields(tmp_path: Path) -> None:
    j = tmp_path / "a.json"
    j.write_text(
        json.dumps(
            {
                "query": "q",
                "prompt": "p",
                "retrieval_chunks": ["c1"],
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "analyze", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "optimized_text" in r.stderr
    assert "optimized_chunks" in r.stderr


def test_analyze_rag_without_query_allowed(tmp_path: Path) -> None:
    j = tmp_path / "a_ok.json"
    j.write_text(
        json.dumps(
            {
                "prompt": "Use context",
                "retrieval_chunks": ["alpha", "beta"],
                "optimized_text": "Use context",
                "optimized_chunks": ["alpha"],
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "analyze", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 0
    assert "original_tokens" in r.stdout


def test_cli_rag_roundtrip_aliases(tmp_path: Path) -> None:
    inp = tmp_path / "rag_in.json"
    opt_out = tmp_path / "rag_opt.json"
    ana_out = tmp_path / "rag_ana.json"
    ver_out = tmp_path / "rag_ver.json"
    inp.write_text(
        json.dumps(
            {
                "query": "revenue q3",
                "prompt": "Use context. Be concise.",
                "retrieval_chunks": [
                    "Revenue increased due to enterprise deals in Q3.",
                    "Revenue increased due to enterprise deals in Q3.",
                    "Other context.",
                ],
                "token_budget": 120,
            }
        ),
        encoding="utf-8",
    )

    r1 = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(inp), "--output", str(opt_out)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r1.returncode == 0

    r2 = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "analyze", "--type", "rag", "--input", str(opt_out), "--output", str(ana_out)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r2.returncode == 0

    r3 = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "verify", "--type", "rag", "--input", str(opt_out), "--output", str(ver_out)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r3.returncode == 0


def test_optimize_rag_invalid_bool_rejected(tmp_path: Path) -> None:
    j = tmp_path / "bad_bool.json"
    j.write_text(
        json.dumps(
            {
                "query": "q",
                "prompt": "p",
                "retrieval_chunks": ["c1"],
                "allow_budget_overflow": "yes",
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "allow_budget_overflow" in r.stderr


def test_rag_input_root_must_be_object(tmp_path: Path) -> None:
    j = tmp_path / "bad_root.json"
    j.write_text(json.dumps(["x"]), encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "object" in r.stderr.lower()


def test_optimize_rag_rejects_non_string_query_and_prompt(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps(
            {
                "query": 123,
                "prompt": False,
                "retrieval_chunks": ["c1"],
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "optimize", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "string" in r.stderr.lower()


def test_analyze_system_rejects_non_string_prompt_fields(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps({"prompt": 123, "optimized_text": False}),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "analyze", "--type", "system", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "string" in r.stderr.lower()


def test_verify_system_rejects_non_string_original_optimized(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps({"original": 123, "optimized": True}),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "verify", "--type", "system", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "string" in r.stderr.lower()


def test_analyze_rag_rejects_non_string_optimized_text(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps(
            {
                "prompt": "p",
                "retrieval_chunks": ["c1"],
                "optimized_text": 99,
                "optimized_chunks": ["c1"],
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "analyze", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "string" in r.stderr.lower()


def test_verify_rag_rejects_non_string_prompt_alias(tmp_path: Path) -> None:
    j = tmp_path / "bad.json"
    j.write_text(
        json.dumps(
            {
                "prompt": 123,
                "optimized_text": "opt",
                "retrieval_chunks": ["a"],
                "optimized_chunks": ["a"],
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ilai.cli", "verify", "--type", "rag", "--input", str(j)],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 1
    assert "string" in r.stderr.lower()
