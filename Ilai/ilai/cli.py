"""Command-line interface for ilai."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ilai import api as ilai_api
from ilai.core.validation import validate_list_str

_CLI_VERIFICATION_NOTE = (
    "Note: verification is heuristic lint only. SAFE means pattern checks passed, not proof of correct behavior."
)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"ilai: cannot read {path}: {e}", file=sys.stderr)
        sys.exit(2)


def _write_text(path: Path, content: str) -> None:
    try:
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        print(f"ilai: cannot write {path}: {e}", file=sys.stderr)
        sys.exit(2)


def _load_json_object(path: Path) -> dict:
    raw_text = _read_text(path)
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object, not {type(data).__name__}")
    return data


def _opt_bool(raw: dict, key: str, default: bool) -> bool:
    v = raw.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    raise ValueError(f"{key} must be a boolean, not {type(v).__name__}")


def _require_str(raw: dict, key: str) -> str:
    if key not in raw:
        raise KeyError(key)
    v = raw[key]
    if not isinstance(v, str):
        raise ValueError(f'{key} must be a string, not {type(v).__name__}')
    return v


def _opt_str(raw: dict, key: str, default: str = "") -> str:
    if key not in raw:
        return default
    v = raw[key]
    if not isinstance(v, str):
        raise ValueError(f'{key} must be a string, not {type(v).__name__}')
    return v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilai", description="Optimize, analyze, and verify LLM prompts.")
    sub = parser.add_subparsers(dest="command", required=True)

    opt_p = sub.add_parser("optimize", help="Optimize a prompt")
    opt_p.add_argument("--type", required=True, choices=sorted(ilai_api.SUPPORTED_TYPES))
    opt_p.add_argument("--input", required=True, type=Path, help="Text file or RAG JSON file")
    opt_p.add_argument("--output", type=Path, help="Write optimized text or JSON")

    ana_p = sub.add_parser("analyze", help="Analyze token counts")
    ana_p.add_argument("--type", required=True, choices=sorted(ilai_api.SUPPORTED_TYPES))
    ana_p.add_argument("--input", required=True, type=Path)
    ana_p.add_argument("--output", type=Path)

    ver_p = sub.add_parser("verify", help="Verify optimization safety")
    ver_p.add_argument("--type", required=True, choices=sorted(ilai_api.SUPPORTED_TYPES))
    ver_p.add_argument("--input", required=True, type=Path)
    ver_p.add_argument("--output", type=Path)

    args = parser.parse_args(argv)

    try:
        if args.command == "optimize":
            return _cmd_optimize(args)
        if args.command == "analyze":
            return _cmd_analyze(args)
        return _cmd_verify(args)
    except (ValueError, TypeError, KeyError) as e:
        print(f"ilai: {e}", file=sys.stderr)
        return 1


def _cmd_optimize(args: argparse.Namespace) -> int:
    t = args.type
    if t == "rag":
        raw = _load_json_object(args.input)
        q = raw.get("query")
        p = raw.get("prompt")
        ch = raw.get("retrieval_chunks")
        bud = raw.get("token_budget")
        if q is None or p is None or ch is None:
            raise ValueError('RAG JSON requires "query", "prompt", and "retrieval_chunks"')
        chunks = validate_list_str("retrieval_chunks", ch)
        allow_overflow = _opt_bool(raw, "allow_budget_overflow", False)
        drop_sub = _opt_bool(raw, "drop_substring_chunks", False)
        q_s = _require_str(raw, "query")
        p_s = _require_str(raw, "prompt")
        res = ilai_api.optimize(
            type="rag",
            query=q_s,
            prompt=p_s,
            retrieval_chunks=chunks,
            token_budget=bud,
            allow_budget_overflow=allow_overflow,
            drop_substring_chunks=drop_sub,
        )
        lines = [
            _CLI_VERIFICATION_NOTE,
            "",
            "=== Optimized prompt ===",
            res.optimized_text or "",
            "",
            f"=== Optimized chunks ({len(res.optimized_chunks or [])}) ===",
        ]
        for i, c in enumerate(res.optimized_chunks or [], 1):
            preview = (c[:200] + "...") if len(c) > 200 else c
            lines.append(f"--- chunk {i} ---\n{preview}")
        lines.extend(
            [
                "",
                "=== Stats ===",
                f"type: {res.type}",
                f"original_tokens: {res.analysis.original_tokens}",
                f"optimized_tokens: {res.analysis.optimized_tokens}",
                f"token_reduction: {res.analysis.token_reduction} ({res.analysis.token_reduction_pct:.2f}%)",
                f"verdict: {res.verification.verdict}",
            ]
        )
        print("\n".join(lines))
        if args.output:
            payload = {
                "query": q_s,
                "prompt": p_s,
                "retrieval_chunks": chunks,
                "optimized_text": res.optimized_text or "",
                "optimized_prompt": res.optimized_text or "",
                "optimized_chunks": res.optimized_chunks,
                "original_prompt": p_s,
                "original_chunks": chunks,
                "analysis": {
                    "original_tokens": res.analysis.original_tokens,
                    "optimized_tokens": res.analysis.optimized_tokens,
                    "chunks_removed": res.analysis.chunks_removed,
                    "metadata": res.analysis.metadata,
                },
                "verification": {
                    "verdict": res.verification.verdict,
                    "missing_constraints": res.verification.missing_constraints,
                    "warnings": res.verification.warnings,
                    "warning_categories": res.verification.warning_categories,
                },
                "notes": res.notes,
                "metadata": res.metadata,
            }
            _write_text(args.output, json.dumps(payload, indent=2))
        return 0

    text = _read_text(args.input)
    res = ilai_api.optimize(type=t, prompt=text)
    print(_CLI_VERIFICATION_NOTE)
    print()
    print(res.optimized_text or "")
    print()
    print(f"tokens: {res.analysis.original_tokens} -> {res.analysis.optimized_tokens} ({res.analysis.token_reduction_pct:.2f}% reduction)")
    print(f"verdict: {res.verification.verdict}")
    if args.output:
        _write_text(args.output, res.optimized_text or "")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    t = args.type
    if t == "rag":
        raw = _load_json_object(args.input)
        if "optimized_text" not in raw or "optimized_chunks" not in raw:
            raise ValueError(
                'RAG analyze input must include "optimized_text" and "optimized_chunks" '
                "to avoid misleading reduction metrics"
            )
        prompt = raw.get("prompt", raw.get("original_prompt"))
        retrieval_chunks = raw.get("retrieval_chunks", raw.get("original_chunks"))
        if prompt is None or retrieval_chunks is None:
            raise ValueError('RAG analyze input must include "prompt" and "retrieval_chunks" (or original_* aliases)')
        if not isinstance(prompt, str):
            raise ValueError(f'prompt must be a string, not {type(prompt).__name__}')
        rep = ilai_api.analyze(
            type="rag",
            query=_opt_str(raw, "query", ""),
            prompt=prompt,
            retrieval_chunks=validate_list_str("retrieval_chunks", retrieval_chunks),
            optimized_text=_require_str(raw, "optimized_text"),
            optimized_chunks=validate_list_str("optimized_chunks", raw["optimized_chunks"]),
            metadata=raw.get("metadata"),
        )
    else:
        data = _read_text(args.input)
        try:
            obj = json.loads(data)
            p = _require_str(obj, "prompt")
            o = _require_str(obj, "optimized_text")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            raise ValueError("analyze input must be JSON with string prompt and optimized_text keys") from e
        rep = ilai_api.analyze(type=t, prompt=p, optimized_text=o)

    print(f"original_tokens: {rep.original_tokens}")
    print(f"optimized_tokens: {rep.optimized_tokens}")
    print(f"reduction: {rep.token_reduction} ({rep.token_reduction_pct:.2f}%)")
    if rep.chunks_removed is not None:
        print(f"chunks_removed: {rep.chunks_removed}")
    if args.output:
        _write_text(
            args.output,
            json.dumps(
                {
                    "original_tokens": rep.original_tokens,
                    "optimized_tokens": rep.optimized_tokens,
                    "token_reduction": rep.token_reduction,
                    "token_reduction_pct": rep.token_reduction_pct,
                    "chunks_removed": rep.chunks_removed,
                    "metadata": rep.metadata,
                },
                indent=2,
            ),
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    t = args.type
    raw = _load_json_object(args.input)
    if t == "rag":
        original_prompt = raw.get("original_prompt", raw.get("prompt"))
        optimized_prompt = raw.get("optimized_prompt", raw.get("optimized_text"))
        original_chunks = raw.get("original_chunks", raw.get("retrieval_chunks"))
        optimized_chunks = raw.get("optimized_chunks")
        if original_prompt is None or optimized_prompt is None or original_chunks is None or optimized_chunks is None:
            raise ValueError(
                'RAG verify input must include original_prompt/optimized_prompt/original_chunks/optimized_chunks '
                "(or prompt/optimized_text/retrieval_chunks aliases)"
            )
        if not isinstance(original_prompt, str):
            raise ValueError(f"original prompt must be a string, not {type(original_prompt).__name__}")
        if not isinstance(optimized_prompt, str):
            raise ValueError(f"optimized prompt must be a string, not {type(optimized_prompt).__name__}")
        vr = ilai_api.verify(
            type="rag",
            original_prompt=original_prompt,
            optimized_prompt=optimized_prompt,
            original_chunks=validate_list_str("original_chunks", original_chunks),
            optimized_chunks=validate_list_str("optimized_chunks", optimized_chunks),
            query=_opt_str(raw, "query", ""),
        )
    else:
        vr = ilai_api.verify(type=t, original=_require_str(raw, "original"), optimized=_require_str(raw, "optimized"))

    print(_CLI_VERIFICATION_NOTE)
    print()
    print(f"verdict: {vr.verdict}")
    if vr.missing_constraints:
        print("missing:")
        for m in vr.missing_constraints:
            print(f"  - {m}")
    if vr.warnings:
        print("warnings:")
        for w in vr.warnings:
            print(f"  - {w}")
    if args.output:
        _write_text(
            args.output,
            json.dumps(
                {
                    "verdict": vr.verdict,
                    "missing_constraints": vr.missing_constraints,
                    "warnings": vr.warnings,
                    "warning_categories": vr.warning_categories,
                    "preserved_constraints": vr.preserved_constraints,
                },
                indent=2,
            ),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
