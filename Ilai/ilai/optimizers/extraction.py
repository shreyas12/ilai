"""Conservative extraction / structured-output prompt optimization."""

from __future__ import annotations

import re

from ilai.core.constraint_utils import dedupe_exact_and_normalized
from ilai.core.text_utils import (
    canonicalize_for_match,
    dedupe_preserve_order,
    is_probably_json_or_schema_block,
    normalize_whitespace,
    split_instruction_units,
)

# Field names only from explicit extraction/field contexts (not arbitrary quoted prose).
_FIELD_LINE = re.compile(
    r"(?i)(?:^|\n)\s*(?:[-*+]\s*)?(?:extract|required\s+)?(?:fields?|keys?)\b[^:]*:\s*(.+)$",
)
_BACKTICK_FIELD = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_]*)`")

_EXTRACTION_CANONICAL_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "json",
        re.compile(r"\b(valid json|json only|return json|output json)\b", re.IGNORECASE),
        "Return valid JSON only.",
    ),
    (
        "no_inference",
        re.compile(r"\b(do not infer|do not guess|avoid assumptions|only extract|verbatim)\b", re.IGNORECASE),
        "Do not infer or guess missing values.",
    ),
    (
        "null_behavior",
        re.compile(r"\b(null|missing|absent|empty)\b", re.IGNORECASE),
        "If a required field is missing, return null.",
    ),
]


def _extract_field_names(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        if not re.search(r"(?i)\b(extract|fields?|required fields?)\b", line):
            continue
        for m in _BACKTICK_FIELD.finditer(line):
            names.append(m.group(1))
    for m in _FIELD_LINE.finditer(text):
        part = m.group(1)
        for piece in re.split(r"[,;]", part):
            piece = piece.strip().strip("`\"'")
            if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", piece):
                names.append(piece)
    return dedupe_preserve_order(names)


def _classify_ext(unit: str) -> str:
    if is_probably_json_or_schema_block(unit) or unit.strip().startswith("```"):
        return "schema"
    low = unit.lower()
    if re.search(r"\bjson\b|\bschema\b|\bvalid json\b", low):
        return "schema"
    if re.search(r"\bdo not infer\b|\bdo not guess\b|\bonly extract\b|\bverbatim\b", low):
        return "no_inference"
    if re.search(r"\bnull\b|\bempty\b|\bmissing\b", low):
        return "null_behavior"
    if re.search(r"\bextract\b|\bpull out\b|\breturn\b", low):
        return "task"
    return "other"


def _dedupe_ext(units: list[str]) -> tuple[list[str], int]:
    seen: set[str] = set()
    out: list[str] = []
    removed = 0
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            out.append(u)
            continue
        k = canonicalize_for_match(u)
        if k in seen and k:
            removed += 1
            continue
        seen.add(k)
        out.append(u)
    return out, removed


def _collapse_ext_canonical(units: list[str]) -> tuple[list[str], int, list[str]]:
    """
    Collapse repeated extraction guidance to canonical lines.
    Field-list lines are preserved as-is.
    """
    seen_rules: set[str] = set()
    out: list[str] = []
    removed = 0
    notes: list[str] = []
    for u in units:
        if _BACKTICK_FIELD.search(u) or _FIELD_LINE.search(u):
            out.append(u)
            continue
        matched = False
        for rule_name, pat, canonical in _EXTRACTION_CANONICAL_RULES:
            if not pat.search(u):
                continue
            matched = True
            if rule_name in seen_rules:
                removed += 1
            else:
                seen_rules.add(rule_name)
                out.append(canonical)
                if canonicalize_for_match(u) != canonicalize_for_match(canonical):
                    notes.append(f"canonicalized extraction {rule_name}")
            break
        if not matched:
            out.append(u)
    return out, removed, notes


def extract_extraction_constraints(prompt: str) -> dict:
    raw = normalize_whitespace(prompt)
    units = split_instruction_units(raw)
    fields = _extract_field_names(raw)
    return {
        "field_names": fields,
        "schema_units": [u for u in units if _classify_ext(u) == "schema"],
        "no_inference": [u for u in units if _classify_ext(u) == "no_inference"],
    }


def optimize_extraction(prompt: str) -> tuple[str, dict]:
    raw = normalize_whitespace(prompt)
    if not raw:
        return "", {"duplicate_items_removed": 0, "notes": [], "preserved_constraints": []}

    units = split_instruction_units(raw)
    schema_blocks: list[str] = []
    rest: list[str] = []
    preserved: list[str] = []
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            schema_blocks.append(u)
            preserved.append(u[:240] + ("..." if len(u) > 240 else ""))
        else:
            rest.append(u)

    rest, d0 = dedupe_exact_and_normalized(rest)
    rest, d1 = _dedupe_ext(rest)
    rest, d2, n2 = _collapse_ext_canonical(rest)
    dup_total = d0 + d1 + d2
    notes: list[str] = []
    notes.extend(n2)
    if d0:
        notes.append(f"exact/norm dedupe removed {d0}")
    if d1:
        notes.append(f"dedupe removed {d1} near-duplicate lines")

    buckets: dict[str, list[str]] = {
        "task": [],
        "schema": [],
        "no_inference": [],
        "null_behavior": [],
        "other": [],
    }
    for u in rest:
        buckets[_classify_ext(u)].append(u)

    seq: list[str] = []
    seq.extend(dedupe_preserve_order(buckets["task"]))
    seq.extend(dedupe_preserve_order(buckets["schema"]))
    seq.extend(schema_blocks)
    seq.extend(dedupe_preserve_order(buckets["no_inference"]))
    seq.extend(dedupe_preserve_order(buckets["null_behavior"]))
    seq.extend(dedupe_preserve_order(buckets["other"]))

    text = "\n\n".join(seq)
    return text, {
        "duplicate_items_removed": dup_total,
        "notes": notes,
        "preserved_constraints": preserved,
    }
