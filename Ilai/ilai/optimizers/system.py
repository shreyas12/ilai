"""Conservative system prompt optimization."""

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

_SYNONYM_GROUPS: list[list[str]] = [
    ["be concise", "do not be verbose", "avoid verbosity"],
    ["do not hallucinate", "do not make things up", "do not invent information"],
    ["if unsure, say you do not know", "if you are unsure, say so", "when uncertain, admit it"],
]

_CANONICAL_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "concise",
        re.compile(r"\b(concise|brief|verbose|verbosity|unnecessary detail)\b", re.IGNORECASE),
        "Be clear and concise.",
    ),
    (
        "hallucination",
        re.compile(r"\b(hallucinat\w*|make things up|invent\w*)\b", re.IGNORECASE),
        "Do not hallucinate or invent facts.",
    ),
    (
        "uncertainty",
        re.compile(r"\b(unsure|uncertain|do not know|don't know|if you cannot)\b", re.IGNORECASE),
        "Say when you are unsure.",
    ),
    (
        "professional_tone",
        re.compile(r"\b(polite|professional(?:ly)?|tone)\b", re.IGNORECASE),
        "Use a professional, polite tone.",
    ),
]


def _canonical_key_for_unit(unit: str) -> str:
    c = canonicalize_for_match(unit)
    for group in _SYNONYM_GROUPS:
        for phrase in group:
            ph = canonicalize_for_match(phrase)
            if ph and (ph in c or c in ph):
                return canonicalize_for_match(group[0])
    return c


def _classify_unit(unit: str) -> str:
    """Return bucket: role | prohibition | uncertainty | format | style | other."""
    if is_probably_json_or_schema_block(unit) or unit.strip().startswith("```"):
        return "format"
    low = unit.lower()
    if re.search(r"\byou are\b|\bact as\b|\brole\b", low) and len(unit) < 400:
        return "role"
    if re.search(
        r"\bdo not\b|\bnever\b|\bmust not\b|\bdon't\b|\bno hallucination\b|\bdo not hallucinate\b",
        low,
    ):
        return "prohibition"
    if re.search(r"\bunsure\b|\buncertain\b|\bdon't know\b|\bdo not know\b|\bif you cannot\b", low):
        return "uncertainty"
    if re.search(r"\bjson\b|\bschema\b|\bformat\b|\boutput\b", low):
        return "format"
    if re.search(r"\bconcise\b|\bverbose\b|\btone\b|\bstyle\b|\bmarkdown\b", low):
        return "style"
    return "other"


def _merge_synonym_units(units: list[str]) -> tuple[list[str], int, list[str]]:
    seen_keys: set[str] = set()
    out: list[str] = []
    removed = 0
    notes: list[str] = []
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            out.append(u)
            continue
        key = _canonical_key_for_unit(u)
        if key in seen_keys and key:
            removed += 1
            notes.append(f"merged synonym-intent duplicate ({key[:40]})")
            continue
        seen_keys.add(key)
        out.append(u)
    return out, removed, notes


def _collapse_to_canonical(units: list[str]) -> tuple[list[str], int, list[str]]:
    """
    Collapse semantically similar units into one canonical instruction.
    Emits canonical guidance at first match and drops repeated variants.
    """
    seen_rules: set[str] = set()
    out: list[str] = []
    removed = 0
    notes: list[str] = []
    for u in units:
        matched = False
        for rule_name, pat, canonical in _CANONICAL_RULES:
            if not pat.search(u):
                continue
            matched = True
            if rule_name in seen_rules:
                removed += 1
            else:
                seen_rules.add(rule_name)
                out.append(canonical)
                if canonicalize_for_match(u) != canonicalize_for_match(canonical):
                    notes.append(f"canonicalized {rule_name} guidance")
            break
        if not matched:
            out.append(u)
    return out, removed, notes


def extract_system_constraints(prompt: str) -> dict:
    """Extract lightweight flags and lines for verification."""
    units = split_instruction_units(normalize_whitespace(prompt))
    prohibitions = [u for u in units if _classify_unit(u) == "prohibition"]
    uncertainty = [u for u in units if _classify_unit(u) == "uncertainty"]
    fmt = [u for u in units if _classify_unit(u) == "format"]
    return {
        "prohibitions": prohibitions,
        "uncertainty": uncertainty,
        "format_blocks": fmt,
        "has_json": any(is_probably_json_or_schema_block(u) for u in units),
    }


def optimize_system(prompt: str) -> tuple[str, dict]:
    """
    Optimize a system prompt conservatively.

    Returns:
        (optimized_text, metadata) with duplicate_items_removed, notes, preserved_constraints
    """
    raw = normalize_whitespace(prompt)
    if not raw:
        return "", {"duplicate_items_removed": 0, "notes": [], "preserved_constraints": []}

    units = split_instruction_units(raw)
    json_blocks: list[str] = []
    rest: list[str] = []
    preserved: list[str] = []
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            json_blocks.append(u)
            preserved.append(u[:240] + ("..." if len(u) > 240 else ""))
        else:
            rest.append(u)

    rest, d1 = dedupe_exact_and_normalized(rest)
    rest, d2, n2 = _merge_synonym_units(rest)
    rest, d3, n3 = _collapse_to_canonical(rest)
    dup_total = d1 + d2 + d3
    notes: list[str] = list(n2)
    notes.extend(n3)
    if d1:
        notes.append(f"exact/norm dedupe removed {d1}")

    buckets: dict[str, list[str]] = {
        "role": [],
        "prohibition": [],
        "uncertainty": [],
        "format": [],
        "style": [],
        "other": [],
    }
    for u in rest:
        buckets[_classify_unit(u)].append(u)

    # Order: role, prohibition + uncertainty, format (text rules), style, other; JSON blocks last in format
    seq: list[str] = []
    seq.extend(dedupe_preserve_order(buckets["role"]))
    seq.extend(dedupe_preserve_order(buckets["prohibition"]))
    seq.extend(dedupe_preserve_order(buckets["uncertainty"]))
    fmt_lines = dedupe_preserve_order(buckets["format"])
    seq.extend(fmt_lines)
    seq.extend(json_blocks)
    seq.extend(dedupe_preserve_order(buckets["style"]))
    seq.extend(dedupe_preserve_order(buckets["other"]))

    seq = dedupe_preserve_order(seq)
    text = "\n\n".join(seq)
    return text, {
        "duplicate_items_removed": dup_total,
        "notes": notes,
        "preserved_constraints": preserved,
    }
