"""Conservative summarization prompt optimization."""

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

_SUMMARY_SYNONYMS: list[list[str]] = [
    ["summarize concisely", "keep it brief", "be brief"],
    ["keep key points", "preserve important details", "do not omit important details"],
    ["do not hallucinate", "do not add facts", "do not invent"],
]

_SUMMARY_CANONICAL_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "task",
        re.compile(r"\b(summarize|summary)\b", re.IGNORECASE),
        "Summarize the source text.",
    ),
    (
        "concise",
        re.compile(r"\b(concise|brief|verbosity|verbose)\b", re.IGNORECASE),
        "Keep the summary concise.",
    ),
    (
        "faithfulness",
        re.compile(r"\b(hallucinat\w*|add facts|invent\w*|stay faithful|only (?:the )?source)\b", re.IGNORECASE),
        "Stay faithful to the source; do not add facts.",
    ),
    (
        "key_points",
        re.compile(r"\b(key points?|important details?|do not omit)\b", re.IGNORECASE),
        "Keep key points and important details.",
    ),
]


def _sum_key(unit: str) -> str:
    c = canonicalize_for_match(unit)
    for group in _SUMMARY_SYNONYMS:
        for phrase in group:
            ph = canonicalize_for_match(phrase)
            if ph and (ph in c or c in ph):
                return canonicalize_for_match(group[0])
    return c


def _classify_summ(unit: str) -> str:
    """faithfulness | length | format | task | style | other"""
    if is_probably_json_or_schema_block(unit) or unit.strip().startswith("```"):
        return "format"
    low = unit.lower()
    if re.search(
        r"\bhallucinat\b|\badd facts\b|\binvent\b|\bonly use\b|\bdo not add\b|\bstay faithful\b",
        low,
    ):
        return "faithfulness"
    if re.search(r"\bwords?\b|\bcharacters?\b|\blength\b|\bmax\b|\blimit\b|\bshort\b|\blong\b", low):
        return "length"
    if re.search(r"\bbullet\b|\bheading\b|\bsection\b|\bmarkdown\b|\bnumbered\b|\bformat\b", low):
        return "format"
    if re.search(r"\bsummarize\b|\bprovide a summary\b|\bwrite a summary\b", low):
        return "task"
    if re.search(r"\btone\b|\bstyle\b|\bvoice\b", low):
        return "style"
    return "other"


def _dedupe_summ(units: list[str]) -> tuple[list[str], int, list[str]]:
    seen: set[str] = set()
    out: list[str] = []
    removed = 0
    notes: list[str] = []
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            out.append(u)
            continue
        k = _sum_key(u)
        if k in seen and k:
            removed += 1
            notes.append(f"merged summary duplicate ({k[:40]})")
            continue
        seen.add(k)
        out.append(u)
    return out, removed, notes


def _collapse_summ_canonical(units: list[str]) -> tuple[list[str], int, list[str]]:
    """Collapse recurring summarization intents to short canonical lines."""
    seen_rules: set[str] = set()
    out: list[str] = []
    removed = 0
    notes: list[str] = []
    for u in units:
        matched = False
        for rule_name, pat, canonical in _SUMMARY_CANONICAL_RULES:
            if not pat.search(u):
                continue
            matched = True
            if rule_name in seen_rules:
                removed += 1
            else:
                seen_rules.add(rule_name)
                out.append(canonical)
                if canonicalize_for_match(u) != canonicalize_for_match(canonical):
                    notes.append(f"canonicalized summarization {rule_name}")
            break
        if not matched:
            out.append(u)
    return out, removed, notes


def extract_summarization_constraints(prompt: str) -> dict:
    units = split_instruction_units(normalize_whitespace(prompt))
    return {
        "faithfulness": [u for u in units if _classify_summ(u) == "faithfulness"],
        "length": [u for u in units if _classify_summ(u) == "length"],
        "format": [u for u in units if _classify_summ(u) == "format"],
        "task": [u for u in units if _classify_summ(u) == "task"],
    }


def optimize_summarization(prompt: str) -> tuple[str, dict]:
    raw = normalize_whitespace(prompt)
    if not raw:
        return "", {"duplicate_items_removed": 0, "notes": [], "preserved_constraints": []}

    units = split_instruction_units(raw)
    preserved: list[str] = []
    schema_blocks: list[str] = []
    rest: list[str] = []
    for u in units:
        if is_probably_json_or_schema_block(u) or u.strip().startswith("```"):
            schema_blocks.append(u)
            preserved.append(u[:240] + ("..." if len(u) > 240 else ""))
        else:
            rest.append(u)

    deduped, d0 = dedupe_exact_and_normalized(rest)

    deduped, d1, notes = _dedupe_summ(deduped)
    deduped, d2, n2 = _collapse_summ_canonical(deduped)
    notes.extend(n2)
    dup_total = d0 + d1 + d2
    if d0:
        notes.insert(0, f"exact/norm dedupe removed {d0}")

    buckets: dict[str, list[str]] = {
        "task": [],
        "faithfulness": [],
        "format": [],
        "length": [],
        "style": [],
        "other": [],
    }
    for u in deduped:
        buckets[_classify_summ(u)].append(u)

    seq: list[str] = []
    seq.extend(dedupe_preserve_order(buckets["task"]))
    seq.extend(dedupe_preserve_order(buckets["faithfulness"]))
    seq.extend(dedupe_preserve_order(buckets["format"]))
    seq.extend(schema_blocks)
    seq.extend(dedupe_preserve_order(buckets["length"]))
    seq.extend(dedupe_preserve_order(buckets["style"]))
    seq.extend(dedupe_preserve_order(buckets["other"]))

    text = "\n\n".join(dedupe_preserve_order(seq))
    return text, {
        "duplicate_items_removed": dup_total,
        "notes": notes,
        "preserved_constraints": preserved,
    }
