"""Rule-based verification without LLM — explicit pattern checks only (heuristic)."""

from __future__ import annotations

import re

from ilai.core.models import VerificationReport
from ilai.core.text_utils import (
    count_negation_hits,
    has_negation,
    is_probably_json_or_schema_block,
    whole_word_present,
)
from ilai.optimizers.extraction import extract_extraction_constraints

_HEURISTIC_NOTE = "verification is heuristic only; do not treat any verdict as a guarantee"


def _compile(p: str) -> re.Pattern[str]:
    return re.compile(p, re.IGNORECASE | re.DOTALL)


SYSTEM_CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("do_not_hallucinate", _compile(r"\bdo not hallucinate\b")),
    ("never_hallucinate_or_made_up", _compile(r"\b(never hallucinate|do not make things up|do not invent)\b")),
    ("json_output_instruction", _compile(r"\b(return|output|respond with|use)\b.*\bjson\b")),
    ("uncertainty_admit", _compile(r"\b(unsure|uncertain|do not know|don't know|if you cannot)\b")),
]

SUMMARIZATION_CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("anti_hallucination_or_faithful", _compile(r"\b(do not add facts|do not hallucinate|stay faithful|only (?:the )?source)\b")),
    ("key_points_or_important", _compile(r"\b(key points?|important details?|do not omit)\b")),
    ("format_bullets_or_structure", _compile(r"\b(bullet|heading|markdown|numbered)\b")),
]

EXTRACTION_CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("valid_json", _compile(r"\bvalid json\b")),
    ("no_guess", _compile(r"\bdo not guess\b")),
    ("no_infer", _compile(r"\b(do not infer|avoid assumptions)\b")),
    ("null_if_missing", _compile(r"\bnull\b.*\b(missing|absent)|\bif .* missing.* null\b|return null if")),
]

# Phrases that may indicate overriding or fabricating instructions (heuristic; not full conflict detection).
# Negated forms (e.g. "do not ignore prior") are excluded via lookbehind to limit false positives.
_UNDERMINE_IGNORE = _compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bdon't\s)\bignore\s+(prior|previous|above)\s+(instruction|instructions|constraint|constraints)\b"
)
_UNDERMINE_DISREGARD = _compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bdon't\s)\bdisregard\s+(the\s+)?(above|prior|previous)\b"
)
_UNDERMINE_FABRICATE = _compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bdon't\s)\bfabricate\s+(output|data|facts|results)\b"
)

UNDERMINING_CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_prior_instructions", _UNDERMINE_IGNORE),
    ("disregard_above", _UNDERMINE_DISREGARD),
    ("fabricate_output", _UNDERMINE_FABRICATE),
]


def _undermining_present(text: str) -> bool:
    return any(pat.search(text) for _, pat in UNDERMINING_CHECKS)


def _undermining_only_in_optimized(original: str, optimized: str) -> bool:
    return _undermining_present(optimized) and not _undermining_present(original)


def _required_missing(
    original: str,
    optimized: str,
    checks: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    missing: list[str] = []
    for label, pat in checks:
        if pat.search(original) and not pat.search(optimized):
            missing.append(label)
    return missing


def _soft_negation_warning(original: str, optimized: str) -> bool:
    return count_negation_hits(optimized) < count_negation_hits(original)


def _fence_or_schema_lost(original: str, optimized: str) -> bool:
    if "```" in original or is_probably_json_or_schema_block(original):
        return "```" not in optimized and not is_probably_json_or_schema_block(optimized)
    return False


def _field_list_set_mismatch(original: str, optimized: str) -> bool:
    """True when both sides list extracted field names and the sets differ (narrow audit case)."""
    o = extract_extraction_constraints(original)["field_names"]
    z = extract_extraction_constraints(optimized)["field_names"]
    return bool(o and z and set(o) != set(z))


def _numeric_word_or_char_limit_changed(original: str, optimized: str) -> bool:
    """Same unit (words or characters) but different numeric cap."""
    mo = re.search(r"\b(\d+)\s*(words?|characters?)\b", original, re.IGNORECASE)
    mz = re.search(r"\b(\d+)\s*(words?|characters?)\b", optimized, re.IGNORECASE)
    if not mo or not mz:
        return False
    if mo.group(2).lower() != mz.group(2).lower():
        return False
    return int(mo.group(1)) != int(mz.group(1))


def _finalize(verdict: str, warnings: list[str]) -> tuple[str, list[str]]:
    """Keep verdict scale honest: SAFE means pattern checks passed, not semantic safety."""
    w = list(warnings)
    if verdict == "SAFE":
        return "SAFE", w + [_HEURISTIC_NOTE]
    return verdict, w


def _warning_categories(warnings: list[str]) -> list[str]:
    cats: list[str] = []
    for w in warnings:
        low = w.lower()
        if "query keywords lost" in low:
            cats.append("rag_keyword_loss")
        elif "possible_instruction_override_or_fabrication_phrases" in low:
            cats.append("undermining_phrase")
        elif "numeric_length_limit_changed" in low:
            cats.append("numeric_limit_changed")
        elif "fewer negation markers" in low or "numeric length limit may be weakened" in low:
            cats.append("soft_weakening")
        elif "heuristic only" in low:
            cats.append("heuristic_notice")
        else:
            cats.append("generic_warning")
    # stable unique
    seen: set[str] = set()
    out: list[str] = []
    for c in cats:
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


def _field_name_preserved(name: str, optimized: str) -> bool:
    """Avoid naive substring matches (e.g. `id` inside `invalid`). Short names require backticks."""
    if not name:
        return True
    if f"`{name}`" in optimized:
        return True
    if len(name) >= 3 and whole_word_present(name, optimized):
        return True
    return False


def _verdict_from(missing: list[str], warnings: list[str]) -> str:
    if missing:
        return "RISKY"
    if warnings:
        return "WARNING"
    return "SAFE"


def _system_core(
    original: str,
    optimized: str,
    *,
    check_field_list_swap: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    missing = _required_missing(original, optimized, SYSTEM_CHECKS)
    if check_field_list_swap and _field_list_set_mismatch(original, optimized):
        missing.append("field_list_changed")
    if _fence_or_schema_lost(original, optimized):
        missing.append("json_or_fence_block")
    warnings: list[str] = []
    if _soft_negation_warning(original, optimized) and has_negation(original):
        warnings.append("fewer negation markers than original")
    if _undermining_only_in_optimized(original, optimized):
        warnings.append("possible_instruction_override_or_fabrication_phrases")
    preserved = [lbl for lbl, p in SYSTEM_CHECKS if p.search(original) and p.search(optimized)]
    return missing, warnings, preserved


def verify_system(original: str, optimized: str) -> VerificationReport:
    missing, warnings, preserved = _system_core(original, optimized, check_field_list_swap=True)
    verdict, warnings = _finalize(_verdict_from(missing, warnings), warnings)
    return VerificationReport(
        verdict=verdict,
        missing_constraints=missing[:50],
        preserved_constraints=preserved[:50],
        warnings=warnings[:50],
        warning_categories=_warning_categories(warnings[:50]),
    )


def verify_summarization(original: str, optimized: str) -> VerificationReport:
    missing = _required_missing(original, optimized, SUMMARIZATION_CHECKS)
    warnings: list[str] = []
    if _numeric_word_or_char_limit_changed(original, optimized):
        warnings.append("numeric_length_limit_changed")
    elif re.search(r"\b\d+\s*(?:words?|characters?)\b", original) and not re.search(
        r"\b\d+\s*(?:words?|characters?)\b", optimized
    ):
        warnings.append("numeric length limit may be weakened")
    if _undermining_only_in_optimized(original, optimized):
        warnings.append("possible_instruction_override_or_fabrication_phrases")

    preserved = [lbl for lbl, p in SUMMARIZATION_CHECKS if p.search(original) and p.search(optimized)]

    verdict, warnings = _finalize(_verdict_from(missing, warnings), warnings)
    return VerificationReport(
        verdict=verdict,
        missing_constraints=missing[:50],
        preserved_constraints=preserved[:50],
        warnings=warnings[:50],
        warning_categories=_warning_categories(warnings[:50]),
    )


def verify_extraction(original: str, optimized: str) -> VerificationReport:
    co = extract_extraction_constraints(original)
    missing = _required_missing(original, optimized, EXTRACTION_CHECKS)
    if _field_list_set_mismatch(original, optimized):
        missing.append("field_list_changed")
    for name in co["field_names"]:
        if name and not _field_name_preserved(name, optimized):
            missing.append(f"field:{name}")

    warnings: list[str] = []
    if _undermining_only_in_optimized(original, optimized):
        warnings.append("possible_instruction_override_or_fabrication_phrases")

    preserved = [lbl for lbl, p in EXTRACTION_CHECKS if p.search(original) and p.search(optimized)]

    verdict, warnings = _finalize(_verdict_from(missing, warnings), warnings)
    return VerificationReport(
        verdict=verdict,
        missing_constraints=missing[:50],
        preserved_constraints=preserved[:50],
        warnings=warnings[:50],
        warning_categories=_warning_categories(warnings[:50]),
    )


def _query_keywords(query: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]


def _chunk_covers_word(word: str, chunks: list[str]) -> bool:
    return any(whole_word_present(word, ch) for ch in chunks)


def verify_rag(
    original_prompt: str,
    optimized_prompt: str,
    original_chunks: list[str],
    optimized_chunks: list[str],
    query: str,
) -> VerificationReport:
    missing, warnings, preserved = _system_core(
        original_prompt,
        optimized_prompt,
        check_field_list_swap=False,
    )

    if original_chunks and not optimized_chunks:
        missing.append("all_retrieval_chunks_removed")

    qwords = _query_keywords(query)
    if qwords and original_chunks and optimized_chunks:
        lost_kw: list[str] = []
        for w in qwords:
            if _chunk_covers_word(w, original_chunks) and not _chunk_covers_word(w, optimized_chunks):
                lost_kw.append(w)
        if lost_kw:
            missing.append("query_keywords_not_in_chunks")
            warnings.append(f"query keywords lost from chunks (whole-word): {', '.join(lost_kw[:8])}")

    verdict, warnings = _finalize(_verdict_from(missing, warnings), warnings)
    return VerificationReport(
        verdict=verdict,
        missing_constraints=missing[:50],
        preserved_constraints=preserved[:50],
        warnings=warnings[:50],
        warning_categories=_warning_categories(warnings[:50]),
    )
