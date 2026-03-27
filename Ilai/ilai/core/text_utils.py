"""Deterministic text helpers for conservative prompt processing."""

from __future__ import annotations

import re

# Heuristic: lines that look like JSON/object/array blocks should not be split internally.
_JSON_START = re.compile(r"^\s*[\[{]")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace; strip leading/trailing; normalize newlines to \\n."""
    if not text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    out: list[str] = []
    prev_empty = True
    for line in lines:
        if line == "":
            if not prev_empty:
                out.append("")
            prev_empty = True
        else:
            out.append(line)
            prev_empty = False
    return "\n".join(out).strip()


def split_instruction_units(text: str) -> list[str]:
    """Split into instruction units conservatively; avoid destroying JSON-like blocks."""
    if not text:
        return []
    t = text.replace("\r\n", "\n").strip()
    if not t:
        return []

    # Markdown fenced blocks: keep each fence block as one unit
    units: list[str] = []
    fence_pat = re.compile(r"```[a-zA-Z0-9]*\s*\n?")
    i = 0
    while i < len(t):
        m = fence_pat.search(t, i)
        if not m:
            units.append(t[i:])
            break
        if m.start() > i:
            units.append(t[i : m.start()])
        start_content = m.end()
        close = t.find("```", start_content)
        if close == -1:
            units.append(t[m.start() :])
            break
        units.append(t[m.start() : close + 3].strip())
        i = close + 3
    # Split non-fence fragments
    expanded: list[str] = []
    sentence_split = re.compile(r"(?<=[.!?])\s+")
    bullet_line = re.compile(r"^\s*([-*+]|\d+[\).])\s+")

    for fragment in units:
        fragment = fragment.strip()
        if not fragment:
            continue
        if fragment.startswith("```") or is_probably_json_or_schema_block(fragment):
            expanded.append(fragment)
            continue
        # Paragraphs
        for para in re.split(r"\n\s*\n", fragment):
            para = para.strip()
            if not para:
                continue
            if is_probably_json_or_schema_block(para):
                expanded.append(para)
                continue
            for line in para.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if bullet_line.match(line):
                    expanded.append(line)
                elif is_probably_json_or_schema_block(line):
                    # Do not split one-line JSON/schema snippets inside a paragraph.
                    expanded.append(line)
                elif sentence_split.search(line):
                    # Sentence boundaries apply to any length; dedupe then sees duplicate
                    # sentences on one line as separate units. Abbreviations (e.g. "e.g.")
                    # or version strings can still yield odd splits in edge cases.
                    for sent in sentence_split.split(line):
                        s = sent.strip()
                        if s:
                            expanded.append(s)
                else:
                    expanded.append(line)
    return expanded if expanded else [t]


def canonicalize_for_match(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace for fuzzy matching."""
    lowered = text.lower()
    no_punct = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", no_punct).strip()


def is_probably_json_or_schema_block(text: str) -> bool:
    """True if text looks like JSON or a schema snippet."""
    s = text.strip()
    if not s:
        return False
    if s.startswith("```"):
        return True
    if _JSON_START.match(s):
        return True
    if re.search(r'"\s*:\s*', s) and (s.startswith("{") or s.startswith("[")):
        return True
    return False


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """Remove exact duplicates preserving first occurrence order."""
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


def _word_tokens(text: str) -> set[str]:
    """Alphanumeric tokens (length >= 1) for overlap; avoids substring matching inside tokens."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def keyword_overlap_score(query: str, text: str) -> float:
    """Jaccard overlap on whole-token sets ([a-z0-9]+ only). No substring matches across token boundaries."""
    qw = _word_tokens(query)
    tw = _word_tokens(text)
    if not qw or not tw:
        return 0.0
    inter = len(qw & tw)
    union = len(qw | tw)
    return inter / union if union else 0.0


def whole_word_present(word: str, text: str) -> bool:
    """True if `word` appears as a whole token (not as a substring of a longer token)."""
    if not word or not text:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(word.lower())}(?![a-z0-9])", text.lower()))


_NEGATION_PATTERNS = (
    r"\bdo not\b",
    r"\bdon't\b",
    r"\bnever\b",
    r"\bmust not\b",
    r"\bshould not\b",
    r"\bno not\b",
    r"\bwithout\b",
    r"\bavoid\b",
    r"\bdo not infer\b",
    r"\bdo not guess\b",
)


def has_negation(text: str) -> bool:
    """True if text likely contains a negation/prohibition phrase."""
    low = text.lower()
    for pat in _NEGATION_PATTERNS:
        if re.search(pat, low):
            return True
    return False


def count_negation_hits(text: str) -> int:
    """Rough count of negation-pattern matches (for comparing original vs optimized)."""
    low = text.lower()
    n = 0
    for pat in _NEGATION_PATTERNS:
        n += len(re.findall(pat, low))
    return n
