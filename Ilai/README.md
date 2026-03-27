# ilai

**Heuristic, conservative prompt compression to cut obvious token waste.**

`ilai` is a small **pip-installable** Python library with a **CLI** for simple, safe **prompt compression**. It uses **deterministic, rule-based** deduplication and light reordering for four modes: **system**, **rag**, **summarization**, and **extraction**. The goal is not to rewrite prompts creatively. The goal is to remove obvious prompt bloat without using cloud APIs or LLMs. MVP scope is intentionally narrow: no embeddings, no agents, no hosted service.

## Install

```bash
pip install -e ".[dev]"   # from a clone: tests + accurate token counts (tiktoken)
# Minimal install (no third-party deps; token counts use a rough fallback):
pip install -e .
# Accurate token counting only:
pip install -e ".[accurate-tokens]"
```

Requires **Python 3.10+**. **`tiktoken`** is optional: without it, [`ilai/core/tokenizer.py`](ilai/core/tokenizer.py) uses a simple fallback estimator. The CLI uses the standard library only (**argparse**).

## Quick start (Python API)

```python
from ilai import optimize, analyze, verify

# System / summarization / extraction: pass prompt=... (must be str)
result = optimize(type="system", prompt="You are a helper.\nBe concise.\nBe concise.")
print(result.optimized_text)
print(result.analysis.token_reduction, result.verification.verdict)

# RAG: query + prompt + retrieval_chunks (list[str]) + optional token_budget (int)
result = optimize(
    type="rag",
    query="What drove revenue?",
    prompt="Answer using the context. Be concise.",
    retrieval_chunks=["chunk one...", "chunk two..."],
    token_budget=800,
    # Strict default: optimized prompt must fit within token_budget, then chunks are added
    # without exceeding the budget. If the optimized prompt alone exceeds token_budget,
    # optimize() raises ValueError (set allow_budget_overflow=True to allow soft overflow).
    # Soft overflow (legacy): allow_budget_overflow=True
    # Substring chunk dedup: opt in with drop_substring_chunks=True (default off)
)
```

### `analyze(...)`

Computes **token counts** and prompt-compression stats for a given original vs optimized pair (and chunk lists for RAG). Arguments use strict types (`str`, `list[str]`, `int`).

For `type="rag"`, pass:
- `prompt`, `retrieval_chunks`, `optimized_text`, `optimized_chunks`
- optional `query` (accepted for symmetry with `optimize`, not used by `analyze`)

`chunks_removed` is computed as `len(retrieval_chunks) - len(optimized_chunks)` from the arrays you provide to `analyze` (it is a size delta, not a semantic quality score).

### `verify(...)`

Runs simple **pattern checks** against a small fixed list of signals. Verdicts are **lint outcomes** only:

- **`RISKY`**: a required pattern or field signal from the original is **missing** in the optimized text, or (for **RAG**) a query keyword that appeared in the original chunks is **missing** from the optimized chunks (whole-word), or (for **system/extraction**) extracted **field lists differ** (`field_list_changed`).
- **`WARNING`**: nothing missing, but a **soft check** fired (e.g. fewer negation hits than the original, numeric length line dropped or **numeric cap changed** while a limit still appears), or the optimized text adds **phrases that may override or fabricate** instructions (regex-only; negated forms like “do not fabricate …” are ignored).
- **`SAFE`**: no missing signals and no soft warnings — **tracked regex/field checks passed**. That is **not** proof of correct model behavior or semantic safety.

Treat output as **lint-style hints**, not guarantees. This verifier is not a semantic judge. It only checks a few tracked patterns, field signals, and warning cases. **Undermining-phrase** checks are **heuristic** (not full deny/allow conflict resolution); they only flag a few imperative-style patterns when they appear **newly** in the optimized text.

Warning strings are grouped by machine-friendly categories in `warning_categories`
(for example: `soft_weakening`, `undermining_phrase`, `rag_keyword_loss`, `heuristic_notice`).

```python
v = verify(type="system", original=before, optimized=after)
print(v.verdict, v.missing_constraints, v.warnings)
```

The CLI prints a one-line reminder that verification is heuristic-only.

## CLI

```bash
ilai optimize --type system --input prompt.txt
ilai optimize --type rag --input rag.json
ilai analyze --type system --input analyze.json   # JSON: prompt + optimized_text
ilai verify --type extraction --input verify.json  # JSON: original + optimized
```

RAG **input JSON** shape:

```json
{
  "query": "...",
  "prompt": "...",
  "retrieval_chunks": ["...", "..."],
  "token_budget": 800,
  "allow_budget_overflow": false,
  "drop_substring_chunks": false
}
```

- **`retrieval_chunks`** must be a **JSON array of strings** (not a single string).
- **`token_budget`**: **strict** by default — the compressed prompt must fit within the budget, then selected chunks are added without exceeding the budget. If the prompt alone is already over budget after compression, `optimize` fails with **`ValueError`**. If nothing fits after the prompt, chunks may be dropped entirely.
- **`allow_budget_overflow`**: if `true`, may keep one best-scoring chunk **even when it exceeds** the budget (soft budget / legacy behavior).
- **`drop_substring_chunks`**: if `true`, removes short chunks that are strict substrings of longer ones (legacy / aggressive dedup).

**RAG defaults (MVP)**

| Option | Default |
|--------|---------|
| `token_budget` | `null` (no cap unless provided) |
| `allow_budget_overflow` | `false` |
| `drop_substring_chunks` | `false` |

## Philosophy (MVP)

- **Conservative prompt compression**: merge obvious duplicates and repeated boilerplate; **do not** aggressively paraphrase.
- **Formatting matters**: deduplication splits on sentence boundaries and line structure; the **same** instructions on **one line** vs **multiple lines** can yield **different** token savings.
- **Transparent**: the prompt-compression rules live in plain Python, not opaque model calls.
- **Not a safety proof**: verification uses a few explicit regex-style checks only; it can miss regressions and may warn when in doubt.
- **Reordering**: optimizers **reorder** instruction buckets for deduplication; that can change emphasis vs the original prompt—review if order matters.

## What ilai guarantees

- Deterministic, rule-based optimization for the four supported types.
- Deterministic, rule-based prompt compression for the four supported types.
- Stable tie-breaking in RAG ranking (score desc, original index asc).
- Structured analysis/verification reports for reproducible review pipelines.

## What ilai does NOT guarantee

- Semantic equivalence of optimized prompts.
- Behavioral safety or policy compliance proof.
- Best possible prompt compression or token reduction for every prompt format.

## Common pitfalls / when not to use ilai

- Do not treat `SAFE` as a semantic guarantee; it only means the tracked lint checks passed.
- If you need embedding similarity, model-based judging, or agentic workflows, `ilai` is not the right tool.
- Very noisy prompts with heavy paraphrase requirements may benefit from human review after prompt compression.

## Supported types

| Type            | Role                                                |
|-----------------|-----------------------------------------------------|
| `system`        | System / developer prompt compression               |
| `summarization` | Summary prompt compression + faithfulness / format |
| `extraction`    | Structured-output prompt compression, JSON, fields |
| `rag`           | Prompt + retrieved chunks + budget                 |

## Limitations

- **No semantic similarity**: chunk ranking uses simple **whole-token overlap**, not embeddings.
- **Verification is heuristic**: do not rely on `verdict` alone for production safety reviews.
- **Four types only** in MVP; other use cases are out of scope.

## Roadmap (not in MVP)

- Optional **agent** workflows (explicitly out of scope for now).
- Stronger or optional verification (e.g. LLM-as-judge **behind a flag**).
- Optional **Typer**-based CLI or extra integrations—only if they stay optional and minimal.

## License

MIT.
