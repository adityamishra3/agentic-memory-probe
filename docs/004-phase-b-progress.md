# Phase B Progress Report

**Status as of:** 2026-07-22, grid expansion built and smoke-tested; no
comparative data collected yet.
**Research question:** (unchanged from Phase A) does retrieval method still
dominate write strategy in agentic, multi-session task completion, and does
that hold once the grid is widened to include two new agentic-specific
write strategies?
**This document covers:** Phase B's first slice only — widening the grid
from Phase A's 6 configs (3 write x 2 retrieval) to the full 15 configs (5
write x 3 retrieval) specified in `docs/001-initial-spec.md`, and confirming
the new pieces work end-to-end. Scaling up task counts, adding new task
types (Group Travel, Formal Reasoning), diagnostic probes, and full-system
baselines are Phase B work not yet started (see §5).

---

## 1. What this phase built

Per `docs/001-initial-spec.md`'s 5x3 grid design, added the two new write
strategies and the third retrieval method that Phase A deliberately deferred:

- **`src/write_strategies/hierarchical.py`** — composes the existing
  `ExtractedFactsStrategy` + `SummarizedEpisodesStrategy` (not a
  reimplementation) so a session writes both layers: extracted facts
  (precision) and a session summary (retrieval anchor), tagged via
  `metadata["layer"]` for later diagnostic probing.
- **`src/write_strategies/structured.py`** — a new (not ported from Memory
  Probe — none exists) LLM extraction prompt into a fixed shopping schema
  `{item, price, rating, compatibility_attrs}`. Only the shopping schema is
  implemented; Group Travel's schema is deferred until that task type is in
  scope.
- **`src/retrieval/hybrid_reranker.py`** — pools top-2k cosine + top-2k
  BM25 candidates, dedups by entry id, and reranks via one LLM-judge call
  down to top-k — skipping that call entirely when the pooled set already
  fits within top-k (saves cost early in an episode when the store is
  still small).
- Wired both strategies and hybrid retrieval into
  `src/adapters/pluggable_memory_system.py` and generalized
  `src/adapters/register.py`'s `GRID_SYSTEM_NAMES` from a hardcoded 6-name
  list to a generated cartesian product (5 write x 3 retrieval = 15).
  Generated the 9 new `configs/grid/*.yaml` files (15 total).
- Updated `scripts/run_all.sh`'s default `GRID_SYSTEMS` and
  `scripts/run_all_parallel.sh`'s default lane split (now 3 lanes, split by
  retrieval method) to cover the full 15-system grid.
- Test suite grew from 27 to 36 tests (all passing, 3 skipped needing a
  live key), covering both new strategies, the reranker, and the expanded
  grid registration/config-generation paths.

## 2. A real bug found only by running it live (again)

Both new grid cells 500'd on their very first `/memory/add` call in the
first live smoke-test attempt:

```
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

Root cause: `gpt-5-mini` is a reasoning-family model, and with the
`max_completion_tokens=2048` default it was observed spending its **entire**
token budget on internal reasoning for these extraction prompts, returning
an empty `content` string with a normal HTTP 200 — no exception, so the
existing exception-based retry in `llm_call` never caught it. This wasn't
specific to the new strategies; it's a latent bug in `src/llm_client.py`'s
JSON-mode path that Phase A's simpler prompts (single-fact extraction,
one-paragraph summarization) happened not to trigger.

**Fix** (`src/llm_client.py`):
1. `reasoning_effort="low"` is now the default for gpt-5/o3/o4 models on
   these mechanical (not hard-reasoning) utility calls — leaves much more of
   the fixed token budget for visible output instead of internal reasoning.
   Explicitly excluded `gpt-4.1` (grouped with the reasoning models only for
   the *temperature* restriction, not this one — sending it `reasoning_effort`
   would 400).
2. As a backstop, `llm_call` now retries (up to `EMPTY_COMPLETION_RETRIES =
   2` times) with a doubled token budget whenever content still comes back
   empty, for genuinely long/complex sessions even at low effort.

Re-ran the same smoke test after the fix: both grid cells completed
end-to-end with zero errors (see §3).

## 3. What's been verified live

Two brand-new grid cells (never run before in this project), one fresh task
each (`baking_item_0`, not previously completed — a genuinely new episode,
not a `resume: true` cache hit):

| memory system | steps completed | steps matched | task success |
|---|---|---|---|
| `hierarchical_cosine` | 6/6 | 2/6 | false |
| `structured_bm25` | 6/6 | 2/6 | false |

Both ran clean end-to-end (no crashes, no JSON errors) through two
concurrent parallel lanes on isolated ports, confirming both the new
strategies/retrieval method and the parallel-lane runner (built at the end
of Phase A, previously unexercised) work together. This is **not**
comparative data — n=1 per config, single category, so the identical 2/6
score is very likely coincidence, not a real finding.

### 3.1 A false alarm along the way

An earlier smoke test (before the two new grid cells existed) appeared to
reuse stale 2026-07-18 data instead of running fresh — traced to
`"resume": true` in the generated configs skipping an already-completed
task item rather than actually being broken. Not a bug, just a reason to
prefer brand-new grid cells (or disabled resume) when verifying the
pipeline actually executes live.

## 4. Current grid status

All 15 configs (5 write strategies x 3 retrieval methods) now exist, are
registered, and are wired end-to-end. Only 2 of the 9 *new* cells have been
smoke-tested live (`hierarchical_cosine`, `structured_bm25`); the other 7
new cells (`hierarchical_bm25`, `hierarchical_hybrid`, `structured_cosine`,
`structured_hybrid`, `raw_hybrid`, `extracted_hybrid`, `summarized_hybrid`)
are wired and unit-tested but not yet exercised against a live episode.

No config has been run at anything beyond `task_file_limit=1`/single- or
few-category scope — there is no 15-config, all-5-category, or
larger-task-count comparative dataset yet.

## 5. What's next

Per `docs/001-initial-spec.md`'s Phase B scope, still open:

- Run the full 15-config grid at the same standardized scope Phase A used
  (`task_file_limit=1`, all 5 categories) to get the first real 5x3
  comparative signal — not yet done.
- Diagnostic probes: Retrieval Relevance (Precision@k), Memory Utilization
  (Beneficial/Harmful/Ignored/Neutral), Failure Classification (including
  the new agentic-specific action-execution-failure category) — not
  started.
- Full-system reference baselines (mem0, letta, mirix, GraphRAG,
  ReasoningBank) — not started.
- New task types: Group Travel Planning, Formal Reasoning (Math/Phys) — not
  started; `structured.py` currently only has a shopping schema.
- Smoke-test the remaining 7 untested new grid cells, and the updated
  3-lane parallel-runner default, on a live run before trusting it at scale.
