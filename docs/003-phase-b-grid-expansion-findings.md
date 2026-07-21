# Phase B — Grid Expansion (5 write x 3 retrieval) — Findings

**Context:** exploring `src/write_strategies/`, `src/retrieval/`, `src/adapters/`,
and `configs/grid/` to add write strategies 4-5 (Hierarchical, Structured/Schema)
and retrieval method 3 (Hybrid+Rerank), per `docs/001-initial-spec.md`.

## Key findings from exploring the existing chassis

- `src/write_strategies/base.py`'s `BaseStrategy` only requires
  `ingest_session(session_text: str) -> List[str]`; retrieval is NOT part of
  the strategy interface — it's always `MemoryStore.retrieve()` (or a
  separate retriever object), so new write strategies only need to decide
  *what* gets written, never *how* it's read back.
- `src/retrieval/store.py`'s `MemoryEntry` has a free-form `metadata: dict`
  field — new strategies can tag entries (e.g. `metadata["layer"]`,
  `metadata["schema"]`) without touching the store or retriever code at all.
- `PluggableMemorySystem` (`src/adapters/pluggable_memory_system.py`) is the
  single place that maps strategy/retrieval name strings to classes — adding
  a new one is a 2-line change (import + dict entry), not a new adapter.
- `src/adapters/register.py`'s `GRID_SYSTEM_NAMES` used to be a hardcoded
  list of 6 strings split via `name.rsplit("_", 1)` at registration time —
  this only works because no write-strategy name itself contains an
  underscore. Now generated as a cartesian product of write strategies x
  retrieval methods (5x3=15), same splitting logic still holds.
- `configs/grid/*.yaml` are trivial 3-line files (`write_strategy`,
  `retrieval_method`, `memory_system_name`); `generate_memoryarena_configs.py`
  already reads `configs/grid/*.yaml` generically (`GRID_DIR.glob("*.yaml")`)
  — it needed zero code changes for the new grid cells, only new yaml files.
- `tests/adapters/test_register.py` already iterates
  `from src.adapters.register import GRID_SYSTEM_NAMES` rather than
  hardcoding the 6 names, so it covers all 15 automatically. Only
  `tests/scripts/test_generate_memoryarena_configs.py` hardcoded the
  6-name expected set and needed updating.

## What was built this session

- `src/write_strategies/hierarchical.py` — composes
  `ExtractedFactsStrategy` + `SummarizedEpisodesStrategy` internally (not a
  reimplementation), tagging each written entry's `metadata["layer"]` as
  `"fact"` or `"summary"` so a later diagnostic probe can distinguish them.
- `src/write_strategies/structured.py` — new LLM extraction prompt (no
  Memory Probe original to port, per spec) into a fixed shopping schema
  `{item, price, rating, compatibility_attrs}`; only the shopping schema is
  implemented, Group Travel's schema is deferred until that task type is
  in scope (Phase B's task-type expansion is a separate, larger piece of
  work not done yet).
- `src/retrieval/hybrid_reranker.py` — pools top-`2k` from cosine + top-`2k`
  from BM25, dedups by entry id, and if the pooled set already fits within
  `top_k` skips the LLM rerank call entirely (saves cost when the store is
  small, e.g. early in an episode).
- Wired both into `PluggableMemorySystem` and `register.py`'s grid name
  generation; generated the 9 new `configs/grid/*.yaml` files (15 total).
- Updated `scripts/run_all.sh`'s default `GRID_SYSTEMS` and
  `scripts/run_all_parallel.sh`'s default 2-lane split to cover all 15
  systems (now 3 lanes, split by retrieval method) — not yet exercised on a
  live run, same caveat as the original 2-lane default before its own smoke
  test.
- Full test suite: 32 passed, 3 skipped (require live `OPENAI_API_KEY`),
  including new tests for both new strategies and the reranker.

## Not yet done (open Phase B work)

- Diagnostic probes (Retrieval Relevance, Memory Utilization, Failure
  Classification incl. action-execution failure) — not started.
- Full-system reference baselines (mem0, letta, mirix, GraphRAG,
  ReasoningBank) — not started.
- Group Travel Planning + Formal Reasoning task types — not started; the
  Structured/Schema strategy currently only supports shopping's schema.
- The updated 3-lane parallel default has not been smoke-tested live (the
  earlier smoke test only exercised the original 2-lane raw_cosine/raw_bm25
  split).
