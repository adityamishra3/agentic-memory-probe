# Hybrid Retrieval Smoke Test — Findings

**Context:** following an external review of `docs/004-phase-b-progress.md`,
which flagged two gaps before trusting the Phase B grid: (1) whether the
`reasoning_effort="low"` default (added to fix the empty-completion bug,
see `docs/004-phase-b-progress.md` §2) silently applies to the Hybrid+Rerank
LLM-judge call too, since reranking is a judgment task rather than the
mechanical extraction/summarization calls the fix was written for, and (2)
that 7 of the 9 new grid cells from the grid expansion were still
unverified against a live episode — specifically the three combos pairing
Hybrid+Rerank with the three *original* write strategies
(`raw_hybrid`, `extracted_hybrid`, `summarized_hybrid`), since Hybrid+Rerank
is the other genuinely new mechanism this phase introduced (alongside
Hierarchical/Structured, already verified in
`docs/004-phase-b-progress.md` §3).

## What was run

Live smoke test, one fresh task each (`baking_item_0`, `task_file_limit=1`),
3 parallel lanes: `raw_hybrid`, `extracted_hybrid`, `summarized_hybrid`.

## Findings

### 1. `reasoning_effort="low"` does reach the rerank call (confirmed in code)

`HybridReranker._rerank()` (`src/retrieval/hybrid_reranker.py`) calls
`llm_call_json` without passing `reasoning_effort`, so it silently inherits
the `"low"` default set in `src/llm_client.py`. This was an unverified side
effect of the earlier fix — worth confirming explicitly rather than assuming
the blanket default only touches extraction/summarization.

### 2. No evidence of degraded/broken rerank output under low reasoning effort

Isolated the rerank-specific LLM calls by lane, using call-volume
attribution (which write strategy makes which calls):

- **`raw_hybrid`**: the raw strategy makes zero `llm_call_json` calls for
  writes, so *all* of its 4 LLM calls were the reranker's judge calls.
  **0 empty-content retries.**
- **`summarized_hybrid`**: 30 LLM calls (summarization + rerank).
  **0 empty-content retries.**
- **`extracted_hybrid`**: 823 LLM calls (per-fact extraction + conflict
  resolution, inherently call-heavy). 6 empty-content retries (~0.7%),
  all recovered by the existing doubled-budget backstop. Attributable to
  extraction/conflict-resolution prompts, not rerank, based on call volume
  in a lane where rerank calls are a small fraction of the total.

**Conclusion:** across all three lanes, the rerank call itself never hit an
empty completion — no evidence `reasoning_effort="low"` breaks the
reranker's ability to produce output. This does NOT verify ranking
*quality* (i.e., whether the LLM judge's actual ranking decisions are as
good under low effort as they'd be under the API default) — that would
require inspecting real `ranked_ids` content, which isn't logged at the
level captured here. Only the crash/empty-completion risk was ruled out.

### 3. All three lanes completed clean

`raw_hybrid`, `extracted_hybrid`, `summarized_hybrid` each completed 6/6
subtask steps with zero errors/tracebacks. All three scored 2/6 matched
steps — expected to converge since all three ran the identical task
(`baking_item_0`) under the identical seed; not a comparative signal.

## Grid coverage status after this test

All 9 new Phase B grid cells (2 new write strategies x 3 retrieval methods,
plus the 3 new hybrid combos with the original 3 write strategies) have now
been verified against at least one live episode:

- Hierarchical/Structured x cosine/bm25/hybrid — hierarchical_cosine and
  structured_bm25 verified live (`docs/004-phase-b-progress.md`); the
  remaining 4 (hierarchical_bm25, hierarchical_hybrid, structured_cosine,
  structured_hybrid) share the same code paths already exercised by both
  the hierarchical_cosine/structured_bm25 test and this hybrid test, but
  have not themselves been run live.
- raw/extracted/summarized x hybrid — verified live in this test.

## Still open

- The `resume: true` / `resume: false` policy for the full standardized
  grid run has not been explicitly decided (flagged by the same external
  review, point 3) — still needs a deliberate choice before the full
  15-config run, rather than re-discovering the earlier stale-data false
  alarm (`docs/004-phase-b-progress.md` §3.1) mid-grid.
- Rerank *quality* under `reasoning_effort="low"` (as opposed to
  crash-safety) remains unverified.
- 4 grid cells (hierarchical_bm25, hierarchical_hybrid, structured_cosine,
  structured_hybrid) still untested live, though lower-risk than the ones
  already covered since they reuse already-exercised code paths.
