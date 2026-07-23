# Azure Content-Filter Crash — Found on the First Real Full-Grid Attempt

**Context:** the first attempt at the full standardized 15-config grid run
(`scripts/run_all_parallel.sh`, 3 lanes, `task_file_limit=1`, all 5
categories) crashed all 3 lanes within the first ~20-35 minutes.

## What happened

All 3 lanes died on the exact same failure class: a `500` from
`/memory/add`, always in `extracted`/`hierarchical`-family configs
(`hierarchical_cosine`, `hierarchical_bm25`, `extracted_hybrid`). The real
root cause, found in each memory server's log:

```
openai.BadRequestError: Error code: 400 - {'error': {'message': "The response
was filtered due to the prompt triggering Azure OpenAI's content management
policy. ...", 'code': 'content_filter', 'innererror': {'code':
'ResponsibleAIPolicyViolation', 'content_filter_result': {'jailbreak':
{'detected': True, 'filtered': True}, ...}}}}
```

**Azure OpenAI's Responsible AI content filter flagged
`src/write_strategies/extracted_facts.py`'s conflict-resolution prompt as a
"jailbreak" false positive.** The prompt legitimately asks the model to
decide ADD/UPDATE/NOOP by comparing a new fact against existing memory
entries -- structurally similar enough to a prompt-injection pattern to trip
Azure's heuristic on some inputs. Direct OpenAI's API never exhibited this
across any of Phase A's runs; this is specific to Azure's (evidently
stricter, or at least differently-tuned) content safety layer for this
particular prompt shape.

There was **no exception handling anywhere in the pipeline** for a
content-filter rejection -- it surfaced as a generic unhandled exception,
crashing the FastAPI request with a 500, which `run_shopping.py`'s HTTP
client (`memory/client.py`) then raised as an uncaught `HTTPError`, killing
the whole grid-cell subprocess.

## The fix

`src/llm_client.py`:
- Added `ContentFilteredError(RuntimeError)`, and `_is_content_filter_error()`
  which detects `openai.BadRequestError` with `.code == "content_filter"`
  (confirmed via the SDK's own `_make_status_error`, which unwraps the
  `{"error": {...}}` envelope before constructing the exception, so `.code`
  reads directly off the inner dict).
- `llm_call` now raises `ContentFilteredError` **immediately**, bypassing
  the existing exception-retry loop -- retrying an identical prompt against
  the same filter would just get filtered again, so there's no point
  burning retries on it. Callers get a distinguishable exception type to
  build their own safe fallback around, since "safe fallback" differs by
  call site.

Per-call-site fallbacks added (all print a warning first, none crash):
- **`extracted_facts.py`** -- extraction call: skip the session's fact
  extraction entirely (empty list). Conflict-resolution call: fall back to
  treating it as ADD (skip resolution, just add the fact) rather than lose
  the fact or crash. A new `content_filtered` counter was added to
  `get_conflict_stats()` for later methodology reporting (how often this
  degraded the strategy to plain ADD).
- **`hierarchical.py`** -- inherits the above fix for free (it composes
  `ExtractedFactsStrategy` internally), plus benefits from...
- **`summarized_episodes.py`** -- stores a placeholder string
  (`CONTENT_FILTERED_PLACEHOLDER`) instead of crashing or dropping the
  session's memory entry.
- **`structured.py`** -- same pattern as extraction: skip the session's
  structured extraction (empty list).
- **`hybrid_reranker.py`** -- falls back to the pooled (unranked) candidate
  order instead of crashing the retrieval call.

8 new unit tests added (53 total passing), including a reconstruction of
the exact real exception shape (`openai.BadRequestError` with
`.code == "content_filter"`, built via `httpx.Request`/`Response` matching
what the SDK actually produces) to verify both the immediate-raise
behavior and each fallback.

## Why this wasn't caught by any earlier smoke test

Every prior smoke test (Phase A on direct OpenAI, and this session's
`hierarchical_cosine`/`structured_bm25`/hybrid-combo tests against Azure)
happened to run on inputs that didn't trip the filter. Content filtering is
inherently input-dependent and probabilistic-feeling from the caller's
side -- a smoke test passing doesn't prove the filter won't fire on a
different task's session text. This is exactly why the real, if noisy,
full-grid run is where this kind of bug surfaces, not smaller checks.

## Methodological note worth keeping for the paper

This is arguably a citable finding, not just an infrastructure bug: running
the identical write-strategy pipeline against Azure OpenAI vs. direct
OpenAI surfaced a real behavioral difference in a third-party safety layer
that silently degrades (or, before this fix, crashes) a specific write
strategy's fidelity. Worth a line in the paper's limitations/methods
section about provider-specific content-filtering as a confound when
comparing results across API backends, and the `content_filtered` counter
now being tracked specifically so the actual frequency can be reported
rather than guessed at.

## Status

Fix committed; full grid run being re-launched. Not yet re-verified that
the fix holds across all 5 categories x 15 configs live (this doc will be
updated, or a follow-up doc added, once the full run completes or fails
again).
