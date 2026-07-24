# Analysis Plan — Pre-Registered Before Results (2026-07-25)

Committed before any task in the 15-config (+1 replicate) grid has run.
Written down now specifically so that focal contrasts cannot be chosen
after seeing outcomes — see rationale below.

## Design

5×3 factorial, WebShop shopping task, n=150 tasks/cell (task_file_limit=30
× 5 categories):

- **Write strategy** (5): raw, extracted, summarized, hierarchical, structured
- **Retrieval method** (3): cosine, bm25, hybrid
- 15 cells total, one lane each. Primary outcome: `overall_success` (binary,
  task-level). Secondary: per-step latency, token cost (from
  `results/usage_log.jsonl`, now config-tagged as of commit `4df109e`).

Plus one replicate cell (16th lane) to estimate run-to-run variance,
otherwise fully confounded with between-cell differences with n=1 run/cell.
Replicate config TBD at launch time — pick the cell nearest the median
observed cost/latency once the other 15 are underway, so the variance
estimate isn't itself cherry-picked toward an extreme cell.

## Primary focal contrasts (confirmatory, pre-registered)

Chosen now, before any data exists, because these are the ones the paper's
central claims will rest on:

1. **raw vs. summarized**, marginal over retrieval method (i.e., pooling
   cosine/bm25/hybrid within each write strategy). This is the contrast
   that motivated the whole implementation-parity audit — the original
   concern was raw unexpectedly outperforming summarized. Testing it as a
   planned contrast means that concern gets a real answer either way,
   rather than becoming a post-hoc explanation for whichever cell looks
   good.
2. **structured/hierarchical vs. raw**, marginal over retrieval method —
   does explicit structuring of memory content improve task success over
   unstructured raw storage.
3. **hybrid vs. {cosine, bm25}**, marginal over write strategy — does
   hybrid's extra per-query LLM call (and cost) buy a significant success-rate
   improvement, for the paper's cost-benefit section.

Significance for these three: two-proportion z-test (or Fisher's exact for
small cells), Bonferroni-corrected across the 3 (α=0.05/3≈0.017). Report
effect size (risk difference + 95% CI) alongside p-value, not p-value alone.

## Everything else is exploratory

All other pairwise cell comparisons (the remaining ~102 of 105 possible
pairs across 15 cells) are exploratory: report descriptively, flag as
exploratory in any table/figure, do not present as confirmatory findings,
and do not apply the same corrected-α standard to them (they weren't
pre-registered, so a "significant" result there is hypothesis-generating,
not hypothesis-confirming).

## Why this is written down now, not after

Choosing which 2-3 of 105 pairwise comparisons to foreground *after* seeing
all outcomes is a well-known form of multiple-comparisons bias (garden of
forking paths) — a reviewer cannot distinguish "we predicted this contrast
would matter" from "we picked the contrast that happened to look good,"
and no amount of additional compute or re-analysis repairs that after the
fact. Pre-registering the 3 contrasts above, before task 1 of 2250 has run,
is the only point at which this problem is actually fixable.

## Known limitations carried from `docs/011`

- Not reproducible (temperature=1.0, no seeding) — do not claim seeded
  reproducibility for any contrast above.
- n=1 run/cell (n=2 for the replicate cell only) — the replicate's variance
  estimate is itself low-precision; treat it as a sanity check on
  confound-vs-noise, not a precise variance figure.
- Raw is the only strategy exposed to unbounded-length entries (still
  unmeasured how often turns exceed 2048 tokens) — flag this as a
  potential confound specifically for contrast #1, not just a general
  caveat.

---

# Amendment 1 (2026-07-25, still BEFORE any post-fix task has run)

This amendment is legitimate pre-registration, not a post-hoc revision: the
archived pre-fix results were discarded (`docs/011` Step 1) and no task in
the governed run has executed, so no outcome data exists that could have
influenced what follows. Nothing above is retracted; A1.1 corrects a test
choice and A1.2 adds a test.

## A1.1 The design is PAIRED — the specified test is the wrong one

The plan above specifies "two-proportion z-test (or Fisher's exact)" for the
three focal contrasts. That assumes **independent** samples. This design is
not independent: **every cell attempts the identical 150 tasks.**

Verified, not assumed —
`env/env_systems/web_shopping_env/runtime/runner/task_files.py:131-133`:
```python
rows = sorted(rows, key=_item_number)
if limit is not None:
    rows = rows[:limit]
```
Deterministic ordering, then a slice. No sampling, no shuffling. Every
config runs items 0-29 of each of the 5 categories. Confirmed empirically:
all 5 dirs under `third_party/MemoryArena/hf_task_cache/` hold exactly 30
task files.

Two consequences:

1. **An unpaired test is invalid here** — it ignores the pairing structure.
2. **More importantly, it wastes power.** Task difficulty is a large shared
   variance component: a task no configuration solves, and one every
   configuration solves, both carry zero information about the factors. An
   unpaired test dumps that variance into the residual; a paired analysis
   removes it. This is not a technicality — it is the difference between
   detecting a ~10pp effect and missing it.

**Revised primary analysis** — mixed-effects logistic regression on per-task
binary outcomes:

```
overall_success ~ write_strategy * retrieval_method + (1 | task_id)
```

The random intercept for `task_id` is justified by the design, not chosen
for convenience. Fit with `statsmodels`
(`BinomialBayesMixedGLM`), or `pymer4`/`lme4` if available.

**Fallbacks, in order of preference, if the mixed model will not converge:**
1. Conditional (task-stratified) logistic regression, or
   Cochran-Mantel-Haenszel stratified by `task_id`.
2. For a single pairwise contrast, **McNemar's test** on the paired
   per-task outcomes (this is the correct paired analogue of the
   two-proportion z-test, and is what contrasts 1-3 should use if the full
   model is unavailable).

Do **NOT** fall back to unpaired two-proportion z-tests. Discarding the
pairing is a power loss, not a conservative choice.

The ~16pp minimum detectable difference quoted elsewhere in this repo is an
*unpaired* figure and is therefore a conservative bound; the paired analysis
should do better. Do not treat 16pp as the expected sensitivity.

## A1.2 Add the interaction test — and it GATES contrasts 1-3

All three pre-registered contrasts are specified as "marginal over" the
other factor. **Pooling over a factor is only clean if that factor does not
moderate the effect.** If the best write strategy differs by retrieval
method, a marginal contrast can hide or even invert the cell-level pattern
(a straightforward Simpson's-paradox exposure).

So add as a pre-registered test, evaluated **first**:

> **C0 — `write_strategy x retrieval_method` interaction** (likelihood-ratio
> test, 8 df).

Two reasons it belongs:

1. **Interpretive gate.** If C0 is significant, contrasts 1-3 must be
   reported *within* levels of the other factor (simple effects) rather
   than marginally, and the cell-level pattern becomes the finding. If C0 is
   null, the marginal contrasts above stand as written.
2. **It is plausibly this study's actual contribution.** Memory Probe
   compared write strategies under one retrieval setup; MemoryArena compared
   whole memory systems. Neither asked whether the *ranking of write
   strategies changes with retrieval method* in an agentic setting. That
   question is what the 5x3 grid is uniquely able to answer, and it would be
   odd to run the grid and not test it.

**Revised multiplicity correction:** 4 pre-registered tests (C0 + contrasts
1-3), Holm-Bonferroni at family-wise alpha=0.05. Holm uniformly dominates
plain Bonferroni, so there is no cost to preferring it. Note this is
*less* punitive per-test than the alpha=0.017 above despite adding a test.

Contrast 2 ("structured/hierarchical vs. raw") is hereby specified as **one
pooled contrast** (the two novel strategies combined vs. raw), not two
separate tests. Splitting it after the fact would be an unregistered
addition.

## A1.3 Additions to secondary outcomes

- Add **step-match rate** (`matched_steps / total_steps`) as a secondary
  outcome. It carries partial credit and so has more resolution than the
  binary outcome — useful where a strategy consistently gets closer without
  crossing the success threshold. Supporting evidence only; confirmatory
  claims rest on `overall_success`.

## A1.4 Cost figures measure memory-system cost ONLY

Contrast 3 is the cost-benefit test, so this boundary is load-bearing and
must appear wherever a cost number does:

`results/usage_log.jsonl` captures only calls made through
`src/llm_client.py` — the write strategies and the hybrid reranker. **The
agent's own inference is not in it.** The vendored agent runs in a
subprocess routed via `OPENAI_BASE_URL` (`src/runner.py:145-148`) and uses
MemoryArena's own client, bypassing our logger entirely.

This is arguably the *better* denominator for contrast 3 — it isolates what
each memory configuration costs to operate, without diluting it by agent
inference common to all cells — but it is not total run cost and must never
be presented as such. For a true total, use Azure portal metrics.

## A1.5 Integrity checks to run BEFORE interpreting anything

Two of these bear directly on the pre-registered contrasts:

1. **Rerank fallback rate** — `HybridReranker.rerank_fallbacks /
   rerank_calls`. Any material rate means hybrid ran with *degraded*
   retrieval (unranked pool order) on some queries, which biases
   **contrast 3 against hybrid**. Must be reported with contrast 3, not
   buried.
2. **Content-filter rate** — `extracted_facts.py`'s `get_conflict_stats()`.
   Biases the strategies that make conflict-resolution calls (extracted,
   hierarchical, structured), i.e. **contrast 2**.
3. **Per-cell n == 150.** A shortfall means a crash; report actual n rather
   than silently analyzing an unbalanced grid.
4. **Set equality of task_ids across all 15 cells** — not merely equal
   counts. The paired analysis in A1.1 depends on it.
5. **No duplicate (config, task_id) rows** in `aggregated_per_task.json`
   (check in `docs/011` Step 6). Duplicates mean stale run dirs are being
   mixed.

## A1.6 Stopping rule

Run all 15 cells (+ replicate) to completion. **No peeking-and-stopping:**
partial success rates must not be used to decide whether to continue,
extend, or drop cells — that reintroduces exactly the selection problem this
document exists to prevent. Monitoring for *operational* failures (crashes,
quota throttling, RAM pressure) is expected and is not peeking, provided
success rates are not used to make design decisions.

Note the replicate-cell selection rule above ("nearest the median observed
cost/latency") is deliberately keyed to **cost/latency, not success rate** —
that is what keeps it from being a peek. Preserve that distinction when
choosing it.
