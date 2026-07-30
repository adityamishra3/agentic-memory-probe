# Paper Notes — Running Log

**Purpose:** this is a living document, not a snapshot. Unlike the other
numbered docs (which record what was built/fixed at a point in time), this
one accumulates findings, caveats, and methodological decisions that will
directly inform how the paper is written — statistics, benchmark context,
limitations, framing. Add to it whenever something paper-relevant comes up,
rather than letting it live only in conversation history. See CLAUDE.md's
"Paper Notes" instruction for when to update this.

---

## 1. Benchmark difficulty context (from the actual MemoryArena paper, not just our own results)

Read directly from `memory-arena.pdf` (arXiv:2602.16313), Table 3, page 7 —
**do not rely on secondhand summaries of this, including this repo's own
`docs/001-initial-spec.md`, which paraphrases a related but distinct claim
(see below).**

For **Bundled Web Shopping** specifically, using `gpt-5.1-mini` as the task
agent:

| category | SR | PS |
|---|---|---|
| Long-context agents (no memory) | 0.06 avg (best 0.12) | 0.64 avg |
| Memory agents (Letta, Mem0, Mem0-g, ReasoningBank) | **0.00 avg** | 0.41 avg |
| RAG systems (BM25, embeddings, MemoRAG, GraphRAG) | **0.00 avg** | 0.54 avg |
| All methods avg | 0.02 | 0.52 |

**Our own pilot's 0/75 success rate (SR=0 across all 15 configs) is fully
consistent with MemoryArena's own reported baselines for this exact task**
— every memory/RAG system in their own paper also scored 0.00 SR on
Bundled Web Shopping. This is NOT a notable/surprising finding to present
as ours; it's expected, citable confirmation that the benchmark is
behaving as its own authors describe.

**Important disambiguation:** `docs/001-initial-spec.md` (line 96-97) notes
"hard SR/PS are near-zero for all methods in the original paper," but that
claim is specifically about **Group Travel Planning** (motivating
MemoryArena's own soft-PS metric there), not Bundled Web Shopping. Both
claims happen to be true, but from different parts of the paper — cite the
right one for the right task.

## 2. Real discrepancy worth investigating: our PS is much lower than theirs

> **PARTIALLY SUPERSEDED — see §18 (2026-07-30), which re-verified this
> section against the PDF.** Two corrections: (i) the reference turn budget
> is **20** (paper, Appendix B.1.1 p20), not the 25 quoted below from
> `setup_web_shopping.md` — that 25 is the *code default*, and the setup doc
> disagrees with the paper it documents; (ii) `max_steps` should **no longer
> be presented as the leading explanation** — §18.5 shows it cannot carry a
> ~24pt gap. The discrepancy itself is confirmed real and, as of §18,
> unexplained.

Our pilot's Progress Score (matched_steps/total_steps) ranged **0.033-0.367**
across the 15 configs. MemoryArena's own memory/RAG baselines ranged
**0.27-0.54** (their lowest, ReasoningBank, was 0.27) — our entire range
sits at or below their lowest reported baseline. This is a real gap, not
explained by the SR=0 confirmation above (SR matches; PS doesn't).

**Leading candidate explanation, verified against MemoryArena's own
reference config:** `docs/MemoryArena-main/setup_web_shopping.md` (line 90)
uses `"max_steps": 25` in its example config. This project's own pipeline
uses **`max_steps: 12`** (`scripts/generate_memoryarena_configs.py`,
originally cut from 20 based on Phase A's empirical turn-count data:
median 4, mean 6.1, 92% of 178 real completed episodes converged at or
under 12 turns). A tighter turn budget mechanically caps how far an agent
can progress before running out of turns — plausibly suppressing PS scores
across the board relative to a 25-turn reference.

**Other candidate (unconfirmed, not verified against the paper):** they
used `gpt-5.1-mini`; this project uses `gpt-5-mini` — a different model in
the same family, chosen for cost/consistency reasons already documented in
`src/llm_client.py`'s own docstring, but plausibly weaker.

**How to handle this in the paper (agreed approach, not yet written):**
state explicitly in Methods that `max_steps` was reduced from MemoryArena's
reference 25 to 12, cite the Phase A empirical justification, and
explicitly caveat that **absolute SR/PS numbers are not directly
comparable to MemoryArena's own Table 3** as a result. The paper's actual
claim is the *relative* comparison across this study's own 15 write-strategy
x retrieval-method conditions, all under the identical, disclosed `max_steps=12`
budget — internal consistency is preserved even though absolute
cross-paper comparability isn't. This is standard practice, not something
to hide -- silently deviating without disclosure would be the actual
credibility risk, not the deviation itself.

## 3. Sample size / statistical power

**Memory Probe's own effect sizes** (the QA-based study this work extends):
14-23 percentage point spread across retrieval methods, only 3-8 points
across write strategies. The smaller (write-strategy) effect is the harder,
more novel thing this study is testing for.

**Rough power calculation** (two-proportion, alpha=0.05, 80% power): reliably
detecting a ~3-8 point effect needs on the order of **150-400 tasks per
condition**, depending on baseline success rate. That's at or beyond even
the full `task_file_limit=30` scope (150 tasks/config) for the smallest
effects — worth stating honestly as a limitation, not something this
study's real-world compute budget can fully resolve.

**n=5 pilot (`task_file_limit=1`) is validation-only, not a findings
source.** Concrete illustration of why: the pilot's apparent
`raw_hybrid`-leads-by-a-lot pattern (PS 36.7%, ~2x the next-best config)
was driven almost entirely by a single task (`home_item_0`, 5/6 matched
steps alone accounting for 45% of that config's total). Pull that one task
out and `raw_hybrid` drops to 25% — no longer a standout. **Any pattern
observed at n=5 should be treated as noise until confirmed at the real
scale**, not reported as a finding.

**Decision reached (not yet fully executed as of this writing):** target
`task_file_limit=30` (matching MemoryArena's own default/full scale for
Bundled Web Shopping — 30 tasks/category x 5 categories = 150/config,
2,250 total across the 15-config grid), run open-ended on the Azure VM,
and report whatever real N is actually achieved per config by whatever
deadline applies — unequal N across conditions is statistically fine to
report (bootstrap CIs / two-proportion tests both handle it), and is more
honest than picking an arbitrary smaller "safe" number in advance.

## 4. Comparison to Memory Probe's own scale (why the N differs so much)

Memory Probe (the QA-based study this work extends) ran the full 10 LoCoMo
conversations, **1,986 QA pairs total per condition**
(`docs/memory-probe-main/configs/settings.py`:
`MAX_QUESTIONS_PER_CONVERSATION = None  # None = all`, confirmed in source,
not just their README).

This project's per-condition N is orders of magnitude smaller (even at the
target `task_file_limit=30` scale, 150/condition) — **but this isn't
because our study is less rigorous; it's because agentic evaluation is
inherently far more expensive per sample than QA evaluation.** Memory
Probe's unit of work is one retrieval + one LLM answer per question. This
study's unit of work is a full multi-turn agentic episode (6 subtask-steps,
each with several agent turns, plus write-strategy LLM calls accumulating
throughout) — dozens of LLM calls per single task, not one. That's the
actual point of this study per `docs/001-initial-spec.md`: testing whether
Memory Probe's QA-based finding holds in a realistically expensive agentic
setting, which is exactly why it can't be run at QA-benchmark sample sizes.
Worth stating this explicitly in the paper rather than leaving the N
disparity unexplained.

## 5. Cost/latency data for the cost-benefit discussion section

(`docs/001-initial-spec.md` explicitly calls for logging "latency per
subtask, token cost per subtask" for this purpose.)

**Real observed per-task time by write strategy** (from actual completed
runs, not estimates):
| write strategy | time/task |
|---|---|
| raw | ~5 min |
| summarized | ~5 min |
| structured | ~15 min |
| extracted | ~50-55 min |
| hierarchical | ~50-110 min, avg ~80 min |

Retrieval method (cosine/bm25/hybrid) adds a smaller secondary effect —
hybrid costs modestly more due to the LLM-judge rerank call.

**Real observed Azure OpenAI cost:** $4.39 total for the complete 75-task
pilot (`task_file_limit=1`) — 14,837 chat calls + 36,658 embedding calls.
This is write-strategy + embedding cost only; the agent's own turn-taking
calls bill separately against a direct OpenAI key, not tracked in this
number (see `docs/007` for why that split exists). Extrapolated linearly
to the full `task_file_limit=30` scope: **~$131-132** for the complete
30/category run.

**Real per-lane-hours estimate for the full 30/category grid** (derived
from the per-task times above): ~1,210 total sequential hours across all
15 configs if done by one lane; ~17 days at 3 parallel lanes, ~25 days at
2 lanes. Actual VM run started with meaningfully different observed
per-task rates in its first few hours than the Windows-pilot-derived
numbers above suggested (see `docs/009` and the live monitoring in this
session for the discrepancy that was still unresolved as of this writing —
worth updating this note once a full first-category completion confirms
which rate is real).

## 6. Provider-specific confound: Azure vs. direct OpenAI (cross-reference)

Already documented in detail in `docs/006`, `docs/007`, `docs/008` — worth
a line in the paper's limitations/methods section, not just internal
engineering docs. Summary for paper purposes: **Azure OpenAI's content
safety filter flagged this study's own conflict-resolution prompt
(`extracted_facts.py`) as a false-positive "jailbreak" on live data**,
something never observed across any of Phase A's direct-OpenAI runs. This
is a genuine, citable methodological finding — running the identical
pipeline against two different API backends surfaced a real behavioral
difference in a third-party safety layer that can silently degrade (before
the fix) or bias (after the fix, via the forced ADD fallback) a specific
write strategy's fidelity. Worth flagging as a confound when comparing
results, and the `content_filtered` counter (`extracted_facts.py`'s
`get_conflict_stats()`) exists specifically so the real frequency can be
reported rather than guessed at.

## Implementation-parity audit vs. reference sources (2026-07-25)

An earlier audit flagged five deviations from
`third_party/MemoryArena/memory/memory_systems/rag.py`. That comparison
used the wrong reference: `rag.py` is one of MemoryArena's *competing
baselines* (their BM25 / Text-Embedding-3-Small rows in Table 3), not the
harness contract our retrieval code is supposed to match. The reference
for the retrieval mechanics is Memory Probe, whose taxonomy we extend.
Verified against primary sources:

- **top_k=5 is correct, not a deviation.** Memory Probe's
  `docs/memory-probe-main/configs/settings.py:12` sets
  `RETRIEVAL_TOP_K = 5`. Lowering to `rag.py`'s default of 3 would break
  comparability with the study being extended.
- **No `score > 0` cutoff is correct.** `docs/memory-probe-main/memory_store.py:119`
  has no filter; `src/retrieval/store.py:122` is a byte-identical port.
  MemoryArena's own BM25 path also does not filter (`rag.py:113-114`
  comments this explicitly); only its embedding path does, so `rag.py` is
  not internally consistent on this point either.
- **BM25 `.lower().split()` tokenization is correct.**
  `docs/memory-probe-main/retrieval/bm25_retriever.py` uses
  `entry.content.lower().split()`; our file differs by one import line.
- **Raw entries are per-turn, not whole sessions.**
  `third_party/MemoryArena/run_shopping.py:807-820` (`build_memory_entries`)
  emits one entry per turn and `memory.add()` is called per entry
  (`:979-980` step-memory path, `:1013-1015` end-of-episode path). The
  claim that `raw.py` stores an unsplit whole-session blob is false.
  Residual real point: a single WebShop observation page can occasionally
  exceed 2048 tokens, and only `raw` would be affected (extracted /
  summarized compress at write time) -- worth measuring rather than
  assuming. Note Memory Probe's own `strategies/verbatim_rag.py` chunks
  in groups of 3 turns, so our actual granularity deviation from Memory
  Probe is 1-turn vs. 3-turn entries.

### Real parity gaps found (all in the hybrid arm)

These are ordering-relevant and were missed by the earlier audit. Not yet
fixed as of this entry.

1. **Candidate pool 33% smaller than reference.** Memory Probe's
   `configs/settings.py:14` sets `HYBRID_CANDIDATE_MULTIPLIER = 3`;
   `src/retrieval/hybrid_reranker.py:31` defaults to
   `pool_multiplier: int = 2` with no config override. We pool 10
   candidates per query where Memory Probe pools 15. Systematically
   handicaps every hybrid config relative to the reference.
2. **Reranker candidate truncation differs, non-uniformly.** Memory Probe
   passes `content[:200]` per candidate to the LLM judge; ours passes full
   `c.content` (`hybrid_reranker.py:60`). Because raw entries are long and
   extracted/summarized entries are short, our judge sees far more raw
   text than Memory Probe's judge did. This is a plausible raw-hybrid
   inflating confound and must be either matched or disclosed.
3. **Rerank prompt semantics inverted.** Memory Probe instructs "Only
   return IDs that are actually relevant. If fewer than k are relevant,
   return fewer"; ours instructs "Include every candidate ID exactly
   once," so we always fill top_k and inject marginal context Memory
   Probe would have dropped.

Minor / uniform: our `wrap_user_prompt` newline-joins entry contents and
omits the `<memory_context>` wrapper on an empty store, where every
MemoryArena baseline emits `<memory>...</memory>` per entry and always
emits the wrapper. This is the one place `rag.py` *is* the right reference
(it defines the harness interface), but the deviation is uniform across
write strategies and so cannot flip a raw-vs-summarized ordering.

**Caveat if any of these are fixed mid-run:** each task gets a fresh,
isolated memory store, so pre-fix and post-fix tasks do not contaminate
each other -- but a config's task sample would then be a mixture of two
retrieval behaviours. That mixture must be disclosed, or affected configs
re-run from scratch.

### Resolution (2026-07-25, same day)

All four real gaps were fixed, so no departure from the reference needs
disclosing on these axes:

1. `pool_multiplier` 2 -> 3 (`src/retrieval/hybrid_reranker.py`), matching
   `HYBRID_CANDIDATE_MULTIPLIER = 3`. Hybrid now pools 15 candidates/query.
2. Judge candidates truncated to 200 chars (`CANDIDATE_PREVIEW_CHARS`),
   matching Memory Probe's `content[:200]`. This removes the raw-favoring
   asymmetry. Truncation is judge-only -- entries injected into the agent
   prompt keep full content (pinned by a regression test).
3. Rerank prompt reverted to Memory Probe's wording, including the "only
   return IDs that are actually relevant / return fewer" instruction and
   the explicit top-k in the prompt body.
4. `wrap_user_prompt` now emits MemoryArena's exact envelope: one
   `<memory>...</memory>` per entry, and an always-present
   `<memory_context>` wrapper holding "None" when empty
   (`rag.py:49-68`).

The four non-issues (top_k=5, no `score > 0` cutoff, `.lower().split()`
BM25 tokenization, per-turn raw entries) were deliberately left alone;
"fixing" them would have moved the implementation away from Memory Probe.

Test coverage was added for each fix -- the pre-existing adapter and
reranker tests were loose enough to pass under both old and new behaviour,
so they would not have caught either regression. Suite: 60 passed,
3 skipped.

**Open measurement, not yet done:** what fraction of WebShop per-turn
entries exceed 2048 tokens (the only surviving asymmetry, since just `raw`
stores uncompressed observations). Requires re-running with trajectory
artifacts saved -- no current run persists `memory_entries`.

**Run hygiene:** fixes 1-3 change hybrid retrieval behaviour and fix 4
changes the prompt envelope for *every* config, so any task already
executed used the old behaviour. Because each task gets a fresh isolated
store, completed and pending tasks do not contaminate each other, but a
sample spanning the fix is a mixture of two prompt formats and must either
be re-run or disclosed as such.

### Comparability boundary: we match Memory Probe, not MemoryArena's RAG baseline

Verified, not assumed: MemoryArena's harness contract is exactly two methods
(`third_party/MemoryArena/memory/server.py:106-119` -- `add_chunk(chunk)` and
`wrap_user_prompt(question)`). Retrieval depth, tokenization, score
thresholds and chunk granularity are internal to each memory system and
unconstrained by the harness. MemoryArena's own baselines disagree on them:
`rag.py:19` uses `top_k=3`, `amem.py:48` uses `k=5`, `lightmem.py:115` uses
`limit=5`, `long_context.py:13` does no retrieval at all (120k-token
context), and Letta/Mem0/GraphRAG delegate entirely to the vendor system.
`rag.py`'s top_k=3 is therefore one baseline's choice and the outlier -- two
other MemoryArena baselines use 5, matching Memory Probe and us.

This is why the envelope fix was different in kind from the other three:
`wrap_user_prompt`'s output format *is* the harness contract, so `rag.py` was
the correct reference there. The retrieval internals are not, and Memory
Probe is the correct reference for those.

**Consequence to state in the paper:** our absolute numbers are NOT directly
comparable to MemoryArena's Table 3 BM25 / Text-Embedding-3-Small columns
(different top_k, tokenization, score handling, chunk granularity). The
comparisons our design does support are (a) internal, across our 15
write-strategy x retrieval-method cells, which are mutually consistent, and
(b) methodological alignment with Memory Probe. Any table placing our
percentages beside their Table 3 percentages needs an explicit caveat or
should be omitted.

## Run-plumbing blockers found and fixed pre-launch (2026-07-25)

An independent audit of the experiment plumbing (separate from the parity
audit above) found five blockers. All are fixed; the ones with write-up
consequences are noted.

1. **Zero retries on transient API errors** (`src/llm_client.py`).
   `max_retries` defaulted to 1, and the guard `attempt < max_retries - 1`
   evaluates to `0 < 0` -- so nothing was ever retried on a 429/5xx/timeout.
   **This was the most serious finding, because the exposure is not uniform
   across the grid:** `raw` makes zero write-time LLM calls, extracted /
   structured / hierarchical make 1+N per chunk, and `hybrid` makes one per
   query. Worse, hybrid's query-time call sits INSIDE MemoryArena's
   per-episode try/except (`run_shopping.py:920`), so a failure there was
   silently recorded as a TASK FAILURE rather than crashing -- systematically
   depressing hybrid's measured success rate relative to cosine/bm25, which
   make no query-time call and cannot fail this way. Unfixed, this could
   have manufactured a "reranking doesn't pay for itself" result out of API
   flakiness. Fixed: `max_retries=5` with exponential backoff, plus a broad
   fallback in `HybridReranker._rerank` that degrades to unranked pool order
   instead of failing the task, with `rerank_calls` / `rerank_fallbacks`
   counters so the degradation rate is REPORTABLE. **Report that rate in the
   paper.** Corroborating evidence this was already biting: four uncommitted
   config files were a hand-rolled retry lane on port 8010 covering exactly
   the four most LLM-heavy cells.

2. **Empty completions silently poisoned `summarized`** (`src/llm_client.py`).
   A persistent empty completion returned `""`; `summarized` then stored the
   empty string, `get_embedding("")` produced a zero vector, and the entry
   could never be surfaced by cosine -- the session's content was lost with
   no exception and no counter. The same event made the JSON strategies crash
   loudly. Two different silent biases, one root cause. Fixed: raises
   `EmptyCompletionError`, retried as transient.

3. **`resume: True` would have reused pre-fix results in all 15 cells**
   (`scripts/generate_memoryarena_configs.py`). 79 per-task result files plus
   ~1073 trajectory artifacts existed under
   `third_party/MemoryArena/results/shopping/`, covering every config, all
   computed under the old prompt envelope. Fixed to `False`; the archive
   procedure is in `docs/011-vm-fresh-start-run-instructions.md`.

4. **Aggregation double-counted stale runs** (`scripts/aggregate_results.py`).
   It iterated every dir under `results/` with no latest-run selection, and
   4-7 dirs existed per config (7 for `raw_cosine`, 1 for `structured_hybrid`).
   `aggregate_per_task` therefore emitted each (config, task_id) once per run
   with conflicting `overall_success` values from different revisions, so any
   mean or CI mixed incompatible runs weighted by re-run count. Fixed with
   latest-run-per-(config, task) selection.

5. **`run_all.sh` would have died after cell 1 of 15.** Its `GRID_TASKS`
   default included `search`, whose `query_ids: all` placeholder makes
   `run_search.py:264` iterate the string into `['a','l','l']`, match nothing,
   and `sys.exit(1)`. Fixed by removing `search` from the default.

### Dead config keys removed

`retrieval_top_k` and `seed` in `configs/base.yaml` were read by NOTHING
(verified: the only occurrence of either string in the repo was that file).
Because `config_used.yaml` snapshots `base.yaml` as the run's provenance
record, they were recording controls that controlled nothing. Removed;
top-k is now `RETRIEVAL_TOP_K` in
`src/adapters/pluggable_memory_system.py`, citing `settings.py:12`.

### Statistical power: why n=150 and not n=5

`task_file_limit` was 1, which is tasks PER CATEGORY across 5 categories =
**n=5 per cell**, not 150. At n=5 the standard error on a cell's success rate
is ~22 percentage points, so no ranking among the 15 cells would be
distinguishable from noise. n=30 gives ~9pp (pairwise MDE ~36pp); n=150 gives
~4pp (pairwise MDE ~16pp) -- the first setting at which the 5-15pp effects
this study is chasing are detectable at all. Set to 30 (=> n=150, 2250 tasks).

Cost, measured rather than estimated: median **100s/step** across 378 real
step transitions in the pre-fix artifacts, x6 steps = ~10 min/task => ~6-7
days on 3 parallel lanes. The hybrid lane is the long pole (extra LLM call
per query), and total wall clock is the slowest lane. The earlier "~17 day"
figure assumed serial execution.

### Analysis plan -- decide BEFORE seeing results

15 cells means 105 pairwise comparisons. Reporting the winners of 105 tests
is p-hacking, and a Bonferroni correction across 105 would erase every real
effect. Analyze as the 5x3 factorial it is (write-strategy and
retrieval-method main effects plus interaction, e.g. logistic regression on
per-task binary success), and pre-specify the two or three focal contrasts --
suggested: raw vs. summarized within each retrieval method, and hybrid vs.
cosine within each write strategy. Committing to this before the run is what
makes it credible.

### Still-open items

- **Run-to-run variance is unmeasured** with one run per cell and is fully
  conflated with between-cell differences. One replicate cell (~8h) would
  quantify it. Not yet decided.
- **The >2048-token entry rate is unmeasured** -- only `raw` stores
  uncompressed observations, so it alone is exposed to very long entries.
  Needs `--save-trajectories`.

## 9. `extracted_hybrid` data-integrity bug (2026-07-25) -- delete and re-run

Discovered during a post-crash forensic audit (grid stopped when Azure
OpenAI credits ran out mid-run, `401 PermissionDenied`). Confirmed via two
independent passes -- an initial spot-check, then an exhaustive per-config,
per-category audit across all 15 configs x 5 categories.

**Finding:** of `extracted_hybrid`'s 150 nominally "completed" task result
files, only **7 are real** (`baking` items 0-6). The other **143** --
`baking` items 7-29 plus all of `electronics`/`grocery`/`beauty`/`home` --
are fake stubs: `interaction_history` shows exactly one turn (the priming
exchange, assistant replies `"Ok."`), then `score`/`success`/matched-steps
all read 0.0 with no real search/click action ever attempted. The stub
block for `baking` items 7-29 was written at a suspiciously uniform ~31s
interval (15:37:54-15:49:28), consistent with the harness marking tasks
"done" while the agent loop was actually dying at the API boundary rather
than genuinely failing the task.

**Root cause (probable, not fully confirmed):** an artifact of one of the
overnight crash-restart cycles (torch import bug / missing Python packages
/ RAM-driven lane kills / Azure credit exhaustion) -- the harness continued
writing step_results after the underlying agent call started failing,
rather than treating an API-boundary failure as a crash and leaving the
task unrecorded.

**Verified NOT present in any other config.** All other 14 configs x
sampled categories show real multi-turn interactions (minimum 9 turns
across every sampled file) and plausible step-match rates (20-47%), with
no ambiguous middle ground -- the fake/real separation is total, not a
matter of degree. A superficially plausible test ("zero `run_*.log` files
in a category = contaminated") is a FALSE signal and must not be used: run
logs are only ever written under a config's `baking/` subdirectory by
design, regardless of which category is actually running, so e.g.
`raw_bm25/electronics` has zero run logs and is nonetheless fully real
(verified directly via turn counts and step-match rate). The reliable test
is interaction_history turn count + step-match rate, not log-file presence.

**Action:** delete `results/shopping/extracted_hybrid/` entirely (all 5
categories, including a bogus `summary_all.json` that currently reports
`num_task_done: 150` against the real 7) and re-run all 150 tasks from
scratch once compute resumes. Not worth attempting to salvage the 7 real
`baking` tasks given the resume-state risk.

**Secondary integrity findings from the same audit (benign, noted for
completeness):**
- No duplicate `step_results` files anywhere across all 15 configs -- the
  aggregator's per-`(config, task_id)` uniqueness holds.
- 9 categories have one extra in-flight `interaction_history` record beyond
  their last `step_results` item (the task that was mid-flight when a lane
  got killed). No matching result file exists, so the aggregator (which
  keys off `step_results`) is unaffected.
- A few duplicate `item_0` `interaction_history` files exist in
  `extracted_cosine/baking`, `raw_bm25/baking`, `raw_hybrid/baking` --
  resume-restart artifacts. Only one `step_results` file survives per item
  so reported results are unaffected, but if `interaction_history` is ever
  parsed directly for token/cost accounting, dedupe by latest timestamp or
  risk double-counting.

## 10. Grid coverage as of the 2026-07-25 credit-exhaustion crash

Excluding the contaminated `extracted_hybrid` above, **1,242 real completed
tasks out of 2,250 planned (55%)**, very unevenly distributed:

| Coverage | Configs |
|---|---|
| 150/150 (fully complete) | `raw_cosine`, `raw_bm25`, `raw_hybrid` |
| 3 of 5 categories (~82-98/150) | `summarized_*` (all 3), `structured_*` (all 3) |
| baking-only (7-19/150) | `extracted_cosine` (10), `extracted_bm25` (7), `hierarchical_*` (all 3, 17-19) |
| contaminated, needs full re-run | `extracted_hybrid` |

`grocery` and `home` are the least-covered categories overall. **The full
5x3 factorial is not currently estimable from this data** -- if a paper
deadline forced an interim analysis, the largest balanced design the
surviving data would support is a reduced 4-write-strategy (raw,
summarized, structured, plus whichever of extracted/hierarchical catches
up) x 3-retrieval-method design restricted to the 3 categories all of them
share (baking, electronics, beauty), NOT the full 5x3 grid. This is a
coverage/completeness caveat, not a statistical one -- it stands regardless
of which contrasts get tested once the grid actually finishes.

## Independent audit, 2026-07-25 ~18:40 UTC (live grid, 11 non-`extracted_hybrid` configs)

Read-only forensic audit of the running grid. Findings below are new (not
the two already-known bugs: `extracted_hybrid` stubs, resume-skip).

### A single transient `/memory/add` 500 kills a whole lane, silently

Confirmed root cause of `summarized_cosine` dying at 18:33 UTC mid-run
(stopped at grocery 11/30, home 0/30 -- 49 tasks short):

- `src/llm_client.py::get_embedding` exhausted its 5 retries against a
  spurious Azure `400 unknown_model: text-embedding-3-small`.
- -> `/memory/add` returned 500.
- -> `third_party/MemoryArena/run_shopping.py:1015` `memory.add(entry)`
  raises `requests.exceptions.HTTPError`, **uncaught**.
- -> `src/runner.py:150` `subprocess.run(..., check=True)` raises
  `CalledProcessError`.
- -> `scripts/run_lane.sh` (`set -euo pipefail`) exits, its `trap cleanup
  EXIT` kills that lane's memory + env servers.

The lane then just is not there any more. Nothing alerts. The ~150-170 min
gaps visible in every config's inter-task timing history are the signature
of this having already happened repeatedly tonight across essentially all
lanes, each time requiring a manual relaunch. **Methodological caveat:**
"time to complete a config" is therefore not a clean latency measurement --
it includes unattended dead time.

The `get_embedding` retry loop was added precisely to survive this class of
blip (see its docstring), but 5 retries with exponential backoff was not
enough. The retry helps; it does not close the hole. The hole is that a
memory-write failure is fatal to the run rather than degrading it.

### Write-strategy cost/latency scales with store size (headline cost finding)

Mean `/memory/add` wall-clock latency, measured from lane run logs, first
10 vs last 10 calls of the current run:

| Strategy | first-10 avg | last-10 avg | max observed |
|---|---|---|---|
| `summarized_*` | ~7 s | ~7-10 s | 166 s |
| `structured_*` | 13-20 s | 18-26 s | 127 s |
| `extracted_*` | 53-72 s | 60-83 s | 248 s |
| `hierarchical_*` | 56-82 s | 90-102 s | **380 s** |

`extracted_facts` does conflict resolution (retrieve similar existing facts,
LLM-compare) before each add, so per-add cost grows with the store.
`hierarchical` composes `ExtractedFactsStrategy` + `SummarizedEpisodesStrategy`
(`src/write_strategies/hierarchical.py`), so it pays that cost plus a
summarization call -- it is the worst case, and it is *still growing*.

This is a real cost-benefit result for the paper, not just an ops problem:
the expensive write strategies cost ~10x the cheap ones per memory write and
the gap widens as memory fills. Per-task wall clock: `summarized_*` /
`structured_*` ~7-15 min, `extracted_*` / `hierarchical_*` ~38-70 min.

**This interacts fatally with the previous finding.** MemoryArena's
`MemoryClient` read timeout is 300 s. `hierarchical_cosine` has already
produced a 380 s add (one `ReadTimeoutError` retry at 18:17 UTC). As stores
grow, adds will cross 300 s routinely, exhaust the client's retries, and
kill lanes via the exact path above. The expensive-strategy lanes are on a
trajectory where they cannot finish.

### Azure content filter silently disables conflict resolution

6,820 occurrences across lane memory-server logs of Azure returning
`400 content_filter` with `innererror.content_filter_result.jailbreak =
{detected: true, filtered: true}` on the **conflict-resolution** prompt.
Handled, not crashing -- `src/write_strategies/extracted_facts.py:173`
prints `[extracted_facts: conflict resolution content-filtered, defaulting
to ADD]` and falls through to a plain ADD.

**This is a confound that must be disclosed.** For a large fraction of
writes, `extracted_facts` (and therefore `hierarchical`) is not doing the
conflict resolution that defines it -- it degrades to append-only. Azure's
jailbreak classifier is firing on a benign "do these two facts conflict?"
prompt over shopping data. The affected-write fraction should be reported.
Sibling fallbacks exist at `structured.py:77`, `summarized_episodes.py:63`,
and `retrieval/hybrid_reranker.py:100` (hybrid rerank falling back to pool
order) -- the hybrid one matters for the same reason and should be counted
too, since "does hybrid's extra LLM call pay for itself" is a central
question and hybrid silently is not always making that call.

### `overall_success` is the wrong metric to report

`overall_success` requires all 6 steps of a task to match ground truth. It
is 0 for every config/category except `raw_bm25`/beauty (2) and
`raw_hybrid`/beauty (1) -- **3 successes in ~1,400 completed tasks**. This
is expected, not broken: at a ~28% per-step match rate, 0.28^6 ~ 0.05%. The
metric with signal is the step-level match rate (`matched_steps` summed over
`total_steps`). Also note `reward` is `None` in **every** step of every
result file across all 15 configs -- structurally unpopulated by this
WebshopPlus variant, not corruption, but unusable as a metric.

### Interim step-level match rates (NOT final -- unequal n, unequal categories)

| Config | tasks | step match % |
|---|---|---|
| `raw_cosine` | 150 | 31.0 |
| `raw_bm25` | 150 | 31.4 |
| `raw_hybrid` | 150 | 28.9 |
| `summarized_cosine` | 101 | 27.6 |
| `summarized_bm25` | 100 | 28.0 |
| `summarized_hybrid` | 96 | 24.1 |
| `structured_cosine` | 88 | 27.5 |
| `structured_bm25` | 88 | 26.5 |
| `structured_hybrid` | 84 | 29.0 |
| `extracted_cosine` | 10 | 23.3 |
| `extracted_bm25` | 8 | 22.9 |
| `hierarchical_cosine` | 17 | 21.6 |
| `hierarchical_bm25` | 20 | 24.2 |
| `hierarchical_hybrid` | 17 | 17.6 |

**`raw` -- the do-nothing baseline -- is currently the best write strategy
on all three retrieval methods.** Every "smarter" strategy is at or below
it. Heavy caveats: `raw` is the only one with all 5 categories (the
categories are not equally hard, so this is confounded with category mix),
and the low-n configs are unstable. But the direction is consistent enough
to flag now, and it is the single most important thing to confirm or refute
once coverage is balanced -- combined with the cost finding above, the
current data says the expensive strategies cost ~10x more per write and buy
nothing.

### Cost to date

`results/usage_log.jsonl`: 317,798 records, **$35.81 estimated total**.
Per-lane tags confirm attribution is working. The tags also show
`extracted_*`'s first (largely discarded) run burned ~$3.01 for 19 completed
tasks, vs ~$3.30 for ~100 tasks on `summarized_*` -- roughly 17x the cost
per completed task.

### Verified clean (no issue found)

- All 15 config JSONs: `memory_system_name` matches filename, no duplicate
  memory/env/upstream port assignments, `task_file_limit` / `max_steps` /
  `task_category` uniform. Live `ss -ltnp` bindings and every server
  process's `/proc/<pid>/environ` match the config files exactly -- no
  cross-wiring despite tonight's port recycling.
- No cross-contamination between write strategies. Each lane's
  content-filter fallback fingerprint matches its declared strategy.
  (`[extracted_facts: ...]` appearing in `hierarchical_*` lanes is correct
  -- `hierarchical` composes `ExtractedFactsStrategy`.)
- Data integrity across all 14 configs with data: zero duplicate/conflicting
  result files for any task_id, zero timestamp inversions, zero
  `matched_steps > total_steps`, zero `success=true` with 0 matches, zero
  NaN, all `task_id` / `source_file` / `timestamp` fields internally
  consistent, `total_steps == 6` uniformly (no 1-turn stubs).
- `raw_*` results untouched since completion (09:05-10:49 UTC).

**Evidence-preservation caveat:** `/tmp/lane_<port>_memory_server.log` is
truncated (`>`) on every lane relaunch, and ports are recycled across
configs. The `raw_*` runs' memory-server logs no longer exist -- they were
overwritten by `extracted_*` reusing ports 8000/8010/8020. Runtime error
rates for the three completed `raw_*` baselines are therefore
unrecoverable, which matters because those are the baselines everything
else is compared against.

## Health check, 2026-07-25 ~19:25 UTC (post-fix, 11 of 12 lanes live)

### Resume re-ingests prior steps' memory through the write strategy again

Newly traced, and it has a real methodological consequence, not just an ops
cost. `third_party/MemoryArena/run_shopping.py:1093-1094` calls
`backfill_memory_from_artifacts(memory, step_artifacts, start_step - 1)`
whenever a *partially completed* task is resumed. That function
(`run_shopping.py:823-856`) replays every prior step's per-turn entries
through `memory.add()` into a fresh store, reconstructing them from the
persisted `interaction_history` payload via
`extract_internal_interaction_artifact` (`:545-563`).

**Why this matters for the paper:** for `raw` the replay is deterministic
(entries are stored verbatim). For `extracted` / `structured` /
`summarized` / `hierarchical` it is NOT -- each replayed entry re-runs the
strategy's LLM calls (fact extraction, conflict resolution, summarization),
which are nondeterministic and, on Azure, subject to the content-filter
fallback documented above. **A task that was resumed therefore has a memory
store that is not the store the original partial run built.** Any task
spanning a crash-restart is a mixture in the same sense the pre/post
prompt-envelope fix tasks are. Given how many restarts happened tonight
this is not a rare edge case, and the affected task count is recoverable
(a task was resumed iff its `interaction_history` has step artifacts
predating its `step_results` timestamp) -- worth counting and disclosing
rather than assuming it is negligible.

**Ops corollary (also a cost data point):** the replay is charged at the
write strategy's full per-add price, and for `hierarchical` that price
grows with store size. Measured live on `hierarchical_cosine`: resuming
`baking/item_17` at step 5/6 required replaying 38 entries (steps 1-4, of
9/6/10/13 turns), running at ~80 s/add and rising -- ~50 minutes of paid
API calls purely to rebuild state before a single new step executed. The
lane emits no `=== task=... step=N/6 ===` line during this window, so it
is easily mistaken for a hang. Because each crash re-pays this, a lane
that crashes often enough can spend most of its wall clock on replay.

### No Azure throttling -- the expensive strategies are latency-bound, not rate-limited

Checked across all 12 lanes' logs at 19:25 UTC: zero genuine HTTP 429s
(apparent "429" grep hits are substring matches inside `content-length`
values). Live response headers read
`x-ratelimit-remaining-requests: 499/500` and
`x-ratelimit-remaining-tokens: ~487k/500k` on every lane sampled. So the
~10x per-write cost gap between cheap and expensive strategies reported
above is intrinsic to the strategies (serial LLM calls per entry, growing
conflict-resolution retrieval), **not** an artifact of provider rate
limiting or of running 11 lanes concurrently. That strengthens the
cost-benefit claim: it should replicate on an unthrottled single-lane run.

The `get_embedding` retry added earlier is demonstrably working -- 4-20
`retrying in Ns` events absorbed per lane with no lane death attributable
to them. But its total backoff is only 1+2+4+8 = 15 s across 5 attempts,
and `hierarchical_hybrid` still died at 19:10 UTC when a spurious Azure
`400 unknown_model: text-embedding-3-small` outlasted that window
(`/tmp/lane_8110_memory_server.log`), reproducing the exact fatal path
described in the 18:40 audit. The 300s->900s memory-client timeout fix
addresses a *different* failure mode and does not cover this one.

### Cost to date

`results/usage_log.jsonl`: 334,610 records, **$37.66 estimated** (up from
$35.81 at 18:40). Zero malformed lines; all 12 lanes' per-config tags are
present and being appended. Note the log carries two generations of tags
for `extracted_*` and `raw_*` (ports 8000/8010/8020 from the earlier run,
8030/8040/8050 now) -- summing by tag alone double-counts the discarded
`extracted_*` first run, so cost-per-config must be computed by tag **and**
`ts` window, which is exactly what the `ts` field was added for.

### Data integrity: clean across all 12 live configs

Re-verified independently at 19:20 UTC over every `step_results` file in
all 12 running configs (658 files): zero `matched_steps > total_steps`,
zero null/NaN, `total_steps == 6` universally, zero 1-turn interaction
stubs (minimum 4 turns, median 4-7), and **zero within-category timestamp
inversions**. A naive filename sort suggests 1-7 "inversions" per config;
those are artifacts of lexical ordering (`item_10` before `item_2`) and of
categories not running in alphabetical order, not corruption -- worth
noting so a future audit does not re-raise it as a finding.

## 13. Implementation-fidelity audit vs BOTH references (2026-07-26)

Audit of `src/` against the two vendored references (`docs/memory-probe-main/`,
`third_party/MemoryArena/`). Findings below were spot-verified by hand, not
taken on the auditor's word. All four earlier parity fixes (`b6008ee`)
confirmed still in place and faithful to Memory Probe.

**Methodological note that must survive:** an earlier audit produced four
FALSE positives (top_k=5, no cosine score cutoff, BM25 tokenization, chunk
granularity) by diffing our code against
`third_party/MemoryArena/memory/memory_systems/rag.py` -- one of MemoryArena's
*competing baselines* -- as though it were the spec. Memory Probe governs the
write-strategy taxonomy and retrieval mechanics; MemoryArena governs only the
harness, environment and scoring. Those four remain correctly rejected. State
which reference governs any parity claim.

### 13.1 MEASURED: `extracted`'s conflict resolution is mostly not running

Counted directly from `/tmp/lane_*_memory_server.log` on the VM: **28,829**
`conflict resolution content-filtered` events, 1,400-2,200 in every lane.
Azure's jailbreak classifier false-positives on the benign ADD/UPDATE/NOOP
conflict prompt; the handler at `src/write_strategies/extracted_facts.py:173`
then defaults to plain ADD.

At roughly 19 events per completed task, `extracted` -- and `hierarchical`,
which composes `ExtractedFactsStrategy` -- degrade toward "append every fact"
rather than the designed dedupe/update behaviour. **This is the A1.5 item-2
measurement the analysis plan requires before interpreting contrast 2
(structured/hierarchical vs raw), and it biases that contrast.** The
denominator (total conflict-resolution attempts) is NOT recoverable: only the
filtered branch prints, and `_conflict_stats` dies with the memory-server
process (13.5). Report the absolute count and per-task rate, and state it is a
lower bound on degradation. `structured` extraction content-filter count is
**0**; embedding-retry count is **0**.

### 13.2 `structured` writes JSON; BM25 tokenises on `.split()` -- near-total term loss

`StructuredSchemaStrategy._add_record` stores `json.dumps(record,
sort_keys=True)` as entry content (`src/write_strategies/structured.py:83`),
while `BM25Retriever` tokenises with `content.lower().split()`
(`src/retrieval/bm25_retriever.py:18,34`).

Verified by running the actual tokeniser on a realistic record/query pair:
overlap is **zero tokens**, because every content word is glued to a quote,
comma or brace. The same content as plain text overlaps on 3 tokens.

Which reference governs: **neither**. The `.split()` tokeniser is a faithful
port of Memory Probe (`docs/memory-probe-main/retrieval/bm25_retriever.py:18`)
and is not the defect; Memory Probe never had a JSON-writing strategy, so this
combination is our own design choice. (Distinct from the rejected earlier
finding, which compared our tokeniser to `rag.py`.)

Effect: severely depresses `structured_bm25`, and the BM25 arm of
`structured_hybrid` (whose candidate pool degenerates to the cosine
contribution). `structured_cosine` unaffected -- embeddings tolerate JSON.
This undercuts the study's strongest novelty claim: one would conclude
"task-aware structure doesn't help under keyword retrieval" when the cause is
punctuation. If re-run: store a plain-text rendering as `content`, keeping
parsed fields in `metadata` (which `structured.py:85` already does).
Otherwise disclose, and consider reporting `structured` under cosine only.

### 13.3 `hierarchical` destroys its own summary layer

`HierarchicalStrategy.__init__` (`src/write_strategies/hierarchical.py:29-30`)
passes **the same `MemoryStore`** to `ExtractedFactsStrategy` and
`SummarizedEpisodesStrategy`. `_resolve_conflict` (`extracted_facts.py:137`)
therefore retrieves *summary* entries as conflict candidates, and on `UPDATE`
calls `store.update(target_id, new_fact, ...)` (`extracted_facts.py:183`),
overwriting an entire summary's content with a single short fact and
re-embedding it. `_tag_layer` then relabels it `layer="fact"`. Since
`add_chunk` is called per turn, turn N's facts can destroy turn N-1's summary
-- the layer that is the strategy's entire point. A `NOOP` against a summary
silently drops the fact instead.

Governed by neither reference (`hierarchical` is this project's own addition),
but it violates its own docstring invariant. Not fixable mid-run. Post-hoc
incidence check: count entries per `layer` per task against the expected one
summary per turn.

### 13.4 Query-time failure exposure is asymmetric across retrieval methods

`cosine` and `hybrid` both call `store.retrieve` -> `get_embedding(query)`, a
network call that raises after retries (`src/retrieval/store.py:116`;
`hybrid_reranker.py:65` sits OUTSIDE its own try at `:89`). `bm25` makes
**zero** query-time network calls. An exception propagates into `run_episode`'s
handler (`run_shopping.py:920/986`), aborting the episode at turn 1 and
recording an ordinary failure -- `build_global_summary`
(`run_shopping.py:1241-1261`) never surfaces `error`, so it is
indistinguishable from genuine agent failure.

Infra blips can therefore subtract success from the 5 `*_cosine` and 5
`*_hybrid` cells and **never** from the 5 `*_bm25` cells. Currently **latent**:
measured embedding-retry count is 0 (13.1). Disclose as a structural
asymmetry; in any re-run, degrade `_retrieve` to "None" instead of raising.

### 13.5 Degradation counters exist but are never persisted

`_conflict_stats` (`extracted_facts.py:73-85`) and
`HybridReranker.rerank_calls/rerank_fallbacks` (`hybrid_reranker.py:57-58`)
have no non-test consumer; they die with the memory-server process, and
`run_grid_config` copies only MemoryArena's `summary.json`
(`src/runner.py:196`). `StructuredSchemaStrategy` and
`SummarizedEpisodesStrategy` have no counter at all. Only the `print()` lines
in `/tmp/lane_*_memory_server.log` survive -- which is how 13.1 was recovered.
**Harvest those logs before they rotate.**

The fallbacks are also **not equally severe**: `summarized` stores a
placeholder (one useless-but-present entry) whereas `extracted` and
`structured` return `[]`, losing the step's memory entirely -- an asymmetry
favouring `summarized` whenever the filter fires.

### 13.6 Fair-but-disclose: the write unit is one TURN, not a session

`build_memory_entries` (`run_shopping.py:806-820`) emits one string per turn
and `run_shopping.py:1013-1015` calls `memory.add` per turn. So `summarized`
compresses a single turn, not a multi-turn session as in Memory Probe
(`strategies/summarized_episodes.py:41-53`); `extracted` runs extraction plus
conflict resolution per turn (hence the store growth and latency in section 5);
and `raw` stores a full WebShop observation page per entry, where Memory Probe
chunked ~3 short conversational turns.

With `top_k=5` fixed for all cells, `raw` injects ~5 full pages while
`extracted`/`structured` inject ~5 one-line facts. The flat top-5 is inherited
from Memory Probe and so is defensible, but the disparity is far larger here
because the content unit is a web page rather than a chat utterance. **This is
a plausible alternative explanation for any `raw` advantage and must be stated
wherever contrast 1 or 2 is reported.**

### 13.7 Minor / inherited

- `MemoryStore.update` doesn't invalidate the BM25 index (rebuild triggers on
  size change only, `bm25_retriever.py:29`), so BM25 scores stale text after an
  UPDATE. Memory Probe has the identical bug -- inherited, not ours. Affects
  only `extracted` and `hierarchical`, the strategies that call `update`.
- Write-strategy calls actually run at **temperature 1**, not 0:
  `_requires_default_temperature("gpt-5-mini")` is True
  (`src/llm_client.py:122-125`) so the kwarg is omitted. Consistent with the
  existing no-reproducibility caveat, but `llm_client.py`'s docstring claim
  that temperature is "a real, loggable parameter" is misleading for the model
  in use -- do not repeat it in the paper.
- On-disk generated configs are stale (`timeout: 300`) for 14 of 15 cells; only
  a `run_lane.sh` launch regenerates them to 900. Any manual `run_grid_config`
  path silently reverts to the timeout that commit `4fb245a` fixed.

## 14. API-outage fabricated results -- a REPRODUCIBLE harness behaviour (2026-07-26)

**Second occurrence of the same mechanism, which upgrades it from a one-off
accident to a property of the harness that must be disclosed.**

### What happened
Azure credit was exhausted at ~20:05 UTC mid-run. Three lanes logged 3,800-4,200
auth failures each. Rather than aborting, `run_shopping.py` kept marking tasks
`done` and writing `step_results` containing no real work, at ~one per 30s.
`watchdog2` then relaunched the dead lanes, producing more. Caught ~30 min
later; all lanes stopped and **129 fabricated tasks (898 files) quarantined**
to `archive/fake_stubs_credit_outage_20260726/`.

### Signature (identical to the earlier `extracted_hybrid` incident)
`interaction_history/eval_item_N_step_1_*.json` holds exactly one turn -- the
priming exchange, assistant replies `"Ok."` -- with score/success/matched steps
all 0 and no search or click ever attempted. A result file is written anyway,
at a near-uniform ~30s cadence against 30-70 min for genuine tasks.

### Why it is reproducible rather than bad luck
Occurrence 1 (`extracted_hybrid`, 143 tasks) followed a crash; occurrence 2
(129 tasks) followed credit exhaustion. Different triggers, identical outcome:
**whenever the agent's LLM calls fail wholesale, the harness records completed
tasks instead of failing.** Two independent causes yielding the same artefact
means any future infra failure will silently fabricate data again.

Contributing detail: the agent's own inference does not pass through
`src/llm_client.py` (it uses MemoryArena's vendored client via
`OPENAI_BASE_URL`, see A1.4), so our retry and error handling cannot see or
stop these failures. Only orchestration-level detection can.

### Distribution of the 129 (contiguous tails -- how it was verified)
| config | category | fabricated items |
|---|---|---|
| hierarchical_cosine | electronics | 15-29 |
| hierarchical_cosine | grocery | 0-25 |
| hierarchical_hybrid | electronics | 16-29 |
| hierarchical_hybrid | beauty | 16-29 |
| hierarchical_hybrid | grocery | 0-29 |
| hierarchical_hybrid | home | 0-29 |

`hierarchical_bm25` and all three `extracted_*` were unaffected. The strict
contiguity -- real work up to the outage, stubs to the end of each category --
corroborates the detection rather than relying on the turn-count heuristic
alone.

### Implication for the paper
Per-cell `n` must be reported as the **post-quarantine** count. A raw file
count is not a task count; an integrity pass (turn count plus timestamp
cadence) is mandatory before analysis and should be stated as part of the
method. Worth its own sentence in Limitations: **a naive run of this harness
through an API outage silently produces plausible-looking null results.**

### Detection tooling
`~/quarantine.py` on the VM (dry-run by default, `--execute` to move files).
It moves BOTH `step_results` and `interaction_history` per affected task --
moving only one leaves `build_resume_state` treating the task as partially
complete, so it would never be re-run.

### State after quarantine
1,725 / 2,250 valid tasks. 9 cells complete at n=150 (`raw`x3, `summarized`x3,
`structured`x3). 6 partial: `extracted_bm25` 66, `extracted_cosine` 66,
`extracted_hybrid` 53, `hierarchical_bm25` 67, `hierarchical_cosine` 61,
`hierarchical_hybrid` 62. Re-scan confirms zero remaining stubs.

## 15. THIRD fabrication event, and why the first safeguard failed (2026-07-28)

Credit on the replacement account ran out at ~22:50 UTC. Same mechanism as
section 14 (harness marks tasks done while every agent call 401s), so this is
now three occurrences across three distinct triggers -- crash, credit
exhaustion, credit exhaustion. Treat fabrication-on-infra-failure as a
**standing property of the harness**, not an incident class.

**12 fabricated tasks** this time (vs 129), contiguous tails as before:
`hierarchical_bm25/home` items 27-29 and `hierarchical_hybrid/home` items
21-29. Quarantined to `archive/fake_stubs_credit_outage_20260728/`; re-scan
confirms zero stubs remain.

### The safeguard partially failed -- worth recording, because the fix is subtle
`watchdog3` had a circuit breaker that refused to relaunch any lane whose log
showed auth errors. It caught exactly one lane and kept relaunching the rest
in a 60s loop. Cause: `run_split_lane.sh` truncates its own log on start, so
every relaunched lane presents a clean log to the next pass. **A per-lane,
log-derived health signal is self-erasing and cannot detect a persistent
account-level fault.**

`watchdog4` fixes this by checking auth **centrally, once per loop iteration,
before any relaunch** -- auth is a property of the account, not of a lane's
log, so truncation cannot defeat it. On failure it kills all lanes and exits
non-zero rather than waiting, on the principle that an idle stopped run costs
nothing while a looping one silently corrupts data. Verified against the dead
key: refuses to launch, 0 lanes started.

### Method implication (extends 14)
The integrity pass is not optional and must be re-run after **every** infra
interruption, not once at the end. Detection latency directly bounds the
damage: ~30 min of looping produced 129 fabricated tasks, ~25 min with a
partial breaker produced 12.

### State after quarantine
2,161 / 2,250 valid. 9 cells complete at n=150. 6 partial: `extracted_cosine`
147, `extracted_bm25` 145, `extracted_hybrid` 139, `hierarchical_bm25` 132,
`hierarchical_hybrid` 126, `hierarchical_cosine` 122. **89 real tasks
remain.**

### Cost note for the cost-benefit section
The final tranche bought only ~9 real tasks before exhausting, implying a tail
cost far above the ~Rs 34/task blended average measured earlier. Consistent
with the store-growth effect in section 5: per-task cost rises through a
category as the memory store fills, so late tasks in the expensive strategies
are the most costly in the whole grid. Any cost-per-task figure quoted in the
paper should be presented as a **range across the run**, not a single mean.

**Correction (2026-07-29):** the store-growth claim above is NOT supported by
the usage log. Memory-side cost per task measured over the whole third-key run
(436 tasks, Rs 5,858) and over the final tranche alone (27 tasks, Rs 365) is
**identical at Rs 13.4-13.5/task** -- flat, not rising. The "tail is more
expensive" inference came from watching credit die, not from measurement.
Total cost/task using the balance as ground truth is ~Rs 32 (implying
agent-side inference ~1.4x the logged memory-side cost). Per-task *latency*
does grow with store size (section 5 / the 18:40 audit) -- cost does not.

## 16. Deep forensic audit (2026-07-29) -- two aggregation-path bugs, one new fabrication variant

Audit going beyond the standard A1.5 pass (which reported clean). Two findings
were hand-verified before being recorded here; both would have corrupted the
final analysis silently.

### 16.1 BLOCKER: the aggregator sees only 60 of ~145 tasks per expensive cell

`summary_all.json` is written per `run_shopping.py` invocation, and
`src/runner.py:196` copies it to the run dir as `raw_output.json`, which is
what `scripts/aggregate_results.py:150` reads. The category-split lanes
introduced on 2026-07-26 (`scripts/run_split_lane.sh`, each lane owning a
disjoint category subset) therefore write **one summary per lane, not per
cell** -- and only the surviving `__b` lane's summary is picked up.

Verified on disk: every `extracted_*` / `hierarchical_*` `raw_output.json`
contains exactly **60 rows covering only `beauty` + `home`**, while
`raw_cosine` and `summarized_cosine` correctly contain 150 rows across all 5
categories. `hierarchical_cosine` has **no `raw_output.json` at all** (its
`summary_all.json` was never written).

| cell | tasks on disk | visible to aggregator |
|---|---|---|
| extracted_bm25 | 147 | 60 (beauty+home) |
| extracted_cosine | 149 | 60 (beauty+home) |
| extracted_hybrid | 141 | 60 (beauty+home) |
| hierarchical_bm25 | 136 | 60 (beauty+home) |
| hierarchical_cosine | 128 | **0** |
| hierarchical_hybrid | 131 | 60 (beauty+home) |
| the 9 complete cells | 150 each | 150 each (exact) |

**The data on disk is complete and valid** -- this is purely an aggregation
input defect. Untreated it would run the paired model (A1.1) on a
`beauty`+`home` subsample for the six expensive cells, and silently violate
A1.5 item 4 (task-id set equality) while every check still "passed".
Root cause is our own split-lane design, not the harness.

**Fix: aggregate from `step_results` on disk, not from `summary_all.json` /
`raw_output.json`.** Also note `results/aggregated_per_task.json` is stale
(450 rows, `raw_*` only, mtime 2026-07-25).

### 16.2 BLOCKER: quarantined fabricated tasks survive in the aggregation input

`~/quarantine.py` moves `step_results` + `interaction_history` per affected
task but never touches `summary_all.json`. So the section-15 fabricated tasks
are still listed as `task_done: true` in the summaries, with `result_file`
paths pointing at files that no longer exist. Verified:

- `results/hierarchical_bm25_shopping_1785279992604083822/raw_output.json` --
  3 dead rows (`home_item_27,28,29`)
- `results/hierarchical_hybrid_shopping_1785279862115601289/raw_output.json` --
  9 dead rows (`home_item_21`-`29`)

Re-running aggregation today would re-import all 12 fabricated nulls. A third
dir carries 44 dead rows from the section-14 event and is excluded only by the
latest-run-wins tiebreak, i.e. by luck. Fixing 16.1 (aggregate from
`step_results`) fixes this too, since quarantine does remove those.

### 16.3 NEW fabrication variant: it operates per STEP, not per task

The stub detector used so far only inspects `step_1`, so it cannot see a task
whose step 1 is real and whose later steps are fabricated. Scanning turn counts
across all 6 steps of all 2,178 tasks found **3 fabricated steps in 2 tasks**:

- `extracted_cosine/beauty/item_7` -- step 5 is 1 turn (`"Ok."` only). Turns
  per step `[4,7,7,4,1,4]`. Step 4->5 elapsed 21 s vs a 2.42-min median.
- `hierarchical_cosine/electronics/item_14` -- steps 5 AND 6 are 1 turn.
  Turns `[4,4,13,4,1,1]`. Step 4->5 elapsed 6 s.

Both are recorded as normal 6-step results with `matched: 2` and pass every
existing check. Numerically negligible (3 of 13,068 steps) but it proves the
fabrication mechanism is per-step, so **the integrity pass must scan all 6
steps**; a longer partial outage would produce many. Recommend excluding these
2 tasks and noting them.

Also surfaced **two outage windows not previously logged**: 2026-07-26 ~12:33
and ~19:36-19:46 (the latter accounting for 9 large intra-task gaps across the
expensive cells).

### 16.4 CLOSED: the `>2048-token raw entry` confound is negligible

Flagged twice as unmeasurable without `--save-trajectories`. It is measurable:
`wrap_user_prompt`'s output is embedded in the persisted conversation, so
retrieved entries can be parsed from `interaction_history` with
`<memory>(.*?)</memory>`.

| cell | uniq entries | median chars | max | >8,192 chars (~2,048 tok) |
|---|---|---|---|---|
| raw_cosine | 250 | 3,320 | 7,309 | **0** |
| raw_bm25 | 250 | 5,246 | 6,849 | **0** |
| raw_hybrid | 250 | 4,086 | 8,292 | **1 (0.4%)** |
| summarized_cosine | 250 | 1,886 | 2,697 | 0 |
| extracted_cosine | 233 | 126 | 341 | 0 |
| structured_cosine | 950 | 293 | 687 | 0 |

**0-0.4% exposure -- close this confound rather than caveating contrast 1.**
Labels: measures *retrieved* (top-5) entries not all stored entries; 8,192
chars is a conservative 4-chars/token proxy; ~250 entries/cell sampled.

### 16.5 Section 13.3 revisited: no summary destruction, but a worse problem

The per-`layer` count proposed in 13.3 is **impossible** -- `metadata["layer"]`
is never persisted (`build_interaction_history_payload`,
`run_shopping.py:689-710`; `extract_internal_interaction_artifact` hardcodes
`"memory_entries": []` at `:562`), and `tmp_tasks` files are verbatim task
definitions with no memory content.

An entry-size proxy does work (`extracted` entries are 111-341 chars,
`summarized` 800-2,700):

| cell | uniq entries | median chars | <400 ch (fact-shaped) | >=800 ch (summary-shaped) |
|---|---|---|---|---|
| hierarchical_cosine | 245 | 1,884 | **0 (0%)** | 245 (100%) |
| hierarchical_bm25 | 239 | 1,581 | 96 (40%) | 142 (59%) |
| hierarchical_hybrid | 240 | 1,748 | 68 (28%) | 172 (72%) |
| summarized_cosine (ref) | 250 | 1,886 | 0 | 250 |

Two readings: (1) **no evidence of wholesale summary-layer destruction** --
summary-shaped entries are 59-100% of what `hierarchical` retrieves, so 13.3's
feared failure mode did not materialise at scale; (2) **under cosine,
`hierarchical`'s fact layer never surfaces at all (0/245)** and its
retrieved-size distribution is indistinguishable from `summarized_cosine`
(median 1,884 vs 1,886). `hierarchical_cosine` is therefore close to a re-run
of `summarized_cosine` at retrieval time, which materially weakens contrast 2
for that cell. Caveat: shape is a proxy for the `layer` label, not the label.

### 16.6 QUANTIFIED: resume-replay contamination (was an open confound)

No artifact records "this task was resumed" -- the `"resume"` field in
`step_results` is just `args.resume` echoed (`run_shopping.py:1150`), true in
1,116/2,178 tasks and NOT per-task evidence. Two derived signals:

- **Exact lower bound: 2 tasks** (`extracted_bm25/baking/7`,
  `hierarchical_cosine/baking/17`) -- another item's artifacts interleave
  inside their step span, impossible without a resume since tasks run serially
  within a category.
- **Upper bound: 85 tasks (3.9%)** by intra-task gap >25 min; overcounts,
  since legitimate `hierarchical`/`grocery` steps routinely take 25-32 min.
- **`raw_* = 0`, and the cheap non-`raw` cells have at most 1 each.** So
  **pre-registered contrast 1 (raw vs summarized) has at most one resumed task
  on either side** -- effectively unaffected.
- Match-rate comparison gapped-vs-clean within each expensive cell shows no
  consistent direction, i.e. no detectable resume effect at these n.
- Zero timestamp inversions within any task.

**Correction to the earlier "Health check" entry:** it claimed replay is
deterministic for `raw` because entries are stored verbatim. That is false.
`extract_internal_interaction_artifact` sets `"memory_entries": []`
(`run_shopping.py:562`), so `backfill_memory_from_artifacts` always takes the
fallback reconstruction path, which differs from `build_memory_entries`
(`:807-820`) in three ways: `User Instruction` becomes the last user *message*
(memory-wrapped prompt included), `Agent Action` becomes raw
`output_message.content` rather than the parsed action, and `Done` is
recomputed as `i+1 == len(turns)` (so the last turn is always marked done,
even on a max-rounds timeout). **All five strategies replay different text.**

### 16.7 Corrections to earlier entries in this document

- **Section 5 per-task timings are wrong.** Measured (step-1 artifact ->
  `step_results` timestamp): `raw` 3.1-3.6 min (not ~5), `summarized` 8.7-9.0
  (not ~5), `structured` 8.9-9.7 (not ~15), `extracted` 36.6-37.5 (not
  ~50-55), `hierarchical` 45.8-49.5 (not ~80 avg). `structured` is
  approximately equal to `summarized`, not 1.7x it.
- **Section 13.1's count is low.** The archive
  (`archive/degradation_logs_20260726/degradation_events.txt`) holds **41,448**
  events, not 28,829. Per-task lower bounds are ~84/task (`extracted`) and
  ~44/task (`hierarchical`), not "~19".
- **Section 13.4 is not "latent".** 7 confirmed tracebacks in
  `/tmp/lane_8020_memory_server.log` show the exact path
  (`hybrid_reranker.py:65` -> `store.py:116` -> `llm_client.py:269` ->
  `AuthenticationError`) escaping the reranker's try and aborting an episode at
  turn 1 as an ordinary failure. All 7 are in the **discarded** gen-1
  `extracted_hybrid` lane, so 0 instances in retained data. State "confirmed
  reachable, 7 observed, all in discarded data".

### 16.8 Degradation rates: best defensible numbers (A1.5 items 1-2)

- **Content filter (item 2).** Lower bound only; the denominator is
  unrecoverable (`_conflict_stats` dies with the process). Taking the per-lane
  max of (archive snapshot, current live log) because neither source alone
  covers the run and they must not be summed: **`extracted_*` >=36,709**,
  **`hierarchical_*` >=17,385**, total retained **>=54,094** (excluding 5,245
  on the discarded gen-1 ports). `structured` and `summarized` content-filter
  counts are **0 exact**.
- **Rerank fallback (item 1).** **Zero `[hybrid_reranker: ...]` lines exist in
  any surviving log** (all 15 live logs plus the archive). Report contrast 3 as
  "no rerank degradation observed in any surviving log; denominator not
  persisted" -- not as a rate.

### 16.9 Checked and clean (so future audits need not repeat)

- **Cross-cell task-definition identity, strong form:** reconstructed the
  per-step `(step, target_asin, target_name)` signature from every result file
  -- **0 mismatches across 150 task_ids x up to 15 cells**, and 0 mismatches
  against `hf_task_cache` ground truth. No cell ran a stale task definition.
- All 2,178 `source_file` paths exist and match their own directory.
- All **13,068** referenced `steps[].log_file` artifacts exist; no step lacks
  an `interaction_history` file.
- `total_steps == 6` and `len(steps) == 6` in all 2,178; 0 unparseable; 0
  `matched > total`; 0 duplicate `step_results`.
- Item coverage is exactly 0-29 per category, gaps only as contiguous
  in-flight tails -- consistent with sequential progress, not scattered loss.
- `summary_all.json` for the **9 complete cells** is exact: n=150, no dupes,
  every `result_file` exists, `matched_steps` sums match disk recomputation
  (raw 283/279/260, structured 224/237/245, summarized 224/226/217).
- No step anywhere has 2 or 3 turns -- the real/fabricated separation is total,
  as section 9 reported.
- 30 stale `tmp_tasks` groups remain from quarantine (harmless -- nothing keys
  off `tmp_tasks` -- but a `tmp_tasks`-based progress count would over-report).

## 17. `hierarchical` implementation audit (2026-07-29) -- coherent design, defeated by the retrieval method

There is no reference implementation to diff against: `hierarchical` and
`structured` are labelled "(NEW)" in `docs/001-initial-spec.md:52,56`. Verified
directly -- Memory Probe (`docs/memory-probe-main/strategies/`) ships only
`verbatim_rag`, `extracted_facts`, `summarized_episodes` (zero occurrences of
"hierarch" anywhere in its tree), and MemoryArena's 12 baselines are whole
third-party products (Letta, Mem0, Zep, GraphRAG...), none a fact-layer +
summary-layer design. So this audit tests **internal correctness against the
strategy's own docstring**, not parity.

### 17.1 The headline: this is a design limitation, NOT a coding error

The cosine retrieval path was checked line by line and is **textbook-correct**:
rows L2-normalised with a zero-norm guard (`src/retrieval/store.py:99-103`),
query normalised (`:117-119`), clean dot product (`:121`), descending argsort
and `top_k` slice (`:122`). **No length term, no score inflation, no
truncation.** `get_embedding` only strips newlines (`src/llm_client.py:281-289`)
and a 1,900-char summary is far inside `text-embedding-3-small`'s 8k-token
limit. So section 16.5's 0-of-245 result is not produced by a retrieval bug.

Two upstream causes, both design-level:

1. **Summaries restate the query.** `build_memory_entries`
   (`third_party/MemoryArena/run_shopping.py:807-820`) embeds
   `User Instruction: {prompt_source}` verbatim in every chunk, and
   `SUMMARY_PROMPT` (`src/write_strategies/summarized_episodes.py:29-43`)
   instructs the model to omit nothing. Each ~1,900-char summary therefore
   contains a near-verbatim restatement of the WebShop task instruction --
   which *is* the retrieval query. A summary is close to a paraphrase of the
   query plus context; a ~130-char extracted fact is a decomposed fragment.
2. **Cosine has no document-length normalisation; BM25 does.** `BM25Okapi`'s
   default `b=0.75` (`src/retrieval/bm25_retriever.py:19`) penalises long
   documents. The two retrieval methods have *opposite* length biases.

**Decisive evidence that this is read-side, not write-side:** conflict
resolution always calls cosine `store.retrieve`
(`src/write_strategies/extracted_facts.py:137`) regardless of the cell's
configured retrieval method, so all three `hierarchical_*` lanes share an
identical write policy and comparable store composition. `hierarchical_bm25`
retrieved 40% fact-shaped entries and `_hybrid` 28% (16.5), so facts
demonstrably exist in the store in quantity. **A 40% -> 0% swing cannot come
from writes.**

**Framing for the paper:** "the write design is coherent; dense cosine
retrieval over a single undifferentiated pool structurally prevents the
precision layer from being read." Not "the code is wrong." Confidence high on
the mechanism; medium on the relative weight of length-bias vs
query-restatement, which cannot be separated without further paid embedding
calls.

### 17.2 Section 13.3's clobbering bug: CONFIRMED BY EXECUTION

Previously reasoned from source; now reproduced on the VM with a stub embedder
(constant vector so the 0.7 threshold always trips) and a stubbed
`llm_call_json` returning `UPDATE`:

```
T1 store: [('e993411d', 'hierarchical', 'summary', 1900 chars)]
T2:        e993411d  layer=fact  len=22  'User prefers red shoes'
           SUMMARY DESTROYED: True
T3 (NOOP): store grew 2 -> 3   # only the summary was added; the fact vanished
```

Path: `hierarchical.py:29-30` shares one store -> `extracted_facts.py:137`
unfiltered top-3 makes summaries eligible conflict candidates -> `:140` keeps
anything `score >= 0.7` -> `:183-187` `store.update(target_id, new_fact)` ->
`store.py:171-176` replaces `entry.content` outright and re-embeds, **with no
type, length or layer guard**. A `NOOP` against a summary silently discards the
fact instead. Both halves reachable; **certain (executed)**. Rare at scale per
16.5.

**One correction to 13.3, in the implementation's favour.** 13.3 lists
"`_tag_layer` then relabels it `layer="fact"`" as part of the harm. That
relabel is **correct** -- after the overwrite the entry genuinely is a fact, so
the tag is reporting the damage honestly, not compounding it. The harm is
entirely `store.update`'s unguarded overwrite.

### 17.3 Ordering (facts-then-summary) is CORRECT and should be defended

`ingest_session` writes facts (`hierarchical.py:33`) before the summary
(`:37`). Within one `add_chunk` the current turn's summary is not yet in the
store, so a fact can only contend with *prior* turns' entries.

Reversing it would resolve every fact against the summary of the very text it
was extracted from -- the most similar entry in the store, and one that by
construction "already fully captures" the fact. That is the worst possible
input to a 0.7-threshold ADD/UPDATE/NOOP decision: near-certain `NOOP` (fact
dropped) or `UPDATE` (fresh summary immediately clobbered). Summary-first would
turn 17.2 from an occasional cross-turn accident into a per-turn certainty.
Do not "fix" the ordering.

### 17.4 `hierarchical_cosine` is approximately a 5x-cost replication of `summarized_cosine`

Under cosine the fact entries are inert: written, embedded (paid for), never in
a top-5. Cosine has no corpus statistics -- no IDF, no collection-level
normalisation -- so adding N never-winning rows leaves the summaries' relative
ranking bit-for-bit unchanged (`store.py:121-122`). The `hierarchical_cosine`
top-5 is the `summarized_cosine` top-5 over the same summary set, consistent
with 16.5's identical median retrieved-entry size (1,884 vs 1,886 chars).

Residual differences are all cost or noise, not signal: occasional summary
clobbering (17.2) *degrades* the summary set relative to `summarized_cosine`;
the perturbation is non-deterministic because these calls run at temperature 1
in practice (13.7); and 16.7 measures `hierarchical` at 45.8-49.5 min/task vs
`summarized` at 8.7-9.0.

**Report it as a negative result rather than a wasted cell:** a two-layer
*write* design with a single flat `top_k=5` *read* has no mechanism to exercise
the second layer, and dense retrieval structurally prefers the coarse layer.
`hierarchical_bm25` and `hierarchical_hybrid` carry whatever contrast-2 signal
exists, and *why* they differ (BM25 length normalisation vs cosine's absence of
it) is the most publishable finding in this component.

### 17.5 The promised diagnostic probe was never possible -- at a deeper level than 16.5 said

16.5 attributed the impossibility to `run_shopping.py`'s artifact payload
omitting memory entries. The more basic cause: **the store is never serialised
at all.** `MemoryStore.save_json` / `to_dict` (`src/retrieval/store.py:198-237`)
have **zero callers** anywhere outside `store.py` (grepped `src/`, `scripts/`,
including `scripts/serve_memory.py` -- no `save`/`dump`/`atexit` hook exists).
The store lives only inside the memory-server process and is discarded on exit,
so `metadata["layer"]` never reaches disk under any configuration.

In memory the tagging is correct: `_tag_layer` (`hierarchical.py:43-48`) reaches
every entry (every id it receives provably exists -- `_add_fact` returns a fresh
`store.add` id at `extracted_facts.py:205`, `UPDATE` returns a `target_id`
`store.update` already confirmed, `NOOP` returns `""` filtered at `:105`), and
nothing later overwrites `layer` (`store.update`'s `metadata.update()` merges,
never deletes). Verified empirically over three turns on the VM.

### 17.6 Smaller defects newly found

1. **`_tag_layer` erases sub-strategy provenance.** `hierarchical.py:47` sets
   `entry.strategy = self.name` ("hierarchical"), overwriting the
   `"extracted"` / `"summarized"` label `store.add` had just written.
   `strategy` *is* in `to_dict()`, so this destroys the one
   layer-discriminating field that would have survived serialisation had
   serialisation existed. Low severity (moot given 17.5), high confidence.
2. **No `get_conflict_stats` passthrough.** Verified on the VM:
   `hasattr(HierarchicalStrategy_instance, 'get_conflict_stats')` is **False**.
   Any post-hoc rescue of `hierarchical`'s ADD/UPDATE/NOOP rates must reach
   through the private `strategy._facts`.
3. **Degradation log lines are mislabelled.** `HierarchicalStrategy` never
   overrides `name` on its children, so its content-filter prints are emitted
   under `[extracted_facts: ...]`. The only surviving degradation record
   (13.5, 16.8) therefore carries the wrong strategy name, and **16.8's
   `hierarchical_* >= 17,385` figure rests on lane/port attribution alone** --
   state that in methods.
4. **`ingest_session` can return the same id twice** (`hierarchical.py:41`) if
   two facts in one turn `UPDATE` the same target, contradicting
   `BaseStrategy.ingest_session`'s "IDs that were created" contract.
   `_tag_layer` running twice is harmless. Low severity.
5. **BM25 index staleness hits `hierarchical` hardest.** 13.7 notes
   `store.update` doesn't invalidate the BM25 index (rebuild triggers on size
   change only, `bm25_retriever.py:29`). `hierarchical` has the most `update`
   traffic *and* the largest text deltas (1,900 -> 130 chars), so
   `hierarchical_bm25` scores stale text more consequentially than
   `extracted_bm25` does.
6. **`SIMILARITY_THRESHOLD = 0.7`** (`extracted_facts.py:64`) was tuned for a
   fact-vs-fact store in Memory Probe. In a mixed store where summaries restate
   both the query and each other, it is a much looser gate than intended --
   inherited constant, novel context.

### 17.7 The one test cannot fail on the main defect

`tests/write_strategies/test_hierarchical.py` passes and is correct, but covers
**only the empty-store path**: `_extract_facts` is stubbed to a single fact
against an empty store, so `_resolve_conflict` short-circuits at
`extracted_facts.py:132` and the entire conflict branch -- all of 17.2 -- is
never exercised. Added to `docs/014` as a required regression test.

### 17.8 Checked and found correct

- Cosine implementation (17.1): correct normalisation both sides, zero-norm
  guarded, correct top-k. No scoring bug.
- `_tag_layer` reaches every entry and is never overwritten (17.5).
- Facts-before-summary ordering is the safe choice (17.3).
- Composition over re-implementation (`hierarchical.py:29-30`) does what the
  docstring claims -- prompt fixes to `extracted_facts` /
  `summarized_episodes` propagate, no drift. **The shared *store* is the
  problem, not the shared *code*.**
- `NOOP` -> `""` -> filtered by `if entry_id:` (`extracted_facts.py:105`) is a
  correct sentinel; no empty id ever reaches `_tag_layer`.

## 18. Verification against the MemoryArena paper PDF (2026-07-30, post-completion)

Grid finished at 2,250/2,250 (15 cells x n=150). Final step-match rates from
`~/aggregate_from_disk.py` (validation gate passed — reproduced all 9
known-exact `matched_steps` sums): marginals **raw 30.4% > structured 26.1% >
summarized 24.7% > hierarchical 23.1% > extracted 22.9%**; retrieval
**cosine 26.0% / bm25 25.4% / hybrid 25.0%**; per-cell range 22.3–31.4%;
SR 3/2250 (0.13%).

All page/table citations below were read directly from `memory-arena.pdf`
(pages 3, 7, 20) — not from a secondhand summary, and not from this
document's own earlier sections.

### 18.1 Our metric IS their metric — for this task, and only because |S_i| is constant

Paper, §4.2 p7, Eq. 5:

> PS_{S_i} = |s_i^pass| / |S_i| ,   PS = (1/N) Σ_i PS_{S_i}

So their PS is a **macro-average over tasks of per-task subtask-pass
fractions**. Ours is a **pooled** `sum(matched_steps)/sum(total_steps)`.
These differ in general. They coincide here:

- **Table 2, p3**: Bundled Web Shopping has `#min ST = 6` **and** `#max ST = 6`
  — every task has exactly 6 subtasks. Also `#T = 150`, avg trace length 41.5k
  tokens.
- Our own integrity pass (§13, §16) confirms `total_steps == 6` universally.
- With a constant denominator, `mean(k_i/6) == Σk_i / Σ6` exactly.

**Therefore our percentages sit on the same scale as their Table 3 PS column.**
There is no metric-definition escape hatch for the gap in §2, and the paper
must not claim one.

Supporting checks:
- **No partial credit on BWS.** §4.3 p7 / Table 3 caption: sPS (soft Process
  Score) was introduced *only* for Group Travel Planning "as PS is all
  near-zero" there. The BWS PS column is hard/binary per subtask.
- **Pass predicate.** Their harness computes it: `run_shopping.py:1040-1046`
  sums `step["match_ground_truth"]` into `matched_steps`/`total_steps`, and
  `build_global_summary:1247` pools them the same way we do. We run their
  harness, so we inherit their criterion by construction.
- **Caveat to disclose:** the paper's prose never spells out the per-subtask
  pass predicate — §4.2 says only "the fraction of subtasks that are correctly
  completed." The GT-ASIN-equality operationalisation comes from the vendored
  code, not the PDF. A reader cannot verify metric equivalence from the paper
  alone; say so rather than asserting equivalence flatly.

### 18.2 Table 3 (p7) per-system BWS values — §1 confirmed exactly

Verified row by row, including §1's "best 0.12" detail. SR / PS:

| System | Mem type | SR | PS |
|---|---|---|---|
| GPT-5.1-mini (long ctx) | 0D | 0.01 | 0.58 |
| GPT-4.1-mini | 0D | 0.00 | 0.43 |
| Gemini-3-Flash | 0D | 0.12 | 0.76 |
| Claude-Sonnet-4.5 | 0D | 0.12 | **0.79** |
| *Long Context Avg* | | *0.06* | *0.64* |
| Letta | 1D | 0.00 | 0.50 |
| Mem0 | 1D | 0.00 | 0.45 |
| Mem0-g | 2D | 0.00 | 0.43 |
| ReasoningBank | 1D | 0.00 | 0.27 |
| *Memory Avg* | | *0.00* | *0.41* |
| BM25 | 0D | 0.00 | 0.56 |
| Text-Embedding-3-Small | 0D | 0.00 | 0.55 |
| MemoRAG | 1D | 0.00 | 0.54 |
| GraphRAG | 2D | 0.00 | 0.52 |
| *RAG Avg* | | *0.00* | *0.54* |
| *All Method Avg* | | *0.02* | *0.52* |

**New observation with framing value:** their BM25 and Text-Embedding-3-Small
rows are labelled **0D**, i.e. they classify flat retrieval over verbatim
chunks as "raw context without any processing" — the same tier as
long-context. This is direct textual support, in their own taxonomy, that our
`raw` strategy is a legitimate do-nothing baseline rather than a strawman.

**Our reference class is BM25 = 0.56 and Text-Embedding-3-Small = 0.55**
(flat store + top-k retrieval, same mechanism as our cells) — *not* the
long-context average of 0.64. §2 compared against the wrong rows.

### 18.3 "Simpler wins" is consistent with the paper — it is the paper's own finding

Named subsection, p8: **"External Memory and RAG Systems Are Not Universally
Beneficial."** Verbatim:

> "We find that augmenting GPT-5-mini with external memory or RAG does not
> consistently outperform using the model's full long-context history alone.
> We attribute this outcome to two forms of mismatch. First, a *representation
> mismatch*: long-context agents reason over a self-consistent, verbatim
> interaction history, whereas external memory systems typically return
> compressed, segmented, reordered, or lossy information that may not align
> well with in-context learning over raw context. Second, a *training
> mismatch*: external memory systems are not jointly optimized with the task
> agent... Consequently, pairing strong long-context agents with external
> memory does not reliably produce a '1 + 1 > 2' effect."

Their Table 3 BWS ordering is monotone in abstraction:
0D (0.64/0.56/0.55) > 1D (0.54, 0.50, 0.45, 0.27) > 2D (0.52, 0.43).
Also §4.4 p8: "In tasks that require precise reuse of earlier subtask
information... retrieval-based approaches are consistently more robust than
agents with external memory that rely on heavier information consolidation and
abstraction." Figure 13 p23 is a case study: BM25 top-k drops the "Compact"
attribute from Step 2; the long-context model retains it.

**How far the analogy holds — state this precisely, do not overclaim:**
- Their contrast varies **two** things at once: degree of processing AND
  whether retrieval happens at all (0D long-context does no retrieval).
- Ours holds retrieval fixed (top-5, three methods) and varies **only** the
  write side.
- So our `raw` is **not** their long-context baseline; it is their BM25 /
  Text-Embedding-3-Small row.
- **This is the contribution:** their "representation mismatch" hypothesis
  predicts verbatim > compressed *at fixed retrieval*, and our 5x3 grid is the
  direct test their design confounds. Frame it as isolating their variable,
  not as replicating their result.

Their within-paper ordering (2D <= 1D <= 0D) also mirrors our marginals.

### 18.4 Configuration parity — what actually deviates

From Appendix **B.1.1, p20** ("Experiment Settings", Bundled Web Shopping),
read directly:
- **`max_rounds = 20`** — "We cap the single-step interaction rounds at
  max_rounds=20." `max_tokens = 4096`, "default sampling parameters."
- Memory injected into a `<memory_context>` block prior to each decision;
  memory updated from the interaction trajectory at the end of each
  single-step episode.
- **B.1 p17:** "we retrieve memory **once at the beginning of each subtask**
  (i.e., session-level memory)." **We match this** — `run_shopping.py:919`
  guards injection with `not memory_injected`. NOT a deviation; previously
  unverified.

| Item | Paper | Ours | Status |
|---|---|---|---|
| Turn cap | **20** (B.1.1 p20) | 12 | **deviation, 40% cut** |
| Tasks | 150 (Table 2 p3) | 150 | match (their *full* test set) |
| Categories | 5 (Table 2 p3) | 5 | match |
| Retrieval frequency | once/subtask (B.1 p17) | once/subtask | match |
| Subtasks per task | 6 (Table 2 p3) | 6 | match |
| Options per subtask | 5 (1 GT + 4 disturbances, Fig 8 p17) | 5 | match |
| Agent model | see below | `gpt-5-mini` | ambiguous |
| BWS top-k | **not stated in paper** | 3 (`rag.py`, code-only) | unverifiable |

**Correction to §2:** the citable reference budget is the paper's **20**, not
`setup_web_shopping.md`'s 25 (which is the code default, `run_shopping.py:239`
mapping `max_steps` -> `args.max_rounds`, consumed at `run_shopping.py:917`).
So the deviation is **12 vs 20**, a 40% cut, not 52%. §2 cited a setup doc that
disagrees with the paper it documents.

**The paper contradicts itself on the agent model.** Table 3 caption and p7 say
"GPT-5.1-mini"; but p8 §4.3 says "augmenting **GPT-5-mini**", B.1.2 lists
GPT-5-mini among evaluated models, and Figures 12, 13, 16, 17 all label models
"GPT-5-mini". Report the inconsistency; do **not** claim our `gpt-5-mini` is
either a deviation or a match — it is unresolvable from the PDF, and it may be
*closer* to what they ran than Table 3's caption implies.

Note also **`top_k` for BWS is never stated in the paper.** The B.1.2 p20
"top k = 5" belongs to Progressive Web Search, not BWS. Our comparability note
on `rag.py`'s top_k=3 rests on code alone — say so.

### 18.5 The absolute gap is REAL, LARGE, and UNEXPLAINED — this is the honest limitation

Each subtask presents **5 options, 1 correct** (Fig 8 p17: "1 Ground Truth + 4
Disturbances, order shuffled"). **Random guessing scores ~20% PS.**

Our full grid spans **22.3–31.4%**. Their comparable RAG rows are **55–56%**.
Our best cell (`raw_cosine`, ~31%) is below their *worst* RAG system (GraphRAG
0.52) and barely above chance.

Candidate explanations, weighed honestly:

1. **`max_steps` 12 vs 20 — demote this.** It is directionally right but cannot
   carry ~24 points. Our Phase A data: median 4 turns, mean 6.1, 92% of 178
   real episodes converged at <=12. And Figure 12 p22 shows *their* agent's
   dominant failure mode is **satisficing** — buying Option 1 without exploring
   — which does not need 20 turns either. A 40% cut to a rarely binding ceiling
   is a weak explanation. **Stop presenting it as leading.**
2. **`gpt-5-mini` vs `gpt-5.1-mini`** — unresolvable; the paper is
   self-inconsistent (18.4).
3. **Our own documented defects** (§13.1 content filter / 28,829 events, §13.2
   structured JSON vs whitespace BM25, §13.3 hierarchical clobbering, §13.6
   raw's larger injected payload) are stronger candidates for the *between-cell*
   pattern — **but all are strategy-specific and none touch `raw_cosine`.**
4. **Unexplained residual.** The ~24pt `raw_cosine` (31%) vs
   Text-Embedding-3-Small (55%) gap survives every explanation above: their
   harness, their task set, their n=150, their metric, same retrieval family.
   Not excluded: BWS top-k (theirs unstated), the prompt / action-format path,
   their `context_window` setting.

**Paper handling:** report this in Limitations as a genuine unexplained
discrepancy with the numbers above. Do **not** attribute it to `max_steps`.
See 18.7 for why disclosing it does not undermine the study.

**Caveat that cuts against us:** at ~26% pooled PS the agent is near chance, so
the ordering among our 15 cells is measured in a lower-signal regime than their
55% regime. Our 8pt raw-vs-extracted marginal gap does clear the ~4pp SE from
§3, so it is real — but the platform is weaker than theirs.

### 18.6 Paper content that SUPPORTS our choices

- **Near-zero SR is expected and citable.** §4.3 p7: "all methods achieve low
  SR and PS, with two environments exhibiting near-zero SR." 12 of their 13
  systems scored exactly 0.00 on BWS. Our 3/2250 (0.13%) is consistent.
  **But note their two 0.12 outliers** (Gemini-3-Flash, Claude-Sonnet-4.5)
  prove BWS SR is *not* floored — it is model-capability-bound. That is an
  argument that our model choice is a real factor, not a nuisance.
- **They independently justify reporting step-level PS over SR.** §4.3 p7:
  "while agents can make some progress on individual subtasks, they fail to
  integrate these partial successes into globally consistent solutions
  dramatically." Cite this for our decision (§16) to treat step-match rate
  rather than `overall_success` as the primary outcome. Note they frame PS as
  "a fine-grained signal of partial progress" — a diagnostic, not a headline.
- **They report no error bars, no CIs, no significance tests** in Table 3 or
  Table 4. BWS uses "default sampling parameters" (B.1.1 p20) — i.e. **their
  BWS numbers are single-run at default temperature with no variance
  reported.** Two consequences: (i) any 1–5pt difference between their rows is
  weakly supported; (ii) our own unmeasured run-to-run variance (§"Still-open
  items") is a limitation **shared with the source paper**, not one we are
  uniquely exposed to. Say this explicitly — our pre-registered mixed-effects
  analysis (docs/012) is *more* rigorous than the source paper's, and that is
  worth stating.

### 18.7 A defensible DISAGREEMENT with the paper (contribution, not error)

Their §4.5 p8 (with Table 4 p8, Table 5 p21) explicitly claims: "More complex
memory mechanisms (e.g., 2D) do not necessarily incur higher task execution
time." Their BWS latencies: long-context fastest (GPT-5.1-mini 95s/subtask,
570s/task), RAG mid (BM25 134/804), memory agents slowest (Letta 219/1314).

**Our §5 measurements contradict this** — a monotone ~10x cheap-to-expensive
gradient that *widens* with store size. Same task, same metric family, larger
n, and a pre-registered design. This is a substantive, data-backed disagreement
with a published claim and is better cost-benefit material than agreeing with
them. Frame it as such.

### 18.8 Free analysis we can still run (no new API spend)

**Per-depth decay replication.** Figure 3a p6 and §4.4 p8 report SR@k declining
monotonically with subtask depth k=1..6, "no method maintaining a consistent
flat region," interpreted as **belief drift** (§4.6 p9). Our `step_results`
already carry per-step `match_ground_truth` for all 2,250 tasks, so this is a
pure re-analysis. Their representation-mismatch hypothesis (18.3) predicts
**`raw`'s advantage should GROW with depth**. Confirming or refuting that is a
direct test of their proposed mechanism and costs nothing. High priority.

## 19. Content filter RESOLVED via Azure guardrail (2026-07-31)

§13.1 recorded 28,829 content-filter events silently reducing `extracted`
(and `hierarchical`) to append-only. §docs/014 §1 established the trigger is
the retrieved WebShop **content**, not the prompt wording (verbatim prompt +
clean synthetic fact = 6/6 pass; verbatim prompt + real observation text =
6/6 filtered), so paraphrasing was ruled out as a fix.

**Fix applied (user, Azure AI Foundry):** a guardrail named
`memory-arena-guardrail` bound to the `gpt-5-mini` and
`text-embedding-3-small` deployments. Prompt Shields / jailbreak detection is
**absent from the control set entirely** (i.e. off); the four content-harm
categories remain at **"Lowest blocking"** with action Block. No code change,
so the **verbatim Memory Probe prompt runs unmodified** — strictly better for
parity than any paraphrase.

**Verification (`~/filter_measure.py`, real observation text harvested from
`interaction_history` on disk, verbatim prompt):**

| Run | N | filtered | note |
|---|---|---|---|
| Baseline, 2026-07-26 | 6 | **6/6 (100%)** | pre-guardrail |
| `filter_test2.py` #1 | 6 | 2/6 | during propagation |
| `filter_test2.py` #2 | 6 | 1/6 | during propagation |
| `filter_diag.py` x2 | 12 + 12 | 0/24 | 12 longest samples |
| `filter_measure.py` | 48 | **0/48** | stratified across full length range |

Final: **0/48, 95% Wilson CI [0.0%, 7.4%]**, content lengths 321–24,546 chars
(mean 3,356) spanning the whole observed distribution. 72 consecutive passes
across the last three runs.

**Methodological notes worth keeping:**
- The residual was briefly **stochastic** — identical content passed in one
  run and blocked in another (2/6, then 1/6, then 0/24). This is why the
  small-N tests disagreed, and why the estimate was redone at N=48 with an
  interval rather than trusting a 6-sample result. Attributed to guardrail
  propagation delay, since it decayed monotonically to zero and has not
  recurred.
- **The CI upper bound is 7.4%, not 0.** N=48 cannot rule out a low-single-digit
  residual. Report the measured rate as `0/48 (95% CI 0–7.4%)`, not as
  "eliminated".
- Azure reported **no category** on the pre-guardrail blocks
  (`content_filter_result` empty), consistent with a jailbreak/prompt-shield
  trigger rather than a content-harm category — matching the §13.1 diagnosis.
- Instrument the counters (docs/014 §4) before the re-run so the *next* run's
  degradation rate is measured from telemetry rather than scraped logs.

**Consequence for the re-run:** the blocker on docs/014 §1 is cleared. But
per docs/014 §4c, fixing this **increases** the incidence of the
`hierarchical` summary-clobbering bug (§17.2) because that bug only fires on
the `UPDATE` branch, which was previously almost never reached. The
`hierarchical` store-separation fix and the `structured` BM25 fix (§13.2)
must land **before** any cell is re-run, and all affected cells should be
re-run as **one temporal batch** to avoid confounding batch effects with the
fixes.

## 20. Two-batch design: what to disclose, and how much weight to give it (2026-07-31)

The re-run (§19) does not cover all 15 cells. Budget allows ~1,250 tasks, not
2,250, so the final grid is assembled from **two temporal batches**.

### 20.1 Batch composition

| Batch | Cells | Conditions |
|---|---|---|
| **B1** (2026-07-24 → 07-30) | `raw_*`, `summarized_*`, `structured_cosine` (7 cells) | original code; pre-guardrail filter; Azure resource #1/#2 |
| **B2** (2026-07-31 → ) | `extracted_*`, `hierarchical_*`, `structured_{bm25,hybrid}` (8 cells) | filter relaxed (§19); `hierarchical` layer separation, `structured` plain-text content, persisted counters |
| **Bridge** | `raw_cosine` @ n=50 | unchanged code, re-run in B2 to *measure* the batch effect |

Full re-run of all 15 cells was considered and **rejected on cost** (2,250
tasks ~ Rs 30,000 vs ~Rs 18,000 available), not on methodological grounds.
Record that it was a budget constraint, not an oversight.

### 20.2 Why the confound is tolerable — the direction argument

The B1/B2 split is **not** random with respect to write strategy, so strategy
is partly confounded with batch. Three things bound the damage:

1. **The confound runs AGAINST our own headline.** Every B2 fix makes the
   *processed* strategies stronger (conflict resolution restored, summaries no
   longer clobbered, BM25 actually matching), while `raw` keeps its
   unimproved B1 result. If `raw` still wins, it wins despite handicapping
   itself. A confound biased against the author's conclusion is a footnote;
   one biased toward it would be fatal. We are in the first case.
2. **The paired design absorbs the dominant variance component.** All cells
   run the identical 150 `task_id`s and the pre-registered model
   (docs/012 A1.1) carries a `(1 | task_id)` random intercept, so task
   difficulty is controlled *within* task. Batch cannot masquerade as task
   difficulty.
3. **The bridge converts argument into measurement.** Points 1-2 are
   reasoning; a reviewer can still ask "is B2 simply easier?" The 50-task
   `raw_cosine` replication answers empirically for ~Rs 670.

### 20.3 What is genuinely weakened — state these, do not hide them

- **Retrieval marginals** (cosine 26.0 / bm25 25.4 / hybrid 25.0) pool across
  both batches, so they are the most batch-contaminated numbers we report.
  The spread is ~1pp and likely not significant regardless -- say so rather
  than implying a clean null.
- **Precise effect sizes** are softer than the *ordering* is. Prefer reporting
  the ordering and the paired contrasts over headline point estimates.
- **The C0 interaction test** (docs/012) compares cells directly and is the
  single most batch-exposed analysis in the plan.

### 20.4 Disclosure: required, but proportionate

Not disclosing is not an option -- the cells are not from one uniform run, and
a reader discovering that independently is far more damaging than a stated
limitation. But it warrants **two sentences in Methods** (batch composition +
what changed between them) and **one line in Limitations** (residual
confound, bounded by the bridge result). It is not a section, and it is not an
apology. Papers routinely report multi-batch execution; combined with the
bridge it reads as rigor.

### 20.5 The re-run may overturn the current headline -- that is correct

Fixed `extracted` / `hierarchical` could overtake `raw`. As of B1 those two
arms measure our defects (§13.1, §13.3, §17.2), not the strategies, so the
current ordering is not yet evidence about the strategies themselves. If the
ordering changes, report the changed ordering. Do not treat the B1 result as
the finding to be defended.

### 20.6 Bridge acceptance criterion -- set BEFORE seeing the result

`raw_cosine` B1 = 31.4% step-match (n=150). Bridge is n=50, so the 95% CI is
roughly +/-13pp.

- Bridge within ~10pp of 31.4% -> batch effect not detectable at this power;
  report as such and proceed.
- Bridge outside that -> do **not** quietly proceed. Escalate: either re-run
  the B1 cells or report the grid as explicitly two-batch with no pooled
  marginals.

State plainly that n=50 detects a **gross** shift only; it is a smoke test,
not an equivalence test. Fixing this criterion in advance is what keeps it
from becoming a post-hoc rationalisation.

## 21. BM25 is degenerate on small stores -- found while fixing 13.2 (2026-07-31)

Discovered while writing the regression test for the `structured` JSON
tokenisation bug: a 2-record store returned **score 0.0 for every candidate**
even with 3-token query overlap.

**Not a bug in our code.** `rank_bm25`'s `BM25Okapi` computes

    idf(t) = log(N - n + 0.5) - log(n + 0.5)

for a term in `n` of `N` documents. Measured directly:

| store size | term in 1 doc | idf |
|---|---|---|
| N=2 | n=1 | **0.0** |
| N=2 | n=2 (e.g. "price") | **-0.071** |

With N=2 every score collapses to 0, so `np.argsort` returns entries in
**index order** -- i.e. retrieval is effectively arbitrary, not relevance
ranked. `BM25Okapi` floors negative idf at `epsilon * average_idf`, but here
average idf is itself negative (-0.0125), so the floor does not rescue it.

### Why this matters for the experiment, not just the test

Our stores start **empty** and grow across the 6 subtasks of a task. So every
`*_bm25` cell spends its early steps retrieving from a store of a handful of
entries, exactly the regime where idf is ~0 or negative and BM25 ranking is
degenerate. The effect is worst for strategies that write **few, short
entries** (`extracted`, `summarized`, `structured`) and mildest for `raw`,
which writes one large entry per step but also grows slowly.

This is a plausible partial contributor to two things we already observed:
- the flat retrieval marginals (cosine 26.0 / bm25 25.4 / hybrid 25.0) -- if
  bm25 is near-random for the first steps, it cannot differentiate itself;
- `hybrid`'s failure to beat either parent, since half its candidate pool is
  BM25 (`hybrid_reranker.py:66-71`) and that half is noise early on.

### Status: DISCLOSE, do not "fix"

Memory Probe uses the same `BM25Okapi` defaults, so changing the idf floor
would break parity with the reference implementation and make our `bm25` arm
non-comparable. Treat as a **property of the method at small store sizes** and
report it, rather than patching it.

### Open action -- quantify it

We cannot currently measure store size per step: `MemoryStore.save_json` /
`to_dict` have **zero callers** (docs/010 17.5), so store state never reaches
disk. The counter-persistence work (docs/014 4) should also snapshot
`store.size()` per step so the B2 run can report **what fraction of BM25
retrievals occurred at N < 10**, turning this from an argument into a measured
caveat. Cheap to add, and it strengthens the retrieval-marginal discussion.

### 20.7 "The other 7 cells had no issue" is an ASSUMPTION, not a measurement

Raised 2026-07-31 and worth stating plainly, because it is the premise the
whole two-batch question turns on.

`raw` makes **no LLM call on the write path** (it chunks verbatim), so it is
genuinely inert to the Azure guardrail change in §19. But `summarized` calls
`_summarize` on every session, and `structured` calls its schema-extraction
prompt -- **both went through the same content filter that was blocking
`extracted`'s conflict resolution at 100%** (§13.1). Their handlers
(`summarized_episodes.py`, `structured.py:77`) also degrade silently: they
skip the session and return `[]`.

We never measured their filter rate, because only the conflict-resolution path
printed a counter. So the claim "only `extracted`/`hierarchical` were
degraded" rests on *where we happened to have instrumentation*, not on
evidence. The B2 telemetry (§19, docs/014 4) now records
`content_filtered` for every strategy that has counters, which closes this for
future runs but not retrospectively for B1.

**Action:** before reporting, grep the surviving B1 lane logs for
`[summarized:` and `[structured:` filter prints and record the counts (or
their absence) explicitly. If B1 `summarized`/`structured_cosine` were also
being filtered at a material rate, those cells are degraded too and the
"7 clean cells" framing in §20.1 needs revising -- possibly widening the
re-run. Do this while `/tmp/lane_*_memory_server.log` still exists; those
logs truncate on relaunch and B2 has already started overwriting some.

### 20.8 Bridge implementation note

The bridge cannot simply re-run `raw_cosine`: `generate_memoryarena_configs.py`
sets `output_dir = results/shopping/{memory_system_name}`
(line ~144), so a naive re-run would **overwrite the B1 `raw_cosine` results
we are keeping**. Either add an output-suffix option to the generator
(`results/shopping/raw_cosine__bridge`) or archive-then-restore. Prefer the
suffix -- archive/restore invites exactly the kind of manual-move mistake that
would silently destroy a completed cell.

#### 20.7a Result of the log grep: INCONCLUSIVE, and permanently so (2026-07-31)

Ran the §20.7 action immediately. Outcome: **cannot be answered
retrospectively.**

Surviving `/tmp/lane_*_memory_server.log` files from B1: only three
(`lane_8000`, `lane_8130`, `lane_8140`), and all three are `extracted` /
`hierarchical` lanes (1,709 / 3,072 / 1,935 `[extracted_facts: ...]` filter
prints respectively). Grep for `[summarized:` and `[structured:` returns
**zero across every surviving log** -- but that is a null result from logs of
lanes that never ran those strategies, so it carries no information. Every
`summarized_*` and `structured_*` lane log was truncated on relaunch during
B1 (`run_split_lane.sh` opens with `>`), and B2 has now overwritten ports
8010-8120.

This cannot be recovered later: the guardrail change (§19) is account-wide, so
the B1 filtering condition no longer exists to be re-tested.

**Consequence for the write-up.** State that the content-filter degradation is
*measured* for `extracted`/`hierarchical` (§13.1) and *unmeasured* for
`summarized`/`structured` in B1, rather than implying the latter were clean.
Both call filter-prone prompts and both degrade silently to `[]`, so a
non-zero rate is possible and simply unknown. This is a limitation of our
instrumentation at the time, and it is exactly what the telemetry added in
§19/docs-014-4 prevents going forward -- B2 records `content_filtered` for
every strategy exposing counters.

**Weak indirect evidence, offered as nothing more:** `summarized` (24.7%) and
`structured_cosine` scored *above* `extracted` (22.9%) in B1, which is not
what one would expect if their write path had also been failing at
`extracted`'s ~100% rate. Suggestive, not probative -- the strategies differ
in too many other ways for this to bound the rate.

**Do not** re-frame §20.1's "7 clean cells" as verified. The accurate phrasing
is "7 cells whose code was unchanged in B2", which is a statement about code,
not about degradation.
