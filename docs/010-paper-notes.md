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
