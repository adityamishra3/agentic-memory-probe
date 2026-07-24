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
