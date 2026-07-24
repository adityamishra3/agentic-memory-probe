# Where Things Stand — Plain-Language Summary (2026-07-25)

Written because the last few hours generated a lot of dense material fast.
This is the orientation doc: read this one, then only the others you need.

## The one-paragraph version

You were about to launch the big experiment. Before launching, we audited the
code and found **two separate categories of problem**: (a) four places where
our implementation had drifted from the study we're building on, and (b) five
plumbing bugs that would have either crashed the run or — worse — silently
produced wrong numbers. All nine are fixed, tested, committed, and pushed.
Separately, we found the experiment was configured to run **5 tasks per
config instead of 150**, which would have made the results statistically
meaningless; that's fixed too. The analysis plan is now written down in
advance so the stats are defensible. **Nothing is running yet. The code is
ready. The remaining question is purely operational: does the VM hold up
with 15 parallel lanes.**

## Which doc is for what

You now have 13 docs and that's confusing. Here's the map:

| Doc | What it's for | Read it when |
|---|---|---|
| **013** (this one) | Orientation | You're lost |
| **012** | The stats plan, locked before results | Writing the analysis |
| **011** | Step-by-step launch instructions for the VM | Launching |
| **010** | Running log of everything paper-relevant | Writing the paper |
| 009 | Old VM migration guide — **partly wrong now**, see the correction appended at its bottom | Setting up a VM again |
| 001–008 | Historical: earlier phases, earlier bugs | Rarely |

If you only ever reopen two, make them **011** (to launch) and **010** (to
write).

## What was actually wrong, in plain terms

### Category A: we'd drifted from the reference implementation (4 fixes)

We're porting a prior study's method ("Memory Probe"). Four things didn't
match it:

1. Our hybrid retrieval was considering **10 candidate memories instead of
   15** before ranking them. Handicapped hybrid across the board.
2. When showing candidate memories to the ranking model, we sent the **full
   text** where the reference sends only the **first 200 characters**. This
   one mattered in a sneaky way: `raw` memories are long and `summarized`
   ones are short, so we were feeding the ranker far more raw text than
   anything else — quietly tilting the comparison toward raw. Since "is raw
   beating summarized?" is one of your headline questions, this could have
   *manufactured* your answer.
3. The ranking prompt's wording differed. (Cosmetic — no behavioral effect.)
4. The format we used to inject memories into the agent's prompt didn't
   match what the benchmark harness expects.

**An important correction to a claim you were told earlier:** a previous
audit also flagged four *other* things (top-k of 5, no score cutoff, BM25
tokenization, chunk splitting). Those were **not bugs**. That audit compared
against the wrong reference file — it used one of the benchmark's *competing
baselines* as if it were the spec. Changing those would have moved us
*away* from the study we're replicating. They were deliberately left alone.

### Category B: plumbing bugs that would have corrupted results (5 fixes)

1. **Retries were silently disabled.** The code said "retry up to 1 time,"
   and the logic meant that worked out to *zero* retries. So any temporary
   API hiccup killed things. This was the worst one, because the damage
   wasn't uniform: `raw` makes no extra AI calls, while `extracted`/
   `hybrid` make many, so they'd fail more often *for reasons unrelated to
   how good they are*. Specifically, a failed hybrid call got recorded as
   "the agent failed this task" — which would have made hybrid look bad and
   handed you a fake conclusion that reranking isn't worth the cost.
2. **Empty AI responses were stored as empty memories.** For `summarized`,
   that meant storing nothing, which then became un-retrievable. Session
   content silently vanished with no error and no counter.
3. **`resume` was on.** The run would have silently reused old results from
   *before* these fixes, in all 15 configs, mixing two different setups with
   no way to tell them apart afterward.
4. **Result aggregation double-counted.** Old leftover run folders (4–7 per
   config) were all being counted, mixing runs from different code versions.
5. **The run script would have died after the first of 15 configs**, because
   it tried to run a "search" task that was never finished being set up.

### The big one: sample size

The config said `task_file_limit: 1`. That reads like "1" but means **1 task
per category × 5 categories = 5 tasks per config.** Not 150.

At 5 tasks, a config's score has a margin of error of roughly **±22
percentage points**. Every one of your 15 configs would have overlapped with
every other one. You'd have burned the compute and been unable to claim
anything. Now set to 30 → **150 tasks per config**, margin of error ~±4pp.

## What we measured (rather than guessed)

- **Speed:** ~100 seconds per step, ~10 minutes per task — from 378 real
  step timings in your old run files.
- **Total time:** ~25 hours (about 1 day) at 15 parallel lanes.
- **API load:** ~240k tokens/min against your 500k limit (~48%), and ~100
  requests/min against your 500 limit (~20%). You have room.
- **Task set:** confirmed all 15 configs run the exact same 150 tasks.

## Two things that could still bite you, that we did NOT fix

Deliberate, not oversights:

1. **If the API throttles hard, a lane will crash** (for the non-hybrid
   strategies). We chose crashing over the alternative, which would be
   quietly storing something different from what the strategy is supposed to
   store — that would corrupt the experiment invisibly. A crash is loud and
   restartable; silent corruption costs you the paper. If a lane dies with a
   429 error, that's a quota signal, not a bug: use fewer lanes.
2. **The run is not reproducible.** The agent runs at temperature 1.0 and
   nothing sets a random seed. There's a `seed.txt` file that controls
   nothing. Don't claim reproducibility in the paper.

## Decided (you don't need to think about these anymore)

- 150 tasks per config, 15 configs, 2250 tasks total.
- 15 parallel lanes, one config each (not 12 — uneven split there would make
  you wait twice as long).
- One extra "replicate" lane, re-running one config a second time, to
  measure how much scores wobble run-to-run. Picked by median *cost*, not
  median *score* — picking by score would be peeking at results.
- The statistics: a paired mixed-effects model, four pre-registered tests,
  everything else labeled exploratory. Locked in `docs/012`.

## What's left to do

1. **VM: `git pull`.** It needs the latest commits.
2. **VM: warm the catalog cache** (`docs/011` Step 3b) — single process,
   before launching lanes. Skipping this is the most likely way to crash the
   machine: 15 lanes each parsing 5.28GB of product data simultaneously.
3. **VM: launch 15 lanes, staggered** ~30s apart.
4. **Watch RAM for the first 30 minutes.** This is the one thing nobody can
   predict from here. If memory runs out or swap kicks in, drop to fewer
   lanes.
5. Then wait ~1 day.

## Jargon translations

- **Cell / config** — one of the 15 combinations (e.g. raw + hybrid).
- **Write strategy** — how a memory gets stored (raw text, extracted facts,
  a summary, etc.).
- **Retrieval method** — how a memory gets found later (embedding
  similarity, keyword match, or both plus an AI re-ranking step).
- **top-k** — how many memories get pulled in per query (5 here).
- **Paired / repeated-measures** — because all 15 configs attempt the *same*
  150 tasks, we can compare them task-by-task instead of just comparing
  averages. Much more sensitive.
- **Interaction** — whether the best *write* strategy changes depending on
  which *retrieval* method you use. Probably your most interesting finding,
  and nobody has tested it before.
- **Focal contrast** — a comparison you commit to caring about *before*
  seeing results, so you can't be accused of cherry-picking.
- **Pre-registration** — writing the analysis plan down in advance.
  `docs/012` is yours.
- **Confound** — something other than what you're studying that could
  explain your result.
- **429** — the API saying "you're sending too much, slow down."

## Commits, newest first

| Commit | What |
|---|---|
| `790ccc2` | Fixed the stats plan: paired analysis + interaction test |
| `0f6005f` | Pre-registered the analysis plan |
| `00aaf8e` | Replaced guessed API-quota numbers with measured ones |
| `4df109e` | Added timestamps to the cost log so cost is attributable per config |
| `f2d953a` | Fixed wrong paths in the launch doc |
| `a12a247` | Found the 5.28GB product catalog missing from the transfer list |
| `b6008ee` | **The main one:** all 9 fixes + sample size 5→150 |

Tests: 69 passing, 3 skipped (the 3 need a live API key — expected).
