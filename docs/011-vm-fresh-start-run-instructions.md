# VM Run Instructions — Fresh Start (2026-07-25)

Handoff for the agent/operator managing the Azure B4ms VM. Read this fully
before touching anything.

## Why this exists

An implementation-parity audit (see `docs/010-paper-notes.md`) found four
deviations from the Memory Probe reference implementation and five
run-plumbing blockers. The parity fixes change the prompt envelope sent to
the agent for **every** config, so **all previously computed results are
from a different experimental condition and cannot be mixed with new
ones.**

### THIS SUPERSEDES `docs/009` ON ONE POINT

`docs/009-azure-vm-migration-handoff.md:92-97` says transferring
`third_party/MemoryArena/results/` is "critical for NOT losing progress"
and warns "if this isn't transferred, the VM will think nothing is already
done."

**That advice is now inverted. We WANT the VM to think nothing is done.**
Prior results must NOT be reused. Everything else in `docs/009` (VM spec,
secrets handling, disable auto-shutdown, not a Spot VM) still stands --
EXCEPT its data-transfer list, which is incomplete: see Step 3b. The real
requirement is ~6GB, not ~630MB, because `data/shopping/product_catalog/`
(5.28GB) is required for SCORING and `docs/009` omits it.

## Step 0 — BLOCKER: confirm the fixes are in the code you're running

All nine fixes (four parity + five blocker) are committed alongside this
document, so a clean `git pull` should satisfy every check below. Run them
anyway — a stale checkout is the single most likely way to waste a week of
compute.

```bash
# Parity fixes (should all print a match)
grep -n "pool_multiplier: int = 3" src/retrieval/hybrid_reranker.py
grep -n "CANDIDATE_PREVIEW_CHARS = 200" src/retrieval/hybrid_reranker.py
grep -n "Only return IDs that are actually relevant" src/retrieval/hybrid_reranker.py
grep -n "<memory>" src/adapters/pluggable_memory_system.py

# Blocker fixes
grep -n "max_retries: int = " src/llm_client.py     # must be 5, NOT 1
grep -n '"resume": False' scripts/generate_memoryarena_configs.py
grep -n "task_file_limit" configs/base.yaml        # must be 30, NOT 1
grep -n "GRID_TASKS" scripts/run_all.sh            # must NOT contain "search"
```

If any check fails, **stop and report back** — do not attempt to fix them
yourself, they were specified deliberately and the exact values matter.

Then confirm the suite passes:
```bash
uv run pytest tests/ -q     # expect: 67 passed, 3 skipped
```
The 3 skips are live-API tests needing `OPENAI_API_KEY`; that's expected.

## Step 1 — Fresh start: ARCHIVE, do not delete

Two result trees carry pre-fix state. Both must be moved out of the way.
**Archive rather than `rm`** — they are evidence for the paper's provenance
record and for the cost analysis.

```bash
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p archive/prefix_${TS}

# 1. MemoryArena's per-task results -- this is what `resume` reads.
#    79 per-task result files + ~1073 trajectory artifacts across all 15 configs.
mv third_party/MemoryArena/results/shopping archive/prefix_${TS}/memoryarena_results_shopping

# 2. Our own run dirs -- 4-7 stale dirs per config, which the aggregator
#    would otherwise double-count.
mv results archive/prefix_${TS}/results
mkdir -p results
```

Do **NOT** move or delete:
- `results/usage_log.jsonl` — cost/usage history must stay continuous across
  the whole project (see `docs/006`). Append-only, safe to keep. NOTE: Step 1
  moves `results/` aside, so move this file back afterwards:
  `cp archive/prefix_${TS}/results/usage_log.jsonl results/ 2>/dev/null || true`
- `third_party/MemoryArena/data/` — ~6GB including the 5.28GB
  `product_catalog/`. Expensive to rebuild and re-transfer.
- `third_party/MemoryArena/data/shopping/product_catalog/.cache/` — the
  warmed catalog pickle from Step 3b. Deleting it forces a full 5.28GB
  re-parse.
- `.env` — secrets.

Confirm the archive worked and the resume source is genuinely gone:
```bash
ls archive/prefix_${TS}/
test ! -d third_party/MemoryArena/results/shopping && echo "resume source cleared OK"
```

## Step 2 — Regenerate configs

The generator writes into `third_party/MemoryArena/configs/web_shopping_configs/`.
Those files are generated output, not vendored source, and `git status`
showing them modified is normal.

```bash
uv run python scripts/generate_memoryarena_configs.py
uv run python -c "
import json,glob,os
ours=[f for f in glob.glob('third_party/MemoryArena/configs/web_shopping_configs/*.json')
      if os.path.basename(f).rsplit('.',1)[0].rsplit('_',1)[-1] in ('cosine','bm25','hybrid')
      and os.path.basename(f).count('_')==1]
bad=[]
for f in sorted(ours):
    ts=json.load(open(f))['task_specific']
    if ts.get('resume') is not False or ts.get('task_file_limit')!=30:
        bad.append((os.path.basename(f), ts.get('resume'), ts.get('task_file_limit')))
print('our configs:',len(ours),'(expect 15)')
print('NONCOMPLIANT:',bad,'(expect [])')
"
```
Must print `our configs: 15` and `NONCOMPLIANT: []`. If not, stop and report.

Do **not** simply `grep '"resume": true'` across that directory — 13 of
MemoryArena's own vendored baseline configs (`bm25.json`, `letta.json`,
`mem0.json`, `long_context-*.json`, …) legitimately have `resume: true` and
we never run them. The check above filters to only our 15
`<write_strategy>_<retrieval_method>.json` files.

## Step 3 — Sanity-check Azure routing before committing days of compute

Per `docs/009:128-133`, network behavior can differ on a fresh VM. Run one
chat + one embedding call and confirm `azure: true` appears in the usage
log:

```bash
uv run python -c "
from src.llm_client import llm_call, get_embedding
print(llm_call('Reply with the single word OK.')[:40])
print('embedding dims:', len(get_embedding('smoke test')))
"
tail -2 results/usage_log.jsonl
```

Note: the usage log is `results/usage_log.jsonl`
(`src/llm_client.py:109`, overridable via `LLM_USAGE_LOG_PATH`), NOT
`logs/usage/*.jsonl`. Also, `src/llm_client.py` deliberately does not call
`load_dotenv()` itself (only real entrypoints do, so that importing it
doesn't require a `.env`) — an inline `python -c` smoke test must call it
first:
```bash
uv run python -c "
from dotenv import load_dotenv; load_dotenv()
from src.llm_client import llm_call, get_embedding
print(llm_call('Reply with the single word OK.')[:40])
print('embedding dims:', len(get_embedding('smoke test')))
"
```

## Step 3b — MANDATORY: warm the product-catalog cache BEFORE launching lanes

`docs/009`'s data-transfer list is **incomplete**: it omits
`data/shopping/product_catalog/` entirely (**5.28GB across 67 files**), so
its "~630MB" figure is wrong. That directory is genuinely required — it
feeds `reward_helpers.py` / `compute_reward.py`, i.e. **task scoring**, not
just the environment. Transfer all of it.

It cannot safely be subsetted. `webshop_plus_client.py:914-924` calls
`select_catalog_files(...)`, and when that returns `None` — which it did for
all 150 task files when checked locally — `load_catalog` falls back to
`sorted(catalog_dir.glob("*.json"))` (`reward_helpers.py:39-43`), i.e. every
file in the directory. A missing file does not crash; it silently yields
incomplete ASIN→category/name lookups, which would corrupt **scores**.

**The launch hazard:** `load_catalog` caches its result as a pickle under
`product_catalog/.cache/catalog_<sha>.pkl`, guarded by a lock with only a
**30-second** timeout (`reward_helpers.py:99-110`). Parsing 5.28GB of JSON
takes far longer than 30s. So if three lanes start cold and simultaneously,
they can all miss the cache, time out on the lock, and parse the full
catalog **concurrently** — the most likely trigger for the exact
swap-thrashing failure documented in `docs/002-phase-a-progress.md` item 5.

So warm it **once, single-process**, and confirm the pickle exists before
launching anything parallel:

```bash
ls third_party/MemoryArena/data/shopping/product_catalog/*.json | wc -l   # expect 67
uv run python -c "
import sys; sys.path.insert(0,'third_party/MemoryArena')
from pathlib import Path
from env.env_systems.web_shopping_env.runtime.reward_helpers import load_catalog
c = load_catalog(Path('third_party/MemoryArena/data/shopping/product_catalog'))
print('catalog warmed: asins=', len(c.category_by_asin))
"
ls -la third_party/MemoryArena/data/shopping/product_catalog/.cache/
```
Expect a `catalog_<sha>.pkl`. This may take several minutes and a lot of
RAM — run it with nothing else competing, and watch `free -h`. Once the
pickle exists, all lanes load it instantly instead of re-parsing 5.28GB.

If `asins=0` or no pickle appears, **stop and report** — scoring would be
silently wrong.

## Step 4 — Launch

Use the **parallel** runner, not `scripts/run_all.sh`. The parallel runner
already defaults `MEMORYARENA_LANE_TASKS` to `shopping` only, so it is
immune to the broken `search`/`query_ids: all` path.

```bash
tmux new -s grid    # or nohup -- the run must survive SSH disconnect
uv run bash scripts/run_all_parallel.sh
```

### Lane count: prefer 15 lanes (one config each) on a 64GB box

`scripts/run_all_parallel.sh`'s 3-lane default and its RAM warning were
written for a 15GB machine. On 64GB, prefer **15 lanes, one config each**:

```bash
MEMORYARENA_LANES="raw_cosine;raw_bm25;raw_hybrid;extracted_cosine;extracted_bm25;extracted_hybrid;summarized_cosine;summarized_bm25;summarized_hybrid;hierarchical_cosine;hierarchical_bm25;hierarchical_hybrid;structured_cosine;structured_bm25;structured_hybrid"   uv run bash scripts/run_all_parallel.sh
```

Why 15 rather than 12: wall clock equals the SLOWEST lane. With 12 lanes,
15 configs split unevenly -- 3 lanes get 2 configs and 9 get 1 -- so you
wait ~50h for a double lane while 9 lanes idle after ~25h. At 15 lanes every
lane holds exactly one config: **~25h (~1 day)**, no straggler, and the five
hybrid configs get their own lanes so hybrid's extra per-query LLM call stops
being a long pole.

Ports do not collide at 15 lanes (`8000+10i` / `8001+10i` / `36004+10i`).

**Stagger the launches.** The launcher starts every lane in a tight loop, so
15 simultaneous WebShop catalog bootstraps peak at the same instant. Insert a
`sleep 30` between lanes, or launch in two waves, to flatten the spike. This
costs nothing in wall clock.

**Quota check.** Two separate deployments:
`chat = 500 RPM / 500k TPM`, `embeddings = 3,000 RPM / 500k TPM`.

Measured from 474 real episode artifacts: the agent makes **6.3 LLM calls
per step** (median 4, p90 13, max 21) at **~3,952 prompt tokens/call**
(median 3,216, p90 8,283). At ~100s/step that is ~3.8 agent calls/min/lane.

| | 12 lanes | 15 lanes |
|---|---|---|
| chat RPM (agent + memory-side) | ~80 | ~100 (20% of 500) |
| chat TPM | ~190k | ~240k (48% of 500k) |

Embeddings are on their own deployment (~110 RPM vs 3,000), so they never
consume chat RPM -- an earlier draft of this doc wrongly flagged RPM as the
tight constraint on that basis. **TPM on the chat deployment is the binding
side, at roughly half quota at 15 lanes.**

Bursts are the real exposure: at p90 (13 calls/step x 8.3k tokens) with lanes
synchronized you would transiently exceed 500k TPM. Backoff absorbs short
bursts, and staggering the starts desynchronizes lanes so they burst less in
lockstep.

**If a lane dies with a 429-ish traceback, that is a quota signal, not a
code bug.** Hybrid degrades gracefully (rerank falls back to pool order), but
the write strategies deliberately do NOT have a fallback -- silently storing
something other than what the strategy specifies would corrupt the experiment
invisibly, so they fail loudly instead. Drop to 10-12 lanes and restart that
config; with `resume: False` you lose only that config, not the grid.

### RAM is the remaining gate — verify empirically

**Watch `free -h` for the first 30 minutes.** If available RAM drops below
~2GB or `si/so` in `vmstat 5` goes non-zero, kill it and drop to 2 lanes:

```bash
MEMORYARENA_LANES="raw_cosine extracted_cosine summarized_cosine hierarchical_cosine structured_cosine raw_bm25 extracted_bm25 summarized_bm25 hierarchical_bm25 structured_bm25;raw_hybrid extracted_hybrid summarized_hybrid hierarchical_hybrid structured_hybrid" \
  uv run bash scripts/run_all_parallel.sh
```

Swap-thrashing is worse than a slower run: it inflates per-step latency
several-fold, which corrupts the latency numbers the paper's cost-benefit
section depends on.

### Expected wall clock

Measured from 378 real step transitions in the pre-fix artifacts: median
**100s/step**, ~10 min per 6-step task. At `task_file_limit: 30` (n=150 per
cell, 2250 tasks total):

- 3 lanes: **~5 days**, but this is optimistic — see below.
- 2 lanes: **~8 days**.

**The hybrid lane is the long pole.** Lane 2 holds all five hybrid configs,
and hybrid makes one extra LLM call per query that cosine/bm25 don't. Total
wall clock equals the slowest lane, so budget **6-7 days** for 3 lanes.
Expect lanes 0 and 1 to finish well before lane 2; that's normal, not a
hang.

## Step 5 — Monitoring

```bash
tail -f /tmp/lane_0_run.log      # also lane_1, lane_2
free -h; vmstat 5 3              # RAM + swap
ls results | wc -l               # completed run dirs (expect 15 at the end)
```

### Things that mean STOP and report

1. **Any lane exits non-zero.** The launcher prints
   `One or more lanes failed`. Do not aggregate results from a failed lane.
2. **Repeated rerank-fallback messages** (`hybrid_reranker: ... falling
   back to pool order`). A few are expected and are logged deliberately so
   the rate can be reported in the paper. A *flood* means the retry/backoff
   is inadequate and hybrid's numbers are being degraded — report the
   count, don't silently continue.
3. **`ContentFilteredError` bursts.** Known Azure behavior (see
   `docs/008`), already handled, but the frequency must be reported.
4. **Per-step latency drifting well above ~100s median.** Usually swap
   pressure or Azure throttling.

### Do NOT do these

- Do **not** re-enable `resume`, or restore the archived results, to "save
  time" after a crash. If a config crashes partway, its completed tasks are
  still valid (each task has a fresh isolated memory store), but you must
  report which config crashed and at what task count so the mixture can be
  handled deliberately rather than silently.
- Do **not** run `scripts/run_all.sh` — its `GRID_TASKS` default includes
  the broken `search` task, which `sys.exit(1)`s and kills the whole grid.
- Do **not** lower `task_file_limit` to make it finish faster. At n=5 the
  entire 15-cell comparison is statistically meaningless (±22pp per cell)
  and the compute would be wasted. If time pressure appears, drop *cells*,
  not sample size — and ask first.
- Do **not** `git commit` the generated
  `third_party/MemoryArena/configs/web_*_configs/*.json` churn.

## Step 6 — On completion

```bash
uv run python scripts/aggregate_results.py results
```

**Verify the aggregation is not double-counting** before trusting it — each
`(memory_system_name, task_id)` pair must appear exactly once in
`results/aggregated_per_task.json`:

```bash
uv run python -c "
import json,collections
d=json.load(open('results/aggregated_per_task.json'))
rows=d if isinstance(d,list) else d.get('rows',d)
c=collections.Counter((r['memory_system_name'],r['task_id']) for r in rows)
dupes={k:v for k,v in c.items() if v>1}
print('rows:',len(rows),'unique:',len(c),'DUPLICATES:',len(dupes))
print(list(dupes.items())[:5])
"
```
If `DUPLICATES` is non-zero, the aggregator is mixing run dirs — report it,
do not hand-edit the output.

Then report back with:
- `results/aggregated.json` and `results/aggregated_per_task.json`
- Total cost from `logs/usage/*.jsonl`
- Per-cell task counts (must be 150 each; anything less means a crash)
- The rerank-fallback and content-filter counts
- Observed median per-step latency, for the paper's cost-benefit section

## Known limitations to carry into the write-up

Not bugs — disclose, don't fix:

1. **The run is not reproducible.** The agent runs at temperature 1.0 and
   nothing calls `random.seed`. `SEED`/`seed.txt` control nothing. Do not
   claim seeded reproducibility.
2. **Run-to-run variance is unmeasured** with one run per cell, and is
   fully conflated with between-cell differences. Consider one replicate
   cell (~8h) to quantify it — ask before spending the compute.
3. **Only `raw` stores uncompressed observations**, so it is the only
   strategy exposed to very long entries. The fraction of per-turn entries
   exceeding 2048 tokens is still unmeasured; capturing it needs
   `--save-trajectories`.
4. Results are **not comparable to MemoryArena's Table 3** BM25 /
   Text-Embedding-3-Small columns — different top_k, tokenization, score
   handling, and chunk granularity. See `docs/010-paper-notes.md`.
