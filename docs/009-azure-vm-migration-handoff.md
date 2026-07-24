# Azure VM Migration — Handoff

**Context:** the full 15-config grid run has been running on a Windows laptop
(15GB RAM total) since 2026-07-23. Repeated RAM exhaustion (competing with
the user's other running apps, plus this workload's own growing memory
stores over a long run) made it clear this laptop isn't a reliable place to
run the much larger 30-tasks/category pass discussed for the actual paper
data. Decision: move the run to a dedicated Azure VM.

## Decision: VM spec

**`Standard_B4ms`** — 4 vCPUs, 16GB RAM, burstable tier. Ubuntu 22.04 or
24.04 LTS.

**Why this, not something bigger:** the total budget is a single $200 Azure
credit that must cover BOTH the VM rental AND all Azure OpenAI usage for
the whole run. A general-purpose `Standard_D8s_v5` (8 vCPU/32GB, originally
considered for more headroom) running 24/7 for the ~20-25 day estimated
duration would cost roughly $180-215 on the VM alone, leaving almost
nothing for the actual OpenAI compute -- not viable under this budget.
`B4ms`'s burstable tier fits because this workload is I/O-bound (waiting on
Azure OpenAI HTTP responses), not CPU-bound, so the cheaper burstable
credit-based tier is a legitimate fit, not a compromise on capability.

Rough combined budget math: B4ms VM cost (~$70-120 for 20-25 days,
region-dependent -- verify current rate in the Azure pricing calculator
before committing) + real observed Azure OpenAI spend rate (see "Real cost
data so far" below, extrapolated) should land in the $165-215 total range
-- tight against the $200 ceiling but plausible, especially if actual
runtime comes in under the pessimistic estimate.

**Lane count: start at 3, monitor, adjust.** Not 4 -- 3 lanes is what
actually ran reliably on the Windows laptop today (even with Windows/other
apps competing for RAM); a dedicated Linux box with no desktop competition
should handle 3 comfortably. Push to 4 only if live memory monitoring shows
real headroom once running; scale back to 2 if not.

**Non-negotiable VM settings:**
1. **Disable auto-shutdown.** Azure VM quick-create flows sometimes enable
   a daily auto-shutdown schedule by default (a cost-saving feature) --
   this would silently kill a multi-week job exactly like the laptop sleep
   incident did today. Double check this is off.
2. **Not a Spot/low-priority VM.** Cheaper, but Azure can reclaim it at any
   time -- worse than today's laptop-sleep incident for a run this long.
3. Same Azure region as the `memory-arena-foundry` OpenAI resource if
   possible, for latency and to avoid cross-region considerations.

## Migration checklist

### Trivial (git-tracked, `git clone` + `uv sync` handles it)
All code, `configs/`, `pyproject.toml`, `uv.lock` are already pushed to
`https://github.com/adityamishra3/agentic-memory-probe.git` (up to commit
`4551f1a` as of this writing). `uv sync` on the VM rebuilds this project's
own lightweight venv automatically.

### Cannot be copied -- must be rebuilt on the VM
**`third_party/MemoryArena/.memoryarena-venv/`** -- Windows-compiled
binaries (torch, spacy, mirix, mem0ai, letta-client, ...), won't run on
Linux regardless of transfer method. Rebuild fresh following
`third_party/MemoryArena/setup_web_shopping.md`'s dependency setup on the
VM. Likely *easier* on native Linux than it was on Windows -- several
documented Windows-specific workarounds (the `ps -eo` monkeypatch for
`sitecustomize.py`, the `0.0.0.0` WinError 10049 connection issue, uv's
faster dependency resolution vs. pip's backtracking) either don't apply on
Linux or were only needed because of Windows in the first place.

### Must transfer directly (never via git) -- secrets
**`.env`** (26 lines: `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_CHAT_DEPLOYMENT`, etc.) -- scp/rsync
directly machine-to-machine over SSH, or manually retype into a fresh
`.env` on the VM. Never commit, never post anywhere.

### Must transfer -- data (gitignored, not secret, but large)
`third_party/MemoryArena/data/` shows as ~16GB total, but the actually
NEEDED files are much smaller -- the original full catalog (5.2GB) and a
redundant duplicate filtered file are not read at runtime and can be
skipped entirely:

```
third_party/MemoryArena/data/shopping/items_shuffle.json        446MB  (required -- this IS the filtered/swapped catalog)
third_party/MemoryArena/data/shopping/items_ins_v2.json         178MB  (required)
third_party/MemoryArena/data/shopping/items_human_ins.json      4.9MB  (required)
third_party/MemoryArena/data/shopping/domain_data.json          41KB   (required)
-- SKIP: items_shuffle_full_1181436.json (5.2GB, original pre-filter source, not read at runtime)
-- SKIP: items_shuffle_filtered.json (446MB, redundant duplicate of items_shuffle.json)
```
Real transfer requirement: **~630MB**, not 16GB.

`third_party/MemoryArena/hf_task_cache/` -- 1.9MB, the actual task
definition files (item_0.json etc. per category). Trivial, just copy.

### Must transfer -- critical for NOT losing progress
**`third_party/MemoryArena/results/shopping/`** (111MB as of this writing,
will keep growing) -- this is what `resume: true` reads (via
`src/runner.py`'s `find_latest_shopping_summary()`, see
`docs/007-agent-azure-routing-and-summary-selection-bug.md`) to know what's
already done. **If this isn't transferred, the VM will think nothing is
completed and redo everything from scratch** -- the single most important
thing to get right in this migration.

**`results/`** (4.5MB as of this writing) -- this project's own
run-tracking directories (`config_used.yaml`, `seed.txt`, `git_commit.txt`,
`raw_output.json` per run) plus `usage_log.jsonl` (the real cost-tracking
data, see `docs/006-azure-openai-and-usage-logging.md`). Needed for cost
continuity and `scripts/aggregate_results.py`/`scripts/summarize_usage.py`
to keep working across the whole run's history, not just the VM portion.

### Suggested transfer commands (adjust user@host)
```bash
# On the VM: get the code
git clone https://github.com/adityamishra3/agentic-memory-probe.git
cd agentic-memory-probe && uv sync

# From the Windows machine, transfer the non-git pieces to the VM:
rsync -avz --progress .env user@vm:agentic-memory-probe/
rsync -avz --progress results/ user@vm:agentic-memory-probe/results/
rsync -avz --progress third_party/MemoryArena/results/ user@vm:agentic-memory-probe/third_party/MemoryArena/results/
rsync -avz --progress third_party/MemoryArena/hf_task_cache/ user@vm:agentic-memory-probe/third_party/MemoryArena/hf_task_cache/
rsync -avz --progress third_party/MemoryArena/data/shopping/items_shuffle.json third_party/MemoryArena/data/shopping/items_ins_v2.json third_party/MemoryArena/data/shopping/items_human_ins.json third_party/MemoryArena/data/shopping/domain_data.json user@vm:agentic-memory-probe/third_party/MemoryArena/data/shopping/
```

## Steps once on the VM

1. `git clone` + `uv sync` (this project's own lightweight venv).
2. Rebuild MemoryArena's heavy venv per `setup_web_shopping.md`.
3. Transfer the pieces listed above (secrets, data subset, task cache, and
   critically the two `results/` directories for continuity).
4. **Re-verify Azure routing works from the VM** before committing to the
   full run -- same smoke test done on the laptop (a tiny `llm_call` +
   `get_embedding` through `src/llm_client.py`, confirming `azure: true` in
   the usage log) -- network/firewall behavior can differ on a fresh VM,
   don't assume it "just works" because it worked on Windows.
5. Launch 3 lanes (`MEMORYARENA_LANES` env var override on
   `scripts/run_all_parallel.sh`, balanced lane assignment already worked
   out in this conversation -- see below), monitor free RAM the same way
   as today (`free -h` on Linux, watching for the same
   `numpy.core._exceptions._ArrayMemoryError` / crash signatures), decide
   whether to scale to 4 lanes or back to 2 based on real headroom.

### The 4-lane split worked out earlier, for reference if scaling up
```
Lane 0: hierarchical_cosine, extracted_cosine
Lane 1: hierarchical_bm25, extracted_bm25
Lane 2: hierarchical_hybrid, structured_cosine, structured_bm25, structured_hybrid
Lane 3: extracted_hybrid, raw_cosine, raw_bm25, raw_hybrid, summarized_cosine, summarized_bm25, summarized_hybrid
```
Weighted by real observed per-task time so no lane is wildly slower than
the others (~130 min-units each for lanes 0-2, lane 3 lighter at ~86 and
will finish early -- not a problem, total wall-clock is bounded by the
slowest lane).

## Snapshot of run status at time of writing (2026-07-23, ~20:50 IST)

Still running on the Windows laptop, 2 lanes, `task_file_limit=1` (5
tasks/category, the pilot/validation scope -- NOT yet the 30/category real
data-collection scope discussed for the paper):

| config | status |
|---|---|
| raw_cosine, raw_bm25, raw_hybrid | COMPLETE |
| extracted_cosine, extracted_bm25 | COMPLETE |
| extracted_hybrid | 4/5 categories |
| summarized_cosine, summarized_bm25 | COMPLETE |
| summarized_hybrid | 1/5 categories |
| hierarchical_cosine, hierarchical_hybrid | COMPLETE |
| hierarchical_bm25 | 1/5 categories |
| structured_cosine | 2/5 categories |
| structured_bm25 | 1/5 categories |
| structured_hybrid | not started |

**Real cost so far:** $2.52 (9,212 chat calls + 21,929 embedding calls,
Azure side only -- agent-turn calls stay on the direct OpenAI key
separately, see `docs/007`'s explanation of why that split exists and is
safe).

Zero crashes since the content-filter fix
(`docs/008-azure-content-filter-crash-and-fix.md`) shipped, though free RAM
has repeatedly dipped into the 0.8-2.7GB range on this 15GB laptop --
exactly the pattern motivating this VM migration.

## Real bugs found setting up the VM (Linux-specific, invisible on Windows)

**`src/runner.py`'s `MEMORYARENA_PYTHON` used `Path(...).resolve()`, which
silently discarded the venv on Linux.** `python -m venv` makes
`.memoryarena-venv/bin/python` a *symlink* to the base interpreter on
Linux; `.resolve()` follows symlinks, so it silently resolved back to the
base Python (missing torch/requests/every venv-installed package) instead
of the venv's own interpreter. Windows venvs *copy* the executable rather
than symlinking it, so this bug had zero effect there -- it was invisible
throughout the entire Windows run. Fixed to `Path(...).absolute()`, which
prepends cwd without touching the filesystem (no symlink-following),
matching how Python's own venv detection works. All 55 tests still pass.

**`.env`'s `JAVA_HOME` still pointed at the Windows JDK path** after being
copied over (`C:\Program Files\Java\jdk-25.0.2`) -- fixed to
`/usr/lib/jvm/java-21-openjdk-amd64` on the VM's own `.env` only (the
Windows machine's `.env` is untouched). A reminder that `.env` needs a
per-machine review after transfer, not a blind copy, even for values that
aren't secrets.

**Verified working on the VM, not just installed:**
- Lucene search against the real index returns actual hits.
- Azure OpenAI routing confirmed live (`llm_call`/`get_embedding` both
  logged `"azure": true` in `usage_log.jsonl`, same as the Windows
  verification in `docs/006`).
- A full `run_shopping.py` invocation, twice in a row: first run bootstraps
  the upstream WebShop service cleanly and completes a real task; second
  run correctly logs "Reusing already-running upstream service" instead of
  relaunching or erroring -- confirming `_list_upstream_processes()`'s
  `ps -eo pid=,args=` call (the thing the Windows-only `sitecustomize.py`
  monkeypatch existed to work around) works natively on Linux without any
  patch, as expected -- Git-Bash's MSYS `ps` doesn't support that flag
  syntax, but native Linux `ps` (procps) does.

**Note on merging the verification test's output:** the small
verification-test run above will have created its own throwaway entries
under the VM's `results/` and `third_party/MemoryArena/results/shopping/`
directories. These should be deleted before transferring the real Windows
progress over, so `scripts/aggregate_results.py` doesn't later sweep up
test data alongside the authoritative dataset.

## Open decision not yet made

Whether the VM run continues at the current pilot scope
(`task_file_limit=1`, 5 tasks/category) to simply finish what's in
progress, or jumps straight to `task_file_limit=30` (150 tasks/category,
matching MemoryArena's own default full scale) for the real paper data --
see this conversation's extended discussion on statistical power (n=5 is
too small to detect Memory Probe's own 3-8 point write-strategy effect
size reliably; ~150-400 tasks/condition would be needed for that
specifically) and the real time/cost math (30/category ≈ 2250 total grid
tasks ≈ ~24-25 days even at 2-3 lanes, ~$94 estimated Azure OpenAI cost
extrapolated from real per-task spend so far).

---

## CORRECTION (2026-07-25): the data-transfer list above is INCOMPLETE

Two errors in this document, found while auditing a fresh-start run. See
`docs/011-vm-fresh-start-run-instructions.md` for the full corrected
procedure.

1. **`data/shopping/product_catalog/` (5.28GB, 67 files) is missing from
   the required list, and IS required.** It feeds
   `env/env_systems/web_shopping_env/runtime/reward_helpers.py` and
   `compute_reward.py` -- i.e. **task scoring**, not just the environment.
   It also cannot be subsetted: `webshop_plus_client.py:914-924` calls
   `select_catalog_files(...)`, which returned `None` for all 150 task
   files when tested, and `load_catalog` then falls back to loading every
   `*.json` in the directory (`reward_helpers.py:39-43`). Missing files do
   not raise -- they silently produce incomplete ASIN lookups and corrupt
   scores. **The real transfer requirement is ~6GB, not the ~630MB stated
   above.**

2. **The "critical for NOT losing progress" advice about transferring
   `third_party/MemoryArena/results/` is now INVERTED.** That guidance
   assumed `resume: True` was desirable. Prior results predate a change to
   the prompt envelope sent to the agent, so reusing them would make every
   grid cell a silent mixture of two experimental conditions. `resume` is
   now `False` and the prior results must be archived, not restored.
