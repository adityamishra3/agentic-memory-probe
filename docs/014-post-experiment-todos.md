# Post-Experiment TODOs (opened 2026-07-26)

Things deliberately deferred until the current grid run finishes. Do NOT act
on these mid-run — several change the experimental condition, and changing it
partway makes cells non-comparable.

Context for all of this: `docs/010-paper-notes.md` section 13 (implementation
fidelity audit), `docs/012-analysis-plan.md` (pre-registered contrasts).

---

## 1. Azure content filter is silently disabling conflict resolution

### What happens
`extracted` (and `hierarchical`, which composes `ExtractedFactsStrategy`)
calls `CONFLICT_RESOLUTION_PROMPT` to decide ADD / UPDATE / NOOP per extracted
fact. Azure returns `400 ... content management policy`, and the handler at
`src/write_strategies/extracted_facts.py:173` falls back to plain ADD. Counted
from `/tmp/lane_*_memory_server.log`: **~34,000 events, 2,400-3,100 in every
one of the 12 lanes** (~63 per completed task).

### The trigger is the CONTENT, not the prompt wording -- tested 2026-07-26
Measured against the live deployment:

| Test | Result |
|---|---|
| Verbatim Memory Probe prompt + clean synthetic fact | **6/6 pass**, returned a correct `UPDATE` |
| Verbatim Memory Probe prompt + real WebShop observation text | **6/6 filtered** |

So Azure's jailbreak/prompt-shield classifier objects to the retrieved WebShop
text being interpolated into the prompt, not to the instruction template.

**Consequence: rephrasing the prompt is NOT the fix.** An earlier plan to
re-run the 6 affected cells with a paraphrased prompt (~900 tasks, ~Rs 15,000,
~60h) would very likely reproduce the same filtering. Do not do it.

### The actual fix: adjust the deployment's content filter
Azure OpenAI content filters are configurable per-deployment in the portal
(Content filters -> custom filter -> lower or disable the **jailbreak /
prompt shield** threshold; some tiers require a modified-content-filter
approval request). This lets the **verbatim** Memory Probe prompt run
unmodified, which is strictly better for parity than any paraphrase, and
requires no code change.

Steps:
1. In the Azure portal for the deployment, create a custom content-filter
   profile with the jailbreak/prompt-shield input filter relaxed, and attach it
   to the `gpt-5-mini` deployment.
2. Re-run the test that produced the table above (`~/filter_test.py` on the VM,
   plus the real-content variant) and confirm real WebShop content now passes.
3. Only then re-run the affected cells.

### If the filter cannot be relaxed
Fallbacks, in descending preference:
- Truncate / strip the retrieved text before it enters the conflict prompt
  (changes behaviour -- must be disclosed, and applied uniformly).
- Route only conflict-resolution calls to a non-Azure OpenAI endpoint.
- Accept it and report the cells as **"extracted facts, append-only"**, with
  the measured event count as a lower bound on degradation.

### Re-run scope if fixed
Only `src/write_strategies/extracted_facts.py` calls conflict resolution
(verified by grep). `structured` does not; `raw`/`summarized` never did.

| | cells | tasks |
|---|---|---|
| Affected | `extracted_{cosine,bm25,hybrid}`, `hierarchical_{cosine,bm25,hybrid}` | 6 x 150 = **900** |
| Unaffected, keep as-is | `raw_*`, `summarized_*`, `structured_*` | 9 x 150 = 1350 |

At the measured ~Rs 16.6/task and ~15 tasks/hr: **~Rs 15,000 and ~60 hours.**
Note the re-run would be a separate temporal batch (temperature 1, no seed),
so batch effects are confounded with the fix -- disclose, and prefer re-running
all 6 cells together rather than piecemeal.

---

## 2. `structured` writes JSON while BM25 tokenises on whitespace

See `docs/010-paper-notes.md` 13.2. Verified: a realistic record/query pair
yields **zero** BM25 token overlap because every content word is glued to a
quote/comma/brace; the same content as plain text overlaps on 3 tokens.

Fix: in `StructuredSchemaStrategy._add_record`
(`src/write_strategies/structured.py:83`) store a plain-text rendering as
`content` and keep the parsed fields in `metadata` (it already writes them
there). Then re-run `structured_bm25` and `structured_hybrid` (300 tasks).
`structured_cosine` is unaffected -- embeddings tolerate JSON.

---

## 3. `hierarchical` can overwrite its own summaries

See `docs/010-paper-notes.md` 13.3. Both sub-strategies share one
`MemoryStore`, so `_resolve_conflict` can retrieve a *summary* as a conflict
candidate and `store.update()` replaces it with a one-line fact.

Note this bug only fires on the `UPDATE` branch, so its incidence is
proportional to how often conflict resolution actually *succeeds* (item 1).
**Fixing item 1 will INCREASE this bug's incidence** -- so fix both together
or not at all.

Fix: give the fact and summary layers separate stores, or add an
`exclude_layer` filter to `MemoryStore.retrieve` so conflict resolution only
ever considers fact entries. Then re-run `hierarchical_*` (450 tasks).

---

## 4. Persist the degradation counters

`_conflict_stats` and `HybridReranker.rerank_calls/rerank_fallbacks` have no
non-test consumer and die with the memory-server process; `structured` and
`summarized` have no counters at all. Today's numbers were only recoverable
because of `print()` lines in `/tmp/lane_*_memory_server.log`.

Before the next run: write these to a JSON file per lane, or expose a
`/memory/stats` endpoint that `run_grid_config` snapshots into `raw_output.json`.
`docs/012-analysis-plan.md` A1.5 items 1-2 require these numbers, so they
should not depend on scraping logs that truncate on relaunch.

**Harvest the current logs before they are lost** -- they are the only
evidence for the counts reported in `docs/010` 13.1.

---

## 4b. BLOCKERS before any number is reported (found 2026-07-29, docs/010 s16)

These two are the highest priority of anything in this file: they corrupt the
final analysis silently, and every existing integrity check still "passes".

### 4b.1 Rebuild aggregation to read `step_results`, not `summary_all.json`
`scripts/aggregate_results.py:150` reads each run dir's `raw_output.json`,
copied by `src/runner.py:196` from MemoryArena's `summary_all.json`. That file
is written **per `run_shopping.py` invocation**, and the category-split lanes
(`scripts/run_split_lane.sh`) each own a disjoint category subset -- so each
cell has several partial summaries and only one is picked up.

Verified on disk: every `extracted_*` / `hierarchical_*` `raw_output.json` has
exactly **60 rows covering only `beauty`+`home`** (vs 147-149 tasks actually on
disk); `hierarchical_cosine` has **no `raw_output.json` at all**. The 9 complete
cells are correct at 150.

Untreated this runs the paired model (012 A1.1) on a `beauty`+`home` subsample
for the six expensive cells while silently violating A1.5 item 4.

**Fix:** aggregate from `step_results/*.json` on disk. **Validate the rewrite
against the 9 complete cells first** -- their `summary_all.json` matched_steps
sums are known-exact (raw 283/279/260, structured 224/237/245, summarized
224/226/217), so a correct rewrite must reproduce them.
Also regenerate `results/aggregated_per_task.json` (currently stale: 450 rows,
`raw_*` only, mtime 2026-07-25).

### 4b.2 Quarantine must also purge the summaries
`~/quarantine.py` moves `step_results` + `interaction_history` but never touches
`summary_all.json`, so quarantined tasks survive in the aggregation input with
`result_file` paths pointing at moved files. Verified: 3 dead rows in
`results/hierarchical_bm25_shopping_1785279992604083822/raw_output.json`
(`home_item_27,28,29`) and 9 in
`results/hierarchical_hybrid_shopping_1785279862115601289/raw_output.json`
(`home_item_21`-`29`). Fixing 4b.1 fixes this too; if aggregation keeps reading
summaries, quarantine must regenerate them.

### 4b.3 Integrity pass must scan all 6 steps, not just step 1
Fabrication operates **per step** (docs/010 16.3): `extracted_cosine/beauty/
item_7` has a fabricated step 5, `hierarchical_cosine/electronics/item_14` has
fabricated steps 5 and 6. All three pass every current check because step 1 is
real. Update `~/integrity.py` accordingly, and **exclude those 2 tasks**
(report n=148/149 for those cells rather than keeping them silently).

## 4c. `hierarchical` fixes (docs/010 s17) -- do these together or not at all

Ordering matters: fixing the content filter (item 1) makes conflict resolution
run more often, which *increases* the clobbering in 4c.1.

### 4c.1 Guard `store.update` against cross-layer overwrites
Confirmed by execution (docs/010 17.2): a 22-char fact replaced a 1,900-char
summary. `src/retrieval/store.py:171` overwrites `entry.content`
unconditionally. Either give the fact and summary layers separate stores, or add
an `exclude_layer` filter to `MemoryStore.retrieve` so conflict resolution only
ever considers fact entries (`src/write_strategies/extracted_facts.py:137`).
Note a `NOOP` against a summary silently drops the fact -- handle both branches.
**Do NOT change the facts-before-summary ordering** (17.3): it is the safe
order, and reversing it makes the bug per-turn certain.

### 4c.2 Add the regression test that would have caught it
`tests/write_strategies/test_hierarchical.py` covers only the empty-store path,
so `_resolve_conflict` short-circuits and the whole conflict branch is
untested -- the one test **cannot fail on the main defect** (17.7). Add a case
with a pre-populated store containing a summary entry, asserting a fact never
overwrites it.

### 4c.3 Persist the store so `layer` is recoverable
`MemoryStore.save_json` / `to_dict` have **zero callers** (17.5), so
`metadata["layer"]` never reaches disk and the "diagnostic probe" the docstring
promises is impossible. Dump the store per task (or expose it via the memory
server) if the layer analysis is wanted. Also stop `_tag_layer` overwriting
`entry.strategy` (`hierarchical.py:47`), which erases the
`extracted`/`summarized` provenance that *is* already in `to_dict()` (17.6.1).

### 4c.4 Fix the mislabelled degradation logs
`HierarchicalStrategy` never overrides `name` on its children, so its
content-filter prints appear as `[extracted_facts: ...]` (17.6.3). Until fixed,
docs/010 16.8's `hierarchical_* >= 17,385` rests on lane/port attribution alone
-- say so in methods. Also add a `get_conflict_stats` passthrough (17.6.2).

### 4c.5 Reconsider `SIMILARITY_THRESHOLD` for mixed-granularity stores
`0.7` (`extracted_facts.py:64`) was tuned by Memory Probe for a fact-vs-fact
store. In `hierarchical`'s mixed store, where summaries restate both the query
and each other, it is a much looser gate than intended (17.6.6).

## 5. Smaller items

- **Query-time failure asymmetry** (`docs/010` 13.4): `cosine`/`hybrid` make a
  network call at retrieve time that can abort an episode and be recorded as an
  ordinary task failure; `bm25` makes none. Currently latent (0 embedding
  retries measured). Mitigate by degrading `_retrieve` to `"None"` instead of
  raising.
- **`MemoryStore.update` doesn't invalidate the BM25 index** (`docs/010` 13.7).
  Memory Probe has the identical bug -- fix only if also disclosing the
  deviation from the reference.
- **Fix the misleading docstring** in `src/llm_client.py` claiming temperature
  is "a real, loggable parameter": for `gpt-5-mini` the kwarg is omitted and
  calls run at temperature 1.
- **Regenerate the on-disk configs** (14 of 15 still carry `timeout: 300`);
  any manual `run_grid_config` path silently reverts the `4fb245a` fix.
