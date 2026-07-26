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
