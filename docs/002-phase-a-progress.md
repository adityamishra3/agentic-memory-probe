# Phase A Progress Report

**Status as of:** 2026-07-18, mid-run (comparative pass in progress)
**Research question:** Does retrieval method still dominate write strategy in agentic, multi-session task completion — extending Memory Probe's (ICLR 2026) QA finding to MemoryArena's agentic benchmarks?
**This document covers:** Phase A only — building and validating the write-strategy × retrieval-method pipeline on Bundled Web Shopping. Phase B (Group Travel, Formal Reasoning, full-scale runs) is not started.

---

## 1. What we set out to build

Per `docs/001-initial-spec.md`, Phase A required a pluggable pipeline that:
- Ports Memory Probe's raw / extracted-facts / summarized-episodes write strategies, and cosine / BM25 retrieval, onto MemoryArena's agentic tasks (not just Memory Probe's original conversational QA).
- Keeps write strategy and retrieval method fully independent and swappable (the whole point of the study — MemoryArena's own authors couldn't isolate this effect because their baselines bundle write+retrieval together).
- Produces a 6-config grid (raw/extracted/summarized × cosine/BM25) that can run against MemoryArena's real benchmark tasks, with full reproducibility (exact config/seed/git-commit per run).

## 2. What we built

### 2.1 Repo scaffold and vendoring
- `agentic-memory-probe` is a `uv`-managed Python 3.10 project (own lightweight deps: numpy, rank_bm25, openai, pyyaml, requests, fastapi, uvicorn, pytest, python-dotenv).
- `third_party/MemoryArena/` — a tracked, vendored copy of MemoryArena's source (not a submodule, so reproduction never depends on the upstream repo staying reachable), with `PROVENANCE.md` recording the source and date. Deliberately **untouched** as source — all our additions live outside it, in `src/`.

### 2.2 Ported chassis (from Memory Probe)
| File | What it is |
|---|---|
| `src/llm_client.py` | Embedding + chat-completion helpers, `temperature` always an explicit logged parameter (reproducibility requirement) |
| `src/retrieval/store.py` | `MemoryStore` — cosine-similarity retrieval chassis |
| `src/retrieval/bm25_retriever.py` | `BM25Retriever` — lexical retrieval over the same store |
| `src/write_strategies/{raw,extracted_facts,summarized_episodes}.py` | The three write strategies, with **verbatim** extraction/conflict-resolution/summarization prompts copied character-for-character from Memory Probe (verified programmatically) for cross-paper fidelity |

### 2.3 The adapter layer (new code, not in Memory Probe)
- `src/adapters/pluggable_memory_system.py` — `PluggableMemorySystem(write_strategy, retrieval_method)`, satisfying MemoryArena's actual duck-typed interface (`add_chunk`, `wrap_user_prompt`), composing one write strategy + one retriever. Fails fast on invalid config strings.
- `src/adapters/register.py` — patches 6 grid systems (`raw_cosine`, `raw_bm25`, `extracted_cosine`, `extracted_bm25`, `summarized_cosine`, `summarized_bm25`) into MemoryArena's `MEMORY_FACTORIES` dict at runtime, without forking any vendored file.
- `scripts/serve_memory.py` + `scripts/run_memory_server.sh` — a launcher that registers the grid systems **inside** the memory server's own long-lived process (a real bug found in final review: registering in the wrong process is silently a no-op — see §4).

### 2.4 Orchestration
- `scripts/generate_memoryarena_configs.py` — renders MemoryArena-format JSON configs per grid cell, matching the real (not assumed) schema.
- `src/runner.py` — `run_grid_config(task, memory_system_name, seed)`: creates a never-overwritten `results/<run_id>_<timestamp>/` directory, snapshots the exact config/seed/git-commit, shells out to MemoryArena's real `run_shopping.py`, and copies the resulting summary back as `raw_output.json`.
- `scripts/run_all.sh` — drives the grid, with `MEMORYARENA_GRID_SYSTEMS` / `MEMORYARENA_GRID_TASKS` env-var overrides added later to scope a partial comparative pass.
- `scripts/aggregate_results.py` — collects all run directories into one results table, handling both shopping- and search-shaped output schemas.
- `scripts/filter_shopping_catalog.py` — one-off data-prep tool (see §4).

### 2.5 Test coverage
24 tests passing, 3 correctly skipped (require a live `OPENAI_API_KEY`), covering: prompt verbatim-ness, strategy/retriever behavior, adapter fail-fast validation, registration idempotency, config generation, and reproducibility snapshotting.

---

## 3. How we validated it (subagent-driven development)

Every one of the 11 build tasks followed the same loop: a fresh implementer subagent did the work test-first, then an independent reviewer subagent re-verified the diff against the real vendored source (not just the implementer's claims) before the task was marked done. Findings that survived review were sent back for a fix + re-review cycle. This caught, before any real run:
- `add_batch` doing serial embedding calls instead of using the batch helper.
- A committed test that only *looked* green (stubbed wrongly).
- A hardcoded output path that didn't match `run_shopping.py`'s real nested artifact structure.
- A relative `MEMORYARENA_PYTHON` path that would resolve to the wrong location once combined with `subprocess.run(cwd=...)`.
- The registration-in-wrong-process bug described below.

A final whole-branch review (on the most capable model) then re-swept the combined diff and caught the cross-task issue that no single task's reviewer could see (§4, item 2).

---

## 4. Real bugs found only by actually running it

Passing tests is necessary but not sufficient — a chain of environment-specific bugs only surfaced once we tried to run the real pipeline against live infrastructure (Task 12). Each was found, root-caused, and fixed:

1. **Windows dependency hell.** MemoryArena's pinned requirements (`torch==1.11.0`, `spacy==3.3.0`, `Flask==2.1.2`, unpinned `transformers`/`werkzeug`) don't co-install cleanly with Python 3.11 or pydantic v2. Fixed by building a scoped venv on Python 3.10, relaxing the specific conflicting pins, and using `uv pip install` (pip's own backtracking resolver churned for 10+ minutes on the same conflict set; uv resolved it in seconds).
2. **Registration-in-the-wrong-process.** `register_grid_systems()` patches `MEMORY_FACTORIES`, a module-level dict — but the memory server runs as a separate long-lived OS process from the runner. Registering in the runner's own process was a silent no-op for the actual HTTP-serving process; every real request would have 400'd. Fixed with `scripts/serve_memory.py`, which registers *inside* the server process before starting it. Caught only by the final whole-branch review, since no single task's diff showed both halves of the mismatch.
3. **`ps -eo pid=,args=` doesn't exist on Windows.** MemoryArena's own upstream-process bootstrap shells out to Linux-only `ps` flags. Fixed via a `sitecustomize.py` dropped into the vendored venv's site-packages (outside `third_party/MemoryArena/`, so the vendored source stays untouched) that monkeypatches the one incompatible function with a `psutil`-based cross-platform equivalent.
4. **`0.0.0.0` isn't a valid client connect target on Windows.** Our own generated configs used `0.0.0.0` for the memory-server URL (valid as a bind address, not reliably valid to connect to). Fixed by switching to `127.0.0.1`.
5. **Full-catalog load = 2+ hours of swap thrashing.** `launch_lite.py` hardcodes loading the *entire* 1.18M-item, 5.4GB `items_shuffle.json` on every episode reset, regardless of task-file limits — on a 15GB-RAM machine this took over 2 hours and caused severe thrashing before being killed. The env var meant to override this file (`MEMORYARENA_WEBSHOP_ITEMS_FILE`) turned out to be silently clobbered by `run_shopping.py`'s own hardcoded `env_overrides`. The real fix: `scripts/filter_shopping_catalog.py` builds a smaller, still-correct substitute (every real `target_asin` ground-truth answer across all 150 Phase A tasks, plus a 100k-item random buffer for realistic search coverage) and the file is swapped in at MemoryArena's *default* path (a data swap, not a source edit). Verified: 33.6 seconds instead of 2+ hours.
6. **Doc/code mismatch on `env_server.py`'s port.** The shopping setup doc claims port 8005; the vendored code hardcodes 8001 (and the search doc agrees with the code). Fixed at the config-generation level.
7. **A stray API key leak.** Early in Task 12, `cat .env` was run to debug an env-var propagation issue and printed the real `OPENAI_API_KEY` into the conversation transcript. Flagged immediately; user was told to rotate the key.

---

## 5. What's actually been observed working, live

Once the above were fixed, real, multi-turn agentic episodes ran successfully end-to-end against `gpt-5-mini`:
- The agent searches, browses, and purchases products in the WebShop environment via real HTTP calls to the bootstrapped upstream service.
- The memory system genuinely writes (`POST /memory/add`) and retrieves (`POST /memory/wrap_user_prompt`) content mid-episode — verified that retrieved `<memory_context>` blocks correctly reflect prior steps' real content, not placeholder text.
- Rewards are computed correctly (`reward=True`/`False`), including one genuine turn-budget exhaustion (`done=False, reward=None, turns=20`) that the harness handled gracefully rather than crashing.
- Category-boundary and full-config-boundary transitions (`baking → beauty → electronics → grocery → home`, then on to the next memory system) work correctly, including MemoryArena's own `summary_all.json` cross-category aggregation.

## 6. Current run status

Given the full "all categories, all 6 configs" grid would take multiple days (a single category × single config at moderate turn counts already took ~5–10 minutes per task), the user directed a deliberately scoped pass, later standardized to a single consistent scope after an initial mismatch (see below):

- **Scope, standardized:** `task_file_limit=1`, all 5 shopping categories (`baking`, `beauty`, `electronics`, `grocery`, `home`), shopping only (search out of scope for this pass). `raw_cosine` and `raw_bm25` were initially run at different scopes (3 tasks/2 categories vs. 1 task/5 categories) — not a fair comparison. `raw_cosine` was re-run at `task_file_limit=1` across all 5 categories (using `resume: true` to skip already-completed work) so all 6 configs now share the exact same scope.
- **All 6 configs completed** at the standardized scope: `raw_cosine`, `raw_bm25`, `extracted_cosine`, `extracted_bm25`, `summarized_cosine`, `summarized_bm25`.
- Mid-run, the OpenAI account hit `insufficient_quota` (429) specifically on `gpt-4o` calls (used by the extraction/summarization write strategies' `llm_call`/`llm_call_json`, separately from the agent's own `gpt-5-mini` turn-taking, which kept working throughout) — this crashed `extracted_cosine` mid-`grocery`. The user added billing credit and the run resumed cleanly from where `resume: true` left off.

### 6.1 Cost/speed changes made after the full grid completed

Once all 6 configs had real data, the user flagged that per-config wall-clock was high and asked for it to be reduced for future (Phase B) runs. Three changes were made:

1. **One consistent model backbone: `gpt-5-mini` everywhere.** `src/llm_client.py`'s `llm_call`/`llm_call_json` default model changed from Memory Probe's original `gpt-4o` to `gpt-5-mini` — the same model the main agent backbone (WebShop/search turn-taking, `configs/base.yaml`'s `agent.model_name`) already used. This is a **deliberate, user-approved deviation** from Memory Probe's original `gpt-4o` prompts for the write-strategy utility calls (fact extraction, conflict resolution, summarization), chosen over an initially-considered `gpt-4o-mini` because `gpt-5-mini` is both cheaper (~$2 vs. ~$9 for gpt-4o's combined input/output pricing on comparable volume) and stronger — so there's no fidelity trade-off worth flagging, and the whole pipeline now runs on a single model family instead of a split. One implementation wrinkle this surfaced: `gpt-5-mini` is a reasoning-family model (like `o3`/`o4`/`gpt-4.1`) that only accepts the API's default `temperature=1` — passing `temperature=0` (the write strategies' reproducibility default) 4xx's. `llm_client.py` now has `_requires_default_temperature()`, mirroring the equivalent check already present in the vendored `third_party/MemoryArena/agent/webshop.py`, and omits the `temperature` kwarg entirely for these models rather than sending an unsupported value.
2. **`max_steps`: 20 → 12.** Checked against real data first: across the 178 completed step-episodes from the full run, turns-per-episode had median 4, mean 6.1, and 92% converged at or under 12 turns (only 5/178 hit the old cap of 20). Cutting to 12 removes cost/time on the long tail without truncating the vast majority of real completions. Changed in `scripts/generate_memoryarena_configs.py`.
3. **Parallel lanes.** Added `scripts/serve_env.py` (port-configurable env-server launcher, mirroring the existing `scripts/serve_memory.py` pattern) and `scripts/run_lane.sh`/`scripts/run_all_parallel.sh`, which run N independent lanes concurrently — each with its own memory server, env server, and bootstrapped upstream WebShop instance on distinct ports (already-parameterized in the vendored code via `upstream_env_server_base`, no vendored source edits needed). Default split: 2 lanes of 3 configs each (by retrieval method). Wall-clock for the full grid becomes roughly the slowest single lane instead of the sum of all 6 configs. **Not yet exercised on a live run** — the 6-config pass that validated these numbers ran fully sequentially via `scripts/run_all.sh`; the parallel path should be smoke-tested on the next (Phase B) run before being trusted at scale. Caution: each lane loads its own filtered WebShop catalog into memory, so on a 15GB-RAM machine more than ~2-3 concurrent lanes risks the swap-thrashing issue in item 5 above.

## 7. What's next

With all 6 configs complete at the standardized scope, `scripts/aggregate_results.py` produces one table across all 6 write×retrieval configs on the shopping task — the first real, if intentionally noisy (1 task/category), comparative signal on whether retrieval method or write strategy dominates in this agentic setting. Next: smoke-test the parallel-lane path on a small run before relying on it for Phase B, then decide whether to scale up (more tasks/category, add search, add Group Travel/Formal Reasoning).
