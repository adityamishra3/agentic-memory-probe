#!/usr/bin/env bash
# Drives the full 6-memory-system x 2-task grid via src.runner.run_grid_config,
# then aggregates all results/ run dirs into results/aggregated.json.
#
# NOT exercised by the test suite -- requires live MemoryArena servers, API
# keys, and downloaded datasets set up manually as part of Task 12.
#
# IMPORTANT: the memory server this script's grid runs talk to over HTTP
# must already be running via `scripts/run_memory_server.sh` (NOT
# `python memory/server.py` directly) -- only that launcher calls
# register_grid_systems() inside the server's own OS process, which is
# required for the 6 grid memory_system_name values below to be recognized.
set -euo pipefail

SEED=42

# MEMORYARENA_PYTHON must point at third_party/MemoryArena/.memoryarena-venv's
# interpreter (Task 12 Step 1) -- run_grid_config shells out to
# run_shopping.py/run_search.py, which need MemoryArena's own heavy
# dependency stack (torch, spacy, pyserini, ...), not this project's
# lightweight uv env. See src/runner.py's MEMORYARENA_PYTHON.
export MEMORYARENA_PYTHON="${MEMORYARENA_PYTHON:-third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe}"

# NOTE: register_grid_systems() is deliberately NOT called here. It must run
# inside the memory server's own long-lived OS process (started separately
# via scripts/run_memory_server.sh, Terminal 2) since MEMORY_FACTORIES is a
# module-level dict in that process's memory -- calling it in this runner's
# own short-lived process would be a no-op for the server, and would also
# crash here anyway, since importing memory.server requires MemoryArena's
# heavy deps that this project's own uv env doesn't have.

uv run python scripts/generate_memoryarena_configs.py

# Override which memory systems / task types run via env vars, e.g. to scope
# a comparative pass to a subset of the grid without touching this script:
#   MEMORYARENA_GRID_SYSTEMS="raw_bm25 extracted_cosine" MEMORYARENA_GRID_TASKS="shopping" bash scripts/run_all.sh
# Defaults now cover the full Phase B 15-system (5 write x 3 retrieval) x 2-task grid.
GRID_SYSTEMS="${MEMORYARENA_GRID_SYSTEMS:-raw_cosine raw_bm25 raw_hybrid extracted_cosine extracted_bm25 extracted_hybrid summarized_cosine summarized_bm25 summarized_hybrid hierarchical_cosine hierarchical_bm25 hierarchical_hybrid structured_cosine structured_bm25 structured_hybrid}"
# `search` is deliberately NOT in this default. configs/base.yaml emits
# `query_ids: all` as an unresolved placeholder, and run_search.py:264
# iterates that string into ['a','l','l'], matches nothing in the ground
# truth, and calls sys.exit(1) -- which, with check=True in src/runner.py
# plus `set -e` above, kills the ENTIRE grid after the first cell. Re-add
# only once query_ids is resolved to a concrete id list.
GRID_TASKS="${MEMORYARENA_GRID_TASKS:-shopping}"

for memory_system_name in $GRID_SYSTEMS; do
  for task in $GRID_TASKS; do
    uv run python -c "
from src.runner import run_grid_config
run_grid_config('$task', '$memory_system_name', seed=$SEED)
"
  done
done

uv run python scripts/aggregate_results.py results
