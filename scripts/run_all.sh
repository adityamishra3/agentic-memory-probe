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

uv run python scripts/generate_memoryarena_configs.py

for memory_system_name in raw_cosine raw_bm25 extracted_cosine extracted_bm25 summarized_cosine summarized_bm25; do
  for task in shopping search; do
    uv run python -c "
import sys
sys.path.insert(0, 'third_party/MemoryArena')
from src.adapters.register import register_grid_systems
from src.runner import run_grid_config
register_grid_systems()
run_grid_config('$task', '$memory_system_name', seed=$SEED)
"
  done
done

uv run python scripts/aggregate_results.py results
