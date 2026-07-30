#!/usr/bin/env bash
# Runs ONE category-scoped lane for a grid cell that is being split across
# several concurrent lanes.
#
# Why this exists separately from scripts/run_lane.sh: a cell's 150 tasks are
# strictly sequential inside one run_shopping.py process, so the only way to
# parallelise a single slow cell (extracted_*/hierarchical_* run ~40-80
# min/task) is to give disjoint task_category subsets to separate processes.
# Two run_lane.sh instances for the same cell cannot do that -- they would
# both regenerate the same <system>.json, so whichever generates second
# silently overwrites the other's ports and points a live lane at another
# lane's memory server. Here each lane owns <system>__<suffix>.json.
#
# Categories are disjoint by construction (the caller assigns them), and
# each task gets a fresh isolated memory store, so splitting a cell this way
# does not change what any individual task sees -- only which process runs
# it. Results still land in results/shopping/<system>/<category>/..., so the
# cell reassembles itself on disk with no merge step.
#
# Usage:
#   MEMORYARENA_LANE_SYSTEM=hierarchical_bm25 \
#   MEMORYARENA_LANE_CATEGORIES="electronics,grocery" \
#   MEMORYARENA_LANE_SUFFIX=a \
#   MEMORYARENA_LANE_MEMORY_PORT=8060 MEMORYARENA_LANE_ENV_PORT=8061 \
#   MEMORYARENA_LANE_UPSTREAM_PORT=36064 \
#   bash scripts/run_split_lane.sh
set -euo pipefail

SEED="${SEED:-42}"
SYSTEM="${MEMORYARENA_LANE_SYSTEM:?must set MEMORYARENA_LANE_SYSTEM}"
CATEGORIES="${MEMORYARENA_LANE_CATEGORIES:?must set MEMORYARENA_LANE_CATEGORIES}"
SUFFIX="${MEMORYARENA_LANE_SUFFIX:?must set MEMORYARENA_LANE_SUFFIX}"
MEMORY_PORT="${MEMORYARENA_LANE_MEMORY_PORT:?must set MEMORYARENA_LANE_MEMORY_PORT}"
ENV_PORT="${MEMORYARENA_LANE_ENV_PORT:?must set MEMORYARENA_LANE_ENV_PORT}"
UPSTREAM_PORT="${MEMORYARENA_LANE_UPSTREAM_PORT:?must set MEMORYARENA_LANE_UPSTREAM_PORT}"

export MEMORYARENA_PYTHON="${MEMORYARENA_PYTHON:-third_party/MemoryArena/.memoryarena-venv/bin/python}"

CONFIG_STEM="${SYSTEM}__${SUFFIX}"

echo "[split-lane $MEMORY_PORT] $SYSTEM categories=[$CATEGORIES] -> ${CONFIG_STEM}.json"
uv run python scripts/generate_memoryarena_configs.py \
  --systems "$SYSTEM" \
  --split-suffix "$SUFFIX" \
  --task-category "$CATEGORIES" \
  --memory-port "$MEMORY_PORT" --env-port "$ENV_PORT" --upstream-port "$UPSTREAM_PORT"

echo "[split-lane $MEMORY_PORT] starting memory server on :$MEMORY_PORT and env server on :$ENV_PORT"
# Tag carries the category subset too -- with a cell split across lanes, the
# lane port alone no longer identifies which slice of work the cost belongs to.
# Telemetry lands per-lane and APPENDS, so a relaunched lane never truncates
# what an earlier attempt recorded -- the failure mode that made docs/010
# 13.1's counters recoverable only by log-scraping (docs/014 4).
MEMORYARENA_MEMORY_PORT="$MEMORY_PORT" \
MEMORYARENA_TELEMETRY_PATH="${MEMORYARENA_TELEMETRY_DIR:-$HOME/telemetry}/lane_${MEMORY_PORT}_${SYSTEM}.jsonl" \
LLM_USAGE_TAG="lane${MEMORY_PORT}:${SYSTEM}:${CATEGORIES}" \
  "$MEMORYARENA_PYTHON" scripts/serve_memory.py \
  > "/tmp/lane_${MEMORY_PORT}_memory_server.log" 2>&1 &
MEMORY_PID=$!
MEMORYARENA_ENV_PORT="$ENV_PORT" "$MEMORYARENA_PYTHON" scripts/serve_env.py \
  > "/tmp/lane_${MEMORY_PORT}_env_server.log" 2>&1 &
ENV_PID=$!

cleanup() {
  kill "$MEMORY_PID" "$ENV_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[split-lane $MEMORY_PORT] waiting for servers to come up..."
for _ in $(seq 1 30); do
  if curl -s -o /dev/null "http://127.0.0.1:${MEMORY_PORT}/docs" && \
     curl -s -o /dev/null "http://127.0.0.1:${ENV_PORT}/docs"; then
    break
  fi
  sleep 1
done

echo "[split-lane $MEMORY_PORT] running $SYSTEM / shopping"
uv run python -c "
from src.runner import run_grid_config
run_grid_config('shopping', '$SYSTEM', seed=$SEED, config_name='$CONFIG_STEM')
"

echo "[split-lane $MEMORY_PORT] done"
