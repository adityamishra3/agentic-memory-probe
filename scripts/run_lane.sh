#!/usr/bin/env bash
# Runs ONE parallel "lane" end-to-end: its own memory server + env server on
# dedicated ports, config generation scoped to just this lane's systems (so
# it doesn't clobber another lane's ports for the same grid cell), then each
# system in the lane sequentially via src.runner.run_grid_config.
#
# Not meant to be run standalone for the full grid -- see
# scripts/run_all_parallel.sh, which launches one run_lane.sh per lane in
# the background and waits for all of them.
#
# Usage: MEMORYARENA_LANE_SYSTEMS="raw_cosine extracted_cosine summarized_cosine" \
#        MEMORYARENA_LANE_MEMORY_PORT=8000 MEMORYARENA_LANE_ENV_PORT=8001 \
#        MEMORYARENA_LANE_UPSTREAM_PORT=36004 MEMORYARENA_LANE_TASKS="shopping" \
#        bash scripts/run_lane.sh
set -euo pipefail

SEED="${SEED:-42}"
LANE_SYSTEMS="${MEMORYARENA_LANE_SYSTEMS:?must set MEMORYARENA_LANE_SYSTEMS}"
MEMORY_PORT="${MEMORYARENA_LANE_MEMORY_PORT:?must set MEMORYARENA_LANE_MEMORY_PORT}"
ENV_PORT="${MEMORYARENA_LANE_ENV_PORT:?must set MEMORYARENA_LANE_ENV_PORT}"
UPSTREAM_PORT="${MEMORYARENA_LANE_UPSTREAM_PORT:?must set MEMORYARENA_LANE_UPSTREAM_PORT}"
LANE_TASKS="${MEMORYARENA_LANE_TASKS:-shopping}"

export MEMORYARENA_PYTHON="${MEMORYARENA_PYTHON:-third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe}"

echo "[lane $MEMORY_PORT] generating configs for: $LANE_SYSTEMS"
uv run python scripts/generate_memoryarena_configs.py \
  --systems "$(echo "$LANE_SYSTEMS" | tr ' ' ',')" \
  --memory-port "$MEMORY_PORT" --env-port "$ENV_PORT" --upstream-port "$UPSTREAM_PORT"

echo "[lane $MEMORY_PORT] starting memory server on :$MEMORY_PORT and env server on :$ENV_PORT"
# LLM_USAGE_TAG stamps every usage record this server writes, so cost can be
# attributed per config rather than pooled into one undifferentiated blob.
# The memory-side LLM calls (write strategies, hybrid rerank) happen in THIS
# server process, not in the run_grid_config subprocess below, so the tag has
# to be set here. With one config per lane it is an exact per-config tag;
# with several configs per lane it identifies the lane, and the `ts` field on
# each record separates the configs by time.
MEMORYARENA_MEMORY_PORT="$MEMORY_PORT" \
LLM_USAGE_TAG="lane${MEMORY_PORT}:$(echo "$LANE_SYSTEMS" | tr ' ' ',')" \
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

echo "[lane $MEMORY_PORT] waiting for servers to come up..."
for _ in $(seq 1 30); do
  if curl -s -o /dev/null "http://127.0.0.1:${MEMORY_PORT}/docs" && \
     curl -s -o /dev/null "http://127.0.0.1:${ENV_PORT}/docs"; then
    break
  fi
  sleep 1
done

for memory_system_name in $LANE_SYSTEMS; do
  for task in $LANE_TASKS; do
    echo "[lane $MEMORY_PORT] running $memory_system_name / $task"
    uv run python -c "
from src.runner import run_grid_config
run_grid_config('$task', '$memory_system_name', seed=$SEED)
"
  done
done

echo "[lane $MEMORY_PORT] done"
