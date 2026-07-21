#!/usr/bin/env bash
# Runs the 6-config grid across N parallel lanes (each with its own memory
# server + env server + bootstrapped upstream WebShop instance on distinct
# ports), instead of scripts/run_all.sh's fully sequential loop. Wall-clock
# for the whole grid is roughly the slowest single lane, not the sum of all
# 6 configs -- e.g. the default 2-lane split (cosine systems vs bm25
# systems) roughly halves total wall-clock for a like-for-like comparative
# pass, since each config's real bottleneck is per-turn LLM round-trip time,
# not CPU/GPU contention.
#
# Default: 2 lanes, split by retrieval method (arbitrary but even: 3
# configs/lane). Override via MEMORYARENA_LANES, a ';'-separated list of
# space-separated system names, one entry per lane, e.g.:
#   MEMORYARENA_LANES="raw_cosine raw_bm25;extracted_cosine extracted_bm25;summarized_cosine summarized_bm25" \
#   bash scripts/run_all_parallel.sh
# (3 lanes there, 2 configs each.) Each lane gets memory port 8000+10*i,
# env port 8001+10*i, upstream port 36004+10*i -- generous spacing so a
# lane's own env_id_cache/log files (templated by {port}) can't collide.
#
# NOTE: RAM is the real ceiling here, not CPU -- each lane bootstraps its
# own filtered WebShop catalog load (scripts/filter_shopping_catalog.py's
# ~33s load, not the original 2+hr/5.4GB one) and holds its own retrieval
# store in memory. On a 15GB-RAM machine, more than ~2-3 concurrent lanes
# risks the same swap-thrashing bug documented in docs/002-phase-a-progress.md
# item 5 -- start with 2 lanes and only go higher if headroom is confirmed.
set -euo pipefail

SEED="${SEED:-42}"
DEFAULT_LANES="raw_cosine extracted_cosine summarized_cosine hierarchical_cosine structured_cosine;raw_bm25 extracted_bm25 summarized_bm25 hierarchical_bm25 structured_bm25;raw_hybrid extracted_hybrid summarized_hybrid hierarchical_hybrid structured_hybrid"
LANES="${MEMORYARENA_LANES:-$DEFAULT_LANES}"

pids=()
i=0
IFS=';' read -ra LANE_ARR <<< "$LANES"
for lane_systems in "${LANE_ARR[@]}"; do
  memory_port=$((8000 + 10 * i))
  env_port=$((8001 + 10 * i))
  upstream_port=$((36004 + 10 * i))

  echo "Launching lane $i (systems: $lane_systems) on memory:$memory_port env:$env_port upstream:$upstream_port"
  MEMORYARENA_LANE_SYSTEMS="$lane_systems" \
  MEMORYARENA_LANE_MEMORY_PORT="$memory_port" \
  MEMORYARENA_LANE_ENV_PORT="$env_port" \
  MEMORYARENA_LANE_UPSTREAM_PORT="$upstream_port" \
  MEMORYARENA_LANE_TASKS="${MEMORYARENA_GRID_TASKS:-shopping}" \
  SEED="$SEED" \
    bash scripts/run_lane.sh > "/tmp/lane_${i}_run.log" 2>&1 &
  pids+=("$!")
  i=$((i + 1))
done

echo "Waiting for ${#pids[@]} lane(s): ${pids[*]}"
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if [ "$failed" -ne 0 ]; then
  echo "One or more lanes failed -- check /tmp/lane_*_run.log before trusting aggregated results." >&2
  exit 1
fi

uv run python scripts/aggregate_results.py results
