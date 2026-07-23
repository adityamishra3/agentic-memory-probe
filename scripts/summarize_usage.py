"""Summarize src/llm_client.py's append-only usage log
(results/usage_log.jsonl by default) into running token/cost totals.

Reads rather than tracks a running total in memory, since llm_client.py's
_log_usage() is deliberately append-only (safe across the parallel-lane
runner's separate OS processes, which a shared in-memory counter wouldn't
be) -- this script is the one place that aggregates across all of them,
mirroring scripts/aggregate_results.py's own run-directory aggregation
pattern.

Usage: uv run python scripts/summarize_usage.py [path/to/usage_log.jsonl]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_LOG_PATH = Path("results/usage_log.jsonl")


def summarize(log_path: Path) -> dict:
    totals = defaultdict(lambda: {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "calls": 0})
    if not log_path.exists():
        return dict(totals)

    corrupted = 0
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Concurrent parallel-lane processes appending to the same
                # file can interleave mid-write on rare occasions (the
                # append-only design trades this for cross-process safety --
                # see src/llm_client.py's _log_usage docstring). Skip rather
                # than crash the whole summary over a handful of corrupted
                # lines.
                corrupted += 1
                continue
            key = (record["kind"], record["model"])
            bucket = totals[key]
            bucket["prompt_tokens"] += record.get("prompt_tokens", 0)
            bucket["completion_tokens"] += record.get("completion_tokens", 0)
            bucket["cost_usd"] += record.get("estimated_cost_usd", 0.0)
            bucket["calls"] += 1

    if corrupted:
        print(f"[summarize_usage: skipped {corrupted} corrupted line(s) -- see summarize()'s comment]")

    return dict(totals)


def main() -> None:
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_PATH
    totals = summarize(log_path)

    if not totals:
        print(f"No usage recorded yet at {log_path}")
        return

    grand_total_cost = 0.0
    for (kind, model), bucket in sorted(totals.items()):
        grand_total_cost += bucket["cost_usd"]
        print(
            f"{kind:10s} {model:30s} calls={bucket['calls']:6d} "
            f"prompt_tokens={bucket['prompt_tokens']:10d} "
            f"completion_tokens={bucket['completion_tokens']:10d} "
            f"est_cost_usd=${bucket['cost_usd']:.4f}"
        )
    print(f"\nEstimated total cost so far: ${grand_total_cost:.4f}")
    print(
        "(Estimate only -- based on LLM_INPUT_PRICE_PER_1M/LLM_OUTPUT_PRICE_PER_1M/"
        "LLM_EMBEDDING_PRICE_PER_1M env vars, defaulting to gpt-5-mini's direct-OpenAI "
        "list price. Set these to your actual Azure deployment's billed rate for an "
        "accurate number -- Azure pricing can differ from direct OpenAI.)"
    )


if __name__ == "__main__":
    main()
