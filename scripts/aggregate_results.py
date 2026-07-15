"""Aggregate grid-run results into a single summary list.

Reads every results/<run_id>_<timestamp>/ directory produced by
src.runner.run_grid_config (Task 10) and combines each run's
config_used.yaml (write_strategy/retrieval_method/memory_system_name) with
its raw_output.json into one flat row.

raw_output.json has two different shapes depending on which task produced
it (see src/runner.py's run_grid_config, which copies the task's own
summary file verbatim into raw_output.json):

- shopping (summary.json/summary_all.json): a flat dict with top-level
  ``num_tasks``/``num_task_success`` fields.
- search (results_summary.json, from third_party/MemoryArena/run_search.py):
  ``{"query_ids": [...], "summary": {...}, "per_query": {...}}`` where
  ``summary`` holds ``processed_evaluations``/``evaluated_responses``/
  ``accuracy``/``recall``/etc. -- there is no ``num_tasks``/
  ``num_task_success`` at any level for this shape.
"""

import json
from pathlib import Path

import yaml


def _extract_task_metrics(raw_output: dict, task: str | None) -> tuple:
    """Return (num_tasks, num_task_success) for either raw_output shape."""
    if task == "search" or ("summary" in raw_output and "num_tasks" not in raw_output):
        summary = raw_output.get("summary", {})
        num_tasks = summary.get("evaluated_responses")
        accuracy = summary.get("accuracy")
        num_task_success = None
        if num_tasks is not None and accuracy is not None:
            num_task_success = round(accuracy * num_tasks)
        return num_tasks, num_task_success
    return raw_output.get("num_tasks"), raw_output.get("num_task_success")


def aggregate(results_root: str) -> list[dict]:
    rows = []
    for run_dir in sorted(Path(results_root).iterdir()):
        if not run_dir.is_dir():
            continue
        raw_output_path = run_dir / "raw_output.json"
        config_path = run_dir / "config_used.yaml"
        if not raw_output_path.exists() or not config_path.exists():
            continue
        raw_output = json.load(open(raw_output_path))
        config = yaml.safe_load(open(config_path))
        run_id = run_dir.name
        # run_id is "<memory_system_name>_<task>_<timestamp>"; memory_system_name
        # itself may contain underscores (e.g. "raw_cosine"), so pull task/timestamp
        # from config/mtime-independent fields where possible and fall back to the
        # config's own memory_system_name field.
        memory_system_name = config.get("memory_system_name")
        parts = run_id.rsplit("_", 2)
        task = config.get("task") or (parts[1] if len(parts) == 3 else None)
        timestamp = parts[2] if len(parts) == 3 else None
        num_tasks, num_task_success = _extract_task_metrics(raw_output, task)
        rows.append({
            "run_id": run_id,
            "memory_system_name": memory_system_name,
            "write_strategy": config.get("write_strategy"),
            "retrieval_method": config.get("retrieval_method"),
            "task": task,
            "num_tasks": num_tasks,
            "num_task_success": num_task_success,
            "timestamp": timestamp,
        })
    return rows


if __name__ == "__main__":
    import sys

    rows = aggregate(sys.argv[1] if len(sys.argv) > 1 else "results")
    Path("results").mkdir(parents=True, exist_ok=True)
    json.dump(rows, open("results/aggregated.json", "w"), indent=2)
    print(f"Aggregated {len(rows)} runs into results/aggregated.json")
