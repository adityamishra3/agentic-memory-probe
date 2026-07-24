"""Aggregate grid-run results into a single summary list.

Reads every results/<run_id>_<timestamp>/ directory produced by
src.runner.run_grid_config (Task 10) and combines each run's
config_used.yaml (write_strategy/retrieval_method/memory_system_name) with
its raw_output.json into one flat row.

raw_output.json has two different shapes depending on which task produced
it (see src/runner.py's run_grid_config, which copies the task's own
summary file verbatim into raw_output.json):

- shopping (summary.json/summary_all.json): a flat dict with top-level
  ``num_tasks``/``num_task_success`` fields, PLUS a ``"results"`` list with
  one entry per individual task (task_id, matched_steps, overall_success,
  etc. -- see third_party/MemoryArena/run_shopping.py's
  build_global_summary()).
- search (results_summary.json, from third_party/MemoryArena/run_search.py):
  ``{"query_ids": [...], "summary": {...}, "per_query": {...}}`` where
  ``summary`` holds ``processed_evaluations``/``evaluated_responses``/
  ``accuracy``/``recall``/etc. -- there is no ``num_tasks``/
  ``num_task_success``/per-task breakdown at any level for this shape.

``aggregate()`` produces one row PER RUN (a single config, e.g. 15
tasks/category collapsed to one num_tasks/num_task_success count) --
useful for a quick per-config comparison table, but NOT enough on its own
for real statistical analysis (confidence intervals, variance across
tasks) once task_file_limit > 1, since it throws away every individual
task's outcome. ``aggregate_per_task()`` produces the complementary
one-row-per-individual-task table (task_id, overall_success,
matched_steps, etc., each tagged with its run's write_strategy/
retrieval_method) by reading the same raw_output.json's "results" list
that aggregate() discards -- this is the table a real per-task variance/CI
analysis should read, not aggregated.json.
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


def _iter_run_dirs(results_root: str, latest_only: bool = True):
    """Yield (run_id, raw_output, config, memory_system_name, task, timestamp)
    for complete run dirs under results_root. Shared by aggregate() and
    aggregate_per_task() so run_id/task/timestamp parsing isn't duplicated.

    With `latest_only` (the default), yields only the most recent run dir per
    (memory_system_name, task). A config that was re-run -- after a crash, a
    parameter change, or a bug fix -- leaves MULTIPLE timestamped dirs behind,
    and yielding all of them made aggregate_per_task() emit the same
    (memory_system_name, task_id) once PER RUN, with different
    `overall_success` values from different code revisions. Any mean or CI
    computed over that output silently averaged incompatible runs together,
    weighted by however many times each config happened to be re-run. Pass
    latest_only=False only to deliberately inspect run history.

    Selection is by the run_id's trailing timestamp (time_ns from
    src/runner.py's make_run_dir), which sorts correctly as a string since
    it is fixed-width and zero-padded; dirs with an unparseable run_id fall
    back to mtime so they are never silently dropped."""
    candidates = {}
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
        record = (run_id, raw_output, config, memory_system_name, task, timestamp)

        if not latest_only:
            yield record
            continue

        # Sort key: parsed timestamp when available, else mtime as a string of
        # comparable magnitude. Never compare None against a real timestamp.
        sort_key = timestamp if timestamp is not None else str(int(run_dir.stat().st_mtime * 1e9))
        key = (memory_system_name, task)
        existing = candidates.get(key)
        if existing is None or sort_key > existing[0]:
            candidates[key] = (sort_key, record)

    if latest_only:
        skipped = 0
        for run_dir in Path(results_root).iterdir():
            if run_dir.is_dir() and (run_dir / "raw_output.json").exists():
                skipped += 1
        skipped -= len(candidates)
        if skipped > 0:
            print(
                f"[aggregate: using latest run per config; ignored {skipped} "
                f"superseded run dir(s). Pass latest_only=False to include them.]"
            )
        for _key, (_sort_key, record) in sorted(candidates.items(), key=lambda kv: str(kv[0])):
            yield record


def aggregate(results_root: str) -> list[dict]:
    rows = []
    for run_id, raw_output, config, memory_system_name, task, timestamp in _iter_run_dirs(results_root):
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


def aggregate_per_task(results_root: str) -> list[dict]:
    """One row per INDIVIDUAL task (not collapsed to a per-run count) --
    needed for any real variance/confidence-interval analysis once
    task_file_limit > 1, since aggregate()'s num_tasks/num_task_success
    alone can't distinguish "12 of 15 succeeded" from which 12. Only
    populated for shopping-shaped output (search has no per-query
    breakdown at this level -- see module docstring)."""
    rows = []
    for run_id, raw_output, config, memory_system_name, task, timestamp in _iter_run_dirs(results_root):
        if task == "search" or ("summary" in raw_output and "num_tasks" not in raw_output):
            continue
        for item in raw_output.get("results", []):
            rows.append({
                "run_id": run_id,
                "memory_system_name": memory_system_name,
                "write_strategy": config.get("write_strategy"),
                "retrieval_method": config.get("retrieval_method"),
                "timestamp": timestamp,
                "task_id": item.get("task_id"),
                "task_done": item.get("task_done"),
                "overall_success": item.get("overall_success"),
                "completed_steps": item.get("completed_steps"),
                "matched_steps": item.get("matched_steps"),
                "total_steps": item.get("total_steps"),
            })
    return rows


if __name__ == "__main__":
    import sys

    results_root = sys.argv[1] if len(sys.argv) > 1 else "results"
    rows = aggregate(results_root)
    task_rows = aggregate_per_task(results_root)

    Path("results").mkdir(parents=True, exist_ok=True)
    json.dump(rows, open("results/aggregated.json", "w"), indent=2)
    json.dump(task_rows, open("results/aggregated_per_task.json", "w"), indent=2)

    print(f"Aggregated {len(rows)} runs into results/aggregated.json")
    print(f"Aggregated {len(task_rows)} individual tasks into results/aggregated_per_task.json")
