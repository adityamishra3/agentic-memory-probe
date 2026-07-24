import json
from pathlib import Path

from scripts import aggregate_results
from scripts.aggregate_results import aggregate, aggregate_per_task


def test_aggregate_reads_all_run_dirs(tmp_path):
    run_dir = tmp_path / "raw_cosine_shopping_1000"
    run_dir.mkdir()
    (run_dir / "raw_output.json").write_text(json.dumps({"num_tasks": 10, "num_task_success": 6}))
    (run_dir / "config_used.yaml").write_text("write_strategy: raw\nretrieval_method: cosine\n")
    rows = aggregate(str(tmp_path))
    assert len(rows) == 1
    assert rows[0]["num_task_success"] == 6
    assert rows[0]["write_strategy"] == "raw"
    assert rows[0]["retrieval_method"] == "cosine"


def test_aggregate_skips_incomplete_dirs(tmp_path):
    incomplete_dir = tmp_path / "raw_bm25_search_2000"
    incomplete_dir.mkdir()
    (incomplete_dir / "config_used.yaml").write_text("write_strategy: raw\nretrieval_method: bm25\n")

    complete_dir = tmp_path / "raw_cosine_shopping_1000"
    complete_dir.mkdir()
    (complete_dir / "raw_output.json").write_text(json.dumps({"num_tasks": 5, "num_task_success": 3}))
    (complete_dir / "config_used.yaml").write_text(
        "write_strategy: raw\nretrieval_method: cosine\n"
    )

    rows = aggregate(str(tmp_path))
    assert len(rows) == 1
    assert rows[0]["run_id"] == "raw_cosine_shopping_1000"


def test_aggregate_per_task_preserves_every_individual_task(tmp_path):
    """Regression test: aggregate()'s num_tasks/num_task_success alone can't
    tell you WHICH tasks succeeded once task_file_limit > 1 -- confirms
    aggregate_per_task() reads the same raw_output.json's per-task
    "results" list that aggregate() discards."""
    run_dir = tmp_path / "raw_cosine_shopping_1000"
    run_dir.mkdir()
    (run_dir / "raw_output.json").write_text(json.dumps({
        "num_tasks": 3,
        "num_task_success": 1,
        "results": [
            {"task_id": "baking_item_0", "task_done": True, "overall_success": True,
             "completed_steps": 6, "matched_steps": 6, "total_steps": 6},
            {"task_id": "baking_item_1", "task_done": True, "overall_success": False,
             "completed_steps": 6, "matched_steps": 2, "total_steps": 6},
            {"task_id": "baking_item_2", "task_done": True, "overall_success": False,
             "completed_steps": 5, "matched_steps": 0, "total_steps": 6},
        ],
    }))
    (run_dir / "config_used.yaml").write_text("write_strategy: raw\nretrieval_method: cosine\n")

    task_rows = aggregate_per_task(str(tmp_path))

    assert len(task_rows) == 3
    assert [r["task_id"] for r in task_rows] == ["baking_item_0", "baking_item_1", "baking_item_2"]
    assert [r["overall_success"] for r in task_rows] == [True, False, False]
    assert all(r["write_strategy"] == "raw" and r["retrieval_method"] == "cosine" for r in task_rows)


def test_aggregate_per_task_skips_search_shaped_output(tmp_path):
    run_dir = tmp_path / "raw_bm25_search_3000"
    run_dir.mkdir()
    (run_dir / "raw_output.json").write_text(json.dumps({
        "query_ids": [1, 2],
        "summary": {"evaluated_responses": 2, "accuracy": 0.5},
        "per_query": {},
    }))
    (run_dir / "config_used.yaml").write_text(
        "write_strategy: raw\nretrieval_method: bm25\ntask: search\n"
    )

    assert aggregate_per_task(str(tmp_path)) == []


def test_aggregate_handles_search_shaped_output(tmp_path):
    run_dir = tmp_path / "raw_bm25_search_3000"
    run_dir.mkdir()
    (run_dir / "raw_output.json").write_text(json.dumps({
        "query_ids": [1, 2, 3, 4],
        "summary": {
            "processed_evaluations": 4,
            "skipped_evaluations": 0,
            "evaluated_responses": 4,
            "accuracy": 0.75,
            "recall": 0.8,
            "average_tool_calls": {"search": 2.0},
            "calibration_error": None,
        },
        "per_query": {},
    }))
    (run_dir / "config_used.yaml").write_text(
        "write_strategy: raw\nretrieval_method: bm25\ntask: search\n"
    )
    rows = aggregate(str(tmp_path))
    assert len(rows) == 1
    row = rows[0]
    assert row["task"] == "search"
    assert row["num_tasks"] == 4
    assert row["num_task_success"] == 3
    assert row["num_tasks"] is not None
    assert row["num_task_success"] is not None


def _make_run_dir(root, memory_system_name, task, timestamp, results):
    """Build one complete run dir the way src/runner.py does."""
    import json as _json
    import yaml as _yaml
    d = root / f"{memory_system_name}_{task}_{timestamp}"
    d.mkdir(parents=True)
    write_strategy, retrieval_method = memory_system_name.rsplit("_", 1)
    (d / "raw_output.json").write_text(_json.dumps({
        "num_tasks": len(results),
        "num_task_success": sum(1 for r in results if r["overall_success"]),
        "results": results,
    }))
    (d / "config_used.yaml").write_text(_yaml.safe_dump({
        "memory_system_name": memory_system_name,
        "task": task,
        "write_strategy": write_strategy,
        "retrieval_method": retrieval_method,
    }))
    return d


def test_superseded_run_dirs_are_ignored(tmp_path):
    """A re-run config leaves multiple timestamped dirs; only the latest counts.

    Regression test for the double-counting bug: without latest-run selection,
    aggregate_per_task emitted the same (memory_system_name, task_id) once per
    run dir with conflicting overall_success values from different revisions.
    """
    old = [{"task_id": "t1", "overall_success": False, "task_done": True,
            "completed_steps": 6, "matched_steps": 2, "total_steps": 6}]
    new = [{"task_id": "t1", "overall_success": True, "task_done": True,
            "completed_steps": 6, "matched_steps": 6, "total_steps": 6}]
    _make_run_dir(tmp_path, "raw_cosine", "shopping", "1000000000000000000", old)
    _make_run_dir(tmp_path, "raw_cosine", "shopping", "2000000000000000000", new)

    per_task = aggregate_per_task(str(tmp_path))
    assert len(per_task) == 1, "task counted once per run dir instead of once"
    assert per_task[0]["overall_success"] is True, "kept the stale run, not the latest"

    summary = aggregate(str(tmp_path))
    assert len(summary) == 1
    assert summary[0]["timestamp"] == "2000000000000000000"


def test_distinct_configs_are_all_kept(tmp_path):
    """Latest-run selection must be per (config, task), not global."""
    rows = [{"task_id": "t1", "overall_success": True, "task_done": True,
             "completed_steps": 6, "matched_steps": 6, "total_steps": 6}]
    _make_run_dir(tmp_path, "raw_cosine", "shopping", "1000000000000000000", rows)
    _make_run_dir(tmp_path, "raw_bm25", "shopping", "1000000000000000001", rows)
    _make_run_dir(tmp_path, "raw_hybrid", "shopping", "1000000000000000002", rows)

    assert len({r["memory_system_name"] for r in aggregate(str(tmp_path))}) == 3
    assert len(aggregate_per_task(str(tmp_path))) == 3


def test_latest_only_false_returns_full_history(tmp_path):
    rows = [{"task_id": "t1", "overall_success": True, "task_done": True,
             "completed_steps": 6, "matched_steps": 6, "total_steps": 6}]
    _make_run_dir(tmp_path, "raw_cosine", "shopping", "1000000000000000000", rows)
    _make_run_dir(tmp_path, "raw_cosine", "shopping", "2000000000000000000", rows)
    assert len(list(aggregate_results._iter_run_dirs(str(tmp_path), latest_only=False))) == 2
