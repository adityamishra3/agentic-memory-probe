import json
from pathlib import Path

from scripts.aggregate_results import aggregate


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
