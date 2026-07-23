import importlib
import os
import time
from pathlib import Path

from src.runner import find_latest_shopping_summary, make_run_dir, snapshot_run_metadata


def test_make_run_dir_is_unique_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dir1 = make_run_dir("raw_cosine_shopping")
    dir2 = make_run_dir("raw_cosine_shopping")
    assert dir1 != dir2
    assert dir1.exists() and dir2.exists()


def test_snapshot_run_metadata_writes_seed_and_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("configs/grid").mkdir(parents=True)
    Path("configs/grid/raw_cosine.yaml").write_text("write_strategy: raw\nretrieval_method: cosine\n")
    run_dir = make_run_dir("raw_cosine_shopping")
    snapshot_run_metadata(run_dir, "configs/grid/raw_cosine.yaml", seed=42)
    assert (run_dir / "seed.txt").read_text().strip() == "42"
    assert "write_strategy: raw" in (run_dir / "config_used.yaml").read_text()
    assert (run_dir / "git_commit.txt").exists()


def test_find_latest_shopping_summary_prefers_summary_all_when_present(tmp_path):
    root = tmp_path / "structured_cosine"
    (root / "beauty" / "run_tag").mkdir(parents=True)
    (root / "beauty" / "run_tag" / "summary.json").write_text("{}")
    (root / "run_tag").mkdir(parents=True)
    (root / "run_tag" / "summary_all.json").write_text("{}")

    result = find_latest_shopping_summary(root)

    assert result == root / "run_tag" / "summary_all.json"


def test_find_latest_shopping_summary_picks_most_recent_mtime_not_alphabetical(tmp_path):
    """Regression test: a real bug where sorted(...)[0] (alphabetical)
    silently picked a STALE "baking" summary.json over a just-generated
    "beauty" one, because 'baking' < 'beauty' alphabetically -- even though
    "beauty" was the run that had actually just completed. No
    summary_all.json exists in this scenario (that's only written when a
    single run_shopping.py invocation spans multiple categories)."""
    root = tmp_path / "structured_cosine"
    baking_summary = root / "baking" / "run_tag" / "summary.json"
    beauty_summary = root / "beauty" / "run_tag" / "summary.json"
    baking_summary.parent.mkdir(parents=True)
    beauty_summary.parent.mkdir(parents=True)

    baking_summary.write_text('{"task_id": "baking_item_0"}')
    beauty_summary.write_text('{"task_id": "beauty_item_0"}')

    old_time = time.time() - 3600
    os.utime(baking_summary, (old_time, old_time))  # baking is the OLDER, stale run

    result = find_latest_shopping_summary(root)

    assert result == beauty_summary


def test_find_latest_shopping_summary_raises_when_nothing_found(tmp_path):
    root = tmp_path / "empty_system"
    root.mkdir()
    try:
        find_latest_shopping_summary(root)
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_memoryarena_python_defaults_to_bare_python(monkeypatch):
    monkeypatch.delenv("MEMORYARENA_PYTHON", raising=False)
    import src.runner as runner_module
    importlib.reload(runner_module)
    assert runner_module.MEMORYARENA_PYTHON == "python"


def test_memoryarena_python_honors_env_override(monkeypatch):
    # A relative override must resolve to an ABSOLUTE path: run_grid_config's
    # subprocess.run() passes cwd=MEMORYARENA_ROOT, and on Windows a relative
    # executable path is looked up relative to the CHILD's cwd, not the
    # caller's -- a relative MEMORYARENA_PYTHON would silently resolve to the
    # wrong (nonexistent) location once cwd changes.
    monkeypatch.setenv("MEMORYARENA_PYTHON", "some/relative/.memoryarena-venv/Scripts/python.exe")
    import src.runner as runner_module
    importlib.reload(runner_module)
    assert Path(runner_module.MEMORYARENA_PYTHON).is_absolute()
    assert runner_module.MEMORYARENA_PYTHON.endswith(
        str(Path("some/relative/.memoryarena-venv/Scripts/python.exe"))
    )
    monkeypatch.delenv("MEMORYARENA_PYTHON", raising=False)
    importlib.reload(runner_module)
