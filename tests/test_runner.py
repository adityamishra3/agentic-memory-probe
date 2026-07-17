import importlib
from pathlib import Path

from src.runner import make_run_dir, snapshot_run_metadata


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


def test_memoryarena_python_defaults_to_bare_python(monkeypatch):
    monkeypatch.delenv("MEMORYARENA_PYTHON", raising=False)
    import src.runner as runner_module
    importlib.reload(runner_module)
    assert runner_module.MEMORYARENA_PYTHON == "python"


def test_memoryarena_python_honors_env_override(monkeypatch):
    monkeypatch.setenv("MEMORYARENA_PYTHON", "/path/to/.memoryarena-venv/Scripts/python.exe")
    import src.runner as runner_module
    importlib.reload(runner_module)
    assert runner_module.MEMORYARENA_PYTHON == "/path/to/.memoryarena-venv/Scripts/python.exe"
    monkeypatch.delenv("MEMORYARENA_PYTHON", raising=False)
    importlib.reload(runner_module)
