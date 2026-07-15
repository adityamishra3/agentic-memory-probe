"""End-to-end run orchestration with reproducibility metadata.

Creates a timestamped results/ directory per run, snapshots the exact grid
config used, the seed, and the current git commit, then shells out to
MemoryArena's real ``run_shopping.py`` / ``run_search.py`` entrypoints
(vendored under third_party/MemoryArena/) against the JSON configs generated
by scripts/generate_memoryarena_configs.py (Task 9), and copies the resulting
summary JSON back into the run dir as ``raw_output.json``.

NOTE: run_grid_config is not exercised by the test suite in this sandboxed
environment -- it requires live servers, API keys, and downloaded datasets
that are set up manually as part of Task 12. Only make_run_dir and
snapshot_run_metadata have committed tests.
"""

import shutil
import subprocess
import time
from pathlib import Path

MEMORYARENA_ROOT = Path("third_party/MemoryArena")


def make_run_dir(run_id: str) -> Path:
    """Create and return a new, never-before-used results/<run_id>_<timestamp> dir.

    Uses nanosecond-resolution timestamps and retries on collision so that
    two calls made in rapid succession (e.g. back-to-back in a test, or on
    a coarse-grained OS clock) never race to the same directory name.
    """
    while True:
        timestamp = str(time.time_ns())
        run_dir = Path("results") / f"{run_id}_{timestamp}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return run_dir


def snapshot_run_metadata(run_dir: Path, config_path: str, seed: int) -> None:
    """Copy the exact grid config used, the seed, and the current git commit into run_dir."""
    shutil.copy(config_path, run_dir / "config_used.yaml")
    (run_dir / "seed.txt").write_text(str(seed))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (run_dir / "git_commit.txt").write_text(commit or "unknown")


def run_grid_config(task: str, memory_system_name: str, seed: int) -> Path:
    """Run one grid cell (task x memory_system) end-to-end via MemoryArena.

    ``task`` is one of "shopping" / "search". ``memory_system_name`` matches
    both the configs/grid/<memory_system_name>.yaml grid cell (Task 1-ish
    inputs) and the generated MemoryArena JSON config filename
    third_party/MemoryArena/configs/web_{shopping,search}_configs/<memory_system_name>.json
    produced by scripts/generate_memoryarena_configs.py (Task 9).
    """
    run_id = f"{memory_system_name}_{task}"
    run_dir = make_run_dir(run_id)
    grid_config_path = f"configs/grid/{memory_system_name}.yaml"
    snapshot_run_metadata(run_dir, grid_config_path, seed)

    if task == "shopping":
        entrypoint = "run_shopping.py"
        config_dir = "web_shopping_configs"
        summary_name = "summary.json"
        ma_output_dir = f"results/shopping/{memory_system_name}"
    elif task == "search":
        entrypoint = "run_search.py"
        config_dir = "web_search_configs"
        summary_name = "results_summary.json"
        ma_output_dir = f"results/web_search/{memory_system_name}"
    else:
        raise ValueError(f"Unknown task type: {task!r} (expected 'shopping' or 'search')")

    subprocess.run(
        [
            "python",
            entrypoint,
            "--config",
            f"configs/{config_dir}/{memory_system_name}.json",
        ],
        cwd=str(MEMORYARENA_ROOT),
        check=True,
    )

    shutil.copy(
        MEMORYARENA_ROOT / ma_output_dir / summary_name,
        run_dir / "raw_output.json",
    )
    return run_dir
