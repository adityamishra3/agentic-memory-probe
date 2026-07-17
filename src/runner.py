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

import os
import shutil
import subprocess
import time
from pathlib import Path

from dotenv import load_dotenv

# Loads OPENAI_API_KEY (and any other secrets) from a repo-root .env into
# this process's environment. subprocess.run() below inherits the parent's
# full environment by default, so once it's here, run_shopping.py/
# run_search.py's own subprocess sees it too without needing their own .env.
load_dotenv()

MEMORYARENA_ROOT = Path("third_party/MemoryArena")

# MemoryArena's own dependency stack (torch, spacy, pyserini, mirix, ...) is
# incompatible with this project's lightweight uv environment and must live
# in a separate interpreter (see Task 12: third_party/MemoryArena/.memoryarena-venv).
# A bare "python" here would resolve to whatever's first on PATH at call
# time -- silently wrong if that happens to be this project's own env, which
# lacks those dependencies entirely. Override via MEMORYARENA_PYTHON.
#
# Resolved to an absolute path: subprocess.run() below passes cwd=MEMORYARENA_ROOT,
# and a relative executable path is looked up relative to the CHILD's cwd on
# Windows, not the caller's -- a relative MEMORYARENA_PYTHON like
# "third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe" would resolve
# to the nonsensical "third_party/MemoryArena/third_party/MemoryArena/..." and
# fail with FileNotFoundError.
MEMORYARENA_PYTHON = str(Path(os.environ.get("MEMORYARENA_PYTHON", "python")).resolve()) \
    if os.environ.get("MEMORYARENA_PYTHON") else "python"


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
    elif task == "search":
        entrypoint = "run_search.py"
        config_dir = "web_search_configs"
        summary_name = "results_summary.json"
        ma_output_dir = f"results/web_search/{memory_system_name}"
    else:
        raise ValueError(f"Unknown task type: {task!r} (expected 'shopping' or 'search')")

    subprocess.run(
        [
            MEMORYARENA_PYTHON,
            entrypoint,
            "--config",
            f"configs/{config_dir}/{memory_system_name}.json",
        ],
        cwd=str(MEMORYARENA_ROOT),
        check=True,
    )

    if task == "shopping":
        # run_shopping.py's real artifact path is
        # output_dir / <task_category> / <run_tag> / summary.json, where
        # task_category is an HF product category (e.g. "baking") and run_tag
        # is built from model/mode/memory_system_name (e.g.
        # "gpt-4-full-raw_cosine") -- see build_run_tag()/ensure_output_dirs()
        # in third_party/MemoryArena/run_shopping.py (~lines 351-369). Neither
        # value is known to us ahead of time (our generated configs set
        # task_specific.task_category: "all", so run_shopping.py iterates
        # every category and writes one summary.json per category directory),
        # so we cannot hardcode the path here. When more than one category
        # runs, run_shopping.py additionally writes a cross-category
        # aggregate at output_dir / <run_tag> / summary_all.json (one level
        # up from the per-category summaries) -- prefer that when present.
        shopping_output_root = MEMORYARENA_ROOT / f"results/shopping/{memory_system_name}"
        summary_all_candidates = sorted(shopping_output_root.glob("*/summary_all.json"))
        if summary_all_candidates:
            source_path = summary_all_candidates[0]
        else:
            per_category_summaries = sorted(shopping_output_root.rglob("summary.json"))
            if not per_category_summaries:
                raise FileNotFoundError(
                    f"No summary.json or summary_all.json found under {shopping_output_root}"
                )
            source_path = per_category_summaries[0]
    else:
        source_path = MEMORYARENA_ROOT / ma_output_dir / summary_name

    shutil.copy(source_path, run_dir / "raw_output.json")
    return run_dir
