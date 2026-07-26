"""Generate MemoryArena-format JSON configs for the 6-way write x retrieval grid.

Reads configs/base.yaml (shared agent/task settings) and each configs/grid/*.yaml
(write_strategy/retrieval_method/memory_system_name for one grid cell) and renders
one JSON config per task type (shopping, search) per grid cell, matching the real
MemoryArena config schema used by third_party/MemoryArena/run_shopping.py and
run_search.py (cross-checked against the vendored example configs in
third_party/MemoryArena/configs/web_shopping_configs/*.json and
web_search_configs/search_task.json, not the simplified schema sketch in the task
brief).

NOTE: the real run_search.py requires task_specific.query_ids to be a concrete
list of ids present in the ground-truth file; this generator currently copies
the "all" sentinel from configs/base.yaml verbatim (see the NOTE there). This is
a known limitation to be resolved before search configs generated here can
actually be executed by run_search.py.
"""

import argparse
import json
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
GRID_DIR = REPO_ROOT / "configs" / "grid"
SHOPPING_OUT_DIR = REPO_ROOT / "third_party" / "MemoryArena" / "configs" / "web_shopping_configs"
SEARCH_OUT_DIR = REPO_ROOT / "third_party" / "MemoryArena" / "configs" / "web_search_configs"


def render_shopping_config(
    base: dict,
    grid: dict,
    memory_port: int = 8000,
    env_port: int = 8001,
    upstream_port: int = 36004,
    task_category=None,
) -> dict:
    """Render a run_shopping.py-compatible config for one grid cell.

    Schema matches third_party/MemoryArena/configs/web_shopping_configs/*.json.

    memory_port/env_port/upstream_port default to the original single-lane
    values (8000/8001/36004) for backward compatibility. scripts/run_lane.sh
    passes distinct ports per parallel lane so multiple lanes' memory
    server, env server, and bootstrapped upstream WebShop instance don't
    collide -- see scripts/run_all_parallel.sh.

    task_category overrides configs/base.yaml's value (normally "all", i.e.
    one process walks every category in sequence). run_shopping.py accepts a
    str or a list here (see its load_config, "task_category: str | list[str]
    | 'all'"), so passing a list lets one grid cell be split across several
    concurrent lanes that each own a disjoint subset of categories -- the
    only way to parallelise within a single cell, since a cell's 150 tasks
    are otherwise strictly sequential in one process. Defaults to None
    (use base.yaml's value unchanged).
    """
    task = base["tasks"][0]
    return {
        "task_name": task["name"],
        "agent": {
            "model_name": base["agent"]["model_name"],
            "temperature": 1.0,
            "max_tokens": 4096,
            "backend": base["agent"]["backend"],
            "api_key": "",
            "base_url": "",
        },
        "memory": {
            "use_step_memory": False,
            "memory_system_name": grid["memory_system_name"],
            "server_url": f"http://127.0.0.1:{memory_port}",
            # 300s was observed live (2026-07-25 grid run) to be too tight
            # for the expensive write strategies: hierarchical's /memory/add
            # latency grows with store size (extracted_facts LLM-compares
            # against existing facts before each write) and already hit 380s
            # once, triggering a ReadTimeout retry. A timed-out add raises
            # uncaught out of run_shopping.py, which kills the whole lane via
            # run_lane.sh's `set -euo pipefail` + EXIT trap -- so this single
            # number was silently responsible for several lane deaths tonight
            # that looked like unrelated crashes. 900s gives real headroom
            # above the observed max without masking a truly hung call.
            "timeout": 900,
        },
        "env": {
            "env_name": task["env_name"],
            # third_party/MemoryArena/env/env_server.py's own __main__ block
            # hardcodes port 8001 (one shared server for both webshop and
            # browsecomp-plus, see its ENV_FACTORIES dict) -- setup_web_shopping.md's
            # "runs on port 8005" claim is stale/wrong relative to the vendored
            # code; setup_web_search_env.md's "runs on 8001" for the SAME
            # server agrees with the actual code. Matching search's config here.
            # scripts/serve_env.py overrides this default per lane.
            "env_server_url": f"http://127.0.0.1:{env_port}",
            "timeout": 3000,
            "env_config": {
                "upstream_env_server_base": f"http://127.0.0.1:{upstream_port}",
                "bootstrap_upstream_env": True,
                "restart_upstream_env": False,
                "upstream_launch_module": "env.env_systems.web_shopping_env.runtime.service.launch_lite",
                "upstream_webshop_data_root": "data/shopping",
                "upstream_limit_goals": task["task_file_limit"],
                "upstream_ready_timeout": 6000,
                "reuse_env": True,
                "env_id_cache_file": ".env_id_cache_{port}_memoryarena_shopping.json",
                "clear_env_id_cache_on_restart": True,
                "clear_python_cache_on_restart": False,
                "upstream_log_file": "logs/upstream_webshop_{port}.log",
                "action_format": "react",
                "enable_feedback": False,
            },
        },
        "task_specific": {
            "task_category": task["task_category"] if task_category is None else task_category,
            "task_file_limit": task["task_file_limit"],
            # Cut from 20: across the 178 completed step-episodes so far,
            # median turns=4, mean=6.1, 92% converged at or under 12, only
            # 5 hit the old cap of 20 -- 12 preserves the vast majority of
            # real completions while cutting cost/time on the long tail.
            "max_steps": 12,
            "split_steps": True,
            # Defaults to False. With resume=True, run_shopping.py returns
            # previously-computed per-task results unchanged, so any task
            # already present under third_party/MemoryArena/results/shopping/
            # is silently reused -- including tasks computed under a DIFFERENT
            # prompt envelope or different hybrid retrieval parameters. That
            # makes each grid cell an undetectable mixture of experimental
            # conditions. Archive that directory for a clean run instead; see
            # docs/011-vm-fresh-start-run-instructions.md.
            #
            # MEMORYARENA_RESUME_OVERRIDE=true is an explicit, opt-in escape
            # hatch for continuing an interrupted run under the SAME code (no
            # prompt-envelope change since the results being resumed were
            # written) -- e.g. resuming after an infra crash (API credit
            # exhaustion, VM restart) rather than after a code fix. Unset (the
            # default everywhere else, including future fresh starts) leaves
            # this at False.
            "resume": os.environ.get("MEMORYARENA_RESUME_OVERRIDE", "").lower() == "true",
            "include_history": False,
        },
        "output": {
            "output_dir": f"results/shopping/{grid['memory_system_name']}",
            "save_trajectories": True,
            "save_metrics": True,
            "save_interactions": True,
        },
    }


def render_search_config(base: dict, grid: dict) -> dict:
    """Render a run_search.py-compatible config for one grid cell.

    Schema matches third_party/MemoryArena/configs/web_search_configs/search_task.json.
    """
    task = base["tasks"][1]
    return {
        "task_name": task["name"],
        "description": f"Web search task with memory system {grid['memory_system_name']}",
        "agent": {
            "model_name": base["agent"]["model_name"],
            "embedding_model": "text-embedding-3-small",
            "max_iterations": 35,
            "provider": None,
        },
        "memory": {
            "use_step_memory": False,
            "memory_system_name": grid["memory_system_name"],
            "memory_url": "http://127.0.0.1:8000",
            "no_memory": False,
        },
        "env": {
            "env_server_url": "http://127.0.0.1:8001",
            "script_path": None,
            "timeout": 3000,
            "index_path": "env/env_systems/web_search_env/embeddings/shard*.index",
            "corpus_path": "web_search_env/data/corpus.jsonl",
            "mcp_url": None,
            "mcp_name": "retrieval-mcp-server",
        },
        "task_specific": {
            "query_ids": task.get("query_ids", "all"),
            "store_eval_in_memory": False,
            "data_dir": "env/env_systems/web_search_env/data",
            "qrel_evidence": "topics-qrels/qrel_evidence.txt",
            "judge_model": "gpt-4.1",
        },
        "output": {
            "output_dir": f"results/web_search/{grid['memory_system_name']}",
        },
    }


def main(argv: list = None) -> None:
    """argv defaults to [] (not sys.argv[1:]) so calling main() directly --
    e.g. from tests, or other scripts importing this module -- doesn't
    accidentally parse the caller's own CLI args (pytest's `-q`, etc.).
    scripts/run_lane.sh and other real CLI invocations pass explicit flags,
    which argparse still reads from sys.argv when run as `__main__` below."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems",
        default=None,
        help="Comma-separated memory_system_name subset to (re)generate (default: all "
        "configs/grid/*.yaml). Used by scripts/run_lane.sh so one lane's config "
        "generation doesn't overwrite another lane's ports for a system it isn't running.",
    )
    parser.add_argument("--memory-port", type=int, default=8000)
    parser.add_argument("--env-port", type=int, default=8001)
    parser.add_argument("--upstream-port", type=int, default=36004)
    parser.add_argument(
        "--task-category",
        default=None,
        help="Comma-separated category subset for this lane (e.g. 'electronics,grocery'). "
        "Default: whatever configs/base.yaml says (normally 'all'). Only meaningful "
        "together with --split-suffix, when splitting one grid cell across lanes.",
    )
    parser.add_argument(
        "--split-suffix",
        default=None,
        help="Write the shopping config to <system>__<suffix>.json instead of "
        "<system>.json, and skip the search config. Required when two lanes run the "
        "SAME grid cell: they must not share one JSON path, or whichever regenerates "
        "second silently rewrites the other's ports mid-run and points it at the "
        "wrong memory server.",
    )
    args = parser.parse_args(argv if argv is not None else [])

    base = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    SHOPPING_OUT_DIR.mkdir(parents=True, exist_ok=True)
    SEARCH_OUT_DIR.mkdir(parents=True, exist_ok=True)

    wanted = set(args.systems.split(",")) if args.systems else None
    categories = args.task_category.split(",") if args.task_category else None

    for grid_file in sorted(GRID_DIR.glob("*.yaml")):
        grid = yaml.safe_load(grid_file.read_text())
        name = grid["memory_system_name"]
        if wanted is not None and name not in wanted:
            continue

        stem = f"{name}__{args.split_suffix}" if args.split_suffix else name
        shopping_path = SHOPPING_OUT_DIR / f"{stem}.json"
        shopping_path.write_text(json.dumps(
            render_shopping_config(
                base, grid, args.memory_port, args.env_port, args.upstream_port,
                task_category=categories,
            ),
            indent=2,
        ))

        # Split lanes are a shopping-only concern; regenerating the search
        # config under a suffixed name would just litter unused files.
        if args.split_suffix:
            continue

        search_path = SEARCH_OUT_DIR / f"{name}.json"
        search_path.write_text(json.dumps(render_search_config(base, grid), indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
