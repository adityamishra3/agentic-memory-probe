"""Launcher for the MemoryArena memory server with the grid systems registered.

Running `python third_party/MemoryArena/memory/server.py` directly starts a
FastAPI process whose module-level `MEMORY_FACTORIES` dict never gets
patched with the grid memory-system names (see
src/adapters/register.py's GRID_SYSTEM_NAMES for the full list) --
`register_grid_systems()` (src/adapters/register.py) only has an effect on
the process it's called in, and run_shopping.py/run_search.py talk to the
memory server over HTTP as a *separate* OS process. If that separate
process's MEMORY_FACTORIES was never patched, every /memory/initialize
request for a grid system name 400s with "Unsupported memory_system".

This script must be used instead of running memory/server.py directly:
it registers the grid systems in-process, then starts the exact same
FastAPI `app` via uvicorn with the exact same host/port/settings as
memory/server.py's own `if __name__ == "__main__":` block, so behavior is
otherwise identical to running server.py directly.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
MEMORYARENA_ROOT = REPO_ROOT / "third_party" / "MemoryArena"

# Loads OPENAI_API_KEY (etc.) from a repo-root .env before anything in this
# process needs it -- register_grid_systems()/PluggableMemorySystem call
# src.llm_client.get_embedding for every add_chunk request this server
# handles. Explicit here rather than relying on memory/server.py's own
# bare load_dotenv() (which happens to also work when CWD is the repo
# root, but that's an implementation detail of vendored code we don't
# maintain).
load_dotenv(REPO_ROOT / ".env")

# memory/server.py does `from memory_systems import (...)` -- an absolute,
# non-package-relative import -- so third_party/MemoryArena/memory itself
# must also be on sys.path, not just its parent (which only makes `memory`
# importable as a package for the `from memory.server import ...` below).
sys.path.insert(0, str(MEMORYARENA_ROOT / "memory"))
sys.path.insert(0, str(MEMORYARENA_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.adapters.register import register_grid_systems  # noqa: E402

register_grid_systems()

import uvicorn  # noqa: E402
from memory.server import app  # noqa: E402

if __name__ == "__main__":
    # MEMORYARENA_MEMORY_PORT lets scripts/run_lane.sh run several memory
    # servers side by side (one per parallel lane), each with its own
    # MEMORY_FACTORIES registry -- see scripts/run_all_parallel.sh.
    port = int(os.environ.get("MEMORYARENA_MEMORY_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
