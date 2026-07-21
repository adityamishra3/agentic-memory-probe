"""Launcher for the MemoryArena env server on a configurable port.

Running `python third_party/MemoryArena/env/env_server.py` directly always
binds port 8001 (hardcoded in its own `if __name__ == "__main__":` block).
For parallel lanes (scripts/run_all_parallel.sh), each lane needs its own
env server on its own port so lanes' upstream WebShop bootstraps (and their
env_id_cache files, already port-templated -- see
scripts/generate_memoryarena_configs.py's env_id_cache_file) don't collide.

This script imports the exact same FastAPI `app` and runs it via uvicorn on
MEMORYARENA_ENV_PORT (default 8001, matching env_server.py's own default),
without editing the vendored source.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MEMORYARENA_ROOT = REPO_ROOT / "third_party" / "MemoryArena"

# env_server.py does `from .env_systems import (...)` / `from env_systems
# import (...)` -- an absolute, non-package-relative import when run as a
# script -- so third_party/MemoryArena/env itself must be on sys.path.
sys.path.insert(0, str(MEMORYARENA_ROOT / "env"))
sys.path.insert(0, str(MEMORYARENA_ROOT))

import uvicorn  # noqa: E402
from env_server import app  # noqa: E402

if __name__ == "__main__":
    port = int(os.environ.get("MEMORYARENA_ENV_PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
