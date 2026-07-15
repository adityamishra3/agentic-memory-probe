#!/usr/bin/env bash
# Starts the MemoryArena memory server (FastAPI/uvicorn on 0.0.0.0:8000) with
# the 6 grid memory systems (raw/extracted/summarized x cosine/bm25)
# registered into it.
#
# Use this instead of `python memory/server.py` / `python third_party/MemoryArena/memory/server.py`
# directly -- register_grid_systems() must run inside the SAME OS process
# that serves HTTP requests, since MEMORY_FACTORIES is a module-level dict
# in that process's memory. See scripts/serve_memory.py for details.
set -euo pipefail

uv run python scripts/serve_memory.py
