#!/usr/bin/env bash
# Starts the MemoryArena memory server (FastAPI/uvicorn on 0.0.0.0:8000) with
# the 6 grid memory systems (raw/extracted/summarized x cosine/bm25)
# registered into it.
#
# Use this instead of `python memory/server.py` / `python third_party/MemoryArena/memory/server.py`
# directly -- register_grid_systems() must run inside the SAME OS process
# that serves HTTP requests, since MEMORY_FACTORIES is a module-level dict
# in that process's memory. See scripts/serve_memory.py for details.
#
# IMPORTANT: this must run under the interpreter that has MemoryArena's own
# heavy dependencies installed (dotenv, mirix, mem0ai, letta-client, torch,
# faiss-cpu, langchain, ... -- see Task 12 Step 1), NOT this project's own
# lightweight `uv` environment, which only has numpy/rank_bm25/openai/fastapi.
# `uv run python` resolves to the latter and fails at import time.
set -euo pipefail

MEMORYARENA_PYTHON="${MEMORYARENA_PYTHON:-third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe}"

"$MEMORYARENA_PYTHON" scripts/serve_memory.py
