# MemoryArena Extension Study

Research question: does retrieval method still dominate write strategy in
agentic, multi-session task completion (unlike Memory Probe's QA finding)?

## Reproduce (Phase A)

    uv sync

Before running the grid, start the memory server in its own terminal via
the launcher below -- NOT `python memory/server.py` directly. The launcher
registers the 6 grid memory systems (raw/extracted/summarized x
cosine/bm25) into the server's own process before it starts accepting
requests; running `memory/server.py` directly only registers them in a
throwaway process and every grid request will 400 with
"Unsupported memory_system".

    bash scripts/run_memory_server.sh

Then, in a separate terminal, run the grid:

    bash scripts/run_all.sh
