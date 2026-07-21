"""
Registration shim: patches the grid memory-system names into MemoryArena's
`MEMORY_FACTORIES` dict at runtime, without forking/modifying any file
inside `third_party/MemoryArena/`.

Two sys.path entries are required before `register_grid_systems()` is
called, since it imports `memory.server` lazily inside the function body:

  1. `third_party/MemoryArena` -- makes `memory` importable as a package,
     so `from memory.server import ...` resolves at all.
  2. `third_party/MemoryArena/memory` -- `memory/server.py` itself does
     `from memory_systems import (...)`, an ABSOLUTE, non-package-relative
     import, so `memory_systems` must also resolve as a top-level module.
     Without this second path entry, step 1 succeeds but importing
     `memory.server` fails with `ModuleNotFoundError: No module named
     'memory_systems'`. See scripts/serve_memory.py for a launcher that
     sets both correctly.

NOTE: importing the real `memory.server` requires MemoryArena's own heavy
dependency stack (dotenv, mirix, mem0ai, letta-client, torch, faiss-cpu,
langchain-*, etc.) -- see Task 12's `.memoryarena-venv` setup. This project's
own lightweight `uv` environment does NOT have these; use
`third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe` (or set
`MEMORYARENA_PYTHON`) to run anything that actually imports `memory.server`
for real. Tests exercise this module against a stubbed `memory.server`
instead (see tests/adapters/test_register.py), so they pass in either
environment.
"""

from src.adapters.pluggable_memory_system import PluggableMemorySystem

_WRITE_STRATEGIES = ("raw", "extracted", "summarized", "hierarchical", "structured")
_RETRIEVAL_METHODS = ("cosine", "bm25", "hybrid")

GRID_SYSTEM_NAMES = [
    f"{write_strategy}_{retrieval_method}"
    for write_strategy in _WRITE_STRATEGIES
    for retrieval_method in _RETRIEVAL_METHODS
]


def _make_factory(write_strategy: str, retrieval_method: str):
    def factory(**kwargs):
        return PluggableMemorySystem(
            write_strategy=write_strategy,
            retrieval_method=retrieval_method,
            **kwargs,
        )
    return factory


def register_grid_systems() -> None:
    """Idempotently patch the grid memory-system factories (5 write
    strategies x 3 retrieval methods = 15 configs) into MemoryArena's
    MEMORY_FACTORIES dict."""
    from memory.server import MEMORY_FACTORIES

    for name in GRID_SYSTEM_NAMES:
        write_strategy, retrieval_method = name.rsplit("_", 1)
        MEMORY_FACTORIES[name] = _make_factory(write_strategy, retrieval_method)
