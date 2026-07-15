"""
Registration shim: patches 6 grid memory-system names into MemoryArena's
`MEMORY_FACTORIES` dict at runtime, without forking/modifying any file
inside `third_party/MemoryArena/`.

`third_party/MemoryArena` must already be on `sys.path` (and importable,
i.e. `memory.server` must be able to resolve its own transitive imports)
before `register_grid_systems()` is called, since it imports
`memory.server` lazily inside the function body.
"""

from src.adapters.pluggable_memory_system import PluggableMemorySystem

GRID_SYSTEM_NAMES = [
    "raw_cosine", "raw_bm25",
    "extracted_cosine", "extracted_bm25",
    "summarized_cosine", "summarized_bm25",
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
    """Idempotently patch the 6 grid memory-system factories into
    MemoryArena's MEMORY_FACTORIES dict."""
    from memory.server import MEMORY_FACTORIES

    for name in GRID_SYSTEM_NAMES:
        write_strategy, retrieval_method = name.rsplit("_", 1)
        MEMORY_FACTORIES[name] = _make_factory(write_strategy, retrieval_method)
