import sys

sys.path.insert(0, "third_party/MemoryArena")

from src.adapters.register import register_grid_systems, GRID_SYSTEM_NAMES


def test_register_adds_all_six_grid_systems():
    from memory.server import MEMORY_FACTORIES

    register_grid_systems()
    for name in GRID_SYSTEM_NAMES:
        assert name in MEMORY_FACTORIES


def test_registered_factory_constructs_pluggable_memory_system():
    from memory.server import MEMORY_FACTORIES

    register_grid_systems()
    system = MEMORY_FACTORIES["raw_bm25"]()
    system.add_chunk("hello")
    assert system.wrap_user_prompt("what did I say?") != "User: what did I say?"
