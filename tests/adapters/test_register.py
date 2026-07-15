"""
Tests for src/adapters/register.py.

NOTE: These tests stub out `memory.server` with a lightweight fake module
(just a plain `MEMORY_FACTORIES` dict) instead of importing MemoryArena's
real `memory.server` module. The real module transitively imports a large
set of competitor-SDK packages that are NOT installed in this venv:
dotenv, mirix, mem0ai, letta-client, tiktoken, torch, faiss-cpu,
semantic_text_splitter, langchain-core, langchain-openai, langchain-graph-retriever,
zep_cloud.

To eventually test `register_grid_systems()` against the REAL memory.server
module (rather than this stub), those packages need to be installed first.
See also the note in src/adapters/register.py.
"""

import sys
import types

import pytest


@pytest.fixture
def fake_memory_server(monkeypatch):
    """Install a minimal fake `memory.server` module exposing a real
    MEMORY_FACTORIES dict, so register_grid_systems()'s own logic can be
    exercised without needing MemoryArena's heavy transitive dependencies
    installed."""
    memory_pkg = types.ModuleType("memory")
    server_mod = types.ModuleType("memory.server")
    server_mod.MEMORY_FACTORIES = {}
    memory_pkg.server = server_mod

    monkeypatch.setitem(sys.modules, "memory", memory_pkg)
    monkeypatch.setitem(sys.modules, "memory.server", server_mod)

    return server_mod


def test_register_adds_all_six_grid_systems(fake_memory_server):
    from src.adapters.register import register_grid_systems, GRID_SYSTEM_NAMES

    register_grid_systems()
    for name in GRID_SYSTEM_NAMES:
        assert name in fake_memory_server.MEMORY_FACTORIES


def test_registered_factory_constructs_pluggable_memory_system(fake_memory_server, monkeypatch):
    from src.adapters.register import register_grid_systems

    # Avoid a real OpenAI embeddings call (and the API key it requires) -
    # this test only exercises register_grid_systems()'s wiring, not the
    # embedding backend.
    monkeypatch.setattr(
        "src.retrieval.store.get_embedding", lambda text, **kwargs: [1.0, 0.0]
    )

    register_grid_systems()
    system = fake_memory_server.MEMORY_FACTORIES["raw_bm25"]()
    system.add_chunk("hello")
    assert system.wrap_user_prompt("what did I say?") != "User: what did I say?"
