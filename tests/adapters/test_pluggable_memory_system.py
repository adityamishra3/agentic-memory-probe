import pytest
from src.adapters.pluggable_memory_system import PluggableMemorySystem
from src.retrieval import store as store_module


def _fake_embedding(text: str, *args, **kwargs):
    """Deterministic fake embedding so tests run without OPENAI_API_KEY."""
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def _fake_embeddings_batch(texts, *args, **kwargs):
    return [_fake_embedding(t) for t in texts]


def test_rejects_unknown_write_strategy():
    with pytest.raises(ValueError):
        PluggableMemorySystem(write_strategy="nonexistent", retrieval_method="cosine")


def test_rejects_unknown_retrieval_method():
    with pytest.raises(ValueError):
        PluggableMemorySystem(write_strategy="raw", retrieval_method="nonexistent")


def test_add_chunk_and_wrap_user_prompt_raw_bm25(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    monkeypatch.setattr(store_module, "get_embeddings_batch", _fake_embeddings_batch)

    system = PluggableMemorySystem(write_strategy="raw", retrieval_method="bm25")
    system.add_chunk("Step 1: searched for 'wireless mouse'. Action: search[wireless mouse].")
    wrapped = system.wrap_user_prompt("What did I search for?")
    assert "wireless mouse" in wrapped
    assert "User: What did I search for?" in wrapped


def test_accepts_hierarchical_and_structured_write_strategies(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    for write_strategy in ("hierarchical", "structured"):
        system = PluggableMemorySystem(write_strategy=write_strategy, retrieval_method="cosine")
        assert system.strategy.name == write_strategy


def test_accepts_hybrid_retrieval_method(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    system = PluggableMemorySystem(write_strategy="raw", retrieval_method="hybrid")
    system.add_chunk("Step 1: searched for 'wireless mouse'.")
    # Single entry in the store => pool fits within top_k, so no LLM rerank call needed.
    wrapped = system.wrap_user_prompt("What did I search for?")
    assert "wireless mouse" in wrapped


def test_wrap_user_prompt_matches_memoryarena_envelope(monkeypatch):
    """Mirrors third_party/MemoryArena/memory/memory_systems/rag.py:49-68."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    monkeypatch.setattr(store_module, "get_embeddings_batch", _fake_embeddings_batch)

    system = PluggableMemorySystem(write_strategy="raw", retrieval_method="bm25")

    # Empty store still emits the wrapper, holding the literal "None".
    assert system.wrap_user_prompt("q?") == (
        "<memory_context>\nNone\n</memory_context>\nUser: q?"
    )

    system.add_chunk("Step 1: searched for 'wireless mouse'.")
    wrapped = system.wrap_user_prompt("What did I search for?")
    lines = wrapped.split("\n")
    assert lines[0] == "<memory_context>"
    assert lines[-2] == "</memory_context>"
    assert lines[-1] == "User: What did I search for?"
    # Each retrieved entry is individually delimited.
    assert all(
        line.startswith("<memory>") and line.endswith("</memory>")
        for line in lines[1:-2]
    )
