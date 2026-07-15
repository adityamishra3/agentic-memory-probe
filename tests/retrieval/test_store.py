import os
import pytest

needs_api_key = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")

from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore


@needs_api_key
def test_add_and_retrieve_returns_added_content():
    store = MemoryStore()
    store.add("The cat sat on the mat.")
    store.add("Paris is the capital of France.")
    results = store.retrieve("What is the capital of France?", top_k=1)
    assert len(results) == 1
    assert "France" in results[0]["entry"].content


@needs_api_key
def test_size_and_clear():
    store = MemoryStore()
    store.add("a")
    store.add("b")
    assert store.size() == 2
    store.clear()
    assert store.size() == 0


def _fake_embedding(text: str, *args, **kwargs):
    """Deterministic fake embedding: encodes a text's length and first-char
    code point so different strings produce distinguishable vectors,
    without ever calling the OpenAI API."""
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def _fake_embeddings_batch(texts, *args, **kwargs):
    return [_fake_embedding(t) for t in texts]


def test_store_add_retrieve_size_clear_without_api_key(monkeypatch):
    """Exercises add/retrieve/size/clear end-to-end with a monkeypatched
    embedding function, so this test runs in keyless CI (no OPENAI_API_KEY)."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    monkeypatch.setattr(store_module, "get_embeddings_batch", _fake_embeddings_batch)

    store = MemoryStore()
    assert store.size() == 0

    store.add("The cat sat on the mat.")
    store.add("Paris is the capital of France.")
    assert store.size() == 2

    results = store.retrieve("Paris is the capital of France.", top_k=1)
    assert len(results) == 1
    assert results[0]["entry"].content == "Paris is the capital of France."
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-6)

    store.clear()
    assert store.size() == 0
    assert store.retrieve("anything") == []


def test_store_add_batch_without_api_key(monkeypatch):
    """add_batch should call get_embeddings_batch once and zip results into
    entries, without requiring OPENAI_API_KEY."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    monkeypatch.setattr(store_module, "get_embeddings_batch", _fake_embeddings_batch)

    store = MemoryStore()
    contents = ["alpha", "beta", "gamma"]
    ids = store.add_batch(contents, strategy="retrieval")

    assert len(ids) == 3
    assert store.size() == 3
    stored_contents = [e.content for e in store.get_all()]
    assert stored_contents == contents
    assert all(e.strategy == "retrieval" for e in store.get_all())
    assert [e.embedding for e in store.get_all()] == [_fake_embedding(c) for c in contents]
