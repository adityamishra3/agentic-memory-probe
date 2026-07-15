import os
import pytest

pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")

from src.retrieval.store import MemoryStore


def test_add_and_retrieve_returns_added_content():
    store = MemoryStore()
    store.add("The cat sat on the mat.")
    store.add("Paris is the capital of France.")
    results = store.retrieve("What is the capital of France?", top_k=1)
    assert len(results) == 1
    assert "France" in results[0]["entry"].content


def test_size_and_clear():
    store = MemoryStore()
    store.add("a")
    store.add("b")
    assert store.size() == 2
    store.clear()
    assert store.size() == 0
