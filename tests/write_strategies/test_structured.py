import json

from src.llm_client import ContentFilteredError
from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies import structured as structured_module
from src.write_strategies.structured import StructuredSchemaStrategy


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_ingest_stores_one_entry_per_record(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = StructuredSchemaStrategy(store)

    monkeypatch.setattr(
        strategy,
        "_extract_records",
        lambda session_text: [
            {"item": "wireless mouse", "price": 19.99, "rating": 4.2, "compatibility_attrs": ["wireless"]},
        ],
    )

    ids = strategy.ingest_session("Step 1: ...")

    assert len(ids) == 1
    entry = store.get_all()[0]
    assert entry.strategy == "structured"
    assert entry.metadata["schema"] == "shopping"
    assert entry.metadata["item"] == "wireless mouse"
    assert json.loads(entry.content)["item"] == "wireless mouse"


def test_ingest_skips_records_without_item(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = StructuredSchemaStrategy(store)

    monkeypatch.setattr(
        strategy,
        "_extract_records",
        lambda session_text: [{"item": "", "price": None, "rating": None, "compatibility_attrs": []}],
    )

    ids = strategy.ingest_session("Step 1: ...")

    assert ids == []
    assert store.size() == 0


def test_extraction_content_filtered_skips_session_without_crashing(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = StructuredSchemaStrategy(store)

    def _raise_content_filtered(*a, **k):
        raise ContentFilteredError("simulated jailbreak false positive")

    monkeypatch.setattr(structured_module, "llm_call_json", _raise_content_filtered)

    ids = strategy.ingest_session("Step 1: ...")

    assert ids == []
    assert store.size() == 0
