from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies.raw import RawChunkStrategy


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_raw_ingest_stores_chunk_unmodified(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = RawChunkStrategy(store)
    ids = strategy.ingest_session("Step 1: searched for 'red shoes'. Action: search[red shoes].")
    assert len(ids) == 1
    assert store.get_all()[0].content == "Step 1: searched for 'red shoes'. Action: search[red shoes]."
    assert store.get_all()[0].strategy == "raw"
