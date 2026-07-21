from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies.hierarchical import HierarchicalStrategy


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_ingest_writes_both_fact_and_summary_layers(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = HierarchicalStrategy(store)

    monkeypatch.setattr(
        strategy._facts,
        "_extract_facts",
        lambda session_text: [{"fact": "User likes red shoes", "speakers": ["User"], "type": "preference"}],
    )
    monkeypatch.setattr(strategy._summary, "_summarize", lambda session_text: "User searched for red shoes.")

    ids = strategy.ingest_session("Step 1: ...")

    assert len(ids) == 2
    layers = {entry.metadata.get("layer") for entry in store.get_all()}
    assert layers == {"fact", "summary"}
    assert all(entry.strategy == "hierarchical" for entry in store.get_all())
