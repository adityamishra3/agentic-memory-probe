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
    # Content is now plain text (docs/010 13.2); the JSON lives in metadata.
    assert json.loads(entry.metadata["record_json"])["item"] == "wireless mouse"
    assert "wireless mouse" in entry.content
    assert "{" not in entry.content and '"' not in entry.content


def test_content_is_bm25_tokenisable(monkeypatch):
    """Regression for docs/010 13.2 -- the bug that made structured_bm25 moot.

    BM25 tokenises with `.lower().split()`, so JSON punctuation glues itself to
    every content word and a realistic record/query pair overlaps on ZERO
    tokens. Assert real overlap, and that BM25 actually ranks the right record
    first.
    """
    from src.retrieval.bm25_retriever import BM25Retriever

    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = StructuredSchemaStrategy(store)

    # NOTE: the corpus must not be tiny. BM25Okapi computes
    # idf = log(N - n + 0.5) - log(n + 0.5), which is exactly 0 for a term in
    # 1 of 2 documents and negative for common terms -- so a 2-record store
    # scores every candidate 0.0 regardless of overlap. That is a property of
    # BM25, not of this strategy (see docs/010 21). Use a realistic store size.
    monkeypatch.setattr(
        strategy,
        "_extract_records",
        lambda session_text: [
            {"item": "ergonomic wireless mouse", "price": 24.99, "rating": 4.5,
             "compatibility_attrs": ["wireless", "ergonomic", "black"]},
            {"item": "stainless steel baking tray", "price": 12.0, "rating": 3.9,
             "compatibility_attrs": ["nonstick", "large"]},
            {"item": "ceramic dinner plate set", "price": 30.0, "rating": 4.1,
             "compatibility_attrs": ["dishwasher safe", "white"]},
            {"item": "cotton bath towel", "price": 15.5, "rating": 4.0,
             "compatibility_attrs": ["absorbent", "grey"]},
            {"item": "electric kettle", "price": 45.0, "rating": 4.7,
             "compatibility_attrs": ["fast boil", "steel"]},
            {"item": "wooden cutting board", "price": 22.0, "rating": 4.3,
             "compatibility_attrs": ["bamboo", "large"]},
            {"item": "silicone spatula", "price": 8.0, "rating": 3.8,
             "compatibility_attrs": ["heat resistant", "red"]},
            {"item": "glass storage jar", "price": 18.0, "rating": 4.4,
             "compatibility_attrs": ["airtight", "clear"]},
        ],
    )
    strategy.ingest_session("Step 1: ...")

    query = "wireless ergonomic mouse black"
    query_tokens = set(query.lower().split())
    target = next(e for e in store.get_all() if "mouse" in e.content)
    overlap = query_tokens & set(target.content.lower().split())
    assert len(overlap) >= 3, f"insufficient BM25 token overlap: {overlap}"

    hits = BM25Retriever(store).retrieve(query, top_k=1)
    assert hits and "mouse" in hits[0]["entry"].content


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
