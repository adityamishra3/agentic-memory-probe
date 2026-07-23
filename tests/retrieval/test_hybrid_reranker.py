from src.llm_client import ContentFilteredError
from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.retrieval import hybrid_reranker as hybrid_module
from src.retrieval.hybrid_reranker import HybridReranker


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_retrieve_empty_store_returns_empty(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    reranker = HybridReranker(store)
    assert reranker.retrieve("anything") == []


def test_retrieve_skips_llm_rerank_when_pool_fits_top_k(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    store.add("red shoes size 9")
    store.add("blue hat")

    def _fail_rerank(*args, **kwargs):
        raise AssertionError("should not call the LLM reranker when candidates <= top_k")

    monkeypatch.setattr(hybrid_module, "llm_call_json", _fail_rerank)

    reranker = HybridReranker(store)
    results = reranker.retrieve("shoes", top_k=5)
    assert len(results) == 2


def test_retrieve_reranks_pooled_candidates_via_llm(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    ids = [store.add(f"item {i} red shoes") for i in range(6)]
    entries_by_id = {e.id: e for e in store.get_all()}

    def _fake_cosine_retrieve(query, top_k):
        return [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(ids[:2])]

    def _fake_bm25_retrieve(query, top_k):
        return [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(ids[2:4])]

    monkeypatch.setattr(store, "retrieve", _fake_cosine_retrieve)

    reranker = HybridReranker(store, pool_multiplier=1)
    monkeypatch.setattr(reranker.bm25, "retrieve", _fake_bm25_retrieve)

    pooled_ids = ids[:4]

    def _fake_rerank(*args, **kwargs):
        return {"ranked_ids": list(reversed(pooled_ids))}

    monkeypatch.setattr(hybrid_module, "llm_call_json", _fake_rerank)

    results = reranker.retrieve("shoes", top_k=2)

    assert len(results) == 2
    assert [r["entry"].id for r in results] == list(reversed(pooled_ids))[:2]


def test_content_filtered_falls_back_to_pool_order(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    ids = [store.add(f"item {i} red shoes") for i in range(6)]
    entries_by_id = {e.id: e for e in store.get_all()}

    monkeypatch.setattr(
        store, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(ids[:2])],
    )
    reranker = HybridReranker(store, pool_multiplier=1)
    monkeypatch.setattr(
        reranker.bm25, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(ids[2:4])],
    )

    def _raise_content_filtered(*a, **k):
        raise ContentFilteredError("simulated jailbreak false positive")

    monkeypatch.setattr(hybrid_module, "llm_call_json", _raise_content_filtered)

    results = reranker.retrieve("shoes", top_k=2)

    assert len(results) == 2
    # Fallback returns the pooled candidates unranked -- pool insertion
    # order is cosine hits (ids[0], ids[1]) then bm25 hits (ids[2], ids[3]),
    # so the first top_k=2 are ids[0], ids[1].
    assert [r["entry"].id for r in results] == ids[:2]
