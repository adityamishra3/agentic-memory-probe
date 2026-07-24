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


def test_pool_multiplier_defaults_to_memory_probe_reference():
    # docs/memory-probe-main/configs/settings.py: HYBRID_CANDIDATE_MULTIPLIER = 3
    assert HybridReranker(MemoryStore()).pool_multiplier == 3


def test_pools_top_k_times_multiplier_from_each_retriever(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    for i in range(40):
        store.add(f"item {i} red shoes")

    seen = {}
    monkeypatch.setattr(store, "retrieve", lambda query, top_k: seen.setdefault("cosine", top_k) and [])
    reranker = HybridReranker(store)
    monkeypatch.setattr(reranker.bm25, "retrieve", lambda query, top_k: seen.setdefault("bm25", top_k) and [])

    reranker.retrieve("shoes", top_k=5)
    assert seen == {"cosine": 15, "bm25": 15}


def test_rerank_truncates_candidate_content_for_the_judge(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    long_ids = [store.add("X" * 5000 + f" marker{i}") for i in range(6)]
    entries_by_id = {e.id: e for e in store.get_all()}

    monkeypatch.setattr(
        store, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(long_ids[:2])],
    )
    reranker = HybridReranker(store, pool_multiplier=1)
    monkeypatch.setattr(
        reranker.bm25, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(long_ids[2:4])],
    )

    captured = {}

    def _capture(prompt, **kwargs):
        captured["prompt"] = prompt
        return {"ranked_ids": long_ids[:4]}

    monkeypatch.setattr(hybrid_module, "llm_call_json", _capture)
    reranker.retrieve("shoes", top_k=2)

    # 4 candidates x 200 chars of content, not 4 x 5000 -- and the judge
    # sees the requested k so it can return fewer than k when appropriate.
    assert captured["prompt"].count("X") == 4 * hybrid_module.CANDIDATE_PREVIEW_CHARS
    assert "marker0" not in captured["prompt"]
    assert "top 2 most relevant" in captured["prompt"]


def test_retrieved_entries_are_never_truncated(monkeypatch):
    """Truncation is judge-only; the prompt injected into the agent keeps full content."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    long_ids = [store.add("Y" * 5000 + f" tail{i}") for i in range(6)]
    entries_by_id = {e.id: e for e in store.get_all()}

    monkeypatch.setattr(
        store, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(long_ids[:2])],
    )
    reranker = HybridReranker(store, pool_multiplier=1)
    monkeypatch.setattr(
        reranker.bm25, "retrieve",
        lambda query, top_k: [{"entry": entries_by_id[i], "score": 1.0, "rank": r} for r, i in enumerate(long_ids[2:4])],
    )
    monkeypatch.setattr(hybrid_module, "llm_call_json", lambda *a, **k: {"ranked_ids": long_ids[:4]})

    results = reranker.retrieve("shoes", top_k=2)
    assert all(len(r["entry"].content) == 5000 + len(" tail0") for r in results)
