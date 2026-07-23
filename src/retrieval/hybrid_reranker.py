"""
Retrieval method: Hybrid + Rerank (identical in spirit to Memory Probe's own
hybrid method — see docs/001-initial-spec.md's retrieval-methods section).

Pools top-2k candidates from cosine similarity and top-2k from BM25 over the
same store, deduplicates by entry id, and uses one extra LLM-judge call to
rerank the pooled candidates down to top-k. This is the only retrieval
method that costs an LLM call per query (the other two are free at query
time), so it's expected to be slower/costlier and is being tested for
whether that cost buys a real accuracy improvement.
"""

from typing import Any, Dict, List

from src.llm_client import ContentFilteredError, llm_call_json
from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever


RERANK_PROMPT = """You are a memory relevance judge. Given a query and a list of candidate memory entries, rank the candidates from most to least relevant to the query.

Query: {query}

Candidates:
{candidates}

Return a JSON object with key "ranked_ids" containing the candidate IDs ordered from most to least relevant (most relevant first). Include every candidate ID exactly once."""


class HybridReranker:
    def __init__(self, store: MemoryStore, pool_multiplier: int = 2):
        self.store = store
        self.bm25 = BM25Retriever(store)
        self.pool_multiplier = pool_multiplier

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.store.size() == 0:
            return []

        pool_k = top_k * self.pool_multiplier
        cosine_hits = self.store.retrieve(query, top_k=pool_k)
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k)

        pooled: Dict[str, Any] = {}
        for hit in cosine_hits + bm25_hits:
            pooled[hit["entry"].id] = hit["entry"]

        candidates = list(pooled.values())
        if len(candidates) <= top_k:
            return [{"entry": e, "score": 0.0, "rank": i} for i, e in enumerate(candidates)]

        ranked_ids = self._rerank(query, candidates)

        results = []
        for rank, entry_id in enumerate(ranked_ids[:top_k]):
            if entry_id in pooled:
                results.append({"entry": pooled[entry_id], "score": 0.0, "rank": rank})
        return results

    def _rerank(self, query: str, candidates: List[Any]) -> List[str]:
        candidate_lines = "\n".join(f"[ID: {c.id}] {c.content}" for c in candidates)
        try:
            result = llm_call_json(
                RERANK_PROMPT.format(query=query, candidates=candidate_lines),
                system="You are a precise relevance-ranking system. Respond with JSON only.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            # See src/llm_client.py's ContentFilteredError docstring --
            # fall back to the pooled (unranked) candidate order rather
            # than crash the whole retrieval call over a filtered prompt.
            print(f"[hybrid_reranker: rerank content-filtered, falling back to pool order: {e}]", flush=True)
            return [c.id for c in candidates]
        ranked_ids = result.get("ranked_ids", [])
        valid_ids = {c.id for c in candidates}
        ranked_ids = [rid for rid in ranked_ids if rid in valid_ids]
        for c in candidates:
            if c.id not in ranked_ids:
                ranked_ids.append(c.id)
        return ranked_ids
