"""
Retrieval method: Hybrid + Rerank (identical in spirit to Memory Probe's own
hybrid method — see docs/001-initial-spec.md's retrieval-methods section).

Pools top-3k candidates from cosine similarity and top-3k from BM25 over the
same store, deduplicates by entry id, and uses one extra LLM-judge call to
rerank the pooled candidates down to top-k. The 3x multiplier, the 200-char
candidate truncation, and the rerank prompt's wording all match Memory
Probe's reference implementation (docs/memory-probe-main/configs/settings.py's
HYBRID_CANDIDATE_MULTIPLIER and retrieval/hybrid_retriever.py) -- see
docs/010-paper-notes.md's parity-audit section for why each matters. This is
the only retrieval
method that costs an LLM call per query (the other two are free at query
time), so it's expected to be slower/costlier and is being tested for
whether that cost buys a real accuracy improvement.
"""

from typing import Any, Dict, List

from src.llm_client import ContentFilteredError, llm_call_json
from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever


RERANK_PROMPT = """You are ranking memory entries by relevance to a question.

Question: {query}

Candidate memories:
{candidates}

Return the IDs of the top {k} most relevant memories, ranked from most to least relevant.
Return JSON: {{"ranked_ids": ["id1", "id2", ...]}}

Only return IDs that are actually relevant. If fewer than {k} are relevant, return fewer."""

# Memory Probe truncates each candidate to this many characters before showing
# it to the judge. Keeping the truncation matters for cross-strategy fairness:
# raw entries are long and extracted/summarized entries are short, so passing
# full content would give the judge far more raw text than any other strategy.
CANDIDATE_PREVIEW_CHARS = 200


class HybridReranker:
    def __init__(self, store: MemoryStore, pool_multiplier: int = 3):
        self.store = store
        self.bm25 = BM25Retriever(store)
        self.pool_multiplier = pool_multiplier
        # Counters so the degradation rate is REPORTABLE rather than guessed
        # at in the write-up. `hybrid` is the only retrieval method making an
        # LLM call at query time, and that call sits inside MemoryArena's
        # per-episode try/except (run_shopping.py:920), so an unhandled error
        # here would be recorded as a TASK FAILURE -- silently depressing
        # hybrid's measured success rate relative to cosine/bm25, which make
        # no query-time call and cannot fail this way. See
        # docs/010-paper-notes.md.
        self.rerank_calls = 0
        self.rerank_fallbacks = 0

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

        ranked_ids = self._rerank(query, candidates, top_k)

        results = []
        for rank, entry_id in enumerate(ranked_ids[:top_k]):
            if entry_id in pooled:
                results.append({"entry": pooled[entry_id], "score": 0.0, "rank": rank})
        return results

    def _rerank(self, query: str, candidates: List[Any], top_k: int) -> List[str]:
        candidate_lines = "\n".join(
            f"[ID: {c.id}] {c.content[:CANDIDATE_PREVIEW_CHARS]}" for c in candidates
        )
        self.rerank_calls += 1
        try:
            result = llm_call_json(
                RERANK_PROMPT.format(query=query, candidates=candidate_lines, k=top_k),
                system="You are a precise relevance-ranking system. Respond with JSON only.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            # See src/llm_client.py's ContentFilteredError docstring --
            # fall back to the pooled (unranked) candidate order rather
            # than crash the whole retrieval call over a filtered prompt.
            self.rerank_fallbacks += 1
            print(f"[hybrid_reranker: rerank content-filtered, falling back to pool order: {e}]", flush=True)
            return [c.id for c in candidates]
        except Exception as e:
            # Broad by design. llm_call already retried transient errors with
            # backoff; if it still failed, degrading retrieval to unranked
            # pool order is strictly better than failing the task, because a
            # failed task is indistinguishable from a genuine agent failure
            # in the results and would bias hybrid downward. A malformed
            # response is caught here too (json.loads raising inside
            # llm_call_json).
            self.rerank_fallbacks += 1
            print(
                f"[hybrid_reranker: rerank failed ({type(e).__name__}: {e}), "
                f"falling back to pool order "
                f"({self.rerank_fallbacks}/{self.rerank_calls} calls degraded)]",
                flush=True,
            )
            return [c.id for c in candidates]
        ranked_ids = result.get("ranked_ids", [])
        valid_ids = {c.id for c in candidates}
        ranked_ids = [rid for rid in ranked_ids if rid in valid_ids]
        for c in candidates:
            if c.id not in ranked_ids:
                ranked_ids.append(c.id)
        return ranked_ids
