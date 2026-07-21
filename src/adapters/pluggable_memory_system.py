"""
PluggableMemorySystem: composes one write strategy + one retrieval method
into an object satisfying MemoryArena's duck-typed memory-system interface
(`add_chunk(chunk: str)` / `wrap_user_prompt(prompt: str) -> str`).

See src/adapters/README.md for the documented MemoryArena interface.
"""

from typing import List, Optional

from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_reranker import HybridReranker
from src.write_strategies.raw import RawChunkStrategy
from src.write_strategies.extracted_facts import ExtractedFactsStrategy
from src.write_strategies.summarized_episodes import SummarizedEpisodesStrategy
from src.write_strategies.hierarchical import HierarchicalStrategy
from src.write_strategies.structured import StructuredSchemaStrategy

_STRATEGIES = {
    "raw": RawChunkStrategy,
    "extracted": ExtractedFactsStrategy,
    "summarized": SummarizedEpisodesStrategy,
    "hierarchical": HierarchicalStrategy,
    "structured": StructuredSchemaStrategy,
}

_RETRIEVAL_METHODS = ("cosine", "bm25", "hybrid")


class PluggableMemorySystem:
    """Adapter satisfying MemoryArena's memory-system interface."""

    def __init__(
        self,
        write_strategy: str,
        retrieval_method: str,
        top_k: int = 5,
        user_id: Optional[str] = None,
    ) -> None:
        if write_strategy not in _STRATEGIES:
            raise ValueError(
                f"Unknown write_strategy: {write_strategy!r}, expected one of {list(_STRATEGIES)}"
            )
        if retrieval_method not in _RETRIEVAL_METHODS:
            raise ValueError(
                f"Unknown retrieval_method: {retrieval_method!r}, expected one of {list(_RETRIEVAL_METHODS)}"
            )

        self.top_k = top_k
        self.user_id = user_id
        self.write_strategy_name = write_strategy
        self.retrieval_method = retrieval_method

        self.store = MemoryStore()
        self.strategy = _STRATEGIES[write_strategy](self.store)
        self.bm25 = BM25Retriever(self.store) if retrieval_method == "bm25" else None
        self.hybrid = HybridReranker(self.store) if retrieval_method == "hybrid" else None

    def add_chunk(self, chunk: str) -> None:
        """MemoryArena-required: ingest a session/chunk of text into memory."""
        self.strategy.ingest_session(chunk)

    def _retrieve(self, query: str) -> List[dict]:
        if self.retrieval_method == "bm25":
            return self.bm25.retrieve(query, top_k=self.top_k)
        if self.retrieval_method == "hybrid":
            return self.hybrid.retrieve(query, top_k=self.top_k)
        return self.store.retrieve(query, top_k=self.top_k)

    def wrap_user_prompt(self, prompt: str) -> str:
        """MemoryArena-required: inject retrieved memory context around the user prompt."""
        if self.store.size() == 0:
            return f"User: {prompt}"

        retrieved = self._retrieve(prompt)
        context = "\n".join(r["entry"].content for r in retrieved)
        return f"<memory_context>\n{context}\n</memory_context>\nUser: {prompt}"
