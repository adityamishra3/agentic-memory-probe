"""
PluggableMemorySystem: composes one write strategy + one retrieval method
into an object satisfying MemoryArena's duck-typed memory-system interface
(`add_chunk(chunk: str)` / `wrap_user_prompt(prompt: str) -> str`).

See src/adapters/README.md for the documented MemoryArena interface.
"""

from typing import List, Optional

from src import telemetry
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

# Single source of truth for retrieval depth, matching Memory Probe's
# docs/memory-probe-main/configs/settings.py:12 (RETRIEVAL_TOP_K = 5).
# MemoryArena's server constructs memory systems via `factory()` with no
# arguments (third_party/MemoryArena/memory/server.py:101), so there is no
# call-site to pass this from -- it must be a constant here, not config.
RETRIEVAL_TOP_K = 5


class PluggableMemorySystem:
    """Adapter satisfying MemoryArena's memory-system interface."""

    def __init__(
        self,
        write_strategy: str,
        retrieval_method: str,
        top_k: int = RETRIEVAL_TOP_K,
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
        self._record("write")

    def _retrieve(self, query: str) -> List[dict]:
        # store_size is captured BEFORE retrieval so it describes the corpus
        # the retriever actually scored against (docs/010 21: BM25 idf is 0 or
        # negative at small N, making ranking arbitrary).
        self._record("retrieve")
        if self.retrieval_method == "bm25":
            return self.bm25.retrieve(query, top_k=self.top_k)
        if self.retrieval_method == "hybrid":
            return self.hybrid.retrieve(query, top_k=self.top_k)
        return self.store.retrieve(query, top_k=self.top_k)

    def _record(self, event: str) -> None:
        """Snapshot degradation counters + store size. Never raises."""
        try:
            payload = {
                "event": event,
                "write_strategy": self.write_strategy_name,
                "retrieval_method": self.retrieval_method,
                "store_size": self.store.size(),
                "user_id": self.user_id,
            }
            stats = getattr(self.strategy, "get_conflict_stats", None)
            if callable(stats):
                payload["conflict_stats"] = stats()
            if self.hybrid is not None:
                payload["rerank_calls"] = self.hybrid.rerank_calls
                payload["rerank_fallbacks"] = self.hybrid.rerank_fallbacks
            telemetry.record(payload)
        except Exception:
            # Telemetry must never cost a grid cell -- see src/telemetry.py.
            pass

    def wrap_user_prompt(self, prompt: str) -> str:
        """MemoryArena-required: inject retrieved memory context around the user prompt.

        Emits the exact envelope every MemoryArena memory system uses (see
        third_party/MemoryArena/memory/memory_systems/rag.py's
        wrap_user_prompt): one <memory>...</memory> per retrieved entry, and
        an always-present <memory_context> wrapper holding the literal "None"
        when the store is empty or retrieval returns nothing.
        """
        lines = ["<memory_context>"]

        if self.store.size() == 0:
            lines.append("None")
        else:
            retrieved = self._retrieve(prompt)
            if retrieved:
                for r in retrieved:
                    lines.append(f"<memory>{r['entry'].content}</memory>")
            else:
                lines.append("None")

        lines.append("</memory_context>")
        lines.append(f"User: {prompt}")
        return "\n".join(lines)
