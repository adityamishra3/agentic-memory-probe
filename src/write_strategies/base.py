"""
Base class for memory write strategies.

Each strategy defines HOW conversation content gets written to memory.
Retrieval is always the same (top-k cosine similarity via MemoryStore) —
only the write policy differs.

Adapted from docs/memory-probe-main/strategies/base.py: MemoryArena delivers
chunks as plain formatted strings via `add_chunk(chunk: str)`, not
structured `Session` objects, so `ingest_session` here takes a plain
`session_text: str` instead of Memory Probe's `Session` object.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from src.retrieval.store import MemoryStore


class BaseStrategy(ABC):
    """
    A memory strategy controls what gets written to the memory store.

    - RawChunkStrategy: stores raw session text
    - ExtractedFactsStrategy: uses LLM to extract structured facts (like A-MEM)
    - SummarizedEpisodesStrategy: uses LLM to summarize each session (like MemGPT)
    """

    name: str = "base"

    def __init__(self, store: MemoryStore):
        self.store = store

    @abstractmethod
    def ingest_session(self, session_text: str) -> List[str]:
        """
        Process session text and write entries to the memory store.

        Args:
            session_text: Plain formatted session/chunk text.

        Returns:
            List of memory entry IDs that were created.
        """
        ...

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve from memory. Same for all strategies."""
        return self.store.retrieve(query, top_k=top_k)

    def get_store(self) -> MemoryStore:
        return self.store
