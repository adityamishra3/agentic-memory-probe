"""
Strategy: Raw chunk storage.

Stores session/chunk text as-is in the memory store. No LLM processing at
write time — cheapest strategy. Adapted from
docs/memory-probe-main/strategies/verbatim_rag.py (BasicRAGStrategy), but
takes a single plain `session_text: str` chunk (as delivered by
MemoryArena.add_chunk) instead of chunking a structured `Session.turns`
list.
"""

from typing import List

from src.write_strategies.base import BaseStrategy


class RawChunkStrategy(BaseStrategy):
    name = "raw"

    def ingest_session(self, session_text: str) -> List[str]:
        """Store the raw session text unmodified."""
        entry_id = self.store.add(session_text, strategy=self.name)
        return [entry_id]
