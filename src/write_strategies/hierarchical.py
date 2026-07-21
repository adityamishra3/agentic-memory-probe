"""
Strategy: Hierarchical (NEW — not in Memory Probe).

Combines Memory Probe's two "expensive" strategies for one session: writes
BOTH the extracted facts (precision layer) AND the session summary (retrieval
anchor layer) to the store, tagged with metadata["layer"] so a diagnostic
probe can later tell which layer a retrieved entry came from. Retrieval
itself is unchanged (top-k over the shared store, same as every other
strategy) — a matched query may surface either layer, or both.

Composes ExtractedFactsStrategy and SummarizedEpisodesStrategy internally
rather than re-implementing extraction/summarization, so this strategy stays
in lockstep with any future changes to those two (e.g. prompt fixes) instead
of drifting.
"""

from typing import List

from src.write_strategies.base import BaseStrategy
from src.write_strategies.extracted_facts import ExtractedFactsStrategy
from src.write_strategies.summarized_episodes import SummarizedEpisodesStrategy


class HierarchicalStrategy(BaseStrategy):
    name = "hierarchical"

    def __init__(self, store):
        super().__init__(store)
        self._facts = ExtractedFactsStrategy(store)
        self._summary = SummarizedEpisodesStrategy(store)

    def ingest_session(self, session_text: str) -> List[str]:
        fact_ids = self._facts.ingest_session(session_text)
        for entry_id in fact_ids:
            self._tag_layer(entry_id, "fact")

        summary_ids = self._summary.ingest_session(session_text)
        for entry_id in summary_ids:
            self._tag_layer(entry_id, "summary")

        return fact_ids + summary_ids

    def _tag_layer(self, entry_id: str, layer: str) -> None:
        for entry in self.store.get_all():
            if entry.id == entry_id:
                entry.metadata["layer"] = layer
                entry.strategy = self.name
                return
