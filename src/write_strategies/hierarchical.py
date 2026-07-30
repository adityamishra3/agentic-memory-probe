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
        # Both layers share one store, so conflict resolution must be barred
        # from treating a SUMMARY as a candidate to update or dedupe against
        # -- otherwise a one-line fact overwrites a whole summary (UPDATE), or
        # the fact is dropped as already-covered (NOOP). Both were observed in
        # the real grid; see docs/010 17.2 and the regression tests in
        # tests/write_strategies/test_hierarchical.py.
        self._facts = ExtractedFactsStrategy(store, conflict_filter=_is_not_summary)
        self._summary = SummarizedEpisodesStrategy(store)

    def ingest_session(self, session_text: str) -> List[str]:
        fact_ids = self._facts.ingest_session(session_text)
        for entry_id in fact_ids:
            self._tag_layer(entry_id, "fact")

        summary_ids = self._summary.ingest_session(session_text)
        for entry_id in summary_ids:
            self._tag_layer(entry_id, "summary")

        return fact_ids + summary_ids

    def get_conflict_stats(self) -> dict:
        """Expose the fact layer's counters (docs/014 4c.4).

        Without this passthrough `hierarchical`'s degradation is invisible to
        telemetry, and its content-filter prints are emitted under the child's
        name (`[extracted_facts: ...]`), so docs/010 16.8's hierarchical counts
        rested on lane/port attribution alone.
        """
        return self._facts.get_conflict_stats()

    def _tag_layer(self, entry_id: str, layer: str) -> None:
        for entry in self.store.get_all():
            if entry.id == entry_id:
                entry.metadata["layer"] = layer
                # Deliberately does NOT reassign entry.strategy: overwriting it
                # with "hierarchical" erased the extracted/summarized
                # provenance that to_dict() already records, making the
                # per-layer analysis this strategy exists to enable impossible
                # (docs/014 4c.3). The layer tag alone carries what we need.
                return


def _is_not_summary(entry) -> bool:
    """Conflict candidates must come from the fact layer only.

    Untagged entries (a fact added earlier in this same session, before
    _tag_layer runs) have no "layer" key and are correctly treated as facts.
    """
    return entry.metadata.get("layer") != "summary"
