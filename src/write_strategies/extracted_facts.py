"""
Strategy: Extracted facts.
Mimics: A-MEM / Mem0

For each session, uses LLM to extract structured facts:
- Key events, preferences, facts about each speaker
- Each fact stored as a separate memory entry with keywords/tags

This mirrors A-MEM's analyze_content + MemoryNote approach: the LLM
extracts keywords, context, and tags from content, then stores enriched
memory entries that can be evolved.

Includes conflict resolution: before adding a new fact, retrieve similar
existing memories and use an LLM to decide ADD / UPDATE / NOOP.

EXTRACTION_PROMPT and CONFLICT_RESOLUTION_PROMPT below are copied
verbatim (full text, unabridged) from
docs/memory-probe-main/strategies/extracted_facts.py. `ingest_session`
is adapted to take a plain `session_text: str` (as delivered by
MemoryArena.add_chunk) instead of Memory Probe's structured `Session`
object, so per-fact `speakers`/`source_turns` bookkeeping tied to
`Session.turns` is dropped; the extracted `speakers` field from the LLM
response (if present) is still preserved in entry metadata.
"""

from typing import Dict, List

from src.llm_client import ContentFilteredError, llm_call_json
from src.write_strategies.base import BaseStrategy


EXTRACTION_PROMPT = """You are a memory extraction agent. Given a conversation session between two people, extract ALL important facts, events, preferences, and details mentioned.

For each fact, provide:
- "fact": A concise, self-contained statement (should make sense without the original context)
- "speakers": Which speaker(s) this fact is about
- "type": One of [event, preference, relationship, plan, personal_detail, opinion]

Conversation:
{conversation}

Return a JSON object with key "facts" containing a list of extracted facts.
Example format:
{{"facts": [{{"fact": "Alice adopted a golden retriever named Max in March", "speakers": ["Alice"], "type": "event"}}, ...]}}

Extract every meaningful piece of information. Be thorough — missing a fact means it's lost forever."""


CONFLICT_RESOLUTION_PROMPT = """You are a memory management system. A new fact has been extracted from a conversation. You must decide how to handle it relative to existing memories.

New fact: {new_fact}

Existing similar memories:
{existing_memories}

Decide one of:
- ADD: The new fact contains genuinely new information not covered by existing memories.
- UPDATE: The new fact updates/supersedes one of the existing memories (provide the ID to update).
- NOOP: The new fact is redundant — the information is already fully captured.

Return JSON: {{"action": "ADD" | "UPDATE" | "NOOP", "target_id": "<id of memory to update, only if UPDATE>", "reason": "brief explanation"}}"""


SIMILARITY_THRESHOLD = 0.7
CONFLICT_TOP_K = 3


class ExtractedFactsStrategy(BaseStrategy):
    name = "extracted"

    def __init__(self, store, conflict_filter=None):
        """
        conflict_filter: optional predicate(entry) -> bool. Only entries it
        accepts may be offered to the conflict resolver as candidates.

        This exists for `hierarchical`, which shares ONE MemoryStore between
        its fact and summary layers. Without it, conflict resolution can
        retrieve a *summary* as a candidate and then either overwrite it with
        a one-line fact (UPDATE branch) or discard the fact as redundant
        (NOOP branch) -- both confirmed in production, see docs/010 17.2.
        Filtering candidates BEFORE the resolver sees them fixes both branches
        at once, which is why the guard lives here rather than around
        store.update().

        Defaults to None so standalone `extracted` behaviour is bit-for-bit
        unchanged -- it is a verbatim port of Memory Probe's strategy and must
        stay comparable (docs/010 13.1).
        """
        super().__init__(store)
        self._conflict_filter = conflict_filter
        self._conflict_stats: Dict[str, int] = {
            "add": 0,
            "update": 0,
            "noop": 0,
            "no_conflict": 0,
            # Azure OpenAI's content-safety filter has been observed
            # flagging this strategy's conflict-resolution prompt as a
            # "jailbreak" false positive (see src/llm_client.py's
            # ContentFilteredError docstring) -- tracked separately so a
            # methods section can report how often this degrades the
            # strategy to a plain ADD instead of real conflict resolution.
            "content_filtered": 0,
        }

    def get_conflict_stats(self) -> Dict[str, int]:
        """Return conflict resolution statistics."""
        return dict(self._conflict_stats)

    def ingest_session(self, session_text: str) -> List[str]:
        """Extract structured facts from session text using LLM, with conflict resolution."""
        facts = self._extract_facts(session_text)
        entry_ids = []

        for fact_obj in facts:
            fact_text = fact_obj.get("fact", "")
            if not fact_text.strip():
                continue

            speakers = fact_obj.get("speakers", [])
            fact_type = fact_obj.get("type", "unknown")

            entry_id = self._resolve_conflict(fact_text, speakers, fact_type)
            if entry_id:  # empty string means NOOP
                entry_ids.append(entry_id)

        return entry_ids

    def _extract_facts(self, session_text: str) -> List[dict]:
        try:
            result = llm_call_json(
                EXTRACTION_PROMPT.format(conversation=session_text),
                system="You are a precise information extraction system. Always respond with valid JSON.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            # Skip this session's fact extraction entirely rather than
            # crashing the whole episode over a filtered prompt -- see
            # src/llm_client.py's ContentFilteredError docstring.
            print(f"[extracted_facts: extraction content-filtered, skipping session: {e}]", flush=True)
            self._conflict_stats["content_filtered"] += 1
            return []
        return result.get("facts", [])

    def _resolve_conflict(self, new_fact: str, speakers: List, fact_type: str) -> str:
        """
        Check new fact against existing memories. Returns the entry_id
        of the created/updated entry, or empty string for NOOP.
        """
        # No conflict possible if store is empty
        if self.store.size() == 0:
            self._conflict_stats["no_conflict"] += 1
            return self._add_fact(new_fact, speakers, fact_type)

        # Retrieve top-k similar existing memories. When a layer filter is
        # active we over-fetch first, so that filtered-out entries do not eat
        # into the CONFLICT_TOP_K budget and starve the resolver of real
        # candidates. With no filter the call is identical to before.
        if self._conflict_filter is None:
            similar = self.store.retrieve(new_fact, top_k=CONFLICT_TOP_K)
        else:
            similar = self.store.retrieve(new_fact, top_k=CONFLICT_TOP_K * 3)
            similar = [s for s in similar if self._conflict_filter(s["entry"])]
            similar = similar[:CONFLICT_TOP_K]

        # Check if any exceed the similarity threshold
        conflicts = [s for s in similar if s["score"] >= SIMILARITY_THRESHOLD]

        if not conflicts:
            self._conflict_stats["no_conflict"] += 1
            return self._add_fact(new_fact, speakers, fact_type)

        # Format existing memories for the LLM
        existing_lines = []
        for item in conflicts:
            entry = item["entry"]
            existing_lines.append(
                f"[ID: {entry.id}] (similarity: {item['score']:.3f}) {entry.content}"
            )
        existing_text = "\n".join(existing_lines)

        # LLM decides
        try:
            result = llm_call_json(
                CONFLICT_RESOLUTION_PROMPT.format(
                    new_fact=new_fact,
                    existing_memories=existing_text,
                ),
                system="You are a memory conflict resolver. Respond with JSON only.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            # Found running the real grid against Azure OpenAI: its content
            # filter flags this prompt (asks the model to compare a new
            # fact against existing memories and decide ADD/UPDATE/NOOP) as
            # a "jailbreak" false positive on some inputs -- crashed the
            # whole grid cell before this fallback existed. Treat as ADD
            # (skip resolution, just add the fact) rather than lose the
            # fact or crash the episode.
            print(f"[extracted_facts: conflict resolution content-filtered, defaulting to ADD: {e}]", flush=True)
            self._conflict_stats["content_filtered"] += 1
            self._conflict_stats["add"] += 1
            return self._add_fact(new_fact, speakers, fact_type)

        action = result.get("action", "ADD").upper()

        if action == "UPDATE":
            target_id = result.get("target_id", "")
            if target_id:
                updated = self.store.update(
                    target_id,
                    new_fact,
                    new_metadata={"speakers": speakers, "fact_type": fact_type},
                )
                if updated:
                    self._conflict_stats["update"] += 1
                    return target_id
            # If update failed (bad ID), fall through to ADD
            self._conflict_stats["add"] += 1
            return self._add_fact(new_fact, speakers, fact_type)

        elif action == "NOOP":
            self._conflict_stats["noop"] += 1
            return ""

        else:  # ADD or unknown
            self._conflict_stats["add"] += 1
            return self._add_fact(new_fact, speakers, fact_type)

    def _add_fact(self, fact_text: str, speakers: List, fact_type: str) -> str:
        """Add a single fact to the store."""
        return self.store.add(
            content=fact_text,
            strategy=self.name,
            metadata={"speakers": speakers, "fact_type": fact_type, "type": fact_type},
        )
