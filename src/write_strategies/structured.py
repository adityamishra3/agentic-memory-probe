"""
Strategy: Structured/Schema (NEW — not in Memory Probe).

Writes into a fixed, domain-specific schema instead of free text, testing
whether task-aware structure — which agentic tasks support but open
conversational QA does not — outperforms generic write strategies. This is
the paper's strongest novelty claim relative to Memory Probe (see
docs/001-initial-spec.md, write strategy 5).

Schema is per-task-type, since "what a structured record looks like" is
inherently task-specific. Only the Bundled Web Shopping schema is
implemented for Phase A/B (`{item, price, rating, compatibility_attrs}`,
matching the spec); Group Travel's schema
(`{traveler, day, activity_slot, constraint_type, value}`) is deferred until
that task type is in scope.

Unlike extracted_facts/summarized_episodes, there is no verbatim Memory
Probe prompt to port here — this prompt is new, written for this study.
Each extracted record is stored as a single memory entry whose content is
the JSON-serialized record (so cosine/BM25 retrieval still operate over
plain text), with the parsed fields also kept in metadata for structured
inspection.
"""

import json
from typing import List

from src.llm_client import ContentFilteredError, llm_call_json
from src.write_strategies.base import BaseStrategy


SHOPPING_SCHEMA_PROMPT = """You are a memory extraction agent for a shopping assistant. Given a session of an agent's actions and observations while shopping online, extract structured records for every product the agent viewed, compared, or interacted with.

For each product, provide:
- "item": the product name or a concise identifying description
- "price": the price if mentioned, else null
- "rating": the rating if mentioned, else null
- "compatibility_attrs": a list of attributes relevant to whether this product matches what the user wants (size, color, material, options selected, etc.)

Session:
{conversation}

Return a JSON object with key "records" containing a list of these structured records.
Example format:
{{"records": [{{"item": "wireless mouse, ergonomic, black", "price": 24.99, "rating": 4.5, "compatibility_attrs": ["wireless", "ergonomic", "black"]}}, ...]}}

Extract every product mentioned. If no products were mentioned, return an empty list."""


class StructuredSchemaStrategy(BaseStrategy):
    name = "structured"

    def __init__(self, store, schema_prompt: str = SHOPPING_SCHEMA_PROMPT):
        super().__init__(store)
        self.schema_prompt = schema_prompt

    def ingest_session(self, session_text: str) -> List[str]:
        records = self._extract_records(session_text)
        entry_ids = []
        for record in records:
            if not record.get("item"):
                continue
            entry_ids.append(self._add_record(record))
        return entry_ids

    def _extract_records(self, session_text: str) -> List[dict]:
        try:
            result = llm_call_json(
                self.schema_prompt.format(conversation=session_text),
                system="You are a precise structured-extraction system. Always respond with valid JSON.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            # See src/llm_client.py's ContentFilteredError docstring --
            # skip this session's structured extraction rather than crash
            # the whole episode over a filtered prompt.
            print(f"[structured: extraction content-filtered, skipping session: {e}]", flush=True)
            return []
        return result.get("records", [])

    def _add_record(self, record: dict) -> str:
        return self.store.add(
            content=self._render(record),
            strategy=self.name,
            metadata={
                "schema": "shopping",
                # The exact JSON is still available for structured inspection;
                # it just no longer doubles as the retrieval surface.
                "record_json": json.dumps(record, sort_keys=True),
                **record,
            },
        )

    @staticmethod
    def _render(record: dict) -> str:
        """Render a record as plain, whitespace-separable text.

        Why not json.dumps (the original behaviour): BM25 tokenises with
        `entry.content.lower().split()` (src/retrieval/bm25_retriever.py:18),
        so in JSON every content word arrives glued to a quote, comma or brace
        -- `"item":` / `"wireless` / `mouse",` -- and a realistic record/query
        pair scores ZERO token overlap, while the same content as plain text
        overlaps on 3 tokens (docs/010 13.2). That made `structured_bm25`
        measure a serialisation artefact rather than the strategy, and it also
        degraded `structured_hybrid`, whose candidate pool is half BM25
        (src/retrieval/hybrid_reranker.py:66-71).

        Deliberately punctuation-free: any trailing comma or colon would be
        glued to the adjacent word by the same `.split()` and re-introduce the
        bug in miniature. Field names are kept as bare words so the record
        stays self-describing for the reranker and the agent.
        """
        parts = [str(record.get("item", "")).strip()]
        for field in ("price", "rating"):
            value = record.get(field)
            if value is not None and value != "":
                parts.append(f"{field} {value}")
        attrs = record.get("compatibility_attrs") or []
        if isinstance(attrs, (list, tuple)):
            attrs = [str(a).strip() for a in attrs if str(a).strip()]
            if attrs:
                parts.append("attributes " + " ".join(attrs))
        elif str(attrs).strip():
            parts.append("attributes " + str(attrs).strip())
        return " ".join(p for p in parts if p)
