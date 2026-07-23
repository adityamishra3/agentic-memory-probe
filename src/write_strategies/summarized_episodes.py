"""
Strategy: Summarized episodes.
Mimics: MemGPT's summarize_messages / recursive summarization

For each session, generates a structured summary capturing key topics,
events, plans, preferences, and temporal markers, and stores it as a
single memory entry.

SUMMARY_PROMPT below is copied verbatim (full text, unabridged) from
docs/memory-probe-main/strategies/summarized_episodes.py. Memory Probe's
`Session` object carried a separate `timestamp` field that MemoryArena's
plain `session_text: str` chunks don't have, so `_summarize` below passes
a fixed `"unknown date"` value for the prompt's `{timestamp}` placeholder
— the prompt text itself is unmodified from the source.
"""

from typing import List

from src.llm_client import ContentFilteredError, llm_call
from src.write_strategies.base import BaseStrategy

# Fallback content when the summarization prompt gets rejected by a
# provider's content filter (see src/llm_client.py's ContentFilteredError
# docstring) -- a placeholder is stored rather than crashing the episode or
# silently dropping the session's memory entry entirely.
CONTENT_FILTERED_PLACEHOLDER = "[summary unavailable: content filtered by provider]"


SUMMARY_PROMPT = """You are a memory summarization agent. Summarize the following conversation session into a detailed but concise summary.

Your summary MUST capture:
1. All key events, updates, or changes in either speaker's life
2. Any plans, commitments, or intentions mentioned
3. Preferences, opinions, or emotional states expressed
4. Temporal markers (dates, "last week", "tomorrow", etc.)
5. Any references to previous conversations or shared history

Write the summary as a coherent paragraph. Include speaker names. Do NOT omit details — every piece of information matters for future recall.

Conversation session ({timestamp}):
{conversation}

Summary:"""


class SummarizedEpisodesStrategy(BaseStrategy):
    name = "summarized"

    def ingest_session(self, session_text: str) -> List[str]:
        """Summarize the session and store as a single memory entry."""
        summary = self._summarize(session_text)
        entry_id = self.store.add(summary.strip(), strategy=self.name)
        return [entry_id]

    def _summarize(self, session_text: str) -> str:
        try:
            return llm_call(
                SUMMARY_PROMPT.format(conversation=session_text, timestamp="unknown date"),
                system="You are a precise summarization system. Capture all important details.",
                temperature=0.0,
            )
        except ContentFilteredError as e:
            print(f"[summarized_episodes: content-filtered, storing placeholder: {e}]", flush=True)
            return CONTENT_FILTERED_PLACEHOLDER
