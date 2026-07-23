from src.llm_client import ContentFilteredError
from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies import summarized_episodes as summarized_episodes_module
from src.write_strategies.summarized_episodes import (
    CONTENT_FILTERED_PLACEHOLDER,
    SUMMARY_PROMPT,
    SummarizedEpisodesStrategy,
)


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_summary_prompt_matches_memory_probe_source():
    assert "memory summarization agent" in SUMMARY_PROMPT
    assert "detailed but concise summary" in SUMMARY_PROMPT


def test_summarized_ingest_returns_single_entry(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = SummarizedEpisodesStrategy(store)
    monkeypatch.setattr(strategy, "_summarize", lambda session_text: "User searched for red shoes, size 9.")
    ids = strategy.ingest_session("Step 1: ...")
    assert len(ids) == 1
    assert store.get_all()[0].content == "User searched for red shoes, size 9."
    assert store.get_all()[0].strategy == "summarized"


def test_content_filtered_stores_placeholder_without_crashing(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = SummarizedEpisodesStrategy(store)

    def _raise_content_filtered(*a, **k):
        raise ContentFilteredError("simulated jailbreak false positive")

    monkeypatch.setattr(summarized_episodes_module, "llm_call", _raise_content_filtered)

    ids = strategy.ingest_session("Step 1: ...")

    assert len(ids) == 1
    assert store.get_all()[0].content == CONTENT_FILTERED_PLACEHOLDER
