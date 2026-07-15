from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies import extracted_facts as extracted_facts_module
from src.write_strategies.extracted_facts import ExtractedFactsStrategy, EXTRACTION_PROMPT, CONFLICT_RESOLUTION_PROMPT


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_extraction_prompt_matches_memory_probe_source():
    assert "memory extraction agent" in EXTRACTION_PROMPT
    assert "extract ALL important facts" in EXTRACTION_PROMPT
    assert "missing a fact means it's lost forever." in EXTRACTION_PROMPT


def test_conflict_resolution_prompt_matches_memory_probe_source():
    assert "memory management system" in CONFLICT_RESOLUTION_PROMPT
    assert "ADD" in CONFLICT_RESOLUTION_PROMPT
    assert "UPDATE" in CONFLICT_RESOLUTION_PROMPT
    assert "NOOP" in CONFLICT_RESOLUTION_PROMPT


def test_extracted_ingest_returns_one_id_per_fact(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    # Force conflict resolution (if triggered by the fake embeddings' similarity)
    # to always ADD, so this test doesn't require a real LLM call.
    monkeypatch.setattr(extracted_facts_module, "llm_call_json", lambda *a, **k: {"action": "ADD"})
    store = MemoryStore()
    strategy = ExtractedFactsStrategy(store)
    monkeypatch.setattr(strategy, "_extract_facts", lambda session_text: [
        {"fact": "User searched for red shoes.", "type": "event"},
        {"fact": "User prefers size 9.", "type": "preference"},
    ])
    ids = strategy.ingest_session("Step 1: ...")
    assert len(ids) == 2
    contents = [e.content for e in store.get_all()]
    assert "User searched for red shoes." in contents
    assert "User prefers size 9." in contents
