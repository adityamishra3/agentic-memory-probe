from src.retrieval import store as store_module
from src.retrieval.store import MemoryStore
from src.write_strategies import extracted_facts as extracted_module
from src.write_strategies.extracted_facts import ExtractedFactsStrategy
from src.write_strategies.hierarchical import HierarchicalStrategy


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_ingest_writes_both_fact_and_summary_layers(monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    strategy = HierarchicalStrategy(store)

    monkeypatch.setattr(
        strategy._facts,
        "_extract_facts",
        lambda session_text: [{"fact": "User likes red shoes", "speakers": ["User"], "type": "preference"}],
    )
    monkeypatch.setattr(strategy._summary, "_summarize", lambda session_text: "User searched for red shoes.")

    ids = strategy.ingest_session("Step 1: ...")

    assert len(ids) == 2
    layers = {entry.metadata.get("layer") for entry in store.get_all()}
    assert layers == {"fact", "summary"}
    # Provenance is preserved (docs/014 4c.3): _tag_layer must NOT overwrite
    # entry.strategy, or the extracted/summarized origin is erased and the
    # layer analysis the docstring promises becomes impossible.
    assert {entry.strategy for entry in store.get_all()} == {"extracted", "summarized"}


# --- regression tests for the cross-layer clobbering bug (docs/010 17.2) ---
#
# The pre-existing test above covers only the EMPTY-store path, so
# _resolve_conflict short-circuits at `if self.store.size() == 0` and the whole
# conflict branch never executes. That test cannot fail on the main defect.
# These two exercise a PRE-POPULATED store, which is where the bug lives.


def _summary_and_fact_store(monkeypatch):
    """A store already holding one summary entry and one fact entry."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    store = MemoryStore()
    summary_id = store.add(
        content="Long session summary: the user browsed several red shoes, "
                "compared prices between $40 and $80, and cared about width.",
        strategy="summarized",
        metadata={"layer": "summary"},
    )
    fact_id = store.add(
        content="User likes red shoes",
        strategy="extracted",
        metadata={"layer": "fact"},
    )
    return store, summary_id, fact_id


def test_fact_never_overwrites_summary(monkeypatch):
    """A fact must not replace a summary via the UPDATE branch.

    Confirmed in production (docs/010 17.2): a 22-char fact replaced a
    1,900-char summary, because both layers share one MemoryStore and
    store.update() overwrites content unconditionally.
    """
    store, summary_id, fact_id = _summary_and_fact_store(monkeypatch)
    original_summary = next(e.content for e in store.get_all() if e.id == summary_id)

    strategy = HierarchicalStrategy(store)

    # Conflict retrieval surfaces the SUMMARY as the best candidate.
    monkeypatch.setattr(
        store,
        "retrieve",
        lambda query, top_k=5: [
            {"entry": next(e for e in store.get_all() if e.id == summary_id),
             "score": 0.93, "rank": 0},
        ],
    )
    # If the LLM is ever consulted, it would clobber the summary.
    monkeypatch.setattr(
        extracted_module,
        "llm_call_json",
        lambda *a, **k: {"action": "UPDATE", "target_id": summary_id, "reason": "x"},
    )
    monkeypatch.setattr(
        strategy._facts,
        "_extract_facts",
        lambda session_text: [{"fact": "User wants width EE", "speakers": ["User"], "type": "preference"}],
    )
    monkeypatch.setattr(strategy._summary, "_summarize", lambda session_text: "Second summary.")

    strategy.ingest_session("Step 2: ...")

    surviving = next(e.content for e in store.get_all() if e.id == summary_id)
    assert surviving == original_summary, "summary was overwritten by a fact"
    assert any("width EE" in e.content for e in store.get_all()), "fact was lost"


def test_noop_against_summary_does_not_drop_the_fact(monkeypatch):
    """The NOOP branch is the other half of the bug (docs/014 4c.1).

    If a summary is offered as a conflict candidate, the resolver can answer
    NOOP ("already covered by that summary") and the fact is silently
    discarded -- losing precision the fact layer exists to provide.
    """
    store, summary_id, _ = _summary_and_fact_store(monkeypatch)
    strategy = HierarchicalStrategy(store)

    monkeypatch.setattr(
        store,
        "retrieve",
        lambda query, top_k=5: [
            {"entry": next(e for e in store.get_all() if e.id == summary_id),
             "score": 0.95, "rank": 0},
        ],
    )
    monkeypatch.setattr(
        extracted_module,
        "llm_call_json",
        lambda *a, **k: {"action": "NOOP", "reason": "covered by summary"},
    )
    monkeypatch.setattr(
        strategy._facts,
        "_extract_facts",
        lambda session_text: [{"fact": "User wants width EE", "speakers": ["User"], "type": "preference"}],
    )
    monkeypatch.setattr(strategy._summary, "_summarize", lambda session_text: "Second summary.")

    strategy.ingest_session("Step 2: ...")

    assert any("width EE" in e.content for e in store.get_all()), \
        "fact was dropped as redundant against a summary"


def test_plain_extracted_strategy_still_sees_all_candidates(monkeypatch):
    """Parity guard: the fix must NOT change standalone `extracted`.

    `extracted` is a verbatim port of Memory Probe's strategy. The layer
    filter is hierarchical-only; if it leaked into the base strategy it would
    silently break cross-paper comparability (docs/010 13.1).
    """
    store, summary_id, _ = _summary_and_fact_store(monkeypatch)
    strategy = ExtractedFactsStrategy(store)

    monkeypatch.setattr(
        store,
        "retrieve",
        lambda query, top_k=5: [
            {"entry": next(e for e in store.get_all() if e.id == summary_id),
             "score": 0.93, "rank": 0},
        ],
    )
    seen = {}

    def _capture(prompt, **kwargs):
        seen["prompt"] = prompt
        return {"action": "NOOP", "reason": "covered"}

    monkeypatch.setattr(extracted_module, "llm_call_json", _capture)
    monkeypatch.setattr(
        strategy,
        "_extract_facts",
        lambda session_text: [{"fact": "User wants width EE", "speakers": ["User"], "type": "preference"}],
    )

    strategy.ingest_session("Step 2: ...")

    assert "prompt" in seen, "base strategy stopped consulting the resolver"
    assert summary_id in seen["prompt"], "base strategy filtered a candidate it should have kept"
