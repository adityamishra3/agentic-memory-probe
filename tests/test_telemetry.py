import json

from src import telemetry
from src.retrieval import store as store_module
from src.adapters.pluggable_memory_system import PluggableMemorySystem


def _fake_embedding(text, *args, **kwargs):
    base = float(len(text))
    first = float(ord(text[0])) if text else 0.0
    return [base, first, base + first]


def test_disabled_by_default_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("MEMORYARENA_TELEMETRY_PATH", raising=False)
    telemetry.record({"event": "write"})
    assert list(tmp_path.iterdir()) == []


def test_records_store_size_and_conflict_stats(monkeypatch, tmp_path):
    """docs/014 4 + docs/010 21: counters and store size must reach disk."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    path = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("MEMORYARENA_TELEMETRY_PATH", str(path))

    sysm = PluggableMemorySystem(write_strategy="extracted", retrieval_method="cosine")
    monkeypatch.setattr(
        sysm.strategy,
        "_extract_facts",
        lambda session_text: [{"fact": "User likes red shoes", "speakers": [], "type": "pref"}],
    )
    sysm.add_chunk("Step 1: ...")
    sysm.wrap_user_prompt("what does the user like?")

    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    kinds = [e["event"] for e in events]
    assert "write" in kinds and "retrieve" in kinds

    write_ev = next(e for e in events if e["event"] == "write")
    assert write_ev["write_strategy"] == "extracted"
    assert write_ev["store_size"] == 1
    # The counter that was previously only recoverable by scraping logs.
    assert "content_filtered" in write_ev["conflict_stats"]


def test_hierarchical_exposes_conflict_stats(monkeypatch, tmp_path):
    """docs/014 4c.4 -- hierarchical degradation was previously unattributable."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    path = tmp_path / "t.jsonl"
    monkeypatch.setenv("MEMORYARENA_TELEMETRY_PATH", str(path))

    sysm = PluggableMemorySystem(write_strategy="hierarchical", retrieval_method="cosine")
    monkeypatch.setattr(
        sysm.strategy._facts,
        "_extract_facts",
        lambda session_text: [{"fact": "User likes red shoes", "speakers": [], "type": "pref"}],
    )
    monkeypatch.setattr(sysm.strategy._summary, "_summarize", lambda s: "A summary.")
    sysm.add_chunk("Step 1: ...")

    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    write_ev = next(e for e in events if e["event"] == "write")
    assert "conflict_stats" in write_ev, "hierarchical counters still invisible"


def test_telemetry_failure_never_breaks_ingest(monkeypatch, tmp_path):
    """A telemetry fault must not cost a grid cell (docs/010 14/15)."""
    monkeypatch.setattr(store_module, "get_embedding", _fake_embedding)
    monkeypatch.setenv("MEMORYARENA_TELEMETRY_PATH", str(tmp_path / "x.jsonl"))
    monkeypatch.setattr(telemetry, "record", lambda e: (_ for _ in ()).throw(RuntimeError("disk full")))

    sysm = PluggableMemorySystem(write_strategy="raw", retrieval_method="cosine")
    sysm.add_chunk("Step 1: some observation text")
    assert sysm.store.size() == 1
    assert "memory_context" in sysm.wrap_user_prompt("query")
