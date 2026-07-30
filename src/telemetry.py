"""Durable per-lane telemetry for degradation counters and store sizes.

Why this exists (docs/014 4, docs/010 21):

1. `ExtractedFactsStrategy._conflict_stats` and
   `HybridReranker.rerank_calls/rerank_fallbacks` had no non-test consumer and
   died with the memory-server process. The 28,829 content-filter events in
   docs/010 13.1 were only recoverable by scraping `print()` lines out of
   `/tmp/lane_*_memory_server.log` -- logs that `run_split_lane.sh` truncates
   on relaunch. docs/012 A1.5 items 1-2 require those numbers, so they must
   not depend on scraped logs.
2. `store.size()` at retrieval time is needed to quantify docs/010 21: BM25's
   idf collapses to 0 on small stores, and our stores start empty and grow
   across 6 subtasks. Without this we can only argue the effect, not measure
   what fraction of retrievals happened in the degenerate regime.

Design constraints:
- **Never break a run.** Every entry point swallows exceptions. A telemetry
  failure must not cost a grid cell -- that is precisely the class of bug that
  produced the fabricated results in docs/010 14/15.
- **Append-only JSONL**, one line per event, so concurrent lanes writing to
  distinct paths never need coordination and a partial write costs one line.
- Path from `MEMORYARENA_TELEMETRY_PATH`; disabled when unset, so tests and
  ad-hoc runs write nothing.
"""

import json
import os
import threading
import time
from typing import Any, Dict, Optional

_LOCK = threading.Lock()
_WARNED = False


def telemetry_path() -> Optional[str]:
    path = os.environ.get("MEMORYARENA_TELEMETRY_PATH", "").strip()
    return path or None


def record(event: Dict[str, Any]) -> None:
    """Append one JSON event. Silent no-op if disabled; never raises."""
    global _WARNED
    path = telemetry_path()
    if not path:
        return
    try:
        event = dict(event)
        event.setdefault("ts", time.time())
        event.setdefault("pid", os.getpid())
        line = json.dumps(event, default=str)
        with _LOCK:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:  # pragma: no cover - defensive by design
        if not _WARNED:
            _WARNED = True
            print(f"[telemetry disabled after error: {exc}]", flush=True)
