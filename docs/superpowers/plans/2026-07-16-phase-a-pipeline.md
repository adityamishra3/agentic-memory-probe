# Phase A Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate the write-strategy × retrieval-method pipeline (raw/extracted/summarized × cosine/BM25 = 6 configs) on MemoryArena's Bundled Web Shopping and Progressive Web Search tasks, reusing Memory Probe's storage/strategy/retrieval code as the chassis.

**Architecture:** This repo (`agentic-memory-probe`) vendors MemoryArena as a tracked copy (see `third_party/MemoryArena/PROVENANCE.md`), not a submodule (it is not a pip package — it's a client/server FastAPI app with a duck-typed `MemorySystem` protocol: `add_chunk(chunk: str)` + `wrap_user_prompt(prompt: str) -> str`). We port Memory Probe's `MemoryStore` (cosine retrieval built in) and its `BM25Retriever`, plus its three write-strategy classes (`BasicRAGStrategy`-equivalent "raw", `ExtractedFactsStrategy`, `SummarizedEpisodesStrategy`), into `src/write_strategies/` and `src/retrieval/`. A new adapter class, `PluggableMemorySystem`, implements MemoryArena's required duck-typed interface by composing one write strategy + one retriever, and is registered into MemoryArena's `MEMORY_FACTORIES` dict via a small registration shim (no fork of MemoryArena's code). A `runner.py` drives MemoryArena's existing `run_shopping.py` / `run_search.py` entrypoints per config, and copies exact config/seed/git-commit into a timestamped `results/` directory per run.

**Tech Stack:** Python 3.10, `uv` for dependency management, FastAPI/uvicorn (from MemoryArena), `rank_bm25`, an embeddings API (text-embedding-3-small, matching Memory Probe), pytest.

## Global Constraints

- Use `uv` for all dependency management; commit `uv.lock`. (spec: Reproducibility requirements)
- Every run writes its exact resolved config, seed, and current git commit hash into its own timestamped `results/<run_id>_<timestamp>/` subdirectory. Never overwrite prior runs. (spec: Reproducibility requirements)
- Fix and log seeds for anything stochastic (sampling, summarization temperature). (spec: Reproducibility requirements)
- Do not hardcode parameters that could plausibly vary between runs — everything goes through config files. (spec: Context)
- Phase A scope only: write strategies {raw, extracted, summarized} × retrieval {cosine, bm25} = 6 configs, on Bundled Web Shopping + Progressive Web Search. Do NOT implement hierarchical/structured strategies or hybrid+rerank retrieval in this plan — those are Phase A-later / Phase B per spec.
- Do not use amem/mem0/letta/mirix/lightmem adapters for the controlled grid. (spec: Implementation chassis)
- Use Memory Probe's exact extraction/conflict-resolution prompts (Appendix C.1/C.2) and summarization prompt (Appendix C.3) verbatim, ported from `docs/memory-probe-main/strategies/extracted_facts.py` and `summarized_episodes.py`, for cross-paper fidelity. (spec: Write strategies)
- Retrieval top_k defaults to 5, matching Memory Probe. (spec: Retrieval methods)

---

## File Structure

```
agentic-memory-probe/
├── pyproject.toml
├── uv.lock
├── third_party/
│   └── MemoryArena/                 # vendored source, see PROVENANCE.md
├── configs/
│   ├── base.yaml                    # shared model/embedding/k/task-list settings
│   └── grid/
│       ├── raw_cosine.yaml, raw_bm25.yaml
│       ├── extracted_cosine.yaml, extracted_bm25.yaml
│       └── summarized_cosine.yaml, summarized_bm25.yaml
├── src/
│   ├── write_strategies/
│   │   ├── base.py                  # BaseStrategy (ported)
│   │   ├── raw.py                   # RawChunkStrategy
│   │   ├── extracted_facts.py       # ExtractedFactsStrategy + prompts
│   │   └── summarized_episodes.py   # SummarizedEpisodesStrategy + prompt
│   ├── retrieval/
│   │   ├── store.py                 # MemoryStore (ported, cosine retrieval)
│   │   └── bm25_retriever.py        # BM25Retriever (ported)
│   ├── adapters/
│   │   ├── pluggable_memory_system.py  # PluggableMemorySystem (MemoryArena interface)
│   │   ├── register.py              # patches MEMORY_FACTORIES
│   │   └── README.md                # documents the real MemoryArena interface
│   └── runner.py                    # loads grid config, invokes run_shopping/run_search
├── scripts/
│   ├── run_all.sh
│   └── aggregate_results.py
├── tests/
│   ├── write_strategies/
│   ├── retrieval/
│   └── adapters/
└── results/
    └── <run_id>_<timestamp>/
        ├── config_used.yaml
        ├── seed.txt
        ├── git_commit.txt
        └── raw_output.json
```

---

### Task 1: Repo scaffold + uv project

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `.gitignore`
- Test: none (scaffolding task)

**Interfaces:**
- Produces: a `uv`-managed project other tasks install into.

- [ ] **Step 1: Initialize uv in the existing repo root**

```bash
uv init --name agentic-memory-probe --python 3.10
```

(Run from `C:\Users\sangh\Desktop\Coding\agentic-memory-probe`, the existing
repo root — do not create a nested project directory.)

- [ ] **Step 2: Add core dependencies**

```bash
uv add numpy rank_bm25 openai pyyaml requests fastapi uvicorn pytest
```

- [ ] **Step 3: Write `README.md`**

```markdown
# MemoryArena Extension Study

Research question: does retrieval method still dominate write strategy in
agentic, multi-session task completion (unlike Memory Probe's QA finding)?

## Reproduce (Phase A)

    uv sync
    bash scripts/run_all.sh
```

- [ ] **Step 4: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
results/
third_party/MemoryArena/data/
.env
```

- [ ] **Step 5: Commit**

```bash
git init
git add pyproject.toml uv.lock README.md .gitignore
git commit -m "chore: scaffold agentic-memory-probe uv project"
```

---

### Task 2: Vendor MemoryArena as a tracked copy + document its real interface

**Files:**
- Create: `third_party/MemoryArena/` (copied from `docs/MemoryArena-main`, tracked directly in git — not a submodule)
- Create: `third_party/MemoryArena/PROVENANCE.md`
- Create: `src/adapters/README.md`
- Test: none (this task documents an external interface — verification is Step 3)

**Interfaces:**
- Produces: `third_party/MemoryArena/memory/server.py` module importable as
  `third_party.MemoryArena.memory.server`, exposing `MEMORY_FACTORIES: Dict[str, Callable]`.
- Produces: documented contract every memory system class must satisfy:
  `add_chunk(self, chunk: str) -> Any` and `wrap_user_prompt(self, prompt: str) -> str`.

- [ ] **Step 1: Copy MemoryArena into the repo and record its provenance**

Vendor the code directly (tracked in our git history, not a submodule) so a
clone-and-go reproduction never depends on the upstream repo staying
reachable. Source URL confirmed with the user:
`https://github.com/ZexueHe/MemoryArena`.

```bash
mkdir -p third_party
cp -r "docs/MemoryArena-main" third_party/MemoryArena
rm -rf third_party/MemoryArena/data   # large/generated data, not source code
```

Write `third_party/MemoryArena/PROVENANCE.md`:

```markdown
# Provenance

Vendored from https://github.com/ZexueHe/MemoryArena on 2026-07-16.
Paper: MemoryArena: Benchmarking Agent Memory in Interdependent Multi-Session
Agentic Tasks (arXiv:2602.16313).

This is an unmodified copy of the upstream source at the above date, used as
a fixed chassis for the write-strategy/retrieval-method ablation described in
`docs/001-initial-spec.md`. Our own additions live under `src/adapters/` and
`src/write_strategies/` in the repo root, not inside this directory. If
upstream MemoryArena is updated, re-copy deliberately and update this file's
date — do not hand-edit files in this directory except via the registration
shim in `src/adapters/register.py`, which patches `MEMORY_FACTORIES` at
runtime without touching vendored source.
```

- [ ] **Step 2: Write `src/adapters/README.md` documenting the real interface**

```markdown
# MemoryArena memory-system interface (verified against third_party/MemoryArena)

Any memory system is a plain Python class (no ABC) registered by name in
`memory/server.py`'s `MEMORY_FACTORIES: Dict[str, Callable[..., Any]]`. It must
implement:

    def add_chunk(self, chunk: str) -> Any
    def wrap_user_prompt(self, prompt: str) -> str

`memory/server.py` is a FastAPI app; `memory/client.py`'s `MemoryClient` talks
to it over HTTP:

    class MemoryClient:
        def __init__(self, user_id: str, memory_system_name: str = "mirix",
                     base_url: str = "http://0.0.0.0:8000", ...)
        def add(self, chunk: str) -> dict            # POST /memory/add
        def wrap_user_prompt(self, question: str) -> str  # POST /memory/wrap_user_prompt

Agent-side call flow (`run_shopping.py::run_episode`, `agent/webshop.py`):
on turn 1, `memory.wrap_user_prompt(observation)` injects retrieved context
into the prompt; after each turn (or at episode end), `memory.add(entry)`
writes a formatted Step/Instruction/Action/Observation/Done chunk.

Reference (simplest existing implementation, our template):
`third_party/MemoryArena/memory/memory_systems/rag.py` — `RAGMemorySystem`.
```

- [ ] **Step 3: Verify the vendored copy resolves and the reference class imports**

```bash
cd third_party/MemoryArena
python -c "from memory.memory_systems.rag import RAGMemorySystem; print(RAGMemorySystem)"
```

Expected: prints the class, no ImportError. If MemoryArena's own deps aren't
installed yet, `pip install -r memory/requirements.txt` first inside a venv
scoped to that check — this does not need to share our `uv` env yet.

- [ ] **Step 4: Commit**

```bash
git add third_party/MemoryArena src/adapters/README.md
git commit -m "chore: vendor MemoryArena source (see PROVENANCE.md), document memory-system interface"
```

---

### Task 3: Port `MemoryStore` (cosine retrieval chassis)

**Files:**
- Create: `src/retrieval/store.py`
- Test: `tests/retrieval/test_store.py`

**Interfaces:**
- Consumes: nothing (base layer).
- Produces:
  ```python
  class MemoryEntry:
      id: str; content: str; metadata: dict; embedding: list[float] | None

  class MemoryStore:
      def __init__(self) -> None: ...
      def add(self, content: str, metadata: dict | None = None,
              source_session: str | None = None, source_turns: list | None = None,
              strategy: str | None = None, embedding: list[float] | None = None) -> str: ...
      def add_batch(self, contents: list[str], **shared_kwargs) -> list[str]: ...
      def retrieve(self, query: str, top_k: int = 5) -> list[dict]: ...
      def get_all(self) -> list[MemoryEntry]: ...
      def size(self) -> int: ...
      def clear(self) -> None: ...
  ```
  Every write strategy and the BM25 retriever in later tasks take a `MemoryStore` instance in their constructor.

- [ ] **Step 1: Write the failing test**

```python
# tests/retrieval/test_store.py
from src.retrieval.store import MemoryStore

def test_add_and_retrieve_returns_added_content():
    store = MemoryStore()
    store.add("The cat sat on the mat.")
    store.add("Paris is the capital of France.")
    results = store.retrieve("What is the capital of France?", top_k=1)
    assert len(results) == 1
    assert "France" in results[0]["entry"].content

def test_size_and_clear():
    store = MemoryStore()
    store.add("a"); store.add("b")
    assert store.size() == 2
    store.clear()
    assert store.size() == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/retrieval/test_store.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.retrieval.store'`

- [ ] **Step 3: Port `MemoryStore` from `docs/memory-probe-main/memory_store.py`**

Copy `docs/memory-probe-main/memory_store.py` to `src/retrieval/store.py`,
adjusting only the import path for the embedding client to
`src.llm_client` (added in Task 4a below) instead of Memory Probe's
`llm_client.py`. Keep `add`, `add_batch`, `retrieve`, `get_all`, `size`,
`clear`, `stats`, `to_dict`/`load_dict`/`save_json`/`load_json` signatures
identical to the source file — these are load-bearing for Task 5/6/7.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/retrieval/test_store.py -v`
Expected: PASS (2 passed) — requires `OPENAI_API_KEY` env var set for the
embedding call; if unset, the test should skip with a clear message rather
than fail opaquely — add:

```python
import os, pytest
pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
```

at the top of the test file.

- [ ] **Step 5: Commit**

```bash
git add src/retrieval/store.py tests/retrieval/test_store.py
git commit -m "feat: port MemoryStore cosine-retrieval chassis from Memory Probe"
```

---

### Task 4: Port BM25 retriever

**Files:**
- Create: `src/retrieval/bm25_retriever.py`
- Test: `tests/retrieval/test_bm25_retriever.py`

**Interfaces:**
- Consumes: `MemoryStore` from Task 3 (`src.retrieval.store.MemoryStore`).
- Produces:
  ```python
  class BM25Retriever:
      def __init__(self, store: MemoryStore) -> None: ...
      def retrieve(self, query: str, top_k: int = 5) -> list[dict]: ...
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/retrieval/test_bm25_retriever.py
from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever

def test_bm25_retrieve_ranks_keyword_match_first():
    store = MemoryStore()
    store.add("The quick brown fox jumps over the lazy dog.")
    store.add("Stock prices rose sharply after the earnings report.")
    retriever = BM25Retriever(store)
    results = retriever.retrieve("earnings report stock", top_k=1)
    assert len(results) == 1
    assert "earnings" in results[0]["entry"].content.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/retrieval/test_bm25_retriever.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.retrieval.bm25_retriever'`

- [ ] **Step 3: Port from `docs/memory-probe-main/retrieval/bm25_retriever.py`**

Copy the file to `src/retrieval/bm25_retriever.py` verbatim, updating only
the import of `MemoryStore` to `from src.retrieval.store import MemoryStore`.
Keep the `rank_bm25.BM25Okapi`-based implementation unchanged.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/retrieval/test_bm25_retriever.py -v`
Expected: PASS (1 passed) — no API key needed, BM25 is lexical-only.

- [ ] **Step 5: Commit**

```bash
git add src/retrieval/bm25_retriever.py tests/retrieval/test_bm25_retriever.py
git commit -m "feat: port BM25Retriever from Memory Probe"
```

---

### Task 5: Port write strategies (raw, extracted, summarized)

**Files:**
- Create: `src/write_strategies/base.py`
- Create: `src/write_strategies/raw.py`
- Create: `src/write_strategies/extracted_facts.py`
- Create: `src/write_strategies/summarized_episodes.py`
- Test: `tests/write_strategies/test_raw.py`
- Test: `tests/write_strategies/test_extracted_facts.py`
- Test: `tests/write_strategies/test_summarized_episodes.py`

**Interfaces:**
- Consumes: `MemoryStore` from Task 3.
- Produces:
  ```python
  class BaseStrategy(ABC):
      name: str = "base"
      def __init__(self, store: MemoryStore): ...
      @abstractmethod
      def ingest_session(self, session_text: str) -> list[str]: ...
      def retrieve(self, query: str, top_k: int = 5) -> list[dict]: ...

  class RawChunkStrategy(BaseStrategy):
      name = "raw"

  class ExtractedFactsStrategy(BaseStrategy):
      name = "extracted"

  class SummarizedEpisodesStrategy(BaseStrategy):
      name = "summarized"
  ```
  All three take a single `session_text: str` argument to `ingest_session` (adapted
  from Memory Probe's `Session` object, since MemoryArena chunks arrive as plain
  formatted strings via `add_chunk(chunk: str)`, not structured `Session` objects).

- [ ] **Step 1: Write the failing tests**

```python
# tests/write_strategies/test_raw.py
from src.retrieval.store import MemoryStore
from src.write_strategies.raw import RawChunkStrategy

def test_raw_ingest_stores_chunk_unmodified():
    store = MemoryStore()
    strategy = RawChunkStrategy(store)
    ids = strategy.ingest_session("Step 1: searched for 'red shoes'. Action: search[red shoes].")
    assert len(ids) == 1
    assert store.get_all()[0].content == "Step 1: searched for 'red shoes'. Action: search[red shoes]."
```

```python
# tests/write_strategies/test_extracted_facts.py
from src.retrieval.store import MemoryStore
from src.write_strategies.extracted_facts import ExtractedFactsStrategy, EXTRACTION_PROMPT

def test_extraction_prompt_matches_memory_probe_source():
    assert "memory extraction agent" in EXTRACTION_PROMPT
    assert "Extract ALL important facts" in EXTRACTION_PROMPT

def test_extracted_ingest_returns_one_id_per_fact(monkeypatch):
    store = MemoryStore()
    strategy = ExtractedFactsStrategy(store)
    monkeypatch.setattr(strategy, "_extract_facts", lambda session_text: [
        {"fact": "User searched for red shoes.", "type": "event"},
        {"fact": "User prefers size 9.", "type": "preference"},
    ])
    ids = strategy.ingest_session("Step 1: ...")
    assert len(ids) == 2
```

```python
# tests/write_strategies/test_summarized_episodes.py
from src.retrieval.store import MemoryStore
from src.write_strategies.summarized_episodes import SummarizedEpisodesStrategy, SUMMARY_PROMPT

def test_summary_prompt_matches_memory_probe_source():
    assert "memory summarization agent" in SUMMARY_PROMPT

def test_summarized_ingest_returns_single_entry(monkeypatch):
    store = MemoryStore()
    strategy = SummarizedEpisodesStrategy(store)
    monkeypatch.setattr(strategy, "_summarize", lambda session_text: "User searched for red shoes, size 9.")
    ids = strategy.ingest_session("Step 1: ...")
    assert len(ids) == 1
    assert store.get_all()[0].content == "User searched for red shoes, size 9."
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/write_strategies/ -v`
Expected: FAIL — modules don't exist yet.

- [ ] **Step 3: Write `src/write_strategies/base.py`**

```python
from abc import ABC, abstractmethod
from src.retrieval.store import MemoryStore

class BaseStrategy(ABC):
    name: str = "base"

    def __init__(self, store: MemoryStore):
        self.store = store

    @abstractmethod
    def ingest_session(self, session_text: str) -> list[str]:
        ...

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        return self.store.retrieve(query, top_k=top_k)
```

- [ ] **Step 4: Write `src/write_strategies/raw.py`**

```python
from src.write_strategies.base import BaseStrategy

class RawChunkStrategy(BaseStrategy):
    name = "raw"

    def ingest_session(self, session_text: str) -> list[str]:
        entry_id = self.store.add(session_text, strategy=self.name)
        return [entry_id]
```

- [ ] **Step 5: Write `src/write_strategies/extracted_facts.py`**

Port `EXTRACTION_PROMPT` and `CONFLICT_RESOLUTION_PROMPT` verbatim from
`docs/memory-probe-main/strategies/extracted_facts.py`, and adapt
`ingest_session` to accept a plain `session_text: str` instead of a `Session`
object:

```python
from src.write_strategies.base import BaseStrategy
from src.llm_client import llm_call_json  # ported alongside store.py in Task 3

EXTRACTION_PROMPT = """You are a memory extraction agent. Given a conversation \
session between two people, extract ALL important facts, events, preferences, \
and details mentioned. For each fact, provide: "fact": ..., "speakers": ..., \
"type": One of [event, preference, relationship, plan, personal_detail, opinion]. \
Conversation: {conversation}. Return a JSON object with key "facts" containing \
a list of these fact objects. Extract every meaningful piece of information. \
Be thorough — missing a fact means it's lost forever."""
# Copy CONFLICT_RESOLUTION_PROMPT verbatim from the source file here too.

SIMILARITY_THRESHOLD = 0.7
CONFLICT_TOP_K = 3

class ExtractedFactsStrategy(BaseStrategy):
    name = "extracted"

    def ingest_session(self, session_text: str) -> list[str]:
        facts = self._extract_facts(session_text)
        ids = []
        for fact in facts:
            ids.append(self.store.add(fact["fact"], metadata={"type": fact.get("type")}, strategy=self.name))
        return ids

    def _extract_facts(self, session_text: str) -> list[dict]:
        response = llm_call_json(EXTRACTION_PROMPT.format(conversation=session_text))
        return response.get("facts", [])
```

- [ ] **Step 6: Write `src/write_strategies/summarized_episodes.py`**

Port `SUMMARY_PROMPT` verbatim from
`docs/memory-probe-main/strategies/summarized_episodes.py`:

```python
from src.write_strategies.base import BaseStrategy
from src.llm_client import llm_call

SUMMARY_PROMPT = """You are a memory summarization agent. Summarize the \
following conversation session into a detailed but concise summary. Your \
summary MUST capture: 1. All key events... 2. Any plans, commitments... \
3. Preferences, opinions... 4. Temporal markers... 5. Any references to \
previous conversations... Write the summary as a coherent paragraph. Include \
speaker names. Do NOT omit details. Conversation: {conversation}"""

class SummarizedEpisodesStrategy(BaseStrategy):
    name = "summarized"

    def ingest_session(self, session_text: str) -> list[str]:
        summary = self._summarize(session_text)
        entry_id = self.store.add(summary, strategy=self.name)
        return [entry_id]

    def _summarize(self, session_text: str) -> str:
        return llm_call(SUMMARY_PROMPT.format(conversation=session_text))
```

Before writing Steps 5-6, open `docs/memory-probe-main/strategies/extracted_facts.py`
and `summarized_episodes.py` and copy the exact full prompt text (the text
above is abbreviated with `...` and MUST be replaced with the verbatim
prompt strings from the source files, per the spec's fidelity requirement).

- [ ] **Step 7: Run tests to verify they pass**

Run: `uv run pytest tests/write_strategies/ -v`
Expected: PASS (6 passed)

- [ ] **Step 8: Commit**

```bash
git add src/write_strategies/ tests/write_strategies/
git commit -m "feat: port raw/extracted/summarized write strategies from Memory Probe"
```

---

### Task 6: `src/llm_client.py` (embedding + LLM call helpers)

**Files:**
- Create: `src/llm_client.py`
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Consumes: nothing (leaf utility); required by Tasks 3, 5.
- Produces:
  ```python
  def get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]: ...
  def llm_call(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> str: ...
  def llm_call_json(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0) -> dict: ...
  ```
  `temperature` must be a required, logged parameter everywhere it's called (spec: fix and log seeds/temperature) — not a silently-defaulted constant buried in call sites.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_llm_client.py
import os, pytest
from src.llm_client import llm_call_json

pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")

def test_llm_call_json_returns_parsed_dict():
    result = llm_call_json('Return exactly this JSON: {"ok": true}')
    assert result == {"ok": True}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_llm_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.llm_client'`

- [ ] **Step 3: Port from `docs/memory-probe-main/llm_client.py`**

Copy the file to `src/llm_client.py`, keeping `get_embedding`, `llm_call`,
and `llm_call_json` signatures. Read the source file first to match its
actual retry/error-handling behavior rather than reimplementing from
scratch.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_llm_client.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/llm_client.py tests/test_llm_client.py
git commit -m "feat: port llm_client embedding/completion helpers from Memory Probe"
```

---

### Task 7: `PluggableMemorySystem` adapter (satisfies MemoryArena's interface)

**Files:**
- Create: `src/adapters/pluggable_memory_system.py`
- Test: `tests/adapters/test_pluggable_memory_system.py`

**Interfaces:**
- Consumes: `MemoryStore` (Task 3), `BM25Retriever` (Task 4),
  `RawChunkStrategy`/`ExtractedFactsStrategy`/`SummarizedEpisodesStrategy` (Task 5).
- Produces:
  ```python
  class PluggableMemorySystem:
      def __init__(self, write_strategy: str, retrieval_method: str,
                   top_k: int = 5, user_id: str | None = None) -> None: ...
      def add_chunk(self, chunk: str) -> None: ...       # MemoryArena-required
      def wrap_user_prompt(self, prompt: str) -> str: ... # MemoryArena-required
  ```
  `write_strategy` must be one of `"raw" | "extracted" | "summarized"`;
  `retrieval_method` must be one of `"cosine" | "bm25"`. Invalid values raise
  `ValueError` immediately in `__init__` (fail fast — this is a boundary
  where bad config strings are genuine external input).

- [ ] **Step 1: Write the failing test**

```python
# tests/adapters/test_pluggable_memory_system.py
import pytest
from src.adapters.pluggable_memory_system import PluggableMemorySystem

def test_rejects_unknown_write_strategy():
    with pytest.raises(ValueError):
        PluggableMemorySystem(write_strategy="nonexistent", retrieval_method="cosine")

def test_rejects_unknown_retrieval_method():
    with pytest.raises(ValueError):
        PluggableMemorySystem(write_strategy="raw", retrieval_method="nonexistent")

def test_add_chunk_and_wrap_user_prompt_raw_bm25():
    system = PluggableMemorySystem(write_strategy="raw", retrieval_method="bm25")
    system.add_chunk("Step 1: searched for 'wireless mouse'. Action: search[wireless mouse].")
    wrapped = system.wrap_user_prompt("What did I search for?")
    assert "wireless mouse" in wrapped
    assert "User: What did I search for?" in wrapped
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/adapters/test_pluggable_memory_system.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement**

```python
from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.write_strategies.raw import RawChunkStrategy
from src.write_strategies.extracted_facts import ExtractedFactsStrategy
from src.write_strategies.summarized_episodes import SummarizedEpisodesStrategy

_STRATEGIES = {
    "raw": RawChunkStrategy,
    "extracted": ExtractedFactsStrategy,
    "summarized": SummarizedEpisodesStrategy,
}

class PluggableMemorySystem:
    def __init__(self, write_strategy: str, retrieval_method: str,
                 top_k: int = 5, user_id: str | None = None):
        if write_strategy not in _STRATEGIES:
            raise ValueError(f"Unknown write_strategy: {write_strategy!r}, expected one of {list(_STRATEGIES)}")
        if retrieval_method not in ("cosine", "bm25"):
            raise ValueError(f"Unknown retrieval_method: {retrieval_method!r}, expected 'cosine' or 'bm25'")
        self.top_k = top_k
        self.user_id = user_id
        self.store = MemoryStore()
        self.strategy = _STRATEGIES[write_strategy](self.store)
        self.retrieval_method = retrieval_method
        self.bm25 = BM25Retriever(self.store) if retrieval_method == "bm25" else None

    def add_chunk(self, chunk: str) -> None:
        self.strategy.ingest_session(chunk)

    def _retrieve(self, query: str) -> list[dict]:
        if self.retrieval_method == "cosine":
            return self.store.retrieve(query, top_k=self.top_k)
        return self.bm25.retrieve(query, top_k=self.top_k)

    def wrap_user_prompt(self, prompt: str) -> str:
        if self.store.size() == 0:
            return f"User: {prompt}"
        retrieved = self._retrieve(prompt)
        context = "\n".join(r["entry"].content for r in retrieved)
        return f"<memory_context>\n{context}\n</memory_context>\nUser: {prompt}"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/adapters/test_pluggable_memory_system.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/adapters/pluggable_memory_system.py tests/adapters/test_pluggable_memory_system.py
git commit -m "feat: add PluggableMemorySystem adapter satisfying MemoryArena interface"
```

---

### Task 8: Registration shim (`MEMORY_FACTORIES` patch)

**Files:**
- Create: `src/adapters/register.py`
- Test: `tests/adapters/test_register.py`

**Interfaces:**
- Consumes: `PluggableMemorySystem` (Task 7); `third_party.MemoryArena.memory.server.MEMORY_FACTORIES` (Task 2).
- Produces: `register_grid_systems() -> None`, which, once called, makes
  6 new names (`"raw_cosine"`, `"raw_bm25"`, `"extracted_cosine"`,
  `"extracted_bm25"`, `"summarized_cosine"`, `"summarized_bm25"`) resolvable
  in MemoryArena's `MEMORY_FACTORIES`, importable by `memory/server.py` when
  it starts up.

- [ ] **Step 1: Write the failing test**

```python
# tests/adapters/test_register.py
import sys
sys.path.insert(0, "third_party/MemoryArena")
from src.adapters.register import register_grid_systems, GRID_SYSTEM_NAMES

def test_register_adds_all_six_grid_systems():
    from memory.server import MEMORY_FACTORIES
    register_grid_systems()
    for name in GRID_SYSTEM_NAMES:
        assert name in MEMORY_FACTORIES

def test_registered_factory_constructs_pluggable_memory_system():
    from memory.server import MEMORY_FACTORIES
    register_grid_systems()
    system = MEMORY_FACTORIES["raw_bm25"]()
    system.add_chunk("hello")
    assert system.wrap_user_prompt("what did I say?") != "User: what did I say?"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/adapters/test_register.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement**

```python
from src.adapters.pluggable_memory_system import PluggableMemorySystem

GRID_SYSTEM_NAMES = [
    "raw_cosine", "raw_bm25",
    "extracted_cosine", "extracted_bm25",
    "summarized_cosine", "summarized_bm25",
]

def _make_factory(write_strategy: str, retrieval_method: str):
    def factory(**kwargs):
        return PluggableMemorySystem(write_strategy=write_strategy, retrieval_method=retrieval_method, **kwargs)
    return factory

def register_grid_systems() -> None:
    from memory.server import MEMORY_FACTORIES
    for name in GRID_SYSTEM_NAMES:
        write_strategy, retrieval_method = name.rsplit("_", 1)
        MEMORY_FACTORIES[name] = _make_factory(write_strategy, retrieval_method)
```

Note: `third_party/MemoryArena` must be on `sys.path` before `memory.server`
is importable — the real entrypoint (Task 9's `runner.py`) inserts it before
importing `memory.server`, matching how MemoryArena's own `memory/server.py`
is normally launched from its own repo root.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/adapters/test_register.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/adapters/register.py tests/adapters/test_register.py
git commit -m "feat: register grid memory systems into MemoryArena's MEMORY_FACTORIES"
```

---

### Task 9: Grid configs (6 write×retrieval combos × 2 tasks)

**Files:**
- Create: `configs/base.yaml`
- Create: `configs/grid/raw_cosine.yaml`, `raw_bm25.yaml`, `extracted_cosine.yaml`,
  `extracted_bm25.yaml`, `summarized_cosine.yaml`, `summarized_bm25.yaml`
- Create: `scripts/generate_memoryarena_configs.py` (renders MemoryArena-format
  JSON configs for `run_shopping.py`/`run_search.py` from the 6 grid YAMLs)
- Test: `tests/scripts/test_generate_memoryarena_configs.py`

**Interfaces:**
- Consumes: `GRID_SYSTEM_NAMES` (Task 8) as the valid `memory_system_name` values.
- Produces: JSON files at `third_party/MemoryArena/configs/web_shopping_configs/<name>.json`
  and `third_party/MemoryArena/configs/web_search_configs/<name>.json`, matching
  the schema documented in `docs/MemoryArena-main/setup_web_shopping.md` (the
  `agent`/`memory`/`env`/`task_specific`/`output` keys).

- [ ] **Step 1: Write `configs/base.yaml`**

```yaml
agent:
  model_name: gpt-5-mini
  backend: openai
  api_key_env: OPENAI_API_KEY
retrieval_top_k: 5
seed: 42
tasks:
  - name: shopping
    env_name: webshop
    task_category: all
    task_file_limit: -1
  - name: search
    env_name: browsecomp-plus
```

- [ ] **Step 2: Write the six `configs/grid/*.yaml` files**, e.g. `configs/grid/raw_cosine.yaml`:

```yaml
write_strategy: raw
retrieval_method: cosine
memory_system_name: raw_cosine
```

(repeat for the other 5 combinations, substituting `write_strategy`,
`retrieval_method`, `memory_system_name` accordingly)

- [ ] **Step 3: Write the failing test for the generator script**

```python
# tests/scripts/test_generate_memoryarena_configs.py
import json, yaml
from scripts.generate_memoryarena_configs import render_shopping_config

def test_render_shopping_config_uses_grid_memory_system_name(tmp_path):
    base = yaml.safe_load(open("configs/base.yaml"))
    grid = yaml.safe_load(open("configs/grid/raw_cosine.yaml"))
    config = render_shopping_config(base, grid)
    assert config["memory"]["memory_system_name"] == "raw_cosine"
    assert config["agent"]["model_name"] == "gpt-5-mini"
    assert config["task_specific"]["task_category"] == "all"
```

- [ ] **Step 4: Run test to verify it fails**

Run: `uv run pytest tests/scripts/test_generate_memoryarena_configs.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 5: Implement `scripts/generate_memoryarena_configs.py`**

```python
import json, yaml
from pathlib import Path

def render_shopping_config(base: dict, grid: dict) -> dict:
    return {
        "agent": {"model_name": base["agent"]["model_name"], "backend": base["agent"]["backend"]},
        "memory": {
            "use_step_memory": False,
            "memory_system_name": grid["memory_system_name"],
            "server_url": "http://0.0.0.0:8000",
        },
        "env": {
            "env_name": "webshop",
            "env_server_url": "http://0.0.0.0:8005",
            "env_config": {"bootstrap_upstream_env": True, "action_format": "react"},
        },
        "task_specific": {
            "task_category": base["tasks"][0]["task_category"],
            "task_file_limit": base["tasks"][0]["task_file_limit"],
            "max_steps": 25,
            "split_steps": True,
            "resume": True,
        },
        "output": {"output_dir": "results/shopping"},
    }

def render_search_config(base: dict, grid: dict) -> dict:
    return {
        "agent": {"model_name": base["agent"]["model_name"], "backend": base["agent"]["backend"]},
        "memory": {
            "use_step_memory": True,
            "memory_system_name": grid["memory_system_name"],
            "server_url": "http://0.0.0.0:8000",
        },
        "env": {"env_name": "browsecomp-plus", "env_server_url": "http://0.0.0.0:8001"},
        "task_specific": {"query_ids": "all"},
        "output": {"output_dir": "results/search"},
    }

def main():
    base = yaml.safe_load(open("configs/base.yaml"))
    grid_dir = Path("configs/grid")
    shopping_out = Path("third_party/MemoryArena/configs/web_shopping_configs")
    search_out = Path("third_party/MemoryArena/configs/web_search_configs")
    shopping_out.mkdir(parents=True, exist_ok=True)
    search_out.mkdir(parents=True, exist_ok=True)
    for grid_file in grid_dir.glob("*.yaml"):
        grid = yaml.safe_load(open(grid_file))
        name = grid["memory_system_name"]
        json.dump(render_shopping_config(base, grid), open(shopping_out / f"{name}.json", "w"), indent=2)
        json.dump(render_search_config(base, grid), open(search_out / f"{name}.json", "w"), indent=2)

if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run test to verify it passes**

Run: `uv run pytest tests/scripts/test_generate_memoryarena_configs.py -v`
Expected: PASS (1 passed)

- [ ] **Step 7: Commit**

```bash
git add configs/ scripts/generate_memoryarena_configs.py tests/scripts/
git commit -m "feat: generate MemoryArena-format configs for the 6-config Phase A grid"
```

---

### Task 10: `runner.py` — end-to-end run with reproducibility metadata

**Files:**
- Create: `src/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `register_grid_systems()` (Task 8), generated JSON configs (Task 9).
- Produces:
  ```python
  def make_run_dir(run_id: str) -> Path: ...  # results/<run_id>_<timestamp>/
  def snapshot_run_metadata(run_dir: Path, config_path: str, seed: int) -> None: ...
  def run_grid_config(task: str, memory_system_name: str, seed: int) -> Path: ...
  ```
  `run_grid_config` writes `config_used.yaml`, `seed.txt`, `git_commit.txt`
  into the run dir before invoking MemoryArena's `run_shopping.py` /
  `run_search.py` as a subprocess against the matching generated JSON config,
  and copies that subprocess's `summary.json`/`results_summary.json` into the
  run dir as `raw_output.json`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_runner.py
from pathlib import Path
from src.runner import make_run_dir, snapshot_run_metadata

def test_make_run_dir_is_unique_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dir1 = make_run_dir("raw_cosine_shopping")
    dir2 = make_run_dir("raw_cosine_shopping")
    assert dir1 != dir2
    assert dir1.exists() and dir2.exists()

def test_snapshot_run_metadata_writes_seed_and_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("configs/grid").mkdir(parents=True)
    Path("configs/grid/raw_cosine.yaml").write_text("write_strategy: raw\nretrieval_method: cosine\n")
    run_dir = make_run_dir("raw_cosine_shopping")
    snapshot_run_metadata(run_dir, "configs/grid/raw_cosine.yaml", seed=42)
    assert (run_dir / "seed.txt").read_text().strip() == "42"
    assert "write_strategy: raw" in (run_dir / "config_used.yaml").read_text()
    assert (run_dir / "git_commit.txt").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_runner.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement**

```python
import shutil, subprocess
from pathlib import Path

def make_run_dir(run_id: str) -> Path:
    import time
    timestamp = str(int(time.time() * 1000))
    run_dir = Path("results") / f"{run_id}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir

def snapshot_run_metadata(run_dir: Path, config_path: str, seed: int) -> None:
    shutil.copy(config_path, run_dir / "config_used.yaml")
    (run_dir / "seed.txt").write_text(str(seed))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (run_dir / "git_commit.txt").write_text(commit or "unknown")

def run_grid_config(task: str, memory_system_name: str, seed: int) -> Path:
    run_id = f"{memory_system_name}_{task}"
    run_dir = make_run_dir(run_id)
    grid_config_path = f"configs/grid/{memory_system_name}.yaml"
    snapshot_run_metadata(run_dir, grid_config_path, seed)

    entrypoint = "run_shopping.py" if task == "shopping" else "run_search.py"
    config_dir = "web_shopping_configs" if task == "shopping" else "web_search_configs"
    subprocess.run(
        ["python", entrypoint, "--config", f"configs/{config_dir}/{memory_system_name}.json"],
        cwd="third_party/MemoryArena", check=True,
    )
    summary_name = "summary.json" if task == "shopping" else "results_summary.json"
    ma_output_dir = "results/shopping" if task == "shopping" else "results/search"
    shutil.copy(Path("third_party/MemoryArena") / ma_output_dir / summary_name, run_dir / "raw_output.json")
    return run_dir
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_runner.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/runner.py tests/test_runner.py
git commit -m "feat: add runner with per-run config/seed/git-commit snapshotting"
```

---

### Task 11: `scripts/run_all.sh` + `scripts/aggregate_results.py`

**Files:**
- Create: `scripts/run_all.sh`
- Create: `scripts/aggregate_results.py`
- Test: `tests/scripts/test_aggregate_results.py`

**Interfaces:**
- Consumes: `results/<run_id>_<timestamp>/raw_output.json` files (Task 10 output).
- Produces: `aggregate(results_root: str) -> list[dict]`, one row per run with
  `{run_id, memory_system_name, write_strategy, retrieval_method, task, num_task_success, num_tasks, timestamp}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/scripts/test_aggregate_results.py
import json
from pathlib import Path
from scripts.aggregate_results import aggregate

def test_aggregate_reads_all_run_dirs(tmp_path):
    run_dir = tmp_path / "raw_cosine_shopping_1000"
    run_dir.mkdir()
    (run_dir / "raw_output.json").write_text(json.dumps({"num_tasks": 10, "num_task_success": 6}))
    (run_dir / "config_used.yaml").write_text("write_strategy: raw\nretrieval_method: cosine\n")
    rows = aggregate(str(tmp_path))
    assert len(rows) == 1
    assert rows[0]["num_task_success"] == 6
    assert rows[0]["write_strategy"] == "raw"
    assert rows[0]["retrieval_method"] == "cosine"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/scripts/test_aggregate_results.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement `scripts/aggregate_results.py`**

```python
import json, yaml
from pathlib import Path

def aggregate(results_root: str) -> list[dict]:
    rows = []
    for run_dir in sorted(Path(results_root).iterdir()):
        raw_output_path = run_dir / "raw_output.json"
        config_path = run_dir / "config_used.yaml"
        if not raw_output_path.exists() or not config_path.exists():
            continue
        raw_output = json.load(open(raw_output_path))
        config = yaml.safe_load(open(config_path))
        rows.append({
            "run_id": run_dir.name,
            "write_strategy": config.get("write_strategy"),
            "retrieval_method": config.get("retrieval_method"),
            "num_tasks": raw_output.get("num_tasks"),
            "num_task_success": raw_output.get("num_task_success"),
        })
    return rows

if __name__ == "__main__":
    import sys
    rows = aggregate(sys.argv[1] if len(sys.argv) > 1 else "results")
    json.dump(rows, open("results/aggregated.json", "w"), indent=2)
    print(f"Aggregated {len(rows)} runs into results/aggregated.json")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/scripts/test_aggregate_results.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Write `scripts/run_all.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
SEED=42
uv run python scripts/generate_memoryarena_configs.py

for memory_system_name in raw_cosine raw_bm25 extracted_cosine extracted_bm25 summarized_cosine summarized_bm25; do
  for task in shopping search; do
    uv run python -c "
from src.adapters.register import register_grid_systems
from src.runner import run_grid_config
register_grid_systems()
run_grid_config('$task', '$memory_system_name', seed=$SEED)
"
  done
done

uv run python scripts/aggregate_results.py results
```

- [ ] **Step 6: Commit**

```bash
git add scripts/run_all.sh scripts/aggregate_results.py tests/scripts/test_aggregate_results.py
git commit -m "feat: add run_all.sh grid driver and results aggregation script"
```

---

### Task 12: Manual environment setup (data downloads, servers) — not code, verify by hand

**Files:** none (infra prerequisites, exact steps only)

This task has no automated test — it is external infrastructure MemoryArena
requires that no amount of our code can substitute for. Do NOT skip it: Tasks
9-11 will fail at runtime without it.

- [x] **Step 1: Install MemoryArena's own dependencies** (done — see notes)

MemoryArena's pinned requirements (`memory/requirements.txt`, torch/mirix/mem0ai/
letta-client/faiss-cpu/langchain stack, and `env/env_systems/web_shopping_env/
requirements-shopping.txt`, torch==1.11.0/spacy==3.3.0/pydantic==2.5.3/etc.)
predate Python 3.11 and pydantic v2 and cannot install as pinned. What actually
worked, in a **separate venv scoped to MemoryArena** (not the project's own
`uv` env, to avoid polluting it with torch/mirix/etc.):

```bash
cd third_party/MemoryArena
# Python 3.10 required — torch==1.11.0 has no wheel for 3.11+. uv already
# manages a 3.10 interpreter for this project; reuse it:
"$(uv python find 3.10)" -m venv .memoryarena-venv
uv pip install -r memory/requirements.txt --python ./.memoryarena-venv/Scripts/python.exe

# requirements-shopping.txt's spacy==3.3.0 conflicts with pydantic==2.5.3
# (spacy 3.3 needs pydantic<1.9; fastapi 0.109.0 needs pydantic>=2). Relax
# spacy to >=3.7.0 (supports pydantic v2, same en_core_web_lg model works)
# and pydantic to >=2.5.3,<3.0.0, then install with uv's resolver (pip's
# backtracking resolver can churn for 10+ minutes on this conflict set —
# uv resolves it in seconds):
sed 's/^spacy==3.3.0$/spacy>=3.7.0/; s/^pydantic==2.5.3$/pydantic>=2.5.3,<3.0.0/' \
  env/env_systems/web_shopping_env/requirements-shopping.txt > /tmp/requirements-shopping-relaxed.txt
uv pip install -r /tmp/requirements-shopping-relaxed.txt --python ./.memoryarena-venv/Scripts/python.exe

# transformers is unpinned in requirements-shopping.txt, so pip/uv resolves
# the newest release (5.x), which requires torch>=2.4 and disables torch
# integration against the pinned torch==1.11.0 — breaks pyserini's
# AnceEncoder (NameError: name 'torch' is not defined). Pin to pyserini
# 0.17.0's actual era:
uv pip install "transformers>=4.6.0,<4.31" --python ./.memoryarena-venv/Scripts/python.exe

# requirements-shopping.txt pins Flask==2.1.2 but doesn't pin werkzeug, so it
# resolves to a modern werkzeug (3.x) that removed `url_quote` -- Flask
# 2.1.2's own internals still import it, crashing the internal WebShop Flask
# service (env/env_systems/web_shopping_env/runtime/service/) at request
# time with "ImportError: cannot import name 'url_quote' from werkzeug.urls".
uv pip install "werkzeug<2.2" --python ./.memoryarena-venv/Scripts/python.exe

./.memoryarena-venv/Scripts/python.exe -m spacy download en_core_web_lg

# env/env_systems/web_shopping_env/upstream_webshop.py::_list_upstream_processes
# shells out to `ps -eo pid=,args=` (Linux procps flag syntax) to check for
# leftover upstream WebShop processes before starting a fresh one -- this is
# not supported by Git-Bash's ps on Windows and always crashes with
# CalledProcessError, before a single task can run. Since vendored files
# stay untouched (PROVENANCE.md), the fix is a `sitecustomize.py` dropped
# into .memoryarena-venv/Lib/site-packages/ (loaded automatically by Python
# at interpreter startup, lives outside third_party/MemoryArena/ entirely)
# that monkeypatches _list_upstream_processes with a psutil-based,
# cross-platform equivalent matching the same launch_module/port matching
# logic. Requires `uv pip install psutil --python ./.memoryarena-venv/Scripts/python.exe`.
```

`.memoryarena-venv/` is git-ignored. Verified end-to-end: `memory.memory_systems`
imports cleanly (amem/lightmem/zep gracefully report "not found", harmless —
not used by the grid), a real Lucene search against the downloaded product
index (Step 2) returns results, and a full live run_shopping.py invocation
gets past its upstream WebShop bootstrap (launches the internal Flask
service, primes an environment via `/create`) without the `ps`/`werkzeug`
crashes above.

- [x] **Step 2: Download the WebShop product database** (done) into
  `third_party/MemoryArena/data/shopping/` from
  `https://huggingface.co/datasets/ai-hyz/MemoryArena-product-db` (public,
  no auth required — confirmed via `HfApi().dataset_info(...).gated == False`).
  135 files, 13GB, via `huggingface_hub.snapshot_download`. Verified against
  a live Lucene query.

- [x] **Step 3: Decrypt and download BrowseComp-Plus data** (done). Both
  `Tevatron/browsecomp-plus` and `Tevatron/browsecomp-plus-corpus` are public
  (no auth required). Ran `decrypt_dataset.py` (creates its own
  `topics-qrels/` output dir first — the script does not create it) → 830
  decrypted queries in `data/browsecomp_plus_decrypted.jsonl` +
  `topics-qrels/queries.tsv`; exported the corpus (100,195 docs, 3.3GB) to
  `env/data/corpus.jsonl`; downloaded the pre-built FAISS shards + query
  answers from `joanna690/websearch-embeddings` into
  `env/env_systems/web_search_env/embeddings/`, and copied
  `browsecomp_all_jsons.jsonl` into `env/env_systems/web_search_env/data/`
  per the doc's Section 7. All git-ignored.

- [x] **Step 4a: JAVA_HOME** (done) — a system `java` on PATH is not
  sufficient; `pyserini`'s `jnius` bridge requires `JAVA_HOME` set explicitly
  to the JDK's install root (not the `javapath` shim dir). JDK 25 (not the
  doc's JDK 21) is installed at `C:\Program Files\Java\jdk-25.0.2` and works
  fine for pyserini/Lucene — verified with a real search against the
  downloaded index:
  ```bash
  export JAVA_HOME="C:\Program Files\Java\jdk-25.0.2"
  export PATH="$JAVA_HOME/bin:$PATH"
  ```

- [x] **Step 4b: OPENAI_API_KEY** (done) — set via a repo-root `.env`
  (git-ignored; loaded automatically by `src/runner.py` and
  `scripts/serve_memory.py` via `python-dotenv`, and inherited down every
  subprocess level from there, so run_shopping.py/run_search.py/the internal
  launch_lite service never need their own copy). `.env.example` documents
  the expected keys.

- [x] **Step 4c: shopping catalog size** (done) — `launch_lite.py` hardcodes
  `"num_products": None`, loading the ENTIRE 1.18M-item, 5.4GB
  `items_shuffle.json` on every `/create` call. On a 15GB-RAM machine this
  took 2+ hours and caused severe swap thrashing before it was killed.
  `scripts/filter_shopping_catalog.py` builds a smaller, still-correct
  substitute: every one of the 150 Phase A test tasks' 694 real
  `target_asin` ground-truth answers (guaranteed present, at their real
  content) plus a 100k-item random buffer for realistic BM25/Lucene search
  coverage (the pre-built `indexes-full` Lucene index is used unmodified;
  hits for ASINs outside the filtered set are silently dropped by
  `engine.py`'s own `if asin in product_item_dict` check — not a crash).

  **The `MEMORYARENA_WEBSHOP_ITEMS_FILE` env var does NOT reliably work as
  an override** — `run_shopping.py` (~line 410) unconditionally hardcodes
  that same env var back to the default unfiltered path in the
  `env_overrides` dict it passes when launching the `launch_lite`
  subprocess, silently clobbering any `.env` setting the moment the real
  pipeline runs (it only appeared to work in isolated
  `WebAgentTextEnv(...)` tests that bypass `run_shopping.py` entirely).
  The fix that actually takes effect: replace the file at the *default*
  path. This is a data swap, not a vendored-source edit — `data/` is
  git-ignored, downloaded content, distinct from the untouched source tree
  `PROVENANCE.md` covers.
  ```bash
  third_party/MemoryArena/.memoryarena-venv/Scripts/python.exe scripts/filter_shopping_catalog.py
  cd third_party/MemoryArena/data/shopping
  mv items_shuffle.json items_shuffle_full_1181436.json   # keep the original
  cp items_shuffle_filtered.json items_shuffle.json       # this is the path run_shopping.py actually reads
  ```
  Result: 466.8MB instead of 5.4GB at the default path. Verified end-to-end
  with the exact flags `run_shopping.py` uses
  (`WebAgentTextEnv(..., limit_goals=-1).reset()`) at **33.6 seconds**
  instead of 2+ hours, no env var required.

- [ ] **Step 5: Start the environment and memory servers in separate terminals, then smoke-test one config**

```bash
# Terminal 1
cd third_party/MemoryArena && python env/env_server.py
# Terminal 2 — use the launcher below, NOT `python memory/server.py` directly:
# register_grid_systems() must run inside the same OS process that serves
# HTTP requests (MEMORY_FACTORIES is a module-level dict in that process),
# so `python memory/server.py` on its own never learns about the 6 grid
# memory_system_name values and every /memory/initialize call for them 400s.
bash scripts/run_memory_server.sh
# Terminal 3 — after Tasks 1-11 are committed
bash scripts/run_all.sh
```

Expected: `results/raw_cosine_shopping_<ts>/raw_output.json` and 11 sibling
run dirs are created, each with non-empty `num_task_success`, and
`results/aggregated.json` lists all 12 runs (6 configs × 2 tasks).

---

## Self-Review

**Spec coverage:** write strategies 1-3 (Task 5), retrieval cosine+BM25 (Tasks 3-4), pluggable adapter against MemoryArena's real interface (Tasks 2, 7-8), Bundled Web Shopping + Progressive Web Search (Tasks 9-12), reproducibility (config/seed/git-commit per run, never overwritten — Task 10), uv + committed lock (Task 1). Diagnostic probes (relevance/utilization/failure) and hierarchical/structured strategies and hybrid+rerank are explicitly out of scope for this Phase A plan per the Global Constraints — follow-on plan once this pipeline is validated end-to-end.

**Placeholder scan:** no TBD/TODO left; Task 5 Step 8 flags the one spot needing manual verbatim-copy from source (prompt text), which is a real action with a real file reference, not a deferred placeholder.

**Type consistency:** `MemoryStore`, `BM25Retriever`, `BaseStrategy` subclasses, and `PluggableMemorySystem` signatures are consistent across Tasks 3, 4, 5, 7, 8.
