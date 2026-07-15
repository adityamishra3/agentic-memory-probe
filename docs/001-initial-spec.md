# MemoryArena Extension Study — Research Spec

## Name of the research: 
Does Retrieval Still Dominate? Diagnosing Write-Retrieval Bottlenecks in Agentic Memory

## Context (read this first, Claude Code)

This is an academic research codebase, not a product. The output is a preprint
targeting arXiv ahead of a September 1 grad-school application deadline (TAMU),
and the results will support a request for faculty mentorship. Prioritize:
correctness, reproducibility, and clean experiment tracking over speed of
implementation. Every run must be traceable back to an exact config, seed, and
git commit. Do not hardcode parameters that could plausibly vary between runs.

**Research question:** Memory Probe (Yuan, Su & Yao, ICLR 2026, arXiv 2603.02473)
ran a controlled 3 write-strategy x 3 retrieval-method factorial study on LoCoMo
(conversational QA) and found retrieval method is the dominant factor: accuracy
spans 14-23 points across retrieval methods but only 3-8 points across write
strategies. Raw chunking (zero LLM calls at write time) matched or beat the
costlier write strategies. This study asks: does that finding hold in *agentic,
multi-session task completion* (MemoryArena, He et al. 2026, arXiv 2602.16313),
and does it still hold once the grid is widened with two new write strategies
designed for structured agentic tasks?

**Why this hasn't been done:** MemoryArena's own authors, when pushed by an
ICML 2026 reviewer for controlled ablations, responded that controlled
ablations are difficult because their baselines are heterogeneous full memory
systems (mem0, Letta, GraphRAG, etc.) that bundle their own write and retrieval
logic together, and some aren't open-sourced — so they could not isolate the
write-strategy effect the way Memory Probe did. This is the direct motivation:
this study closes that gap by building write/retrieval as independently
swappable components on top of a single fixed chassis.

**Core design principle:** replicate Memory Probe's exact 3x3 grid on
MemoryArena's tasks, then extend it to 5x3 by adding two new write strategies
motivated by the structured, tool-using nature of agentic tasks (which
conversational QA doesn't have). Retrieval methods are held identical to Memory
Probe's for direct comparability across papers.

## Experimental grid: 5 write strategies x 3 retrieval methods = 15 configs

**Write strategies** (implemented as pre-processing before storage; strategies
1-3 replicate Memory Probe exactly, for cross-paper comparability):
1. **Basic RAG / raw chunks** — store raw text, zero LLM calls at write time
2. **Extracted Facts** — Mem0-style: LLM extracts self-contained facts per
   session, followed by embedding-based matching + LLM conflict resolution
   (ADD/UPDATE/NOOP). Use Memory Probe's exact extraction + conflict-resolution
   prompts (Appendix C.1/C.2 of arXiv 2603.02473) for fidelity.
3. **Summarized Episodes** — MemGPT-style: compress each session into one
   summary paragraph. Use Memory Probe's exact summarization prompt (Appendix
   C.3).
4. **Hierarchical (NEW)** — store both the extracted facts AND the session
   summary jointly (facts for precision, summary as a retrieval anchor).
   Retrieval returns both layers for a matched entry. Tests whether combining
   Memory Probe's two "expensive" strategies changes the picture.
5. **Structured/Schema (NEW)** — write into a fixed, domain-specific schema
   instead of free text (e.g. for Bundled Web Shopping:
   `{item, price, rating, compatibility_attrs}`; for Group Travel:
   `{traveler, day, activity_slot, constraint_type, value}`). Tests whether
   task-aware structure — which agentic tasks support but open conversational
   QA does not — outperforms generic write strategies specifically in
   agentic settings. This is the paper's strongest novelty claim relative to
   Memory Probe, since it's a write strategy that only makes sense once memory
   is used to drive actions, not just answer questions.

**Retrieval methods** (identical to Memory Probe, k=5 default):
1. **Cosine similarity** — embedding-based (text-embedding-3-small), top-k
2. **BM25** — keyword/lexical, top-k
3. **Hybrid+Rerank** — pool top-2k from both cosine and BM25, LLM-judge rerank
   down to top-k (one extra LLM call per query)

Implementation chassis: `rag.py`'s `RAGMemorySystem` already implements raw
chunk storage with swappable BM25/embedding retrieval — extend it to (a) accept
a pluggable write-preprocessing function before `add_chunk`, and (b) add the
hybrid+rerank retrieval mode. Do not use amem/mem0/letta/mirix/lightmem
adapters for the controlled grid — they bundle write and retrieval together
and cannot isolate the effect being studied. Those adapters ARE used later as
full-system reference baselines (see below), run once each, not part of the
15-config grid.

**Full-system reference baselines** (run once each per task type, for context,
not part of the controlled comparison): mem0, letta (MemGPT-style), mirix,
GraphRAG, ReasoningBank if adapter available.

**Task scope (phased):**
- Phase A (build/validate pipeline): Bundled Web Shopping + Progressive Web
  Search. Cheap, fast, and MemoryArena's own results show retrieval-based
  methods help most in Progressive Web Search — good sanity-check environment.
- Phase B (scale up once Phase A validates): add Group Travel Planning +
  Formal Reasoning (Math/Phys).

**Metrics** (match MemoryArena's definitions for direct comparability to
their Table 3):
- SR (Task Success Rate)
- PS (Task Progress Score, fraction of subtasks completed)
- sPS (soft Progress Score) for Group Travel Planning specifically, since hard
  SR/PS are near-zero for all methods in the original paper
- Also log: latency per subtask, token cost per subtask (useful for a
  cost/benefit discussion section)

**Diagnostic probes** (ported from Memory Probe Section 2.3, adapted from QA
correctness to agentic subtask success):
1. **Retrieval Relevance** — LLM judge scores whether each retrieved memory
   entry is relevant to the current subtask; report Precision@k
2. **Memory Utilization** — compare agent-with-memory vs. agent-without-memory
   subtask outcomes; classify Beneficial / Harmful / Ignored / Neutral
3. **Failure Classification** — for failed subtasks, classify into:
   *retrieval failure* (relevant memory not surfaced), *utilization failure*
   (relevant memory surfaced but agent reasoned incorrectly), *hallucination*
   (agent's action contradicts its own retrieved memory), and a **new
   agentic-specific category: action-execution failure** (agent correctly
   retrieved and understood the relevant memory, but selected the wrong
   tool/action anyway — e.g., knew the compatible product but clicked the
   wrong one). This fourth category cannot occur in pure QA settings and is
   itself a small but genuine contribution beyond Memory Probe's framework.

## Repo structure (research-paper style)

```
memoryarena-ext/
├── README.md                  # states research question + how to reproduce, up front
├── pyproject.toml             # uv-managed, pinned versions
├── uv.lock
├── configs/
│   ├── base.yaml              # shared: model, embedding model, k, task list
│   ├── grid/                  # the 15 controlled configs (5 write x 3 retrieval)
│   │   ├── raw_cosine.yaml, raw_bm25.yaml, raw_hybrid.yaml
│   │   ├── extracted_cosine.yaml, extracted_bm25.yaml, extracted_hybrid.yaml
│   │   ├── summarized_cosine.yaml, summarized_bm25.yaml, summarized_hybrid.yaml
│   │   ├── hierarchical_cosine.yaml, hierarchical_bm25.yaml, hierarchical_hybrid.yaml
│   │   └── structured_cosine.yaml, structured_bm25.yaml, structured_hybrid.yaml
│   └── baselines/              # full-system reference baselines, run once each
│       ├── mem0.yaml, letta.yaml, mirix.yaml, graphrag.yaml, reasoningbank.yaml
├── src/
│   ├── adapters/               # MemoryArena adapter wrappers per write strategy
│   ├── write_strategies/       # one module per strategy, shared interface
│   ├── retrieval/               # single fixed retrieval backend implementation
│   ├── metrics/                # SR, PS, latency, token cost computation
│   └── runner.py                # loads config, runs one condition end-to-end
├── scripts/
│   ├── run_all.sh               # loops runner.py over every config
│   └── aggregate_results.py    # collects all run outputs into one results table
├── results/
│   └── <run_id>_<timestamp>/    # never overwritten; one dir per run
│       ├── config_used.yaml     # exact config, copied at run time
│       ├── seed.txt
│       ├── git_commit.txt
│       └── raw_output.json      # per-task: task_id, write_strategy, SR, PS, latency, token_cost
├── notebooks/
│   └── analysis.ipynb          # exploratory analysis only, not part of pipeline
└── paper/
    └── draft.md / draft.tex     # preprint draft, references results/ tables directly
```

## Reproducibility requirements

- Use `uv` for all dependency management. Commit `uv.lock`.
- Every run writes its exact resolved config, seed, and current git commit hash
  into its own timestamped `results/` subdirectory. Never overwrite prior runs.
- Fix seeds for anything stochastic (sampling, summarization temperature, etc.)
  and log them per run.
- `scripts/aggregate_results.py` should be the only thing that reads across
  multiple run directories — individual runs stay isolated and self-contained.
- README states the research question and one-command reproduction steps
  (`uv sync && bash scripts/run_all.sh`) at the top, before any setup detail.

## Immediate next step for Claude Code

1. Scaffold the repo structure above.
2. Read MemoryArena's actual adapter interface and task registry (don't assume
   — inspect the library) and document the real interface in
   `src/adapters/README.md`.
3. Implement write strategies 1-3 (ports from Memory Probe's approach) against
   the fixed retrieval backend, get raw/extracted/summarized running end-to-end
   on one task type first, before scaling to the full grid.
4. Flag back to me once the two new write strategies are decided so it can
   implement 4 and 5.