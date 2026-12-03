
# Agentic Memory Probe

An experimental framework for investigating the effect of memory write
strategies and retrieval methods on multi-session LLM agent performance.

This study extends the methodology introduced by **Memory Probe** from
conversational question answering to agentic task completion using
the **MemoryArena** benchmark.

**Research status:** Experiments completed; manuscript in preparation.

## Research Question

How do memory write strategies and retrieval methods affect the performance
of LLM agents operating across multiple sessions?

Prior work has investigated the relative importance of memory representation
and retrieval in conversational question answering. This study examines
whether those findings generalize to agentic environments, where agents
must retain information and execute actions across multiple sessions.

## Experimental Design

The framework implements a factorial experimental design comprising five
memory write strategies and three retrieval methods, resulting in 15
experimental configurations.

### Memory Write Strategies

| Strategy | Description |
|---|---|
| Raw | Preserves original interaction context without LLM-based summarization |
| Summarized | Compresses interaction history into episode-level summaries |
| Extracted Facts | Extracts individual facts from interaction history |
| Structured | Represents information using a predefined domain-specific schema |
| Hierarchical | Combines extracted facts and episode-level summaries |

### Retrieval Methods

| Method | Description |
|---|---|
| Cosine Similarity | Semantic retrieval using vector embeddings |
| BM25 | Lexical retrieval using term-based relevance scoring |
| Hybrid + Reranking | Combines semantic and lexical retrieval followed by LLM-based reranking |

### Experimental Grid

| Write Strategy | Cosine | BM25 | Hybrid |
|---|:---:|:---:|:---:|
| Raw | ✓ | ✓ | ✓ |
| Summarized | ✓ | ✓ | ✓ |
| Extracted Facts | ✓ | ✓ | ✓ |
| Structured | ✓ | ✓ | ✓ |
| Hierarchical | ✓ | ✓ | ✓ |

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Benchmark | MemoryArena |
| Task | Bundled Web Shopping |
| Experimental configurations | 15 |
| Target episodes per configuration | 150 |
| Evaluated episodes | 2,247 |
| Evaluated task steps | 13,482 |
| Retrieval top-k | 5 |
| Agent model | GPT-5-mini |
| Agent turn budget | 12 |
| Primary evaluation metric | Step-match accuracy |

## Preliminary Results

### Performance by Memory Write Strategy

Results aggregated across the three retrieval methods:

| Write Strategy | Step-Match Accuracy |
|---|---:|
| Raw | 30.4% |
| Structured | 26.3% |
| Summarized | 24.7% |
| Hierarchical | 24.2% |
| Extracted Facts | 23.3% |

### Performance by Retrieval Method

| Retrieval Method | Step-Match Accuracy |
|---|---:|
| Hybrid + Reranking | 26.1% |
| Cosine Similarity | 25.8% |
| BM25 | 25.5% |

Under the evaluated experimental conditions, differences between memory
write strategies were larger than differences between retrieval methods.

Raw context storage achieved the highest aggregate step-match accuracy,
outperforming summarized storage by 5.7 percentage points and extracted
facts by 7.1 percentage points.

These results suggest that information preservation during memory writes
may be particularly important in agentic task completion.

The findings are specific to the evaluated benchmark, implementation,
model and experimental configuration. They should not be interpreted as
a universal advantage of raw memory storage.

A detailed statistical analysis and discussion of experimental limitations
are being prepared as part of the research manuscript.

## Architecture

The framework separates memory representation from retrieval, allowing
write strategies and retrieval methods to be evaluated independently.

```mermaid
flowchart TD
    A[MemoryArena Agent] --> B[Interaction History]
    B --> C[Memory Write Strategy]

    C --> C1[Raw]
    C --> C2[Summarized]
    C --> C3[Extracted Facts]
    C --> C4[Structured]
    C --> C5[Hierarchical]

    C1 --> D[Memory Store]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D

    D --> E[Retrieval Layer]

    E --> E1[Cosine Similarity]
    E --> E2[BM25]
    E --> E3[Hybrid + Reranking]

    E1 --> F[Retrieved Context]
    E2 --> F
    E3 --> F

    F --> A
    A --> G[Evaluation and Telemetry]
```

## Implementation

The framework includes:

- Pluggable memory write strategies.
- Independent retrieval implementations.
- Integration with the MemoryArena evaluation harness.
- Configuration-driven experimental execution.
- Parallel execution of experimental configurations.
- LLM client retry and error-handling mechanisms.
- Token usage and execution telemetry.
- Experiment aggregation utilities.
- Tests for memory strategies, retrieval methods, adapters and
  infrastructure components.

## Repository Structure

```text
agentic-memory-probe/
├── configs/
│   ├── base.yaml
│   └── grid/
├── docs/
├── scripts/
├── src/
│   ├── adapters/
│   ├── retrieval/
│   └── write_strategies/
├── tests/
├── third_party/
│   └── MemoryArena/
├── .env.example
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

| Directory | Purpose |
|---|---|
| `configs/` | Experimental configurations and factorial grid |
| `src/adapters/` | Integration with MemoryArena |
| `src/retrieval/` | Memory storage and retrieval implementations |
| `src/write_strategies/` | Memory representation strategies |
| `scripts/` | Experiment execution and analysis utilities |
| `tests/` | Automated testing |
| `docs/` | Research notes, implementation decisions and experiment history |
| `third_party/` | Upstream benchmark implementation |

## Getting Started

### Prerequisites

- Python 3.10 or later
- uv package manager
- Supported LLM and embedding API credentials
- MemoryArena dependencies and benchmark datasets

### Installation

Clone the repository:

```bash
git clone https://github.com/adityamishra3/agentic-memory-probe.git
cd agentic-memory-probe
```

Install project dependencies:

```bash
uv sync
```

Configure environment variables using the provided template:

```bash
cp .env.example .env
```

Populate the environment file with the required API credentials.

MemoryArena requires its own dependencies and benchmark datasets.
Refer to the upstream MemoryArena documentation and the experiment
setup instructions in `docs/`.

### Running Experiments

Generate the experiment configurations:

```bash
uv run python scripts/generate_memoryarena_configs.py
```

Start the memory server:

```bash
bash scripts/run_memory_server.sh
```

In a separate terminal, launch the experimental grid:

```bash
bash scripts/run_all.sh
```

The memory server must be started through the provided launcher to
register the experimental memory systems correctly.

The full experiment requires substantial API usage and computational
resources. Review the configuration and setup documentation before
launching it.

### Running Tests

```bash
uv run pytest
```

Some integration tests require live API credentials.

## Limitations

- The evaluation focuses on the Bundled Web Shopping task in MemoryArena.
- The agent turn budget is limited to 12.
- Raw context storage introduces scalability and memory-growth concerns
  that are not fully addressed by the current evaluation.
- Provider-specific content filtering affected certain memory operations,
  particularly conflict resolution in extracted and hierarchical memory.
- Implementation-level limitations in structured and hierarchical memory
  are documented in the research notes.
- Model stochasticity prevents guaranteed deterministic reproduction.
- Absolute scores are not directly comparable with all published
  MemoryArena baselines because experimental settings differ.

These limitations motivate further investigation into information
preservation, memory compression, retrieval efficiency and scalable
agent memory infrastructure.

## Research Contributions

This project extends existing agent memory research through:

1. Adapting memory write and retrieval strategies to a multi-session
   agentic task-completion benchmark.
2. Expanding the experimental design to five write strategies and
   three retrieval methods.
3. Implementing structured and hierarchical memory representations.
4. Evaluating 15 experimental configurations across 2,247 episodes.
5. Investigating the relative effect of memory representation and
   retrieval on task performance.

## Development Tools

Claude Code was used as an AI-assisted development tool during
implementation, debugging, testing and documentation.

The research methodology, experimental decisions, implementation audits
and known limitations are documented in the repository.

## Acknowledgments

This work builds upon the following research:

### Memory Probe

**Diagnosing Retrieval vs. Utilization Bottlenecks in LLM Agent Memory**

Boqin Yuan, Yue Su and Kun Yao.

ICLR 2026 Workshop on Memory for LLM-Based Agentic Systems.

- Paper: https://arxiv.org/abs/2603.02473
- OpenReview: https://openreview.net/forum?id=cxYbqAtBIz

### MemoryArena

The MemoryArena benchmark provides the agentic evaluation environment
used in this study.

- Paper: https://arxiv.org/abs/2602.16313

The original research and benchmark implementations remain attributable
to their respective authors.

## Author

**Aditya Mishra**

Research conducted under the mentorship of Dr. Rajiv Iyer,
Associate Professor, Amity University Maharashtra.

GitHub: https://github.com/adityamishra3

## Publication Status

The research manuscript is currently in preparation.

The experimental results presented here have not yet undergone peer review.
