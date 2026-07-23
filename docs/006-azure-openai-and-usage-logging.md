# Azure OpenAI Support + Usage/Cost Logging

**Context:** to fund the full Phase B grid run, switched from paying
directly on the user's own OpenAI key to a free-credit Azure OpenAI
resource ($200 credit), and added the token/cost logging the spec always
called for (`docs/001-initial-spec.md`: "log latency and token cost per
subtask") but was never implemented in Phase A.

## What was built

- **`src/llm_client.py`** now routes through Azure's newer OpenAI-compatible
  v1 API (`{endpoint}/openai/v1/`, `api-version` query param) whenever
  `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT` are set, using the plain
  `openai.OpenAI` client with a `base_url` override rather than the separate
  `AzureOpenAI` class -- Azure's v1 surface is deliberately SDK-compatible,
  so no Azure-specific client code was needed. Deployment names (which may
  differ from the base model name) are read from
  `AZURE_OPENAI_CHAT_DEPLOYMENT` / `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`.
- Every chat/embedding call now appends one JSON line to
  `results/usage_log.jsonl` (path overridable via `LLM_USAGE_LOG_PATH`) with
  token counts and an estimated cost. Append-only by design, not
  read-modify-write: the parallel-lane runner has multiple OS processes
  writing concurrently, and an in-memory running total wouldn't span
  processes anyway. `scripts/summarize_usage.py` aggregates the log
  afterward (mirrors `scripts/aggregate_results.py`'s own
  aggregate-after-the-fact pattern).
- Estimated cost uses `LLM_INPUT_PRICE_PER_1M` / `LLM_OUTPUT_PRICE_PER_1M` /
  `LLM_EMBEDDING_PRICE_PER_1M` env vars, defaulting to gpt-5-mini's official
  direct-OpenAI list price ($0.125/$1.00/$0.02 per 1M tokens) -- override
  these to match the Azure deployment's actual billed rate if it differs.

## A real limitation found while building this (not worked around)

**The vendored agent's own turn-taking calls (WebShop/search actions) CANNOT
be routed through Azure without forking vendored source.**
`third_party/MemoryArena/agent/webshop.py` constructs its OpenAI client as
`OpenAI(api_key=self.api_key, base_url=self.base_url)` -- no way to inject
the `api-version` query parameter Azure's v1 endpoint still requires (even
on the new SDK-compatible path). Appending `?api-version=...` directly into
`base_url` doesn't work either -- httpx concatenates `base_url + path`, so
an embedded query string ends up in the middle of the URL, not at the end.

Per this project's own principle of keeping `third_party/MemoryArena/`
untouched, this was not worked around by forking `webshop.py`. Practical
consequence: **only this project's own write-strategy/embedding/rerank
calls (`src/llm_client.py`) go through Azure; the agent's own turn-taking
stays on the direct OpenAI key.** This is actually a reasonable split in
practice -- per the earlier rough cost estimate
(`docs/004-phase-b-progress.md` was written before this, but the same
reasoning applies), agent turns are the *cheap* part (~$3-8 estimated for
the whole grid) while extraction/conflict-resolution/hierarchical/rerank
calls are the *expensive* part (~$10-35+ estimated) -- so the free Azure
credit covers the part that actually needs it.

## A regression caught before it shipped

An earlier draft added `load_dotenv()` at module import time in
`llm_client.py` (to make Azure env vars available without every entrypoint
loading them explicitly). This broke test hermeticity: importing the module
during test collection loaded the real `.env`, which silently un-skipped
`tests/test_llm_client.py`'s live-API test (its `skipif` checks
`os.getenv("OPENAI_API_KEY")`, which became truthy once `.env` loaded) --
confirmed by a real `results/usage_log.jsonl` entry appearing after a test
run that should have been fully offline, and the suite's runtime jumping
from ~2s to ~115s. Fixed by removing the module-level `load_dotenv()`:
`llm_client.py`'s functions were already deliberately lazy about reading
env vars (only at call time, not import time) specifically so importing it
doesn't require credentials to be set; `scripts/serve_memory.py` already
calls `load_dotenv()` explicitly before importing anything that reaches
this module, which is sufficient for real runs without compromising test
isolation.

## Model name also made env-configurable (not hardcoded)

The write-strategy/embedding model names (`gpt-5-mini`, `text-embedding-3-small`)
were Python default-argument literals in `llm_client.py`. Replaced with
`DEFAULT_CHAT_MODEL = os.getenv("LLM_CHAT_MODEL", "gpt-5-mini")` /
`DEFAULT_EMBEDDING_MODEL = os.getenv("LLM_EMBEDDING_MODEL", "text-embedding-3-small")`,
used as the functions' default parameter values -- switching models is now
a `.env` change (`LLM_CHAT_MODEL=gpt-5.4-mini`), not a code edit. Confirmed
no other file under `src/` hardcodes a model name literal.

## Considered switching to gpt-5.4-mini given the $200 Azure credit; decided against it for the full grid run

`gpt-5.4-mini` is 6x the input price and 4.5x the output price of
`gpt-5-mini` ($0.75/$4.50 vs $0.125/$1.00 per 1M tokens, confirmed via
search against OpenAI's current pricing). Scaling the rough Azure-side
spend estimate (~$10-35 for write-strategy/rerank calls only -- agent
turns stay on the direct OpenAI key regardless of this choice, see above)
by that multiplier lands around $60-210 -- close to or over the full
credit, with no real usage data yet to narrow that range (this doc's
logging exists specifically to get that ground truth going forward).
Unlike a normal pay-as-you-go OpenAI account, Azure trial credit typically
hard-stops with no billing fallback once exhausted -- so overrunning mid-grid
is a harder failure than Phase A's `insufficient_quota` incident. Also,
`reasoning_effort="low"` was only empirically validated against
`gpt-5-mini`'s specific empty-completion behavior (`docs/004-phase-b-progress.md`
§2) -- swapping models right before a long unattended run adds a second
unvalidated variable. Decision: run the full standardized grid on
`gpt-5-mini`; if credit remains afterward, re-run a small subset on
`gpt-5.4-mini` as a lower-risk side-check rather than committing the whole
credit upfront.

## What the user still needs to do (external, portal-only)

1. In the Azure portal, create an Azure OpenAI (Foundry) resource and
   deploy: a chat model (targeting `gpt-5-mini` or an equivalent available
   in the chosen region/tier) and an embedding model (`text-embedding-3-small`
   or equivalent).
2. Add to `.env`: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`
   (`https://<resource-name>.openai.azure.com`), and -- only if the
   deployment names don't literally match `gpt-5-mini`/
   `text-embedding-3-small` -- `AZURE_OPENAI_CHAT_DEPLOYMENT` /
   `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`.
3. Optionally set `LLM_INPUT_PRICE_PER_1M` / `LLM_OUTPUT_PRICE_PER_1M` /
   `LLM_EMBEDDING_PRICE_PER_1M` if the Azure deployment's billed rate is
   known to differ from the direct-OpenAI list price used as the default.

Not yet done: an end-to-end smoke test confirming the Azure routing
actually works against a real Azure resource (only unit-tested against a
mocked client so far, since no Azure resource exists yet to test against).
