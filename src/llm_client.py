"""
Thin wrapper around OpenAI API for LLM calls and embeddings.

Ported from docs/memory-probe-main/llm_client.py, keeping the same
retry/error-handling behavior. `temperature` is exposed as a real,
loggable parameter on llm_call/llm_call_json (per spec: fix and log
seeds/temperature) rather than being silently swallowed.

NOTE: default model changed from Memory Probe's original gpt-4o to
gpt-5-mini (deliberate deviation, user-approved) -- gpt-5-mini is both
cheaper and stronger than gpt-4o for these mechanical write-strategy
utility calls (extraction, conflict resolution, summarization), so
there's no fidelity trade-off worth flagging, unlike an earlier
gpt-4o-mini candidate. This also unifies the whole pipeline on one
model family: the main agent backbone (webshop/search turn-taking,
configured separately via configs/base.yaml's agent.model_name) was
already on gpt-5-mini.

gpt-5-mini is a reasoning-family model (like o3/o4/gpt-4.1) that only
accepts the API default temperature (1) -- passing any other value
4xx's. _requires_default_temperature() below mirrors the equivalent
check already present in the vendored
third_party/MemoryArena/agent/webshop.py (_use_completion_tokens_param),
and omits the temperature kwarg entirely for these models rather than
sending an unsupported value.

AZURE OPENAI SUPPORT: if AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT are
set, this module routes through Azure's newer OpenAI-compatible v1 API
(`{endpoint}/openai/v1/`, api-version query param) using the plain `OpenAI`
client rather than the separate `AzureOpenAI` class -- Azure's v1 surface is
deliberately SDK-compatible, so a `base_url` override is enough, no
Azure-specific client code needed. `model=` must be the Azure *deployment*
name, not the base model name, if they differ -- set
AZURE_OPENAI_CHAT_DEPLOYMENT / AZURE_OPENAI_EMBEDDING_DEPLOYMENT if your
deployment names don't match "gpt-5-mini"/"text-embedding-3-small"
verbatim.

USAGE/COST LOGGING: every call appends one JSON line to
LLM_USAGE_LOG_PATH (default results/usage_log.jsonl) with token counts and
an estimated cost, using LLM_INPUT_PRICE_PER_1M / LLM_OUTPUT_PRICE_PER_1M /
LLM_EMBEDDING_PRICE_PER_1M (defaults: gpt-5-mini's official list price,
$0.125/$1.00/$0.02 per 1M tokens -- override to match your actual
deployment's billed rate, which may differ from the direct-OpenAI list
price). Append-only (not read-modify-write) so concurrent parallel-lane
processes writing to the same file don't race each other; a summary
script sums the file's lines rather than this module tracking a running
total in memory (which wouldn't span processes anyway).
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import List, Optional

from openai import BadRequestError, OpenAI


class ContentFilteredError(RuntimeError):
    """Raised when the provider's content-safety filter rejects a prompt
    (`openai.BadRequestError` with `.code == "content_filter"`), rather than
    letting that surface as a generic, retry-then-crash exception.

    Found live running the real grid against Azure OpenAI: Azure's
    Responsible AI content filter flagged src/write_strategies/
    extracted_facts.py's conflict-resolution prompt as a "jailbreak" false
    positive (the prompt legitimately asks the model to decide ADD/UPDATE/
    NOOP by comparing a new fact against existing memories -- structurally
    similar to a prompt-injection pattern, apparently enough to trip the
    heuristic) and crashed the whole grid cell with an unhandled 500.
    Direct OpenAI's API didn't exhibit this in the same runs (Phase A never
    hit it) -- Azure's content filter is evidently stricter/different for
    this specific prompt shape. Retrying the identical prompt would just
    get filtered again, so llm_call raises this immediately (no retry) and
    callers decide their own safe fallback (e.g. extracted_facts.py treats
    a filtered conflict-resolution call as ADD rather than crashing)."""


class EmptyCompletionError(RuntimeError):
    """Raised when a call returns HTTP 200 with empty content even after
    EMPTY_COMPLETION_RETRIES budget doublings.

    Treated as transient (retried with backoff) rather than returned as "".
    Returning empty content was silently harmful and asymmetrically so:
    `summarized` stored the empty string, `get_embedding("")` produced a
    zero vector, and the resulting entry could never be retrieved by cosine
    -- the session's content was lost with no exception and no counter --
    while the JSON strategies raised JSONDecodeError on the same event."""


def _is_content_filter_error(exc: Exception) -> bool:
    return isinstance(exc, BadRequestError) and getattr(exc, "code", None) == "content_filter"

# Deliberately NOT calling load_dotenv() here -- this module's functions are
# lazy about needing API keys (only read env vars at call time, not import
# time) specifically so importing it doesn't require .env/OPENAI_API_KEY to
# be set (e.g. so tests can import it and stay skipped/offline). Real
# entrypoints (scripts/serve_memory.py) already call load_dotenv() explicitly
# before importing anything that reaches this module -- adding it here too
# previously caused test collection itself to load the real .env, silently
# un-skipping the live-API test in tests/test_llm_client.py.

_client: Optional[OpenAI] = None

# `or default` rather than os.getenv(key, default) throughout this module:
# a .env line present but left blank (e.g. from .env.example's template)
# reads as '', not absent, so the two-arg form would silently resolve to an
# empty/wrong value instead of falling back -- see _resolve_chat_model's
# docstring below for where this was first caught.
USAGE_LOG_PATH = os.getenv("LLM_USAGE_LOG_PATH") or "results/usage_log.jsonl"

# Model names used as default values below are env-configurable (not
# hardcoded) so switching models (e.g. gpt-5-mini -> gpt-5.4-mini) is a
# config/env change, not a code edit. Read at import time, same as
# USAGE_LOG_PATH above -- real entrypoints already call load_dotenv() before
# importing anything that reaches this module (see the note above on why
# this module itself doesn't call load_dotenv()).
DEFAULT_CHAT_MODEL = os.getenv("LLM_CHAT_MODEL") or "gpt-5-mini"
DEFAULT_EMBEDDING_MODEL = os.getenv("LLM_EMBEDDING_MODEL") or "text-embedding-3-small"


def _requires_default_temperature(model: str) -> bool:
    """True for reasoning-family models that only accept temperature=1."""
    model_l = model.lower()
    return any(token in model_l for token in ("gpt-5", "gpt-4.1", "o4", "o3"))


def _supports_reasoning_effort(model: str) -> bool:
    """True for models that accept `reasoning_effort` -- a strict subset of
    _requires_default_temperature: gpt-4.1 is NOT a reasoning model (fixed
    temperature there is an unrelated API restriction) and 400s if sent
    reasoning_effort, so it's deliberately excluded here."""
    model_l = model.lower()
    return any(token in model_l for token in ("gpt-5", "o4", "o3"))


def _using_azure() -> bool:
    return bool(os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"))


def azure_agent_env_overrides() -> Optional[dict]:
    """Env var overrides for routing the VENDORED agent (third_party/MemoryArena/
    agent/webshop.py) through Azure too, or None if Azure isn't configured.

    webshop.py builds its own OpenAI client as
    `OpenAI(api_key=self.api_key, base_url=self.base_url)`, falling back to
    `os.getenv("OPENAI_API_KEY")` / `os.getenv("OPENAI_API_BASE") or
    os.getenv("OPENAI_BASE_URL")` when config values are blank (which they
    are, deliberately -- see scripts/generate_memoryarena_configs.py, never
    write a real secret into a committed JSON config). Empirically confirmed
    (docs/006-azure-openai-and-usage-logging.md) that Azure's v1 endpoint
    needs nothing beyond api_key + base_url here, same as this module's own
    _get_client() -- no api-version query param, which webshop.py has no way
    to inject anyway.

    Intentionally NOT set globally / written to .env: src/runner.py applies
    this only to the specific subprocess it spawns (via subprocess.run's
    `env=` kwarg), so nothing else that might expect the real
    direct-OpenAI OPENAI_API_KEY (e.g. a judge model not deployed on this
    Azure resource) is affected.
    """
    if not _using_azure():
        return None
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    return {
        "OPENAI_API_KEY": os.environ["AZURE_OPENAI_API_KEY"],
        "OPENAI_BASE_URL": f"{endpoint}/openai/v1/",
    }


def _resolve_chat_model(model: str) -> str:
    """Map a base model name to its Azure deployment name, if configured.
    `or model` rather than `os.getenv(key, model)` deliberately -- a .env
    line present but left blank (`AZURE_OPENAI_CHAT_DEPLOYMENT=`) reads as
    `''`, not absent, so the plain two-arg getenv would silently resolve to
    an empty model name instead of falling back."""
    if _using_azure():
        return os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") or model
    return model


def _resolve_embedding_model(model: str) -> str:
    if _using_azure():
        return os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT") or model
    return model


def _get_client() -> OpenAI:
    """Lazily construct the client so importing this module doesn't require
    an API key to be set (e.g. when tests are skipped). Routes through
    Azure's v1-compatible endpoint when AZURE_OPENAI_API_KEY/ENDPOINT are
    set, otherwise the direct OpenAI API.

    `api-version` is only sent if AZURE_OPENAI_API_VERSION is explicitly set
    -- newer Azure AI Foundry endpoints (*.services.ai.azure.com, as opposed
    to the classic *.openai.azure.com deployments-based surface) have been
    observed working with no api-version query param at all, so a hardcoded
    default here would risk sending an unwanted/wrong param rather than
    matching what's actually confirmed to work."""
    global _client
    if _client is None:
        if _using_azure():
            endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
            client_kwargs = {
                "api_key": os.environ["AZURE_OPENAI_API_KEY"],
                "base_url": f"{endpoint}/openai/v1/",
            }
            api_version = os.getenv("AZURE_OPENAI_API_VERSION")
            if api_version:
                client_kwargs["default_query"] = {"api-version": api_version}
            _client = OpenAI(**client_kwargs)
        else:
            _client = OpenAI()
    return _client


def _log_usage(kind: str, model: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
    """Append one usage record. Best-effort: a logging failure must never
    break the actual LLM call it's recording."""
    try:
        # `or default` rather than os.getenv(key, default): a .env line
        # present but left blank reads as '', not absent -- see the same
        # fix/comment on _resolve_chat_model above.
        input_price = float(os.getenv("LLM_INPUT_PRICE_PER_1M") or "0.125")
        output_price = float(os.getenv("LLM_OUTPUT_PRICE_PER_1M") or "1.00")
        embedding_price = float(os.getenv("LLM_EMBEDDING_PRICE_PER_1M") or "0.02")

        if kind == "embedding":
            cost = (prompt_tokens / 1_000_000) * embedding_price
        else:
            cost = (prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price

        # `ts` and `tag` exist so cost can be ATTRIBUTED, not just totalled.
        # Without them this log is an undifferentiated append-only blob across
        # every run in the project's history: there is no way to separate one
        # config's cost from another's, or a pre-fix run from a post-fix one.
        # The paper's central question -- whether hybrid's extra LLM call per
        # query pays for itself -- is a per-config cost comparison, so it is
        # unanswerable without this. `ts` alone is sufficient (records can be
        # aligned to a run by the timestamps on results/<run_id>/ dirs); `tag`
        # makes it direct when set. Set LLM_USAGE_TAG per lane/config.
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "model": model,
            "azure": _using_azure(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": round(cost, 6),
        }
        tag = os.getenv("LLM_USAGE_TAG")
        if tag:
            record["tag"] = tag
        os.makedirs(os.path.dirname(USAGE_LOG_PATH) or ".", exist_ok=True)
        with open(USAGE_LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        print(f"[llm_client: usage logging failed (non-fatal): {e}]", flush=True)


def get_embedding(
    text: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    verbose: bool = False,
    max_retries: int = 8,
) -> List[float]:
    """Get embedding for a single text string.

    `max_retries` mirrors `llm_call`'s transient-failure retry (exponential
    backoff) -- previously this call had NONE, so a single transient Azure
    error (observed: a spurious `400 unknown_model` that succeeded moments
    later on other lanes) killed the whole memory server and, with it, the
    entire lane, unlike `llm_call` which survives the same class of blip.

    8 rather than llm_call's 5: live evidence (2026-07-25 grid run) showed
    the first fix's 5 retries (1+2+4+8+16=31s total backoff) still wasn't
    enough -- a lane died with retries exhausted while the same blip cleared
    on sibling lanes within about a minute. 8 gives up to 127s of cumulative
    backoff (1+2+4+8+16+32+64), better matched to how long this specific
    Azure blip has actually been observed to last."""
    text = text.replace("\n", " ").strip()
    if not text:
        return [0.0] * 1536
    if verbose:
        print(f"[Embedding API call: {len(text)} chars]", end=" ", flush=True)
    resolved_model = _resolve_embedding_model(model)
    for attempt in range(max_retries):
        try:
            response = _get_client().embeddings.create(input=[text], model=resolved_model)
            if response.usage:
                _log_usage("embedding", model, prompt_tokens=response.usage.prompt_tokens)
            return response.data[0].embedding
        except Exception as e:
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                print(
                    f"[get_embedding: {type(e).__name__} on attempt {attempt + 1}/"
                    f"{max_retries}, retrying in {delay}s]",
                    end=" ",
                    flush=True,
                )
                time.sleep(delay)
            else:
                raise


def get_embeddings_batch(
    texts: List[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    max_retries: int = 8,
) -> List[List[float]]:
    """Get embeddings for a batch of texts. See `get_embedding`'s docstring
    for why this retries transient failures instead of propagating them."""
    cleaned = [t.replace("\n", " ").strip() or "empty" for t in texts]
    resolved_model = _resolve_embedding_model(model)
    for attempt in range(max_retries):
        try:
            response = _get_client().embeddings.create(input=cleaned, model=resolved_model)
            if response.usage:
                _log_usage("embedding", model, prompt_tokens=response.usage.prompt_tokens)
            return [d.embedding for d in response.data]
        except Exception as e:
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                print(
                    f"[get_embeddings_batch: {type(e).__name__} on attempt {attempt + 1}/"
                    f"{max_retries}, retrying in {delay}s]",
                    end=" ",
                    flush=True,
                )
                time.sleep(delay)
            else:
                raise


EMPTY_COMPLETION_RETRIES = 2


def llm_call(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = DEFAULT_CHAT_MODEL,
    temperature: Optional[float] = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    max_retries: int = 5,
    reasoning_effort: Optional[str] = "low",
) -> str:
    """Single LLM call. `temperature` is logged and passed through to the API
    (except for reasoning-family models, which only accept the default).

    `reasoning_effort` (gpt-5-family only; ignored for other models) caps how
    much of `max_completion_tokens` the model spends on internal reasoning
    before it has to produce visible output. These write-strategy utility
    calls (extraction, conflict resolution, summarization) are mechanical,
    not hard reasoning problems, so the default is "low" rather than the
    API's own default -- with the default effort, gpt-5-mini was observed
    spending its entire 2048-token budget on reasoning and returning EMPTY
    content with a normal 200 response (no exception raised, so the
    exception-retry loop below never caught it). Pass reasoning_effort=None
    to omit the parameter entirely (API default) if a caller needs to.

    As a second line of defense (e.g. a genuinely long/complex session even
    at low effort), retrying with a doubled token budget still kicks in
    below (up to EMPTY_COMPLETION_RETRIES times) whenever content comes back
    empty.

    `max_retries` covers TRANSIENT API failures (429 rate limits, 5xx,
    timeouts) with exponential backoff. It defaults to 5 rather than Memory
    Probe's 1 (docs/memory-probe-main/llm_client.py:41) deliberately: Memory
    Probe ran a short QA loop where a raised exception was cheap, whereas
    this project's multi-day agentic grid crashes the whole run on an
    unhandled error. Critically, retry exposure is NOT uniform across the
    grid -- `raw` makes zero write-time LLM calls while extracted /
    structured / hierarchical make 1+N per chunk, and `hybrid` makes one per
    query -- so a low retry ceiling silently biases against exactly the
    strategies the study is measuring. See docs/010-paper-notes.md.

    Content-filter rejections are NOT retried (identical prompt, identical
    outcome) -- they raise ContentFilteredError immediately so callers can
    run their own fallback.

    An empty completion that survives EMPTY_COMPLETION_RETRIES is treated as
    a transient error rather than returned as "": returning empty content
    caused `summarized` to silently store a zero-vector entry that cosine
    retrieval can never surface (session content lost, no exception, no
    counter), while the JSON strategies crashed on it. Same root cause, two
    different silent biases."""
    fixed_temperature = _requires_default_temperature(model)
    logged_temperature = "default(1)" if fixed_temperature else temperature
    print(f"[llm_call: model={model} temperature={logged_temperature}]", end=" ", flush=True)

    kwargs = {
        # The resolved (possibly Azure-deployment) name goes to the API;
        # every classification check above/below (_requires_default_temperature,
        # _supports_reasoning_effort, pricing lookup) uses the original base
        # `model` name, since an Azure deployment can be renamed to anything.
        "model": _resolve_chat_model(model),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }

    if temperature is not None and not fixed_temperature:
        kwargs["temperature"] = temperature

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    if reasoning_effort is not None and _supports_reasoning_effort(model):
        kwargs["reasoning_effort"] = reasoning_effort

    budget = max_tokens
    for attempt in range(max_retries):
        try:
            for empty_attempt in range(EMPTY_COMPLETION_RETRIES):
                response = _get_client().chat.completions.create(
                    **kwargs, max_completion_tokens=budget
                )
                content = response.choices[0].message.content
                if response.usage:
                    _log_usage(
                        "chat",
                        model,
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                    )
                if content:
                    return content
                if empty_attempt < EMPTY_COMPLETION_RETRIES - 1:
                    print(
                        f"[llm_call: empty content at max_completion_tokens={budget}, "
                        f"retrying with {budget * 2}]",
                        end=" ",
                        flush=True,
                    )
                    budget *= 2
            # Exhausted the empty-content budget. Fall through to the retry
            # path instead of returning "" -- see docstring.
            raise EmptyCompletionError(
                f"empty content after {EMPTY_COMPLETION_RETRIES} attempts "
                f"at max_completion_tokens={budget}"
            )
        except Exception as e:
            if _is_content_filter_error(e):
                # Retrying an identical prompt just gets filtered again --
                # raise immediately (not a transient error) so the caller's
                # own fallback logic runs instead of burning retries.
                raise ContentFilteredError(str(e)) from e
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                print(
                    f"[llm_call: {type(e).__name__} on attempt {attempt + 1}/"
                    f"{max_retries}, retrying in {delay}s]",
                    end=" ",
                    flush=True,
                )
                time.sleep(delay)
            else:
                raise e


def llm_call_json(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = DEFAULT_CHAT_MODEL,
    temperature: Optional[float] = 0.0,
    **kwargs,
) -> dict:
    """LLM call that returns parsed JSON."""
    raw = llm_call(prompt, system=system, model=model, temperature=temperature, json_mode=True, **kwargs)
    return json.loads(raw)
