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
"""

import json
import time
from typing import List, Optional

from openai import OpenAI

_client: Optional[OpenAI] = None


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


def _get_client() -> OpenAI:
    """Lazily construct the OpenAI client so importing this module doesn't
    require OPENAI_API_KEY to be set (e.g. when tests are skipped)."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def get_embedding(text: str, model: str = "text-embedding-3-small", verbose: bool = False) -> List[float]:
    """Get embedding for a single text string."""
    text = text.replace("\n", " ").strip()
    if not text:
        return [0.0] * 1536
    if verbose:
        print(f"[Embedding API call: {len(text)} chars]", end=" ", flush=True)
    response = _get_client().embeddings.create(input=[text], model=model)
    return response.data[0].embedding


def get_embeddings_batch(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """Get embeddings for a batch of texts."""
    cleaned = [t.replace("\n", " ").strip() or "empty" for t in texts]
    response = _get_client().embeddings.create(input=cleaned, model=model)
    return [d.embedding for d in response.data]


EMPTY_COMPLETION_RETRIES = 2


def llm_call(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = "gpt-5-mini",
    temperature: Optional[float] = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    max_retries: int = 1,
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
    empty."""
    fixed_temperature = _requires_default_temperature(model)
    logged_temperature = "default(1)" if fixed_temperature else temperature
    print(f"[llm_call: model={model} temperature={logged_temperature}]", end=" ", flush=True)

    kwargs = {
        "model": model,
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
            return content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e


def llm_call_json(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = "gpt-5-mini",
    temperature: Optional[float] = 0.0,
    **kwargs,
) -> dict:
    """LLM call that returns parsed JSON."""
    raw = llm_call(prompt, system=system, model=model, temperature=temperature, json_mode=True, **kwargs)
    return json.loads(raw)
