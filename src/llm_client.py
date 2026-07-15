"""
Thin wrapper around OpenAI API for LLM calls and embeddings.

Ported from docs/memory-probe-main/llm_client.py, keeping the same
retry/error-handling behavior. `temperature` is exposed as a real,
loggable parameter on llm_call/llm_call_json (per spec: fix and log
seeds/temperature) rather than being silently swallowed.
"""

import json
import time
from typing import List, Optional

from openai import OpenAI

_client: Optional[OpenAI] = None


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


def llm_call(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = "gpt-4o",
    temperature: Optional[float] = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    max_retries: int = 1,
) -> str:
    """Single LLM call. `temperature` is logged and passed through to the API."""
    print(f"[llm_call: model={model} temperature={temperature}]", end=" ", flush=True)

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }

    if temperature is not None:
        kwargs["temperature"] = temperature
    kwargs["max_completion_tokens"] = max_tokens

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(max_retries):
        try:
            response = _get_client().chat.completions.create(**kwargs)
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e


def llm_call_json(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: str = "gpt-4o",
    temperature: Optional[float] = 0.0,
    **kwargs,
) -> dict:
    """LLM call that returns parsed JSON."""
    raw = llm_call(prompt, system=system, model=model, temperature=temperature, json_mode=True, **kwargs)
    return json.loads(raw)
