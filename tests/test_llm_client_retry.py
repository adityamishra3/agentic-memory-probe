"""Unit tests for llm_call's empty-content retry behavior (gpt-5-mini can
spend its whole max_completion_tokens budget on reasoning and return empty
content with a normal 200 response -- see src/llm_client.py's docstring).
Mocks the OpenAI client so these run without a live OPENAI_API_KEY."""

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from src import llm_client


@pytest.fixture(autouse=True)
def _isolate_usage_log(monkeypatch, tmp_path):
    """Every test in this file exercises llm_call, which now appends a usage
    record per call -- redirect that to a temp path so tests don't pollute
    the real results/usage_log.jsonl."""
    monkeypatch.setattr(llm_client, "USAGE_LOG_PATH", str(tmp_path / "usage_log.jsonl"))


def _response(content, prompt_tokens=10, completion_tokens=5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _content_filter_error():
    """Build a real openai.BadRequestError shaped exactly like the one Azure
    OpenAI's content-safety filter actually returned (observed running the
    real grid) -- .code == "content_filter" after the SDK's own
    _make_status_error unwraps the {"error": {...}} envelope into the body
    passed to the exception (see openai._base_client's _make_status_error)."""
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(400, request=request, json={"error": {"code": "content_filter"}})
    body = {"message": "content filtered", "code": "content_filter", "type": None, "param": "prompt"}
    return BadRequestError("content filtered", response=response, body=body)


class _RaisingCompletions:
    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        raise self.exc


class _RaisingClient:
    def __init__(self, exc):
        self.chat = SimpleNamespace(completions=_RaisingCompletions(exc))


def test_retries_with_doubled_budget_on_empty_content(monkeypatch):
    fake_client = _FakeClient([_response(""), _response("hello")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    result = llm_client.llm_call("prompt", max_tokens=100)

    assert result == "hello"
    assert len(fake_client.chat.completions.calls) == 2
    assert fake_client.chat.completions.calls[0]["max_completion_tokens"] == 100
    assert fake_client.chat.completions.calls[1]["max_completion_tokens"] == 200


def test_reasoning_effort_defaults_to_low_for_reasoning_models(monkeypatch):
    fake_client = _FakeClient([_response("hello")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    llm_client.llm_call("prompt", model="gpt-5-mini")

    assert fake_client.chat.completions.calls[0]["reasoning_effort"] == "low"


def test_reasoning_effort_omitted_for_gpt_4_1(monkeypatch):
    fake_client = _FakeClient([_response("hello")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    llm_client.llm_call("prompt", model="gpt-4.1")

    assert "reasoning_effort" not in fake_client.chat.completions.calls[0]


def test_gives_up_after_empty_completion_retries_exhausted(monkeypatch):
    """Persistent empty content now RAISES rather than returning "".

    Previously this returned "", which was silently harmful and
    asymmetrically so: `summarized` stored the empty string, get_embedding("")
    produced a zero vector, and the entry could never be retrieved by cosine
    -- losing the session's content with no exception and no counter -- while
    the JSON strategies crashed on the same event. max_retries=1 keeps this
    focused on the empty-content loop rather than the transient-retry loop.
    """
    fake_client = _FakeClient([_response(""), _response("")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    with pytest.raises(llm_client.EmptyCompletionError):
        llm_client.llm_call("prompt", max_tokens=100, max_retries=1)

    assert len(fake_client.chat.completions.calls) == llm_client.EMPTY_COMPLETION_RETRIES


def test_resolves_azure_deployment_name_for_chat(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "my-gpt5-mini-deployment")
    fake_client = _FakeClient([_response("hello")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    llm_client.llm_call("prompt", model="gpt-5-mini")

    assert fake_client.chat.completions.calls[0]["model"] == "my-gpt5-mini-deployment"
    # classification (reasoning_effort/temperature) still keys off the base model name
    assert fake_client.chat.completions.calls[0]["reasoning_effort"] == "low"


def test_azure_not_used_without_both_env_vars(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    assert llm_client._using_azure() is False


def test_azure_agent_env_overrides_none_when_not_configured(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    assert llm_client.azure_agent_env_overrides() is None


def test_azure_agent_env_overrides_builds_openai_compatible_vars(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")

    overrides = llm_client.azure_agent_env_overrides()

    assert overrides == {
        "OPENAI_API_KEY": "fake-key",
        "OPENAI_BASE_URL": "https://fake.openai.azure.com/openai/v1/",
    }


def test_get_client_builds_azure_base_url(monkeypatch):
    monkeypatch.setattr(llm_client, "_client", None)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "preview")

    client = llm_client._get_client()

    assert str(client.base_url) == "https://fake.openai.azure.com/openai/v1/"
    assert client.api_key == "fake-key"
    monkeypatch.setattr(llm_client, "_client", None)  # don't leak into later tests


def test_logs_usage_record_per_call(monkeypatch, tmp_path):
    log_path = tmp_path / "usage_log.jsonl"
    monkeypatch.setattr(llm_client, "USAGE_LOG_PATH", str(log_path))
    fake_client = _FakeClient([_response("hello", prompt_tokens=1000, completion_tokens=200)])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    llm_client.llm_call("prompt", model="gpt-5-mini")

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["kind"] == "chat"
    assert record["model"] == "gpt-5-mini"
    assert record["prompt_tokens"] == 1000
    assert record["completion_tokens"] == 200
    assert record["estimated_cost_usd"] > 0


def test_is_content_filter_error_detects_azure_content_filter():
    assert llm_client._is_content_filter_error(_content_filter_error()) is True


def test_is_content_filter_error_false_for_other_errors():
    assert llm_client._is_content_filter_error(RuntimeError("something else")) is False


def test_llm_call_raises_content_filtered_error_immediately_no_retry(monkeypatch):
    """Regression test: Azure OpenAI's content filter crashed the whole
    live grid run with an unhandled 500 -- see docs/007's writeup. Content
    filter errors must raise ContentFilteredError immediately (not retry --
    an identical prompt would just get filtered again) so callers get a
    distinguishable exception to build a safe fallback around."""
    fake_client = _RaisingClient(_content_filter_error())
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    try:
        llm_client.llm_call("prompt", max_retries=3)
        assert False, "expected ContentFilteredError"
    except llm_client.ContentFilteredError:
        pass

    # No retry -- exactly one API call attempted, not up to max_retries=3.
    assert len(fake_client.chat.completions.calls) == 1


class _SequencedCompletions:
    """Fake completions whose `create` walks a list of either exceptions to
    raise or responses to return, so transient-failure-then-recovery can be
    exercised deterministically."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _SequencedClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=_SequencedCompletions(script))


class _Transient(Exception):
    """Stand-in for a 429/5xx/timeout -- anything not a content filter."""


def test_transient_error_is_retried_with_backoff(monkeypatch):
    """Regression test: max_retries defaulted to 1, and the guard
    `attempt < max_retries - 1` made that ZERO retries on any 429/5xx.

    Retry exposure is asymmetric across the grid -- `raw` makes no write-time
    LLM calls while extracted/structured/hierarchical make 1+N per chunk and
    hybrid makes one per query -- so a zero-retry ceiling silently biased
    results against exactly the strategies under study."""
    client = _SequencedClient([
        _Transient("simulated 429"),
        _Transient("simulated 500"),
        _response("recovered"),
    ])
    sleeps = []
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: sleeps.append(s))

    assert llm_client.llm_call("hi") == "recovered"
    assert len(client.chat.completions.calls) == 3
    assert sleeps == [1, 2], f"expected exponential backoff, got {sleeps}"


def test_transient_error_eventually_raises(monkeypatch):
    client = _SequencedClient([_Transient("persistent 500")] * 3)
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    with pytest.raises(_Transient):
        llm_client.llm_call("hi", max_retries=3)
    assert len(client.chat.completions.calls) == 3


def test_default_max_retries_is_not_one():
    """Pins the fix itself: max_retries=1 is a silent zero-retry config."""
    import inspect

    default = inspect.signature(llm_client.llm_call).parameters["max_retries"].default
    assert default >= 4, f"max_retries default regressed to {default}"


def test_empty_completion_is_retried_as_transient(monkeypatch):
    """A persistent empty completion escalates through the transient-retry
    loop (EMPTY_COMPLETION_RETRIES inner attempts per outer attempt) and
    surfaces as EmptyCompletionError rather than an empty string."""
    client = _SequencedClient([_response("")] * (2 * llm_client.EMPTY_COMPLETION_RETRIES))
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    with pytest.raises(llm_client.EmptyCompletionError):
        llm_client.llm_call("hi", max_retries=2)
    assert len(client.chat.completions.calls) == 2 * llm_client.EMPTY_COMPLETION_RETRIES


def test_usage_record_includes_timestamp_and_optional_tag(monkeypatch, tmp_path):
    """Cost must be ATTRIBUTABLE, not just totalled.

    Without a timestamp the log is an undifferentiated append-only blob across
    the project's entire history, so per-config cost -- which is what the
    "does hybrid's extra LLM call pay for itself?" question actually needs --
    cannot be recovered at all.
    """
    log_path = tmp_path / "usage_log.jsonl"
    monkeypatch.setattr(llm_client, "USAGE_LOG_PATH", str(log_path))
    monkeypatch.setenv("LLM_USAGE_TAG", "lane8000:raw_hybrid")
    monkeypatch.setattr(llm_client, "_get_client", lambda: _FakeClient([_response("hi")]))

    llm_client.llm_call("prompt", model="gpt-5-mini")

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert record["tag"] == "lane8000:raw_hybrid"
    # Parseable ISO-8601, timezone-aware.
    from datetime import datetime
    parsed = datetime.fromisoformat(record["ts"])
    assert parsed.tzinfo is not None


def test_usage_record_omits_tag_when_unset(monkeypatch, tmp_path):
    log_path = tmp_path / "usage_log.jsonl"
    monkeypatch.setattr(llm_client, "USAGE_LOG_PATH", str(log_path))
    monkeypatch.delenv("LLM_USAGE_TAG", raising=False)
    monkeypatch.setattr(llm_client, "_get_client", lambda: _FakeClient([_response("hi")]))

    llm_client.llm_call("prompt", model="gpt-5-mini")

    record = json.loads(log_path.read_text().strip().splitlines()[0])
    assert "tag" not in record
    assert "ts" in record


def _embedding_response(vector=None, prompt_tokens=3):
    vector = vector or [0.1, 0.2, 0.3]
    return SimpleNamespace(
        data=[SimpleNamespace(embedding=vector)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=0),
    )


class _SequencedEmbeddings:
    """Same script-of-exceptions-then-response shape as
    _SequencedCompletions, but for the embeddings endpoint."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _SequencedEmbeddingsClient:
    def __init__(self, script):
        self.embeddings = _SequencedEmbeddings(script)


def test_get_embedding_retries_transient_error_with_backoff(monkeypatch):
    """Regression test: get_embedding previously had NO retry at all -- a
    single transient error (observed live: a spurious Azure `400
    unknown_model` that succeeded moments later on other lanes) propagated
    straight out of memory.add and killed the whole lane, unlike llm_call
    which already survives the same class of blip."""
    client = _SequencedEmbeddingsClient([
        _Transient("simulated 400 unknown_model"),
        _Transient("simulated 500"),
        _embedding_response([0.5, 0.5]),
    ])
    sleeps = []
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: sleeps.append(s))

    assert llm_client.get_embedding("some text") == [0.5, 0.5]
    assert len(client.embeddings.calls) == 3
    assert sleeps == [1, 2], f"expected exponential backoff, got {sleeps}"


def test_get_embedding_eventually_raises(monkeypatch):
    client = _SequencedEmbeddingsClient([_Transient("persistent 400")] * 5)
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    with pytest.raises(_Transient):
        llm_client.get_embedding("some text")
    assert len(client.embeddings.calls) == 5


def test_get_embeddings_batch_retries_transient_error_with_backoff(monkeypatch):
    client = _SequencedEmbeddingsClient([
        _Transient("simulated 400 unknown_model"),
        _embedding_response([0.1, 0.2]),
    ])
    client.embeddings._script[-1] = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2]), SimpleNamespace(embedding=[0.3, 0.4])],
        usage=SimpleNamespace(prompt_tokens=6, completion_tokens=0),
    )
    monkeypatch.setattr(llm_client, "_get_client", lambda: client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    result = llm_client.get_embeddings_batch(["a", "b"])
    assert result == [[0.1, 0.2], [0.3, 0.4]]
    assert len(client.embeddings.calls) == 2
