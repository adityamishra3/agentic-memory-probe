"""Unit tests for llm_call's empty-content retry behavior (gpt-5-mini can
spend its whole max_completion_tokens budget on reasoning and return empty
content with a normal 200 response -- see src/llm_client.py's docstring).
Mocks the OpenAI client so these run without a live OPENAI_API_KEY."""

import json
from types import SimpleNamespace

import pytest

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
    fake_client = _FakeClient([_response(""), _response("")])
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)

    result = llm_client.llm_call("prompt", max_tokens=100)

    assert result == ""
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
