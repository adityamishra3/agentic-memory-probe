"""Unit tests for llm_call's empty-content retry behavior (gpt-5-mini can
spend its whole max_completion_tokens budget on reasoning and return empty
content with a normal 200 response -- see src/llm_client.py's docstring).
Mocks the OpenAI client so these run without a live OPENAI_API_KEY."""

from types import SimpleNamespace

from src import llm_client


def _response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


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
