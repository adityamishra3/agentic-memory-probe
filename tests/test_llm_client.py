import os
import pytest

from src.llm_client import llm_call_json

pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")


def test_llm_call_json_returns_parsed_dict():
    result = llm_call_json('Return exactly this JSON: {"ok": true}')
    assert result == {"ok": True}
