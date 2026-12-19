"""Claude client against a fake SDK object (no network, no key needed)."""

from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from gated_agent.agent.claude_client import ClaudeClient
from gated_agent.agent.llm import LLMError, make_client


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return self.response


def response(text='{"a": 1}', stop="end_turn", iterations=None):
    blocks = [NS(type="thinking", thinking=""), NS(type="text", text=text)] if text is not None else []
    return NS(content=blocks, stop_reason=stop, model="claude-opus-5-5",
              usage=NS(input_tokens=1200, output_tokens=800, iterations=iterations))


def client(resp=None, error=None, **kw):
    fake = FakeMessages(resp or response(), error)
    c = ClaudeClient(model="claude-opus-5-5", max_tokens=16000, effort="high", sdk=NS(beta=NS(messages=fake)), **kw)
    return c, fake


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def test_system_message_moves_to_system_param_and_schema_to_output_config():
    c, fake = client()
    c.chat([{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "x"}, {"role": "user", "content": "again"}], json_schema=SCHEMA)
    kw = fake.calls[0]
    assert kw["system"] == "rules"
    assert [m["role"] for m in kw["messages"]] == ["user", "assistant", "user"]
    assert kw["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 16000


def test_no_schema_no_system_and_no_sampling_params():
    c, fake = client()
    c.chat([{"role": "user", "content": "hi"}])
    kw = fake.calls[0]
    assert "system" not in kw and kw["output_config"] == {"effort": "high"}
    assert not {"temperature", "seed", "top_p"} & kw.keys()  # rejected by current Claude models


def test_fallbacks_opt_in_adds_beta_header():
    c, fake = client(fallbacks="default")
    c.chat([{"role": "user", "content": "hi"}])
    assert fake.calls[0]["fallbacks"] == "default"
    assert fake.calls[0]["betas"] == ["server-side-fallback-2026-07-01"]
    c2, fake2 = client()
    c2.chat([{"role": "user", "content": "hi"}])
    assert "fallbacks" not in fake2.calls[0] and "betas" not in fake2.calls[0]


def test_response_is_mapped_to_common_shape():
    c, _ = client()
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.content == '{"a": 1}' and r.finish_reason == "stop" and r.model == "claude-opus-5-5"
    assert r.usage["prompt_tokens"] == 1200 and r.usage["completion_tokens"] == 800
    assert r.usage["fallback_used"] is False
    assert r.settings["provider"] == "anthropic"


def test_max_tokens_maps_to_length_and_refusal_to_empty_content():
    c, _ = client(response(stop="max_tokens"))
    assert c.chat([{"role": "user", "content": "hi"}]).finish_reason == "length"
    c, _ = client(response(text=None, stop="refusal"))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.finish_reason == "refusal" and r.content == ""


def test_fallback_use_is_recorded():
    c, _ = client(response(iterations=[NS(type="message"), NS(type="fallback_message")]), fallbacks="default")
    assert c.chat([{"role": "user", "content": "hi"}]).usage["fallback_used"] is True


def test_sdk_errors_become_llm_error():
    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    c, _ = client(error=err)
    with pytest.raises(LLMError):
        c.chat([{"role": "user", "content": "hi"}])


def test_settings_never_hold_a_key_and_make_client_needs_no_credentials():
    c = make_client({"provider": "anthropic", "model": "claude-opus-5-5", "max_tokens": 16000, "effort": "high"})
    assert isinstance(c, ClaudeClient)
    assert c.settings == {"provider": "anthropic", "model": "claude-opus-5-5", "max_tokens": 16000,
                          "effort": "high", "fallbacks": None}
