"""LLM client against a local stub server (no LM Studio needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gated_agent.agent.llm import LLMError, OpenAICompatibleClient, make_client


class Stub:
    def __init__(self, reply: dict, status: int = 200):
        self.reply, self.status, self.requests = reply, status, []
        stub = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                data = json.dumps(stub.reply).encode()
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def reply(content='{"a": 1}', finish="stop", reasoning="thinking..."):
    return {
        "model": "stub-model",
        "choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


@pytest.fixture
def stub():
    s = Stub(reply())
    yield s
    s.close()


def test_request_carries_settings_and_schema(stub):
    c = OpenAICompatibleClient(stub.url, "m1", temperature=0.2, seed=7, max_tokens=100)
    schema = {"type": "object"}
    r = c.chat([{"role": "user", "content": "hi"}], json_schema=schema)
    body = stub.requests[0]["body"]
    assert stub.requests[0]["path"] == "/v1/chat/completions"
    assert body["model"] == "m1" and body["temperature"] == 0.2 and body["seed"] == 7
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert "Authorization" not in stub.requests[0]["headers"]
    assert r.content == '{"a": 1}' and r.finish_reason == "stop" and r.model == "stub-model"
    assert r.reasoning_chars == len("thinking...")
    assert r.settings == {"provider": "openai_compatible", "base_url": stub.url, "model": "m1",
                          "temperature": 0.2, "seed": 7, "max_tokens": 100}


def test_no_schema_means_no_response_format(stub):
    OpenAICompatibleClient(stub.url, "m1").chat([{"role": "user", "content": "hi"}])
    assert "response_format" not in stub.requests[0]["body"]


def test_api_key_only_from_environment(stub, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "secret-123")
    OpenAICompatibleClient(stub.url, "m1", api_key_env="TEST_LLM_KEY").chat([{"role": "user", "content": "x"}])
    assert stub.requests[0]["headers"]["Authorization"] == "Bearer secret-123"
    assert "secret-123" not in json.dumps(OpenAICompatibleClient(stub.url, "m1", api_key_env="TEST_LLM_KEY").settings)


def test_http_error_raises():
    s = Stub({"error": "boom"}, status=500)
    try:
        with pytest.raises(LLMError):
            OpenAICompatibleClient(s.url, "m1").chat([{"role": "user", "content": "x"}])
    finally:
        s.close()


def test_make_client_from_config(stub):
    c = make_client({"provider": "openai_compatible", "base_url": stub.url, "model": "m2", "temperature": 0.2,
                     "seed": 1, "max_tokens": 50, "timeout_s": 5})
    assert c.settings["model"] == "m2"
    with pytest.raises(ValueError):
        make_client({"provider": "carrier-pigeon"})
