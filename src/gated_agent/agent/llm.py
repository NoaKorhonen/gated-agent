"""Minimal LLM client for any OpenAI-compatible /v1/chat/completions server (LM Studio, Ollama...).

Why no SDK: one HTTP POST is all we need, and stdlib urllib keeps the dependency list short
and the request fully visible. The cloud model (Claude) is one more class with the same
`chat()` / `settings` interface, in claude_client.py; its credentials come from the
environment, never from a file.

The client knows nothing about trading: it sends text and returns text plus metadata that
is written to every log line (model, settings, tokens, latency).
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import yaml

LLM_CONFIG = Path("config/llm.yaml")


class LLMError(RuntimeError):
    """The server could not be reached or returned an error."""


@dataclass
class LLMResponse:
    content: str
    finish_reason: str
    model: str
    latency_s: float
    usage: dict = field(default_factory=dict)
    reasoning_chars: int = 0  # thinking models return hidden reasoning; we log only its size
    settings: dict = field(default_factory=dict)


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, temperature: float = 0.2, seed: int = 0,
                 max_tokens: int = 4096, timeout_s: float = 600, api_key_env: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.api_key_env = api_key_env

    @property
    def settings(self) -> dict:
        """Everything needed to repeat a call; logged with each proposal. Never the key."""
        return {"provider": "openai_compatible", "base_url": self.base_url, "model": self.model,
                "temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens}

    def chat(self, messages: list[dict], json_schema: dict | None = None) -> LLMResponse:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "seed": self.seed, "max_tokens": self.max_tokens}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "proposal", "strict": True, "schema": json_schema}}
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise LLMError(f"environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"

        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMError(f"LLM request failed: {e}") from e
        latency = time.perf_counter() - t0

        choice = data["choices"][0]
        msg = choice.get("message", {})
        return LLMResponse(
            content=msg.get("content") or "",
            finish_reason=choice.get("finish_reason", ""),
            model=data.get("model", self.model),
            latency_s=round(latency, 3),
            usage=data.get("usage", {}),
            reasoning_chars=len(msg.get("reasoning_content") or ""),
            settings=self.settings,
        )


def make_client(cfg: dict):
    provider = cfg.get("provider")
    if provider == "openai_compatible":
        return OpenAICompatibleClient(cfg["base_url"], cfg["model"], cfg.get("temperature", 0.2), cfg.get("seed", 0),
                                      cfg.get("max_tokens", 4096), cfg.get("timeout_s", 600), cfg.get("api_key_env"))
    if provider == "anthropic":
        from gated_agent.agent.claude_client import ClaudeClient  # imported only when used
        return ClaudeClient(cfg["model"], cfg.get("max_tokens", 16000), cfg.get("effort", "high"),
                            cfg.get("fallbacks"), cfg.get("timeout_s", 600))
    raise ValueError(f"unknown LLM provider {provider!r}")


def load_llm_config(path: Path = LLM_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
