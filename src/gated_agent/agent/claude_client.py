"""Cloud model: Claude via the official Anthropic SDK, behind the same chat()/settings interface.

Credentials are never read or stored here. The SDK finds them itself: the ANTHROPIC_API_KEY
environment variable, or a sign-in made with `ant auth login`. Nothing about them is logged.

Differences from the local client that matter for the experiment:
- Current Claude models reject temperature/seed, so repeated runs differ by sampling only.
  Repeats are therefore independent draws, not seeded replays.
- Thinking is always on; its depth is set with `effort`. Its text is not returned.
- Optional server-side fallbacks: if Claude declines a request, the API may re-run it on
  another Claude model. Whether that happened is logged in usage["fallback_used"].
"""

import time

import anthropic

from gated_agent.agent.llm import LLMError, LLMResponse

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FINISH = {"end_turn": "stop", "max_tokens": "length", "refusal": "refusal", "stop_sequence": "stop"}


class ClaudeClient:
    def __init__(self, model: str, max_tokens: int = 16000, effort: str = "high",
                 fallbacks: str | None = None, timeout_s: float = 600, sdk=None):
        self.model, self.max_tokens, self.effort, self.fallbacks = model, max_tokens, effort, fallbacks
        self.timeout_s = timeout_s
        self._sdk = sdk  # created on first use, so building the client needs no credentials

    @property
    def settings(self) -> dict:
        return {"provider": "anthropic", "model": self.model, "max_tokens": self.max_tokens,
                "effort": self.effort, "fallbacks": self.fallbacks}

    def _client(self):
        if self._sdk is None:
            self._sdk = anthropic.Anthropic(timeout=self.timeout_s)
        return self._sdk

    def chat(self, messages: list[dict], json_schema: dict | None = None) -> LLMResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        kw = {"model": self.model, "max_tokens": self.max_tokens,
              "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"],
              "output_config": {"effort": self.effort}}
        if system:
            kw["system"] = system
        if json_schema is not None:
            kw["output_config"]["format"] = {"type": "json_schema", "schema": json_schema}
        if self.fallbacks:
            kw["fallbacks"], kw["betas"] = self.fallbacks, [FALLBACK_BETA]

        t0 = time.perf_counter()
        try:
            r = self._client().beta.messages.create(**kw)
        except anthropic.AuthenticationError as e:
            raise LLMError("Claude API: not signed in (run `ant auth login` or set ANTHROPIC_API_KEY)") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.type}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"Claude API unreachable: {e}") from e
        latency = time.perf_counter() - t0

        text = "" if r.stop_reason == "refusal" else "".join(b.text for b in r.content if b.type == "text")
        iterations = getattr(r.usage, "iterations", None) or []
        return LLMResponse(
            content=text,
            finish_reason=FINISH.get(r.stop_reason, r.stop_reason or ""),
            model=r.model,
            latency_s=round(latency, 3),
            usage={"prompt_tokens": r.usage.input_tokens, "completion_tokens": r.usage.output_tokens,
                   "fallback_used": any(getattr(i, "type", "") == "fallback_message" for i in iterations)},
            settings=self.settings,
        )
