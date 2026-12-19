"""One human-requested trial: rotation with its default settings, through the same gates and log
as the agent's proposals. No LLM. Settings were fixed before the run (rules.yaml defaults).

lookback_days and top_k are listed although they equal the defaults, so that the sensitivity
gate perturbs them; switching `enabled` alone would give it nothing to test.
"""

import json

from gated_agent.__main__ import _dev
from gated_agent.agent.llm import LLMResponse
from gated_agent.pipeline import run_round

PROPOSAL = {
    "hypothesis": "Human trial: holding the 3 strongest of 8 ETFs by 6-month return keeps the "
                  "portfolio invested and trades less than the pullback rules.",
    "changes": [{"path": "rotation.enabled", "value": True},
                {"path": "rotation.lookback_days", "value": 126},
                {"path": "rotation.top_k", "value": 3}],
    "expected_effect": "Higher exposure and return than the current rules.",
}


class HumanProposal:
    settings = {"provider": "human", "model": "none"}

    def chat(self, messages, json_schema=None):
        return LLMResponse(content=json.dumps(PROPOSAL), finish_reason="stop", model="human", latency_s=0.0,
                           usage={}, settings=self.settings)


if __name__ == "__main__":
    dev, limits = _dev()
    out = run_round(HumanProposal(), dev, limits, harness=False, explain=False, max_trials=1)
    print(json.dumps({"trial": out["total_trials"], "pending": out["pending"],
                      **out["results"][0].get("evaluation", {"error": out["results"][0]["attempts"]})}, indent=1))
