"""Explainer: the LLM describes an accepted proposal in plain language for the human reviewer.

It decides nothing and its text is never fed back to the proposer. If the model is not
reachable, the report says so instead of failing the round.
"""

import json

from gated_agent.agent.llm import LLMError

PROMPT = """You explain a proposed change to a trading-rule configuration to a non-expert who
will decide whether to approve it. You do not decide anything. In 5-8 plain sentences:
what changes, why it might help, what the test numbers below show (research years were seen
by the proposer, validation years were not), and the main risk or doubt. No advice to invest.

Proposal:
{proposal}

Test results (returns are fractions per year, after costs):
{evaluation}"""


def explain(client, proposal: dict, evaluation: dict) -> str:
    slim = {name: {k: v for k, v in s.items() if k not in ("base", "candidate")}
            for name, s in evaluation["stages"].items()}
    msg = PROMPT.format(proposal=json.dumps(proposal, indent=2), evaluation=json.dumps(slim, indent=2))
    try:
        r = client.chat([{"role": "user", "content": msg}])
    except LLMError as e:
        return f"(explanation unavailable: {e})"
    return r.content.strip() or "(explanation unavailable: empty answer)"
