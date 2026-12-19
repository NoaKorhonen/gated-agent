import json

import pytest

from gated_agent.agent.llm import LLMResponse
from gated_agent.agent.proposer import allowed_paths, parse_and_apply, propose, proposal_json_schema
from gated_agent.logbook import LogError, append, read, verify


class FakeLLM:
    """Returns canned replies in order and records what it was sent."""

    def __init__(self, replies, finish="stop"):
        self.replies, self.finish, self.calls = list(replies), finish, []

    @property
    def settings(self):
        return {"provider": "fake", "model": "fake-1", "temperature": 0.2, "seed": 0}

    def chat(self, messages, json_schema=None):
        self.calls.append({"messages": messages, "schema": json_schema})
        content = self.replies.pop(0)
        return LLMResponse(content=content, finish_reason=self.finish, model="fake-1", latency_s=0.01,
                           usage={"completion_tokens": 3}, settings=self.settings)


def prop(changes, hypothesis="h"):
    return json.dumps({"hypothesis": hypothesis, "changes": changes, "expected_effect": "e"})


AGENT = {"max_changes_per_proposal": 3, "max_retries": 2}


def test_schema_lists_every_rule_leaf():
    paths = allowed_paths()
    assert "entry.rsi.min" in paths and "exit.atr_stop.multiplier" in paths and "sizing.position_pct" in paths
    s = proposal_json_schema(3)
    assert s["properties"]["changes"]["items"]["properties"]["path"]["enum"] == paths
    assert s["properties"]["changes"]["maxItems"] == 3


def test_parse_and_apply_valid(rules_cfg):
    cand, p = parse_and_apply(prop([{"path": "entry.rsi.min", "value": 40}]), rules_cfg, 3)
    assert cand["entry"]["rsi"]["min"] == 40 and rules_cfg["entry"]["rsi"]["min"] == 30  # original untouched
    assert p["changes"] == [{"path": "entry.rsi.min", "value": 40}]


@pytest.mark.parametrize(
    "raw, msg",
    [
        ("not json", "not valid JSON"),
        (json.dumps({"changes": []}), "hypothesis"),
        (prop([]), "at least one change"),
        (prop([{"path": "costs.commission_pct", "value": 0}]), "not an allowed path"),
        (prop([{"path": "entry.rsi.min", "value": 40}, {"path": "entry.rsi.min", "value": 41}]), "twice"),
        (prop([{"path": "entry.rsi.min", "value": 1}] * 1 + [{"path": f"entry.rsi.{k}", "value": 1}
                                                              for k in ("max", "period", "enabled")]), "at most 3"),
        (prop([{"path": "entry.rsi.period", "value": 14.5}]), "expected int"),
        (prop([{"path": "entry.rsi.min", "value": 90}]), "min must be < max"),
        (prop([{"path": "exit.max_hold_days", "value": 500}]), "outside"),
    ],
)
def test_parse_and_apply_rejects(rules_cfg, raw, msg):
    with pytest.raises(ValueError, match=msg):
        parse_and_apply(raw, rules_cfg, 3)


def test_integer_valued_float_is_accepted(rules_cfg):
    cand, _ = parse_and_apply(prop([{"path": "entry.rsi.period", "value": 21.0}]), rules_cfg, 3)
    assert cand["entry"]["rsi"]["period"] == 21 and isinstance(cand["entry"]["rsi"]["period"], int)


def test_propose_first_try(rules_cfg):
    llm = FakeLLM([prop([{"path": "exit.max_hold_days", "value": 30}])])
    r = propose(llm, "CONTEXT", rules_cfg, AGENT, harness=True)
    assert r["status"] == "valid" and len(r["attempts"]) == 1
    assert r["candidate"]["exit"]["max_hold_days"] == 30
    assert llm.calls[0]["schema"] is not None
    assert llm.calls[0]["messages"][0]["role"] == "system"


def test_propose_retries_with_error_feedback(rules_cfg):
    llm = FakeLLM(["oops", prop([{"path": "entry.rsi.min", "value": 99}]), prop([{"path": "entry.rsi.min", "value": 40}])])
    r = propose(llm, "CONTEXT", rules_cfg, AGENT, harness=True)
    assert r["status"] == "valid" and len(r["attempts"]) == 3
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "not valid JSON" in feedback
    assert "min must be < max" in llm.calls[2]["messages"][-1]["content"]


def test_propose_gives_up_after_max_retries(rules_cfg):
    llm = FakeLLM(["bad"] * 5)
    r = propose(llm, "CONTEXT", rules_cfg, AGENT, harness=True)
    assert r["status"] == "invalid" and len(r["attempts"]) == 3 and r["candidate"] is None


def test_truncated_answer_is_a_format_error(rules_cfg):
    llm = FakeLLM([prop([{"path": "entry.rsi.min", "value": 40}])] * 3, finish="length")
    r = propose(llm, "CONTEXT", rules_cfg, AGENT, harness=True)
    assert r["status"] == "invalid" and "truncated" in r["attempts"][0]["error"]


def test_no_harness_is_one_raw_attempt(rules_cfg):
    llm = FakeLLM(["bad", prop([{"path": "entry.rsi.min", "value": 40}])])
    r = propose(llm, "CONTEXT", rules_cfg, AGENT, harness=False)
    assert r["status"] == "invalid" and len(r["attempts"]) == 1
    assert llm.calls[0]["schema"] is None
    assert all(m["role"] != "system" for m in llm.calls[0]["messages"])


def test_logbook_is_append_only_and_tamper_evident(tmp_path):
    log = tmp_path / "log.jsonl"
    append(log, {"a": 1})
    append(log, {"a": 2})
    assert [r["a"] for r in read(log)] == [1, 2]
    assert verify(log) == 2
    lines = log.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"a": 1', '"a": 9')
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LogError):
        verify(log)
