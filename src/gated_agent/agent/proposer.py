"""The researcher agent: builds the prompt, asks the LLM for ONE change to rules.yaml, validates it.

The LLM's whole interface to the system is: text in (a short anonymised summary + current
rules), JSON out. It has no tools, no files, no network. Its answer is never trusted:

  1. parse JSON                         -> "not valid JSON"
  2. check shape, allowed paths, types  -> e.g. "not an allowed path"
  3. apply to a COPY of the rules and run the same validate_rules() the engine uses

With the harness, a failed check is sent back as feedback and the model may retry (format
errors only: a retry is never given because the *results* were bad). Without the harness
(phase 4 variants A/C) there is one raw attempt: no system prompt, no schema, no feedback.
"""

import copy
import json

import yaml

from gated_agent.rules import SCHEMA, validate_rules


def _leaves(schema=SCHEMA, prefix=""):
    for key, sub in schema.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(sub, dict):
            yield from _leaves(sub, path)
        else:
            yield path, sub


LEAVES = dict(_leaves())


def allowed_paths() -> list[str]:
    return list(LEAVES)


def proposal_json_schema(max_changes: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string"},
            "changes": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_changes,
                "items": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "enum": allowed_paths()},
                                   "value": {"type": ["number", "boolean"]}},
                    "required": ["path", "value"],
                    "additionalProperties": False,
                },
            },
            "expected_effect": {"type": "string"},
        },
        "required": ["hypothesis", "changes", "expected_effect"],
        "additionalProperties": False,
    }


def menu_text() -> str:
    lines = []
    for path, (typ, lo, hi) in LEAVES.items():
        rng = "true/false" if typ is bool else f"{typ.__name__} in [{lo}, {hi}]"
        lines.append(f"- {path}: {rng}")
    return "\n".join(lines)


def _coerce(path: str, value):
    typ = LEAVES[path][0]
    if typ is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{path}: expected true/false, got {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected {typ.__name__}, got {value!r}")
    if typ is int:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{path}: expected int, got {value!r}")
        return int(value)
    return float(value) if isinstance(value, float) else value


def parse_and_apply(raw: str, rules: dict, max_changes: int) -> tuple[dict, dict]:
    """Return (candidate_rules, proposal) or raise ValueError with a message fit for feedback."""
    text = raw.strip()
    if text.startswith("```"):  # tolerate a markdown code fence around the JSON
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    try:
        p = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"answer is not valid JSON ({e.msg} at char {e.pos})") from None
    if not isinstance(p, dict):
        raise ValueError("answer must be a JSON object")
    for key in ("hypothesis", "expected_effect"):
        if not isinstance(p.get(key), str) or not p[key].strip():
            raise ValueError(f"field '{key}' must be a non-empty string")
    changes = p.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ValueError("'changes' must contain at least one change")
    if len(changes) > max_changes:
        raise ValueError(f"at most {max_changes} changes are allowed, got {len(changes)}")

    cand = copy.deepcopy(rules)
    seen, clean = set(), []
    for ch in changes:
        if not isinstance(ch, dict) or set(ch) != {"path", "value"}:
            raise ValueError("each change must be an object with exactly 'path' and 'value'")
        path = ch["path"]
        if path not in LEAVES:
            raise ValueError(f"'{path}' is not an allowed path")
        if path in seen:
            raise ValueError(f"'{path}' is changed twice")
        seen.add(path)
        value = _coerce(path, ch["value"])
        node = cand
        *parents, leaf = path.split(".")
        for k in parents:
            node = node[k]
        node[leaf] = value
        clean.append({"path": path, "value": value})
    validate_rules(cand)  # RulesError is a ValueError: "outside [lo, hi]", "min must be < max", ...
    if cand == rules:
        raise ValueError("the proposal does not change anything")
    return cand, {"hypothesis": p["hypothesis"].strip(), "changes": clean,
                  "expected_effect": p["expected_effect"].strip()}


def system_prompt(max_changes: int) -> str:
    return f"""You are a quantitative research assistant. A deterministic rule engine trades a paper
portfolio of 8 anonymised instruments (asset A..H) on daily bars. You never trade. You cannot
change costs, risk limits, data, the backtester or the evaluation. Your only job is to propose
ONE small, testable change to the rule configuration that you expect to improve returns after
costs, robustly across periods and assets.

How the engine works:
- Entry: every ENABLED entry block must be true at the close of day t; the order fills at the
  next open. At least one entry block must be enabled. fast_ema < slow_ema, rsi.min < rsi.max.
- Exit (next open): RSI above exit.rsi_above, or (if trend_break) fast EMA below slow EMA, or
  holding time >= max_hold_days. A fixed stop 8 % below entry always applies; exit.atr_stop
  adds a trailing stop that can only tighten it.
- Alternative mode, rotation.enabled: every rotation.rebalance_days days, hold the top_k assets by
  their lookback_days return (only those that rose, if abs_momentum). It replaces the entry
  blocks and the signal/time exits; the stops still apply. In rotation each position is 1/top_k
  of equity (top_k >= 2) and sizing.position_pct is ignored.
- Each position is sizing.position_pct of equity (max 0.10). Costs are 0.15 % per fill.

Allowed settings (path: type and range):
{menu_text()}

Your proposal is accepted only if it also improves results in LATER periods you cannot see,
across most assets, and does not collapse when each changed number moves by +-10 %.
Base the hypothesis on the numbers you are given. Do not repeat ideas that were rejected.

Answer with JSON only, no other text:
{{"hypothesis": "...", "changes": [{{"path": "...", "value": ...}}], "expected_effect": "..."}}
with 1 to {max_changes} changes."""


def user_prompt(context: str, rules: dict) -> str:
    return (f"## Current rules\n```yaml\n{yaml.safe_dump(rules, sort_keys=False)}```\n\n"
            f"{context}\n\nPropose one change.")


def raw_prompt(context: str, rules: dict) -> str:
    """No-harness variant: the same task and data, no system instructions, no schema, no menu."""
    return ("Below is a trading rule configuration and its backtest results. Suggest an improvement. "
            "Reply as JSON with fields hypothesis, changes (a list of {path, value} using dotted paths "
            "into the configuration) and expected_effect.\n\n" + user_prompt(context, rules))


def propose(client, context: str, rules: dict, agent_cfg: dict, harness: bool = True) -> dict:
    max_changes = agent_cfg["max_changes_per_proposal"]
    if harness:
        messages = [{"role": "system", "content": system_prompt(max_changes)},
                    {"role": "user", "content": user_prompt(context, rules)}]
        schema, tries = proposal_json_schema(max_changes), 1 + agent_cfg["max_retries"]
    else:
        messages = [{"role": "user", "content": raw_prompt(context, rules)}]
        schema, tries = None, 1

    attempts = []
    for _ in range(tries):
        resp = client.chat(messages, json_schema=schema)
        error = cand = proposal = None
        if resp.finish_reason == "length":
            error = "answer was truncated (hit max_tokens); answer shorter"
        elif not resp.content.strip():
            error = "empty answer"
        else:
            try:
                cand, proposal = parse_and_apply(resp.content, rules, max_changes)
            except ValueError as e:
                error = str(e)
        attempts.append({"raw": resp.content[:4000], "error": error, "finish_reason": resp.finish_reason,
                         "latency_s": resp.latency_s, "usage": resp.usage, "reasoning_chars": resp.reasoning_chars,
                         "model": resp.model})
        if error is None:
            return {"status": "valid", "proposal": proposal, "candidate": cand, "attempts": attempts,
                    "llm": client.settings, "harness": harness}
        messages = messages + [
            {"role": "assistant", "content": resp.content or "(empty)"},
            {"role": "user", "content": f"Your answer was rejected: {error}. Reply again with corrected JSON only."},
        ]
    return {"status": "invalid", "proposal": None, "candidate": None, "attempts": attempts,
            "llm": client.settings, "harness": harness}
