"""Research loop and acceptance pipeline (phase 3).

    agent proposes  ->  validated JSON  ->  4 gates  ->  pending/<id>/  ->  human `approve`

Gates, evaluated in order (stop at the first failure):
  1. research    better than the current rules on the RESEARCH years the agent was shown
                 (mean gain > 0 and better in a majority of years)
  2. validation  same test on VALIDATION years the agent never saw
  3. assets      validation P&L better for a majority of instruments (not one lucky asset)
  4. sensitivity every changed number moved +-10 %: validation gain must stay positive at the
                 median and no neighbour may lose more than 1 pp per year (no knife-edge optimum)

The agent only ever gets anonymised research-year numbers. For rejected proposals it is told
the failed gate's NAME, never validation numbers. That still leaks ~1 bit per trial, which is
why every trial is counted and reported (the more trials, the more likely a lucky pass).

Acceptance means "a robust improvement over the current rules", not "beats the market".
Benchmarks (SPY, buy & hold, random timing) are reported alongside; the final verdict needs
the locked test, which this loop never touches.
"""

import copy
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import yaml

from gated_agent import logbook
from gated_agent.agent.proposer import LEAVES, propose
from gated_agent.benchmarks import buy_and_hold
from gated_agent.rules import RulesError, load_rules, validate_rules
from gated_agent.walkforward import evaluate_window, make_windows

RULES_PATH = Path("config/rules.yaml")
LOGS_DIR = Path("logs")
PENDING_DIR = Path("pending")
DISCLAIMER = "> Paper portfolio only. Not investment advice."


# ---------- gates (pure functions, easy to test and explain) ----------

def stage_windows(base: list[float], cand: list[float]) -> dict:
    diffs = [c - b for b, c in zip(base, cand)]
    wins = sum(d > 0 for d in diffs)
    mean = sum(diffs) / len(diffs)
    return {"passed": mean > 0 and wins * 2 > len(diffs), "mean_gain": mean, "wins": wins, "n": len(diffs),
            "base": base, "candidate": cand}


def stage_assets(base: dict, cand: dict) -> dict:
    assets = sorted(set(base) | set(cand))
    better = [a for a in assets if cand.get(a, 0.0) > base.get(a, 0.0)]
    return {"passed": len(better) * 2 > len(assets), "better": len(better), "n": len(assets),
            "base": base, "candidate": cand}


def stage_sensitivity(gains: list[float], max_loss: float = 0.01) -> dict:
    if not gains:
        return {"passed": True, "note": "no numeric change to perturb", "gains": []}
    med, worst = statistics.median(gains), min(gains)
    return {"passed": med > 0 and worst > -max_loss, "median_gain": med, "worst_gain": worst, "gains": gains}


def neighbours(cand: dict, changes: list[dict], step: float) -> list[dict]:
    out = []
    for ch in changes:
        typ, lo, hi = LEAVES[ch["path"]]
        if typ is bool:
            continue
        v = ch["value"]
        d = max(1, round(abs(v) * step)) if typ is int else (abs(v) * step or (hi - lo) * 0.01)
        for sign in (-1, 1):
            n = copy.deepcopy(cand)
            node = n
            *parents, leaf = ch["path"].split(".")
            for k in parents:
                node = node[k]
            node[leaf] = v + sign * d if typ is int else round(v + sign * d, 6)
            try:
                validate_rules(n)
            except RulesError:
                continue
            out.append(n)
    return out


# ---------- evaluation ----------

def asset_pnl(fills, last_close: dict) -> dict:
    """P&L per asset after commissions (slippage is already in the fill prices).

    Positions still open at the end are valued at `last_close`, so the assets add up to the
    change in equity. Leaving them out hid up to a whole year's gain of a held asset.
    """
    cost, shares, pnl = {}, {}, {}
    for f in fills.itertuples():
        if f.side == "buy":
            cost[f.asset] = f.shares * f.price + f.commission
            shares[f.asset] = f.shares
        else:
            pnl[f.asset] = pnl.get(f.asset, 0.0) + f.shares * f.price - f.commission - cost.pop(f.asset)
            shares.pop(f.asset)
    for a, c in cost.items():  # still held
        pnl[a] = pnl.get(a, 0.0) + float(shares[a] * last_close[a]) - c
    return pnl


def _windows(dev, years):
    cal = next(iter(dev.values())).index
    return [w for w in make_windows(cal) if years[0] <= int(w.name) <= years[1]]


def window_eval(dev, rules, limits, years) -> list[dict]:
    out = []
    for w in _windows(dev, years):
        r = evaluate_window(dev, rules, limits, w)
        sells = r.fills[r.fills["side"] == "sell"]
        out.append({
            "window": w.name,
            "ret": float(r.equity.iloc[-1] / r.equity.iloc[0] - 1),
            "round_trips": int(len(sells)),
            "exposure": float((1 - r.cash / r.equity).mean()),
            "exits": sells["reason"].value_counts().to_dict(),
            "commission": float(r.fills["commission"].sum()),
            "pnl": asset_pnl(r.fills, {t: df["close"].loc[r.equity.index[-1]] for t, df in dev.items()}),
        })
    return out


def _sum_pnl(rows):
    tot = {}
    for r in rows:
        for a, v in r["pnl"].items():
            tot[a] = tot.get(a, 0.0) + v
    return tot


def evaluate_candidate(dev, base: dict, cand: dict, limits: dict, changes: list[dict]) -> dict:
    ag = limits["agent"]
    stages = {}
    rb, rc = window_eval(dev, base, limits, ag["research_years"]), window_eval(dev, cand, limits, ag["research_years"])
    stages["research"] = stage_windows([r["ret"] for r in rb], [r["ret"] for r in rc])
    if not stages["research"]["passed"]:
        return {"accepted": False, "failed_stage": "research", "stages": stages}

    vb, vc = window_eval(dev, base, limits, ag["validation_years"]), window_eval(dev, cand, limits, ag["validation_years"])
    base_v = [r["ret"] for r in vb]
    stages["validation"] = stage_windows(base_v, [r["ret"] for r in vc])
    if not stages["validation"]["passed"]:
        return {"accepted": False, "failed_stage": "validation", "stages": stages}

    stages["assets"] = stage_assets(_sum_pnl(vb), _sum_pnl(vc))
    if not stages["assets"]["passed"]:
        return {"accepted": False, "failed_stage": "assets", "stages": stages}

    gains = []
    for n in neighbours(cand, changes, ag["sensitivity_step"]):
        nv = [r["ret"] for r in window_eval(dev, n, limits, ag["validation_years"])]
        gains.append(sum(c - b for b, c in zip(base_v, nv)) / len(nv))
    stages["sensitivity"] = stage_sensitivity(gains)
    if not stages["sensitivity"]["passed"]:
        return {"accepted": False, "failed_stage": "sensitivity", "stages": stages}
    return {"accepted": True, "failed_stage": None, "stages": stages}


# ---------- what the agent sees ----------

def research_context(dev, rules: dict, limits: dict, history: list[str]) -> str:
    """Anonymised summary of the research years only: no tickers, no dates, no validation data."""
    alias = {t: f"asset {chr(ord('A') + i)}" for i, t in enumerate(sorted(dev))}
    rows = window_eval(dev, rules, limits, limits["agent"]["research_years"])
    tickers = sorted(dev)
    lines = ["## Results of the current rules on research periods (after costs)",
             "Periods are consecutive years; each starts with a fresh portfolio of 100,000.", "",
             "| period | strategy return | equal-weight buy & hold | round trips | avg invested | exits (signal/max_hold/stop) | commission |",
             "|---|---|---|---|---|---|---|"]
    for k, (r, w) in enumerate(zip(rows, _windows(dev, limits["agent"]["research_years"])), 1):
        data_w = {t: df.loc[w.fit_start : w.test_end] for t, df in dev.items()}
        ew = buy_and_hold(data_w, {t: 1 / len(tickers) for t in tickers}, limits, trade_from=w.test_start)
        ex = r["exits"]
        lines.append(f"| period {k} | {r['ret']:+.1%} | {ew.iloc[-1] / ew.iloc[0] - 1:+.1%} | {r['round_trips']} | "
                     f"{r['exposure']:.0%} | {ex.get('signal', 0)}/{ex.get('max_hold', 0)}/{ex.get('stop', 0)} | "
                     f"{r['commission']:,.0f} |")
    pnl = _sum_pnl(rows)
    lines += ["", "## P&L by asset over all research periods (after costs, open positions at period end included)"]
    lines += [f"- {alias[t]}: {pnl.get(t, 0.0):+,.0f}" for t in tickers]
    lines += ["", "## Earlier proposals for these rules (most recent last)"]
    lines += history[-15:] or ["(none yet)"]
    return "\n".join(lines)


def _history_line(rec: dict) -> str:
    if rec["status"] != "valid":
        return f"- trial {rec['trial']}: invalid answer ({rec['attempts'][-1]['error']})"
    ch = ", ".join(f"{c['path']}={c['value']}" for c in rec["proposal"]["changes"])
    ev = rec["evaluation"]
    verdict = "ACCEPTED (waiting for human approval)" if ev["accepted"] else f"REJECTED at gate '{ev['failed_stage']}'"
    r = ev["stages"].get("research")
    seen = f"research periods: mean change {r['mean_gain']:+.2%} per period, better in {r['wins']}/{r['n']} -> " if r else ""
    return f"- trial {rec['trial']}: {ch} -> {seen}{verdict}"


# ---------- the loop ----------

def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def run_round(client, dev, limits: dict, rules_path: Path = RULES_PATH, logs_dir: Path = LOGS_DIR,
              pending_dir: Path | None = PENDING_DIR, harness: bool = True, explain: bool = True,
              round_id: str | None = None, max_trials: int | None = None, stop_on_accept: bool = True) -> dict:
    """One research round. The experiment runner passes pending_dir=None (nothing goes to a human)
    and stop_on_accept=False (every trial in the budget is run, so shares are comparable)."""
    rules_path, logs_dir = Path(rules_path), Path(logs_dir)
    log = logs_dir / "proposals.jsonl"
    base = load_rules(rules_path)
    base_sha = _sha(rules_path.read_bytes())
    round_id = round_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    prior = logbook.read(log)
    trial = logbook.verify(log)  # also refuses to run on a tampered log
    history = [_history_line(r) for r in prior if r.get("base_rules_sha256") == base_sha]

    results, pending_id = [], None
    for _ in range(limits["agent"]["proposals_per_round"] if max_trials is None else max_trials):
        trial += 1
        context = research_context(dev, base, limits, history)
        res = propose(client, context, base, limits["agent"], harness=harness)
        rec = {"round": round_id, "trial": trial, "harness": harness, "llm": res["llm"],
               "base_rules_sha256": base_sha, "base_rules": base, "prompt_sha256": _sha(context),
               "status": res["status"],
               "attempts": res["attempts"], "proposal": res["proposal"]}
        if res["status"] == "valid":
            rec["evaluation"] = evaluate_candidate(dev, base, res["candidate"], limits, res["proposal"]["changes"])
        logbook.append(log, rec)
        history.append(_history_line(rec))
        results.append(rec)
        if res["status"] == "valid" and rec["evaluation"]["accepted"] and pending_dir is not None:
            pending_id = f"{round_id}-t{trial}"
            _write_pending(Path(pending_dir) / pending_id, rec, res["candidate"], base, client if explain else None, trial)
        if res["status"] == "valid" and rec["evaluation"]["accepted"] and stop_on_accept:
            break
    return {"round": round_id, "trials_this_round": len(results), "total_trials": trial,
            "pending": pending_id, "results": results}


def _write_pending(d: Path, rec: dict, cand: dict, base: dict, client, total_trials: int) -> None:
    from gated_agent.agent.explainer import explain

    d.mkdir(parents=True, exist_ok=True)
    (d / "rules.yaml").write_text("# Proposed by the researcher agent; applied only by `python -m gated_agent approve`.\n"
                                  + yaml.safe_dump(cand, sort_keys=False), encoding="utf-8", newline="\n")
    (d / "proposal.json").write_text(json.dumps(rec, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    explanation = explain(client, rec["proposal"], rec["evaluation"]) if client else "(explanation skipped)"
    st = rec["evaluation"]["stages"]
    rows = "\n".join(f"| {name} | {'pass' if s['passed'] else 'FAIL'} | {_stage_summary(name, s)} |"
                     for name, s in st.items())
    ch = "\n".join(f"| `{c['path']}` | {_get(base, c['path'])} | {c['value']} |" for c in rec["proposal"]["changes"])
    md = f"""# Pending proposal {d.name}

{DISCLAIMER}

**Hypothesis:** {rec['proposal']['hypothesis']}

**Expected effect:** {rec['proposal']['expected_effect']}

| setting | current | proposed |
|---|---|---|
{ch}

## Gates (all passed)

| gate | result | numbers |
|---|---|---|
{rows}

Total proposals tried so far (all rounds, valid or not): **{total_trials}**. The more trials,
the more likely one passes by luck; treat a pass as a candidate, not a proof.

## Explanation (written by the LLM; it decides nothing)

{explanation}

## Decide

    python -m gated_agent approve {d.name}

Approving copies `rules.yaml` here over `config/rules.yaml` and logs it. To reject, do nothing
(or delete this folder); the proposal stays in `logs/proposals.jsonl` either way.
"""
    (d / "report.md").write_text(md, encoding="utf-8", newline="\n")


def _get(rules, path):
    node = rules
    for k in path.split("."):
        node = node[k]
    return node


def _stage_summary(name, s):
    if name in ("research", "validation"):
        return f"mean gain {s['mean_gain']:+.2%} per year, better in {s['wins']}/{s['n']} years"
    if name == "assets":
        return f"better P&L in {s['better']}/{s['n']} assets"
    if s.get("gains"):
        return f"neighbours: median gain {s['median_gain']:+.2%}, worst {s['worst_gain']:+.2%}"
    return s.get("note", "")


def approve(pending_id: str, rules_path: Path = RULES_PATH, pending_dir: Path = PENDING_DIR,
            logs_dir: Path = LOGS_DIR) -> dict:
    rules_path, d = Path(rules_path), Path(pending_dir) / pending_id
    rec = json.loads((d / "proposal.json").read_text(encoding="utf-8"))
    approvals = Path(logs_dir) / "approvals.jsonl"
    if any(r["pending_id"] == pending_id for r in logbook.read(approvals)):
        raise RuntimeError(f"{pending_id} already approved")
    if _sha(rules_path.read_bytes()) != rec["base_rules_sha256"]:
        raise RuntimeError("stale proposal: config/rules.yaml changed since it was made")
    new = (d / "rules.yaml").read_bytes()
    validate_rules(yaml.safe_load(new))
    rules_path.write_bytes(new)
    return logbook.append(approvals, {"pending_id": pending_id, "from_sha256": rec["base_rules_sha256"],
                                      "to_sha256": _sha(new), "changes": rec["proposal"]["changes"]})
