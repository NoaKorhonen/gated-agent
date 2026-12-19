"""The one door to the locked final-test period.

    python -m gated_agent.final_eval --yes

Rules of the door:
- It opens once per locked period. The opening is written to a hash-chained log
  (logs/locked_openings.jsonl) BEFORE any number is computed, so a crash or a look at partial
  output still counts as an opening. A second run is refused: testing again would need a new,
  never-seen period (new data after the current end date and a new split).
- It evaluates the current config/rules.yaml and the short list in config/final_candidates.yaml,
  which is committed before the opening. Nothing found here can be fed back.
- Indicators warm up on the two years before the locked start (as in walk-forward);
  trades happen only inside the locked period.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from gated_agent import logbook
from gated_agent.agent.proposer import parse_and_apply
from gated_agent.backtest import metrics, run_backtest
from gated_agent.benchmarks import buy_and_hold, random_timing, round_trips
from gated_agent.guard import GuardError
from gated_agent.report import chart_final

OPENINGS_LOG = Path("logs/locked_openings.jsonl")
OUT_DIR = Path("reports/final")
CANDIDATES = Path("config/final_candidates.yaml")
NO_FILLS = pd.DataFrame(columns=["side"])
WARMUP = pd.DateOffset(years=2)


def _sha_rules(rules: dict) -> str:
    return hashlib.sha256(yaml.safe_dump(rules, sort_keys=True).encode()).hexdigest()


def _ret(eq: pd.Series) -> float:
    return float(eq.iloc[-1] / eq.iloc[0] - 1)


def load_candidates(path, base: dict) -> list[dict]:
    """The pre-committed list: each entry's changes applied to the current rules and validated."""
    out, seen = [], set()
    for c in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["candidates"]:
        raw = json.dumps({"hypothesis": c["name"], "expected_effect": "see dev gates", "changes": c["changes"]})
        rules, _ = parse_and_apply(raw, base, len(c["changes"]))
        if _sha_rules(rules) in seen:
            raise ValueError(f"duplicate candidate: {c['name']}")
        seen.add(_sha_rules(rules))
        out.append({"name": c["name"], "rules": rules, "base_rules": base, "changes": c["changes"]})
    return out


def run_final(data: dict[str, pd.DataFrame], splits: dict, data_sha: str, limits: dict, rules: dict,
              candidates: list[dict], log_path: Path = OPENINGS_LOG, out_dir: Path = OUT_DIR,
              n_random: int = 1000, trials: dict | None = None) -> dict:
    if data_sha != splits["data_sha256"]:
        raise GuardError("data differs from the data the split was made on; refusing to open")
    lstart, lend = splits["locked_test"]["start"], splits["locked_test"]["end"]
    for r in logbook.read(log_path):
        if r["event"] == "opened" and r["locked_start"] == lstart:
            raise GuardError(f"locked period {lstart}..{lend} was already opened at {r['ts']}; "
                             "a new test needs a new, never-seen period")
    logbook.verify(log_path)
    logbook.append(log_path, {"event": "opened", "locked_start": lstart, "locked_end": lend,
                              "data_sha256": data_sha, "rules_sha256": _sha_rules(rules),
                              "candidates": [c["name"] for c in candidates], "trials": trials})

    t0 = pd.Timestamp(lstart)
    sliced = {t: df.loc[t0 - WARMUP: pd.Timestamp(lend)] for t, df in data.items()}
    tickers, bench = sorted(sliced), limits["universe"]["benchmark"]

    res = run_backtest(sliced, rules, limits, trade_from=t0)
    m = metrics(res.equity, res.fills, res.cash)
    trips = round_trips(res.fills, sliced[tickers[0]].index)
    spy = buy_and_hold(sliced, {bench: 1.0}, limits, trade_from=t0)
    ew = buy_and_hold(sliced, {t: 1 / len(tickers) for t in tickers}, limits, trade_from=t0)
    curves = {"current rules": res.equity}
    out = {
        "locked_period": {"start": lstart, "end": lend},
        "current_rules": m,
        "spy_buy_hold": _ret(spy),
        "spy_metrics": metrics(spy, NO_FILLS),
        "equal_weight_buy_hold": _ret(ew),
        "equal_weight_metrics": metrics(ew, NO_FILLS),
        "per_asset_buy_hold": {t: _ret(buy_and_hold(sliced, {t: 1.0}, limits, trade_from=t0)) for t in tickers},
        "random_timing": None,
        "candidates": [],
        "trials": trials,
    }
    if len(trips):
        r = random_timing(sliced, trips, rules, limits, n_runs=n_random, seed=7, trade_from=t0)["total_return"]
        out["random_timing"] = {"n_runs": n_random, "median": float(r.median()),
                                "p05": float(r.quantile(0.05)), "p95": float(r.quantile(0.95)),
                                "p_value": float((r >= m["total_return"]).mean())}

    cache = {_sha_rules(rules): res}

    def result_of(rs: dict):
        key = _sha_rules(rs)
        if key not in cache:
            cache[key] = run_backtest(sliced, rs, limits, trade_from=t0)
        return cache[key]

    for c in candidates:
        r = result_of(c["rules"])
        cr, br = _ret(r.equity), _ret(result_of(c["base_rules"]).equity)
        curves[c["name"]] = r.equity
        out["candidates"].append({"name": c["name"], "changes": c.get("changes"), "return": cr,
                                  "base_return": br, "survives": cr > br,
                                  "metrics": metrics(r.equity, r.fills, r.cash)})

    logbook.append(log_path, {"event": "result", "locked_start": lstart,
                              "current_rules_return": m["total_return"], "spy_buy_hold": out["spy_buy_hold"],
                              "candidates_survived": sum(c["survives"] for c in out["candidates"]),
                              "candidates_tested": len(out["candidates"])})
    _write(out, Path(out_dir))
    curves |= {"SPY": spy, "equal weight": ew}
    eq = pd.DataFrame(curves)
    eq.to_csv(Path(out_dir) / "equity.csv", float_format="%.2f", lineterminator="\n", index_label="date")
    chart_final(eq, Path(out_dir) / "equity.png")
    return out


def _pct(x):
    return "n/a" if x is None else f"{x:+.1%}"


def _row(name: str, m: dict) -> str:
    inv = f"{m['avg_exposure']:.0%}" if "avg_exposure" in m else ""
    return (f"| {name} | {_pct(m['total_return'])} | {_pct(m['cagr'])} | {_pct(m['max_drawdown'])} | "
            f"{m['sharpe']:.2f} | {m['n_round_trips'] or ''} | {inv} |")


def _write(out: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    m, rt = out["current_rules"], out["random_timing"]
    lines = [
        "# Final evaluation on the locked period",
        "",
        "> Paper portfolio only. Not investment advice. All numbers are after costs.",
        "",
        f"Locked period: {out['locked_period']['start']} – {out['locked_period']['end']}. "
        "Opened once; the opening is logged in `logs/locked_openings.jsonl`.",
        "",
        "| | return | CAGR | max drawdown | Sharpe | round trips | avg invested |",
        "|---|---|---|---|---|---|---|",
        _row("current rules", m),
        *[_row(c["name"], c["metrics"]) for c in out["candidates"]],
        _row("SPY buy & hold", out["spy_metrics"]),
        _row("equal-weight buy & hold", out["equal_weight_metrics"]),
        "",
        "![Growth of 100](equity.png)",
        "",
    ]
    if rt:
        lines += [f"Random timing of the same trades ({rt['n_runs']} runs): median {_pct(rt['median'])}, "
                  f"5–95 % {_pct(rt['p05'])} … {_pct(rt['p95'])}; share at least as good as the rules: "
                  f"{rt['p_value']:.1%}.", ""]
    lines += ["## Proposals that passed all dev gates (list fixed before the opening)", ""]
    if out["candidates"]:
        lines += ["| proposal | changes | return | its base rules | survives |", "|---|---|---|---|---|"]
        for c in out["candidates"]:
            ch = ", ".join(f"{x['path']}={x['value']}" for x in c.get("changes") or [])
            lines.append(f"| {c['name']} | {ch} | {_pct(c['return'])} | {_pct(c['base_return'])} | "
                         f"{'yes' if c['survives'] else 'no'} |")
    else:
        lines.append("None: no proposal passed all four gates on the dev data, so none was tested here.")
    if out["trials"]:
        lines += ["", f"Total proposals tried before this opening: **{out['trials']['total']}** "
                      f"({out['trials']['detail']})."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    from gated_agent import data as data_mod
    from gated_agent import experiment, guard
    from gated_agent.__main__ import load_limits
    from gated_agent.rules import load_rules

    p = argparse.ArgumentParser(prog="python -m gated_agent.final_eval", description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", default="phase4", help="experiments/<id> whose trials are counted")
    p.add_argument("--n-random", type=int, default=1000)
    p.add_argument("--yes", action="store_true", help="really open the locked period (one time only)")
    args = p.parse_args()

    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    exp_dir = Path("experiments") / args.experiment
    rules = load_rules("config/rules.yaml")
    cands = load_candidates(CANDIDATES, rules)
    research = guard.trial_summary()["total_trials"]
    exp_trials = sum(logbook.verify(f) for f in exp_dir.glob("*/rep*/proposals.jsonl")) if exp_dir.exists() else 0
    stopped = experiment.set_aside_trials(exp_dir)
    trials = {"total": research + exp_trials + stopped,
              "detail": f"{research} research, {exp_trials} experiment, {stopped} in stopped runs"}
    if not args.yes:
        print(f"This opens the locked period ONCE and logs it. It would test the current rules and "
              f"{len(cands)} candidate(s) ({', '.join(c['name'] for c in cands)}); {trials['total']} trials so far. Re-run with --yes.")
        return
    out = run_final(data_mod.load_universe(tickers), guard.load_splits(), data_mod.data_hash(tickers), lim,
                    rules, cands, n_random=args.n_random, trials=trials)
    print((OUT_DIR / "report.md").read_text(encoding="utf-8"))
    return out


if __name__ == "__main__":
    main()
