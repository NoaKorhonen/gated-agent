"""The one door to the locked final-test period.

    python -m swinglab.final_eval --yes

Rules of the door:
- It opens once per locked period. The opening is written to a hash-chained log
  (logs/locked_openings.jsonl) BEFORE any number is computed, so a crash or a look at partial
  output still counts as an opening. A second run is refused: testing again would need a new,
  never-seen period (new data after the current end date and a new split).
- It evaluates what exists at that moment: the current config/rules.yaml, and every
  experiment proposal that passed all four dev gates. Nothing found here can be fed back.
- Indicators warm up on the two years before the locked start (as in walk-forward);
  trades happen only inside the locked period.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from swinglab import logbook
from swinglab.backtest import metrics, run_backtest
from swinglab.benchmarks import buy_and_hold, random_timing, round_trips
from swinglab.guard import GuardError

OPENINGS_LOG = Path("logs/locked_openings.jsonl")
OUT_DIR = Path("reports/final")
WARMUP = pd.DateOffset(years=2)


def _sha_rules(rules: dict) -> str:
    return hashlib.sha256(yaml.safe_dump(rules, sort_keys=True).encode()).hexdigest()


def _ret(eq: pd.Series) -> float:
    return float(eq.iloc[-1] / eq.iloc[0] - 1)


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
    out = {
        "locked_period": {"start": lstart, "end": lend},
        "current_rules": m,
        "spy_buy_hold": _ret(buy_and_hold(sliced, {bench: 1.0}, limits, trade_from=t0)),
        "equal_weight_buy_hold": _ret(buy_and_hold(sliced, {t: 1 / len(tickers) for t in tickers}, limits,
                                                   trade_from=t0)),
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

    cache: dict[str, float] = {}

    def ret_of(rs: dict) -> float:
        key = _sha_rules(rs)
        if key not in cache:
            cache[key] = _ret(run_backtest(sliced, rs, limits, trade_from=t0).equity)
        return cache[key]

    for c in candidates:
        cr, br = ret_of(c["rules"]), ret_of(c["base_rules"])
        out["candidates"].append({"name": c["name"], "changes": c.get("changes"), "return": cr,
                                  "base_return": br, "survives": cr > br})

    logbook.append(log_path, {"event": "result", "locked_start": lstart,
                              "current_rules_return": m["total_return"], "spy_buy_hold": out["spy_buy_hold"],
                              "candidates_survived": sum(c["survives"] for c in out["candidates"]),
                              "candidates_tested": len(out["candidates"])})
    _write(out, Path(out_dir))
    return out


def _pct(x):
    return "n/a" if x is None else f"{x:+.1%}"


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
        "| | return | CAGR | max drawdown | Sharpe | round trips |",
        "|---|---|---|---|---|---|",
        f"| current rules | {_pct(m['total_return'])} | {_pct(m['cagr'])} | {_pct(m['max_drawdown'])} | "
        f"{m['sharpe']:.2f} | {m['n_round_trips']} |",
        f"| SPY buy & hold | {_pct(out['spy_buy_hold'])} | | | | |",
        f"| equal-weight buy & hold | {_pct(out['equal_weight_buy_hold'])} | | | | |",
        "",
    ]
    if rt:
        lines += [f"Random timing of the same trades ({rt['n_runs']} runs): median {_pct(rt['median'])}, "
                  f"5–95 % {_pct(rt['p05'])} … {_pct(rt['p95'])}; share at least as good as the rules: "
                  f"{rt['p_value']:.1%}.", ""]
    lines += ["## Proposals that passed all dev gates", ""]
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
    from swinglab import data as data_mod
    from swinglab import experiment, guard
    from swinglab.__main__ import load_limits
    from swinglab.rules import load_rules

    p = argparse.ArgumentParser(prog="python -m swinglab.final_eval", description=__doc__.split("\n\n")[0])
    p.add_argument("--experiment", default="phase4", help="experiments/<id> whose accepted proposals to test")
    p.add_argument("--n-random", type=int, default=1000)
    p.add_argument("--yes", action="store_true", help="really open the locked period (one time only)")
    args = p.parse_args()

    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    exp_dir = Path("experiments") / args.experiment
    cands = [{"name": f"{c['variant']}/{c['repeat']}/t{c['trial']}", "rules": c["rules"],
              "base_rules": c["base_rules"], "changes": c["proposal"]["changes"]}
             for c in (experiment.accepted_candidates(exp_dir) if exp_dir.exists() else [])]
    research = guard.trial_summary()["total_trials"]
    exp_trials = sum(logbook.verify(f) for f in exp_dir.glob("*/rep*/proposals.jsonl")) if exp_dir.exists() else 0
    stopped = experiment.set_aside_trials(exp_dir)
    trials = {"total": research + exp_trials + stopped,
              "detail": f"{research} research, {exp_trials} experiment, {stopped} in stopped runs"}
    if not args.yes:
        print(f"This opens the locked period ONCE and logs it. It would test the current rules and "
              f"{len(cands)} accepted proposal(s); {trials['total']} trials so far. Re-run with --yes.")
        return
    out = run_final(data_mod.load_universe(tickers), guard.load_splits(), data_mod.data_hash(tickers), lim,
                    load_rules("config/rules.yaml"), cands, n_random=args.n_random, trials=trials)
    print((OUT_DIR / "report.md").read_text(encoding="utf-8"))
    return out


if __name__ == "__main__":
    main()
