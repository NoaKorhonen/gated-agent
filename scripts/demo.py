"""A 60-second tour with no LLM and nothing written to disk.

    uv run python -m gated_agent fetch    # once, downloads the prices
    uv run python scripts/demo.py
"""

import json
import time
from pathlib import Path

from gated_agent import data as data_mod
from gated_agent import final_eval, guard, logbook
from gated_agent.__main__ import _dev
from gated_agent.agent.proposer import parse_and_apply
from gated_agent.backtest import metrics, run_backtest
from gated_agent.benchmarks import buy_and_hold
from gated_agent.rules import load_rules


def step(n: int, title: str) -> None:
    print(f"\n[{n}/5] {title}\n" + "-" * 72)


def main() -> None:
    t0 = time.perf_counter()
    print("gated-agent demo. Paper portfolio only. Not investment advice.")
    dev, limits = _dev()
    rules = load_rules("config/rules.yaml")

    step(1, "Deterministic rules trade the development years, after costs")
    r = run_backtest(dev, rules, limits)
    m = metrics(r.equity, r.fills, r.cash)
    spy = buy_and_hold(dev, {"SPY": 1.0}, limits)
    print(f"{m['start']} to {m['end']}: rules {m['total_return']:+.1%} ({m['n_round_trips']} round trips, "
          f"{m['avg_exposure']:.0%} invested), SPY {spy.iloc[-1] / spy.iloc[0] - 1:+.1%}")

    step(2, "The model may only return JSON from a fixed menu; anything else is refused")
    for value in (500, 35):
        raw = json.dumps({"hypothesis": "hold longer", "expected_effect": "fewer trades",
                          "changes": [{"path": "exit.max_hold_days", "value": value}]})
        try:
            parse_and_apply(raw, rules, 3)
            print(f"max_hold_days = {value}: valid, goes on to the gates")
        except ValueError as e:
            print(f"max_hold_days = {value}: refused ({e})")

    step(3, "A real logged proposal, and what each gate decided")
    rec = next(x for x in reversed(logbook.read(Path("logs/proposals.jsonl"))) if x["evaluation"]["accepted"])
    print("change:", ", ".join(f"{c['path']} = {c['value']}" for c in rec["proposal"]["changes"]))
    for gate, s in rec["evaluation"]["stages"].items():
        print(f"  {gate:<12} {'pass' if s['passed'] else 'FAIL'}")

    step(4, "The same idea on the locked years (opened once, after the list was fixed)")
    final = json.loads(Path("reports/final/summary.json").read_text(encoding="utf-8"))
    print(f"  {'current rules':<16} {final['current_rules']['total_return']:+.1%}")
    for c in final["candidates"]:
        print(f"  {c['name']:<16} {c['return']:+.1%}  {'survives' if c['survives'] else 'does not survive'}")
    print(f"  {'SPY buy & hold':<16} {final['spy_buy_hold']:+.1%}")

    step(5, "Trying to open the locked years again")
    tickers = limits["universe"]["tickers"]
    try:
        final_eval.run_final(data_mod.load_universe(tickers), guard.load_splits(), data_mod.data_hash(tickers),
                             limits, rules, [])
        raise SystemExit("the locked period opened twice: this is a bug")
    except guard.GuardError as e:
        print(f"refused: {e}")
    n = logbook.verify(final_eval.OPENINGS_LOG)
    print(f"hash chain of the openings log verified ({n} records)")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s.")


if __name__ == "__main__":
    main()
