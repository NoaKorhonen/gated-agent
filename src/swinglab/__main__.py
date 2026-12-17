"""Command line: python -m swinglab {fetch,backtest}.

fetch     download data once into data/raw/ and lock the final-test split (data/splits.json)
backtest  run config/rules.yaml on the DEV period only (the locked period is never loaded)
"""

import argparse
import json
from pathlib import Path

import yaml

from swinglab import data as data_mod
from swinglab import guard
from swinglab.backtest import metrics, run_backtest
from swinglab.rules import load_rules

LIMITS = Path("config/limits.yaml")
RULES = Path("config/rules.yaml")


def load_limits(path: Path = LIMITS) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_fetch(args) -> None:
    lim = load_limits()
    u = lim["universe"]
    if guard.SPLITS_PATH.exists() and not args.force:
        print(f"{guard.SPLITS_PATH} exists: data is frozen. Use cached data (nothing to do).")
        return
    if args.force:
        raise SystemExit("Refusing: re-fetching would invalidate the locked split. "
                         "A new locked period needs a new, never-seen date range (see README).")
    manifest = data_mod.fetch_and_cache(u["tickers"], u["start"], u["end"])
    print("fetched:", json.dumps(manifest["rows"]))
    universe = data_mod.load_universe(u["tickers"])
    calendar = next(iter(universe.values())).index
    sha = data_mod.data_hash(u["tickers"])
    s = guard.create_splits(calendar, lim["split"]["locked_test_fraction"], sha)
    print("aligned trading days:", len(calendar))
    print("splits:", json.dumps({"dev": s["dev"], "locked_test": s["locked_test"]}, indent=2))


def cmd_backtest(args) -> None:
    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    splits = guard.load_splits()
    dev = guard.dev_view(data_mod.load_universe(tickers), splits, data_mod.data_hash(tickers))
    rules = load_rules(args.rules)
    res = run_backtest(dev, rules, lim)
    m = metrics(res.equity, res.fills)
    m["final_equity"] = round(float(res.equity.iloc[-1]), 2)
    m["costs_paid"] = round(float(res.fills["commission"].sum()), 2)
    m["exits_by_reason"] = res.fills[res.fills["side"] == "sell"]["reason"].value_counts().to_dict()
    print(json.dumps(m, indent=2))
    out = Path("results")
    out.mkdir(exist_ok=True)
    res.fills.to_csv(out / "dev_fills.csv", index=False, lineterminator="\n")
    res.equity.to_csv(out / "dev_equity.csv", lineterminator="\n")


def cmd_report(args) -> None:
    from swinglab.evaluate import evaluate_dev
    from swinglab.report import write_report

    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    splits = guard.load_splits()
    sha = data_mod.data_hash(tickers)
    dev = guard.dev_view(data_mod.load_universe(tickers), splits, sha)
    result = evaluate_dev(dev, load_rules(args.rules), lim, n_random=args.n_random)
    path = write_report(result, Path(args.out), {"data_sha256": sha, "rules": args.rules, "n_random": args.n_random})
    print(path.read_text(encoding="utf-8").split("## Whole dev period")[0])


def main() -> None:
    p = argparse.ArgumentParser(prog="swinglab", description="Paper-portfolio swing lab. Not investment advice.")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download data once and lock the final-test split")
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=cmd_fetch)
    b = sub.add_parser("backtest", help="backtest rules on the dev period")
    b.add_argument("--rules", default=str(RULES))
    b.set_defaults(func=cmd_backtest)
    r = sub.add_parser("report", help="phase 2: walk-forward + benchmarks report on the dev period")
    r.add_argument("--rules", default=str(RULES))
    r.add_argument("--n-random", type=int, default=1000)
    r.add_argument("--out", default="reports/phase2")
    r.set_defaults(func=cmd_report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
