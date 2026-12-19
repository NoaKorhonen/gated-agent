"""Command line: python -m gated_agent {fetch,backtest}.

fetch     download data once into data/raw/ and lock the final-test split (data/splits.json)
backtest  run config/rules.yaml on the DEV period only (the locked period is never loaded)
"""

import argparse
import json
from pathlib import Path

import yaml

from gated_agent import data as data_mod
from gated_agent import guard
from gated_agent.backtest import metrics, run_backtest
from gated_agent.rules import load_rules

LIMITS = Path("config/limits.yaml")
RULES = Path("config/rules.yaml")


def load_limits(path: Path = LIMITS) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_fetch(args) -> None:
    lim = load_limits()
    u = lim["universe"]
    if guard.SPLITS_PATH.exists() and not args.force and not any(data_mod.RAW_DIR.glob("*.csv")):
        same = guard.restore_data(data_mod.fetch_yfinance(u["tickers"], u["start"], u["end"]), data_mod.RAW_DIR)
        print("prices downloaded:", "identical to the original snapshot" if same else
              "Yahoo has re-adjusted some prices since the original snapshot, so results will differ slightly")
        return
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
    from gated_agent.evaluate import evaluate_dev
    from gated_agent.report import write_report

    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    splits = guard.load_splits()
    sha = data_mod.data_hash(tickers)
    dev = guard.dev_view(data_mod.load_universe(tickers), splits, sha)
    result = evaluate_dev(dev, load_rules(args.rules), lim, n_random=args.n_random)
    path = write_report(result, Path(args.out), {"data_sha256": sha, "rules": args.rules, "n_random": args.n_random})
    print(path.read_text(encoding="utf-8").split("## Whole dev period")[0])


def _dev():
    lim = load_limits()
    tickers = lim["universe"]["tickers"]
    return guard.dev_view(data_mod.load_universe(tickers), guard.load_splits(), data_mod.data_hash(tickers)), lim


def cmd_research(args) -> None:
    from gated_agent.agent.llm import load_llm_config, make_client
    from gated_agent.pipeline import run_round

    dev, lim = _dev()
    cfg = load_llm_config()
    if args.model:
        cfg["model"] = args.model
    client = make_client(cfg)
    for _ in range(args.rounds):
        out = run_round(client, dev, lim, harness=not args.no_harness)
        for r in out["results"]:
            if r["status"] != "valid":
                line = f"invalid after {len(r['attempts'])} attempt(s): {r['attempts'][-1]['error']}"
            else:
                ch = ", ".join(f"{c['path']}={c['value']}" for c in r["proposal"]["changes"])
                ev = r["evaluation"]
                line = f"{ch} -> {'ACCEPTED' if ev['accepted'] else 'rejected at ' + ev['failed_stage']}"
            secs = sum(a["latency_s"] for a in r["attempts"])
            print(f"trial {r['trial']} ({secs:.0f}s): {line}")
        print(f"round {out['round']}: pending = {out['pending']}")
    print(json.dumps(guard.trial_summary(), indent=2))


def _exp_cfg(args) -> dict:
    with open("config/experiment.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.variants:
        cfg["variants"] = {k: v for k, v in cfg["variants"].items() if k in args.variants.split(",")}
    if args.repeats:
        cfg["repeats"] = args.repeats
    return cfg


def cmd_experiment(args) -> None:
    from gated_agent import experiment

    dev, lim = _dev()
    cfg = _exp_cfg(args)
    experiment.run_experiment(Path("experiments") / cfg["id"], dev, lim, Path("config/rules.yaml"),
                              cfg["variants"], cfg["llms"], cfg["repeats"])


def cmd_experiment_report(args) -> None:
    from gated_agent import experiment
    from gated_agent.report import write_experiment_report

    cfg = _exp_cfg(args)
    s = experiment.summarize(Path("experiments") / cfg["id"], cfg["variants"], cfg["llms"], cfg["repeats"])
    s["set_aside_trials"] = experiment.set_aside_trials(Path("experiments") / cfg["id"])
    s["research_trials"] = guard.trial_summary()["total_trials"]
    print(write_experiment_report(s, cfg, Path("reports/phase4")))


def cmd_approve(args) -> None:
    from gated_agent.pipeline import approve

    rec = approve(args.pending_id)
    print(f"approved {args.pending_id}: config/rules.yaml updated ({rec['to_sha256'][:12]})")


def cmd_trials(args) -> None:
    print(json.dumps(guard.trial_summary(), indent=2))


def main() -> None:
    p = argparse.ArgumentParser(prog="gated_agent", description="LLM proposals tested on a paper portfolio. Not investment advice.")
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
    rs = sub.add_parser("research", help="phase 3: let the LLM propose rule changes (writes logs/, pending/)")
    rs.add_argument("--rounds", type=int, default=1)
    rs.add_argument("--model", help="override config/llm.yaml model")
    rs.add_argument("--no-harness", action="store_true", help="raw single attempt, no schema/feedback")
    rs.set_defaults(func=cmd_research)
    ap = sub.add_parser("approve", help="human decision: apply a pending proposal to config/rules.yaml")
    ap.add_argument("pending_id")
    ap.set_defaults(func=cmd_approve)
    for name, fn, hlp in (("experiment", cmd_experiment, "phase 4: run the A-D experiment (resumable)"),
                          ("experiment-report", cmd_experiment_report, "phase 4: mean and SD per variant")):
        ex = sub.add_parser(name, help=hlp)
        ex.add_argument("--variants", help="comma-separated subset, e.g. A,B")
        ex.add_argument("--repeats", type=int)
        ex.set_defaults(func=fn)
    tr = sub.add_parser("trials", help="verify logs and show the total number of proposals tried")
    tr.set_defaults(func=cmd_trials)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
