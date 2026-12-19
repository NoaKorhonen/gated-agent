"""Phase 4: what does the harness add to the model? (variants in config/experiment.yaml)

    A = local model + harness      B = the same local model, no harness

Each variant is run `repeats` times. A repeat is one research round with the full trial
budget, starting from the same base rules and an empty history, logged in its own
hash-chained file (experiments/<id>/<variant>/repNN/proposals.jsonl). Repeats are therefore
independent, which is what makes a standard deviation meaningful.

Differences from `research`: nothing goes to pending/ (no human step in an experiment), and a
round does not stop at the first accepted proposal, so every repeat has the same number of
trials. Accepted candidates are later tested once on the locked period by final_eval.

A stopped run can be restarted: finished repeats are skipped and a partly finished repeat
continues with its remaining budget. Trials already logged are never removed.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

from swinglab import logbook, pipeline
from swinglab.agent.llm import make_client as _make_llm
from swinglab.agent.proposer import parse_and_apply

METRICS = ("valid_share", "valid_first_try_share", "research_pass_share", "validation_pass_share",
           "accepted_share", "mean_research_gain", "llm_seconds", "cost_usd", "output_tokens")


def default_client(variant: str, cfg: dict, rep: int):
    """Local models get a different seed per repeat; Claude has no seed (independent draws)."""
    cfg = dict(cfg)
    if cfg.get("provider") == "openai_compatible":
        cfg["seed"] = cfg.get("seed", 0) + rep
    return _make_llm(cfg)


def _log(exp_dir: Path, variant: str, rep: int) -> Path:
    return Path(exp_dir) / variant / f"rep{rep:02d}" / "proposals.jsonl"


def run_experiment(exp_dir, dev, limits: dict, rules_path, variants: dict, llms: dict, repeats: int,
                   make_client=default_client, progress=print) -> None:
    budget = limits["agent"]["proposals_per_round"]
    for rep in range(1, repeats + 1):  # interleave variants so a long run stays balanced if stopped
        for name, v in variants.items():
            log = _log(exp_dir, name, rep)
            done = logbook.verify(log)
            if done >= budget:
                continue
            client = make_client(name, llms[v["llm"]], rep)
            out = pipeline.run_round(client, dev, limits, rules_path=rules_path, logs_dir=log.parent,
                                     pending_dir=None, harness=v["harness"], explain=False,
                                     round_id=f"{name}-rep{rep:02d}", max_trials=budget - done,
                                     stop_on_accept=False)
            if progress:
                stages = [r["evaluation"]["failed_stage"] or "accepted" if r["status"] == "valid" else "invalid"
                          for r in out["results"]]
                progress(f"{name} rep{rep:02d}: {', '.join(stages)}")


def _repeat_metrics(rows: list[dict], price: tuple[float, float]) -> dict:
    n = len(rows)
    valid = [r for r in rows if r["status"] == "valid"]
    stage = lambda r: r["evaluation"]["failed_stage"]  # noqa: E731
    attempts = [a for r in rows for a in r["attempts"]]
    tin = sum(a["usage"].get("prompt_tokens", 0) for a in attempts)
    tout = sum(a["usage"].get("completion_tokens", 0) for a in attempts)
    gains = [r["evaluation"]["stages"]["research"]["mean_gain"] for r in valid
             if "research" in r["evaluation"].get("stages", {})]
    return {
        "trials": n,
        "valid_share": len(valid) / n,
        "valid_first_try_share": sum(r["status"] == "valid" and len(r["attempts"]) == 1 for r in rows) / n,
        "research_pass_share": sum(stage(r) != "research" for r in valid) / n,
        "validation_pass_share": sum(stage(r) not in ("research", "validation") for r in valid) / n,
        "accepted_share": sum(r["evaluation"]["accepted"] for r in valid) / n,
        "mean_research_gain": statistics.fmean(gains) if gains else None,
        "llm_seconds": sum(a["latency_s"] for a in attempts),
        "cost_usd": (tin * price[0] + tout * price[1]) / 1e6,
        "output_tokens": tout,
        "fallback_used": sum(bool(a["usage"].get("fallback_used")) for a in attempts),
        "models": sorted({a.get("model", "") for a in attempts}),
    }


def _accepted_ideas(rows: list[dict]) -> list[dict]:
    """Accepted proposals grouped by their exact changes: ten copies of one idea are one idea."""
    ideas = Counter(json.dumps({c["path"]: c["value"] for c in r["proposal"]["changes"]}, sort_keys=True)
                    for r in rows if r["status"] == "valid" and r["evaluation"]["accepted"])
    return [{"changes": json.loads(k), "count": n} for k, n in ideas.most_common()]


def set_aside_trials(exp_dir) -> int:
    """Trials of stopped runs, kept next to the experiment as <id>_*. Not compared, still counted."""
    exp_dir = Path(exp_dir)
    return sum(logbook.verify(f) for f in exp_dir.parent.glob(f"{exp_dir.name}_*/*/rep*/proposals.jsonl"))


def summarize(exp_dir, variants: dict, llms: dict, repeats: int) -> dict:
    out, total = {}, 0
    for name, v in variants.items():
        cfg = llms[v["llm"]]
        price = (cfg.get("price_in_per_mtok", 0.0), cfg.get("price_out_per_mtok", 0.0))
        reps, all_rows, accepted_repeats = [], [], 0
        for rep in range(1, repeats + 1):
            log = _log(exp_dir, name, rep)
            total += logbook.verify(log)
            rows = logbook.read(log)
            if rows:
                reps.append(_repeat_metrics(rows, price))
                all_rows += rows
                accepted_repeats += reps[-1]["accepted_share"] > 0
        mean, sd = {}, {}
        for m in METRICS:
            xs = [r[m] for r in reps if r[m] is not None]
            mean[m] = statistics.fmean(xs) if xs else None
            sd[m] = statistics.stdev(xs) if len(xs) > 1 else None
        ideas = _accepted_ideas(all_rows)
        out[name] = {"accepted_total": sum(i["count"] for i in ideas), "accepted_repeats": accepted_repeats,
                     "accepted_ideas": ideas, "llm": v["llm"], "harness": v["harness"], "repeats": reps, "mean": mean, "sd": sd,
                     "llm_settings": {k: cfg[k] for k in ("provider", "model", "effort", "temperature") if k in cfg}}
    return {"variants": out, "total_trials": total}


def accepted_candidates(exp_dir) -> list[dict]:
    """Every proposal that passed all four dev gates, rebuilt into full rules for final_eval."""
    found = []
    for log in sorted(Path(exp_dir).glob("*/rep*/proposals.jsonl")):
        logbook.verify(log)
        variant, rep = log.parent.parent.name, log.parent.name
        for r in logbook.read(log):
            if r["status"] == "valid" and r["evaluation"]["accepted"]:
                base = r["base_rules"]
                cand, _ = parse_and_apply(json.dumps(r["proposal"]), base, len(r["proposal"]["changes"]))
                found.append({"variant": variant, "repeat": rep, "trial": r["trial"],
                              "proposal": r["proposal"], "rules": cand, "base_rules": base})
    return found

