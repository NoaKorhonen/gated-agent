"""Re-evaluate every logged valid proposal with the current gate code and print what changed.

Read-only: the hash-chained logs keep the original verdicts. Identical proposals from the same
base rules are evaluated once. Uses the dev period only.
"""

import json
from collections import Counter
from pathlib import Path

from gated_agent import logbook
from gated_agent.__main__ import _dev
from gated_agent.agent.proposer import parse_and_apply
from gated_agent.pipeline import evaluate_candidate


def verdict(ev: dict) -> str:
    return "accepted" if ev["accepted"] else f"rejected at {ev['failed_stage']}"


if __name__ == "__main__":
    dev, limits = _dev()
    cache, total, flips = {}, 0, Counter()
    for log in [Path("logs/proposals.jsonl"), *sorted(Path("experiments").glob("*/*/rep*/proposals.jsonl"))]:
        logbook.verify(log)
        for r in logbook.read(log):
            if r["status"] != "valid":
                continue
            total += 1
            changes, base = r["proposal"]["changes"], r.get("base_rules")
            if base is None:  # the first round did not log its base rules; all five failed at research,
                assert r["evaluation"]["failed_stage"] == "research"  # which the asset gate cannot change
                continue
            key = json.dumps([base, changes], sort_keys=True)
            if key not in cache:
                cand, _ = parse_and_apply(json.dumps(r["proposal"]), base, len(changes))
                cache[key] = evaluate_candidate(dev, base, cand, limits, changes)
            old, new = r["evaluation"], cache[key]
            name = ", ".join(f"{c['path']}={c['value']}" for c in changes)
            group = log.parts[1] if log.parts[0] == "experiments" else "research"
            if "assets" in old["stages"]:
                n = new["stages"].get("assets", {}).get("better")
                flips[(group, name, verdict(old), old["stages"]["assets"]["better"], verdict(new), n)] += 1
            elif verdict(old) != verdict(new):
                flips[(group, name, verdict(old), None, verdict(new), None)] += 1
    print(f"{total} valid proposals, {len(cache)} distinct. Those that reached the asset gate, or changed:")
    for (group, name, vo, bo, vn, bn), k in sorted(flips.items(), key=str):
        print(f"{'CHANGED ' if vo != vn else 'same    '} {k}x {group}: {name}: {vo} ({bo}/8) -> {vn} ({bn}/8)")
