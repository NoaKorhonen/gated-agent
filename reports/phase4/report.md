# Phase 4 report: with and without the harness

> Paper portfolio only. Not investment advice. All numbers are after costs.

Experiment `phase4`: 10 independent repeats per variant, each one research round
with the full trial budget from the same base rules and an empty history. Values are
**mean ± sample SD over repeats**. Shares are per trial.

> **Correction:** The asset gate was corrected on 2026-12-19 (it had ignored positions still open at year-end). Re-evaluated with the fix, `exit.max_hold_days = 40` (3 trials in B) changes from rejected to accepted: B has 24 acceptances (48 % ± 30 %), 2 distinct ideas and 9 of 10 repeats with an acceptance. A is unchanged. See `scripts/recheck_gates.py`.

| variant | model | harness | repeats | valid answer | valid on 1st try | passes research gate | passes validation gate | accepted (all 4 gates) | mean research-year gain | model time / repeat | cost / repeat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | qwen/qwen3.5-9b | yes | 10 | 100% ± 0% | 96% ± 8% | 18% ± 18% | 10% ± 11% | 8% ± 10% | -0.21 pp ± +0.13 pp | 266 s ± 75 s | $0.00 ± $0.00 |
| B | qwen/qwen3.5-9b | no | 10 | 78% ± 18% | 78% ± 18% | 52% ± 27% | 48% ± 30% | 42% ± 37% | +0.15 pp ± +0.26 pp | 779 s ± 66 s | $0.00 ± $0.00 |

## Accepted proposals, duplicates removed

| variant | accepted proposals | distinct ideas | repeats with an acceptance | the ideas |
|---|---|---|---|---|
| A | 4 | 1 | 4 | `exit.max_hold_days = 35` (4x) |
| B | 21 | 1 | 6 | `exit.max_hold_days = 60` (21x) |

## Notes

- **Total trials so far: 133** (100 in this experiment, 9
  in `research` runs, 24 in stopped runs that are not compared here). Every one is in a hash-chained log; the more trials, the more likely
  a lucky survivor, which is why the locked period exists.
- "Passes validation gate" = the proposal also beat the current rules on the validation years
  it never saw. "Survives the locked period" is measured once, by `final_eval`, for accepted
  proposals only.
- Mean research-year gain: average change in yearly return vs. current rules, over valid proposals.
- Cost: tokens × list price; output tokens include hidden thinking. Local model cost is $0 (electricity not counted).
- Cloud answers served by a fallback model: 0.
