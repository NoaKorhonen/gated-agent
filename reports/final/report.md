# Final evaluation on the locked period

> Paper portfolio only. Not investment advice. All numbers are after costs.

Locked period: 2023-12-04 – 2026-11-30. Opened once; the opening is logged in `logs/locked_openings.jsonl`.

| | return | CAGR | max drawdown | Sharpe | round trips | avg invested |
|---|---|---|---|---|---|---|
| current rules | +14.7% | +4.7% | -6.7% | 0.80 | 163 | 34% |
| hold 35 days | +13.6% | +4.3% | -9.5% | 0.70 | 124 | 39% |
| hold 40 days | +12.1% | +3.9% | -10.6% | 0.63 | 114 | 39% |
| hold 60 days | +14.1% | +4.5% | -10.5% | 0.71 | 99 | 41% |
| SPY buy & hold | +66.6% | +18.6% | -18.7% | 1.16 |  |  |
| equal-weight buy & hold | +62.9% | +17.7% | -21.6% | 1.05 |  |  |

![Growth of 100](equity.png)

Random timing of the same trades (1000 runs): median +12.2%, 5–95 % +2.6% … +23.7%; share at least as good as the rules: 36.3%.

## Proposals that passed all dev gates (list fixed before the opening)

| proposal | changes | return | its base rules | survives |
|---|---|---|---|---|
| hold 35 days | exit.max_hold_days=35 | +13.6% | +14.7% | no |
| hold 40 days | exit.max_hold_days=40 | +12.1% | +14.7% | no |
| hold 60 days | exit.max_hold_days=60 | +14.1% | +14.7% | no |

Total proposals tried before this opening: **133** (9 research, 100 experiment, 24 in stopped runs).
