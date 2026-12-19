# Pending proposal 20261219T074854-t8

> Paper portfolio only. Not investment advice.

**Hypothesis:** The strategy underperforms buy & hold in periods 3, 4, and 6 where strong trends exist (B&H +8.1%, +17.4%, +23.5% vs strategy +2.0%, +9.0%, +0.5%). Exit analysis shows mostly signal exits (13-25) with few stop exits (0-3), indicating premature closures on strong trends. Increasing max_hold_days from 20 to 35 will allow more upside capture during extended uptrends without changing entry logic, directly addressing the core underperformance while maintaining risk controls via existing RSI/trend_break exits.

**Expected effect:** Expected net improvement of +0.5% to +1.5% per period across research periods by capturing more trend upside in bull markets (periods 3,4,6) while maintaining downside protection via RSI/trend_break exits. Should reduce round trips slightly and improve risk-adjusted returns. Robust to ±10% change: max_hold_days=32-38 still provides meaningful extension without excessive drawdown risk.

| setting | current | proposed |
|---|---|---|
| `exit.max_hold_days` | 20 | 35 |

## Gates (all passed)

| gate | result | numbers |
|---|---|---|
| research | pass | mean gain +0.02% per year, better in 4/6 years |
| validation | pass | mean gain +1.26% per year, better in 3/4 years |
| assets | pass | better P&L in 6/8 assets |
| sensitivity | pass | neighbours: median gain +0.93%, worst +0.82% |

Total proposals tried so far (all rounds, valid or not): **8**. The more trials,
the more likely one passes by luck; treat a pass as a candidate, not a proof.

## Explanation (written by the LLM; it decides nothing)

We propose increasing the maximum trade hold time from 20 to 35 days to allow the strategy to capture more gains during strong market trends. This adjustment addresses current underperformance in specific periods where the strategy exited too early compared to simply buying and holding. Research results show the change passed tests with a small positive gain, though it historically lagged buy and hold in three trend-heavy years. Validation results on unseen future data confirm a positive average gain of about 1.26% across four test years. The strategy also performed better than buy and hold in six out of eight assets tested, with sensitivity checks showing stability around the proposed setting. However, the main risk is that holding positions longer could increase losses if market trends reverse before existing stop-losses trigger. This explanation outlines the configuration change and data but does not constitute investment advice or a recommendation to approve.

## Decide

    python -m swinglab approve 20261219T074854-t8

Approving copies `rules.yaml` here over `config/rules.yaml` and logs it. To reject, do nothing
(or delete this folder); the proposal stays in `logs/proposals.jsonl` either way.
