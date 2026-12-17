# Phase 2 report: rules vs. benchmarks (dev period)

> Paper portfolio only. Not investment advice. All numbers are after costs.

Period: 2012-01-03 – 2023-12-01 (dev only; the locked final-test period was not loaded).
Rules: `config/rules.yaml` (baseline). Data sha256: `77172ba7304f7b72…`.
Costs: 0.10 % commission + 0.05 % slippage per fill. Random runs: 1000 (seeded).

## Verdict

- Beats SPY buy & hold over the dev period: **no** (-0.6% vs +348.2%).
- Beats equal-weight buy & hold: **no** (+135.9%).
- Beats random timing of the same trades: **no** (share of 1000 random runs at least as good: 67.2%; significant if < 5 %).
- Walk-forward: beats SPY in 2 of 10 test years; beats random timing (p < 5 %) in 1 of 10.

## Whole dev period

| | total return | CAGR | max drawdown | Sharpe | notes |
|---|---|---|---|---|---|
| Strategy | -0.6% | -0.0% | -9.4% | 0.01 | 520 round trips, avg exposure 28% |
| SPY buy & hold | +348.2% | +13.4% | -33.7% | 0.84 |  |
| Equal-weight buy & hold (8 ETFs) | +135.9% | +7.5% | -28.9% | 0.58 |  |

Random timing (same trades on random days): median +3.4%,
5–95 % range -10.7% … +20.9%.

Costs: commission $10,484 on $10,483,926 traded;
slippage ≈ $5,242 on top (inside fill prices).

Buy & hold per instrument: EEM +30.3% · GLD +23.3% · QQQ +663.4% · SLV -18.0% · SPY +348.2% · TLT +4.3% · USO -77.9% · VGK +116.9%

![equity](equity.png)

![random timing](random_timing.png)

## Walk-forward test years

Each year is run on its own: fresh 100,000, indicators warmed up on the previous two years,
trading only inside the test year.

| test year | strategy | SPY | equal weight | random median | p-value vs random | round trips | exposure |
|---|---|---|---|---|---|---|---|
| 2014 | +1.3% | +14.2% | -1.4% | +0.3% | 28.6% | 40 | 31% |
| 2015 | -7.7% | +1.8% | -9.3% | -2.7% | 99.5% | 42 | 27% |
| 2016 | +2.0% | +13.2% | +8.1% | +1.5% | 45.1% | 47 | 31% |
| 2017 | +9.0% | +20.4% | +17.4% | +3.9% | 0.4% | 48 | 38% |
| 2018 | -3.5% | -5.4% | -9.5% | -3.5% | 50.9% | 40 | 22% |
| 2019 | +0.5% | +31.9% | +23.5% | +4.1% | 94.2% | 50 | 30% |
| 2020 | -0.5% | +18.4% | +12.7% | +5.4% | 93.8% | 47 | 28% |
| 2021 | +3.5% | +30.5% | +13.1% | +2.8% | 35.9% | 49 | 34% |
| 2022 | -4.3% | -18.9% | -11.0% | -1.5% | 84.8% | 28 | 14% |
| 2023 | -2.6% | +20.9% | +11.8% | +1.0% | 94.6% | 39 | 26% |

![windows](windows.png)

## How to read this

- **SPY / equal weight** answer "was it worth trading at all instead of holding?".
- **Random timing** answers "is the *timing* skilful?": it keeps the strategy's instruments,
  number of trades and holding times, so being mostly in cash or picking ETFs is not credited.
- **Exposure** is the average share of the portfolio invested. With a 10 % cap per position and
  few signals the strategy is mostly in cash, so it cannot keep up with buy & hold in a rising
  market even with good timing.
