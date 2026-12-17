# swing-lab

A paper-portfolio lab where **simple deterministic rules make every trade** and (from phase 3)
an LLM acts only as a *researcher* that proposes changes to `config/rules.yaml`. A proposal is
accepted only if it survives tests on data the model has never seen.

> **Paper portfolio only. Not investment advice.** No broker APIs, no real orders, ever.

The point of this project is honest measurement, not returns. "No rule beats the index after
costs" is a valid, reportable result.

Status: **phases 1–2 done** (engine; walk-forward and benchmarks). Phases 3–5 (agent, A–D
comparison, polish) are still to come.

## Reproduce from scratch

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 itself).

```bash
git clone <this repo> swing-lab && cd swing-lab
uv sync                              # exact versions from uv.lock
uv run pytest                        # all tests, incl. look-ahead tests
uv run python -m swinglab backtest   # baseline rules on the dev period
uv run python -m swinglab report     # phase 2 report -> reports/phase2/ (~2 min, 11,000 seeded runs)
```

The price data is committed in `data/raw/` (with `manifest.json` and a sha256), so no network
is needed and results are byte-identical. `python -m swinglab fetch` was run once to create it;
it refuses to run again, because re-fetching would invalidate the locked split.

> Windows note: if the repo sits in a very deep folder, numpy can fail to import because of the
> 260-character path limit. Put the venv on a short path:
> `$env:UV_PROJECT_ENVIRONMENT = "C:\venvs\swinglab"` before `uv sync`.

## Phase 1 result (dev period 2012-01-03 – 2023-12-01, after costs)

| | value |
|---|---|
| total return | −0.58 % |
| CAGR | −0.05 % |
| max drawdown | −9.4 % |
| round trips | 520 (exits: 274 max-hold, 218 signal, 28 stop) |
| commissions paid | $10,484 (slippage is in the fill prices on top of this) |

## Phase 2 result: the baseline rules have no edge

Full report: [reports/phase2/report.md](reports/phase2/report.md). Dev period only, after costs:

| | total return | max drawdown |
|---|---|---|
| Strategy (avg 28 % invested) | −0.6 % | −9.4 % |
| SPY buy & hold | +348.2 % | −33.7 % |
| Equal-weight buy & hold (8 ETFs) | +135.9 % | −28.9 % |
| Random timing of the same trades (1000 runs, median) | +3.4 % | |

- 67 % of random-timing runs did at least as well as the strategy, so its timing is no better
  than chance.
- Walk-forward (10 isolated test years 2014–2023): beats SPY in 2 years (2018, 2022: falling
  markets where being mostly in cash helped) and beats random timing at p < 5 % in 1 year (2017).
  With 10 tests, about 0.5 such "wins" are expected by luck alone.

**Benchmarks.** *Buy & hold* (SPY, and an equal-weight basket of all 8 ETFs) uses the same
costs and next-open fills. *Random timing* keeps the strategy's own trades (instruments, number,
holding times) but starts them on random, non-overlapping days, through the same backtester and
stop-loss. It separates timing skill from "being mostly in cash" and from the ETF choice.
**Walk-forward** windows are 2 years of warm-up ("fit", used by the agent in phase 3) followed
by 1 test year. Each window is a fresh 100,000 run on data cut at the window end.

## How it works (phase 1)

```
data/raw/*.csv ─► data.py (clean, align) ─► guard.dev_view (cut before locked period)
                                                 │
config/rules.yaml ─► rules.py (indicators.py) ─► entry/exit signals per day
                                                 │
config/limits.yaml ─► backtest.py + portfolio.py ─► fills, equity, metrics
```

| module | responsibility |
|---|---|
| `data.py` | one-time yfinance fetch, CSV cache, cleaning, common calendar, anonymisation (`asset A`, `day 120`) |
| `indicators.py` | EMA, Wilder RSI, volume ratio; all causal (use only past data) |
| `rules.py` | whitelist-validated `rules.yaml` → numeric features → boolean signals |
| `portfolio.py` | cash, long-only whole-share positions, commission, enforces the risk limits |
| `backtest.py` | daily event loop: fills at next open, intraday stop, max holding time, metrics |
| `guard.py` | creates the locked split once; `dev_view` is the only way dev runs get data |
| `walkforward.py` | 2y fit → 1y test windows, each evaluated in isolation |
| `benchmarks.py` | buy & hold, random timing of the strategy's own trades |
| `evaluate.py` / `report.py` | phase 2 numbers → markdown, CSV/JSON and charts in `reports/phase2/` |

### Leakage protections in place now

- **Locked final test**: the last 20 % of trading days (2023-12-04 – 2026-11-30, 750 days) were
  locked in `data/splits.json` right after the first fetch. Dev runs only get data through
  `guard.dev_view`, which cuts it and refuses to run if the data hash changed.
- **No look-ahead**: `tests/test_leakage.py` cuts the data at ~50 points and requires the
  indicator values (exact floats), signals, fills and equity up to the cut to be identical.
- **The leak test is itself tested**: `tests/test_leakage_detector.py` injects three look-ahead
  bugs and asserts that the leak test catches each one.
- **Next-day execution**: a signal at the close of day t fills at the open of day t+1 (tested).

## Assumptions (decided with the project owner)

| topic | choice | why |
|---|---|---|
| instruments | SPY, GLD, USO (S&P 500, gold, oil) + SLV, QQQ, TLT, EEM, VGK | owner chose gold, oil and S&P 500; with only 3 instruments the 10 % cap would leave ≥70 % cash and the robustness test "across instruments" would be thin, so 5 liquid ETFs were added |
| ETFs vs futures | ETFs | continuous futures have roll jumps and CL=F traded at −$37 in April 2020 |
| prices | yfinance `auto_adjust=True` (splits + dividends), USD, FX ignored | total-return-like series; USO's 2020 1:8 reverse split is adjusted |
| benchmark ("the index") | SPY buy & hold | |
| period | 2012-01-01 – 2026-11-30 | ~15 years, several regimes |
| locked final test | last 20 % of trading days | from the project brief |
| costs | 0.10 % commission + 0.05 % slippage per fill, both directions | |
| capital | 100,000 (USD) | |
| risk | max 10 % of equity per position at entry, max 10 positions, stop 8 % below entry fill, long only, no leverage | |
| fills | whole shares; sells before buys; buys in ticker order if cash is short | deterministic |
| stop-loss | triggers when the day's low ≤ stop; fills at the stop, or at the open if it gapped below | |
| RSI | Wilder smoothing seeded from the first change (not an SMA seed) | simpler; documented in code |

### Decisions for later phases

- **Local LLM runtime: LM Studio** (not Ollama, which the brief named). LM Studio is already
  installed and serves the same OpenAI-compatible API at `http://localhost:1234/v1`. Models
  available locally: `google/gemma-4-26b-a4b-qat`, `qwen/qwen3.5-9b`. Base URL and model go in
  `config/llm.yaml`, never in code.
- **The model never writes code.** It may only propose values for `config/rules.yaml`. To give
  it more room safely, phase 3 starts by widening the rule *menu* with pre-built, tested,
  leak-checked blocks. Every new block is off by default, so the phase 1–2 baseline is unchanged.

  | block | parameters the agent may set | notes |
  |---|---|---|
  | `entry.trend` / `entry.rsi` / `entry.volume` | existing + `enabled` | can be switched off |
  | `entry.bollinger` | `enabled`, `period`, `num_std` | buy when close ≤ lower band |
  | `entry.momentum` | `enabled`, `lookback_days`, `min_return` | require past return ≥ threshold |
  | `exit.atr_stop` | `enabled`, `period`, `multiplier` | trailing stop; can only be *tighter* than the locked 8 % stop |
  | `exit.max_hold_days` | range widened to 1–60 | |
  | `sizing.position_pct` | 0.02–0.10 | can never exceed the locked 10 % cap |

  Still locked (agent can never touch): costs, 10 % cap, 8 % hard stop, max positions, data split,
  backtester, evaluation, logs.
- **Visual monitoring (phase 5)**, still paper only:
  - a TradingView **Pine Script indicator generated from `rules.yaml`** that plots the same
    entry/exit signals on a chart (for eyeballing and the demo; Python stays the source of truth,
    numbers will not match exactly because data and cost handling differ);
  - **forward paper trading**: `python -m swinglab paper`, run once per trading day after the
    close, fetches the new bar, fills at the next open like the backtest, appends to a log and
    updates a simple monitoring page (portfolio, open positions, trades, vs SPY). Data after
    2026-11-30 is genuinely unseen, so this is the most honest test available.
  - No order execution, broker API or TradingView webhook will be built. If real money is ever
    considered, that is the owner's own decision and manual action; a sensible minimum bar is
    passing the locked final test and several months of forward paper trading, beating both SPY
    and random timing after costs.
- **Tools for the model: none** for now (no web, files or code execution). A sandboxed
  `backtest_on_dev` tool is a possible extra variant E in phase 4; not decided.

### Transparency notes

- During the one-time data quality check (NaNs, broken bars, split adjustment) I printed
  full-period summary stats, which include the locked period's largest daily moves. No strategy
  results were computed on the locked period.

## Limitations (so far)

- Daily bars only: intraday order of events is unknown (a stop and the day's high can't be ordered).
- Adjusted prices back-fill dividends into old prices; fine for returns, not for exact historical
  fill prices.
- Survivorship: the ETF list was picked today, with hindsight.
