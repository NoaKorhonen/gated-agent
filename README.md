# swing-lab

A paper-portfolio lab where **simple deterministic rules make every trade** and (from phase 3)
an LLM acts only as a *researcher* that proposes changes to `config/rules.yaml`. A proposal is
accepted only if it survives tests on data the model has never seen.

> **Paper portfolio only. Not investment advice.** No broker APIs, no real orders, ever.

The point of this project is honest measurement, not returns. "No rule beats the index after
costs" is a valid, reportable result.

Status: **phases 1–3 done** (engine; walk-forward and benchmarks; LLM researcher with gates and
human approval). **Phase 4 is done as a with/without-harness comparison on one local model (A vs. B, 10 repeats each)**; the Gemma
variants were stopped and the Claude variants never run, so it does not compare models. Phase 5 (polish) is still to come.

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

## Phase 3: the LLM researcher

```bash
# LM Studio: load a model and start its local server (http://localhost:1234)
uv run python -m swinglab research --rounds 1     # up to 5 proposals, logged, gated
uv run python -m swinglab trials                  # verify logs, total trials (overfitting meter)
uv run python -m swinglab approve <pending-id>    # the ONLY way a proposal reaches config/rules.yaml
```

```
research-year summary (anonymised) ─► LLM ─► JSON proposal ─► validate (schema + engine rules)
        ▲                                         │ format error: feedback + retry (max 2)
        │ gate name only                          ▼
        └──────── history ◄── 4 gates: research → validation (unseen) → assets → ±10 % sensitivity
                                                  │ all passed
                                                  ▼
                              pending/<id>/report.md  ──(human: approve)──► config/rules.yaml
every proposal, valid or not ─► logs/proposals.jsonl (append-only, sha256-chained)
```

What the model gets: the current `rules.yaml`, a table of the current rules' results on six
**research** years (named "period 1..6"), P&L per instrument (named "asset A..H"), the menu of
allowed settings with ranges, and one line per earlier proposal for these rules (its research
numbers and the name of the gate it failed). It never sees tickers, dates, raw prices,
validation-year numbers or the locked test. It has no tools.

| gate | passes if | why |
|---|---|---|
| research | mean gain > 0 vs current rules and better in a majority of research years | it must at least work where the model looked |
| validation | the same on validation years 2020–2023, which the model never sees | out-of-sample check |
| assets | validation P&L better for a majority of the 8 instruments | not one lucky asset |
| sensitivity | each changed number moved ±10 %: median validation gain > 0, none worse than −1 pp/yr | no knife-edge optimum |

Passing means "a robust improvement over the current rules", not "beats the market". A human
still decides. Telling the model *which* gate failed leaks about one bit of validation
information per trial, so the total number of trials is reported everywhere.

### First real round (Qwen 3.5 9B in LM Studio, harness on)

| trial | proposal | format | research gate | mean change per research year | better years |
|---|---|---|---|---|---|
| 1 | enable ATR trailing stop, multiplier 2.5 | valid, 1st try | fail | −0.65 pp | 2/6 |
| 2 | position size 10 % → 7 % | valid, 1st try | fail | −0.09 pp | 2/6 |
| 3 | RSI min 35 → 38, volume ratio 0.8 → 0.75, max hold 20 → 25 | valid, 1st try | fail | −0.37 pp | 2/6 |
| 4 | max hold 20 → 15 days | valid, 1st try | fail | −0.99 pp | 2/6 |
| 5 | RSI max 55 → 60 | valid, 1st try | fail | −0.14 pp | 3/6 |

- 5/5 answers were valid on the first attempt (schema-constrained output), 0 retries.
- 0/5 passed even the research gate, i.e. none beat the current rules on the years the model
  was shown. No validation data was used and nothing reached `pending/`.
- 27–81 s per proposal, 1,000–3,100 output tokens each (about 70 % hidden reasoning); 237 s total.
- The model's reasoning was fluent but not always right: e.g. it expected smaller positions to
  cut "commission drag", but commissions are proportional to trade size, so the cost *share*
  does not change. Plausible-sounding text is exactly why every claim is tested, not trusted.

## Phase 4: what does the harness add? (A vs. B)

| variant | model | harness | status |
|---|---|---|---|
| A | local: Qwen 3.5 9B (LM Studio) | yes | **10 repeats** |
| B | local: Qwen 3.5 9B | no | **10 repeats** |
| C | local MoE: Gemma 4 26B-A4B | yes | stopped after 10 of 50 trials |
| D | local MoE: Gemma 4 26B-A4B | no | stopped after 8 of 50 trials |
| E, F | cloud: Claude Opus 5.5 | yes / no | not run: no paid API spend |

### Result (mean ± sample SD over 10 repeats of 5 trials)

Acceptance numbers are re-evaluated with the asset gate as corrected on 2026-12-19; the verdicts
logged during the run are in brackets where they differ.

| | A: harness | B: no harness |
|---|---|---|
| valid answers | **100 % ± 0 %** | 78 % ± 18 % |
| passes validation gate | 10 % ± 11 % | 48 % ± 30 % |
| accepted (all 4 gates) | 8 % ± 10 % | 48 % ± 30 % (42 % ± 37 %) |
| accepted proposals, duplicates removed | **1 idea** (`max_hold_days` 35, 4 times) | **2 ideas** (`max_hold_days` 60, 21 times; 40, 3 times) (1 idea) |
| repeats with at least one acceptance | 4 of 10 | 9 of 10 (6 of 10) |
| distinct valid proposals | 29 of 50 | 7 of 39 |
| model time per repeat | 266 s ± 75 s | 779 s ± 66 s |

Full table: [reports/phase4/report.md](reports/phase4/report.md).

What this shows:
- **The harness makes the model reliable and faster.** Every answer was usable, in about a third
  of the model time. All 11 invalid answers in B were cut off at 8,000 tokens while the model was
  still thinking; B has no retry. A was cut off twice and recovered on retry.
- **It did not make the proposals better, and may have made them worse.** B got at least one
  acceptance in 9 of 10 repeats, A in 4 of 10 (Fisher's exact test, two-sided p ≈ 0.06: suggestive,
  not conclusive). B's acceptance *share* overstates the gap, because B kept re-proposing a change
  that had already been accepted, while A moved on to new ideas and most of those failed.
- **Both found the same thing: hold positions longer.** That is one finding, not 28.
- **The gain is small and weakly supported.** On the validation years the changes add
  +1.3 pp (35 days) and +1.5 pp (60 days) a year, mostly from one year of the four. 60 is the top
  of the allowed range, so the sensitivity gate could only test the neighbour below it (54).
  Neither change has been tested on the locked period, and neither comes near buy & hold.

What it does not show:
- **Nothing about model vs. model.** Only one model was completed.
- **Not which part of the harness helps.** A and B differ in prompt, schema and retries at once.

**Why Gemma was stopped (owner's decision, 2026-12-19).** 18 of 100 trials took about 7 hours at
roughly 8 tokens/s. 9 of the 18 were invalid, all because the model used its whole 8,000-token
budget on hidden reasoning. The estimate for the rest was 30+ hours. The partial logs are in
`experiments/phase4_stopped/`, and 6 trials from an earlier run with a wrong context size are in
`experiments/phase4_aborted/`. They are not compared, but they count toward the trial total (129 at the end of phase 4).

The Claude client is unit-tested against a fake SDK but has never made a real call. To run C–F
later, uncomment them in `config/experiment.yaml` (E and F cost an estimated $10–15 for 10 repeats
each and need `ant auth login` or `ANTHROPIC_API_KEY`).

### Setup

"Harness" = system instructions, the menu of allowed settings, a JSON schema the server
enforces, and up to two retries with the validation error fed back. "No harness" = the same
task and the same numbers in one plain prompt, one attempt, no schema. The gates, logs and
locked period are identical for both: they are not part of what is being compared.

```bash
uv run python -m swinglab experiment                 # variants in config/experiment.yaml (A, B)
uv run python -m swinglab experiment-report          # -> reports/phase4/report.md
uv run python -m swinglab.final_eval                 # dry run: says what it would test
uv run python -m swinglab.final_eval --yes           # opens the locked period ONCE (logged)
```

Design choices:
- **10 independent repeats per variant.** A repeat is one round with the full budget of 5
  trials from the same base rules and an empty history, in its own hash-chained log under
  `experiments/phase4/<variant>/repNN/`. Reported as mean ± sample SD over repeats.
- **No early stop and nothing goes to `pending/`** in the experiment, so every repeat has the
  same number of trials. All experiment trials count toward the total trial count.
- **Metrics per repeat:** share of valid answers (and valid on the first try), share passing the
  research gate, share passing the validation gate ("improves validation"), share accepted by
  all four gates, model time and cost. "Survives the locked period" is measured once by
  `final_eval` for accepted proposals: it must beat its own base rules there after costs.
- **Repeats differ by:** a different seed per repeat for the local model (temperature 0.2).
  Claude does not accept temperature or seed, so its repeats are independent samples.
- **Claude settings (not run):** `effort: high` (thinking depth), structured output via `output_config`,
  server-side fallbacks on (if Claude declines, the API may re-run on another Claude model; each
  such answer is counted in the report). Cost = tokens × list price ($4 / $20 per million
  input / output tokens); hidden thinking counts as output.
- **Credentials** never enter the repo: the Anthropic SDK reads them from `ant auth login` or
  the `ANTHROPIC_API_KEY` environment variable. The local model costs $0 (electricity not counted).

## After phase 4: first research round with rotation in the menu (2026-12-19)

Qwen 3.5 9B, harness on, normal `research` run. The round stops at the first accepted proposal,
so it used 3 of its 5 trials (132 trials in total now).

| trial | change | result |
|---|---|---|
| 6 | `exit.trend_break = false` | rejected at the research gate |
| 7 | `exit.atr_stop` on, multiplier 2.5 | rejected at the research gate |
| 8 | `exit.max_hold_days = 35` | passed all gates, waiting for human approval in `pending/` |

- **The agent did not try rotation**, so the owner asked for one direct test (next section).
- Trial 8 is the same change variant A found in phase 4. It is the same data and the same gates,
  so it is not independent confirmation. Research-year gain is only +0.02 pp a year; the
  validation gain (+1.26 pp) comes mostly from one year of the four.

### Rotation, tested once with its default settings (human trial, 2026-12-19)

Top 3 of 8 ETFs by 126-day return, re-ranked every 21 trading days, equal weight. The settings were
fixed before the run and not tuned afterwards. It is trial 9 in `logs/proposals.jsonl` (133 trials
in total), run with `scripts/rotation_trial.py` through the same gates as the agent's proposals.

**Verdict: rejected at the asset gate.** Rules unchanged, locked period not opened.

| gate | result |
|---|---|
| research years | pass: +3.5 pp a year, better in 4 of 6 |
| validation years | pass: +2.9 pp a year, better in 3 of 4 |
| assets | **fail: better in 2 of 8 ETFs, more than half required** |

Whole dev period (2012-01-03 – 2023-12-01, after costs; computed after the verdict):

| | total return | per year | max drawdown | avg invested |
|---|---|---|---|---|
| current rules | −0.6 % | −0.0 % | −9 % | 28 % |
| **rotation** | **+71 %** | **+4.6 %** | **−29 %** | **86 %** |
| equal-weight buy & hold | +136 % | +7.5 % | −29 % | 100 % |
| SPY buy & hold | +348 % | +13.4 % | −34 % | 100 % |

- **Better than the current rules, still worse than doing nothing.** Holding all eight ETFs
  returned almost twice as much with the same drawdown.
- **Much of the gain over the current rules goes with being invested** (86 % vs. 28 %), so it is not
  evidence that the ranking picks winners.
- **The validation gain depends on one asset.** USO (oil) made about +11,200 in those years and
  all eight ETFs together about +7,700: without USO the total is negative.
- **The asset gate has a flaw this test exposed.** It counts only closed positions and ignores
  those still open at year-end, which matters more for rotation. Counted with open positions,
  rotation is better in 3 of 8 ETFs, so the verdict is the same. Fixed the same day, see below.

### Asset gate corrected, earlier results re-checked (2026-12-19)

Positions still open at year-end are now valued at the last close. A test requires the eight ETFs'
P&L to add up to the portfolio's change in value, in both modes. `scripts/recheck_gates.py`
re-evaluates every logged proposal; the hash-chained logs keep the original verdicts.

| proposal | before | after |
|---|---|---|
| `max_hold_days = 40` (3 trials in phase 4, 6 in stopped runs) | rejected, 4 of 8 | **passes all gates, 6 of 8** |
| `max_hold_days = 35` (including the pending proposal) | accepted, 6 of 8 | accepted, 6 of 8 |
| `max_hold_days = 60` | accepted, 6 of 8 | accepted, 7 of 8 |
| rotation | rejected, 2 of 8 | rejected, 3 of 8 |
| `volume.min_ratio = 1.2` | rejected, 4 of 8 | rejected, 4 of 8 |

- The bug was found because a result looked wrong, not by a test. The fix was made after seeing
  results, but it is a measurement error, and it did not rescue the proposal that exposed it.
- It cannot be undone completely: during the runs the model saw the old verdicts in its history
  and a per-asset table with the same omission, so its later proposals might have differed.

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
| `agent/llm.py` | stdlib client for any OpenAI-compatible server (LM Studio); settings logged |
| `agent/proposer.py` | prompt, JSON schema from the rule menu, validation, retry on format errors |
| `agent/explainer.py` | plain-language explanation for the human reviewer; decides nothing |
| `pipeline.py` | research round, 4 gates, `pending/`, `approve` |
| `logbook.py` | append-only, sha256-chained JSONL logs |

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
| agent data split | research years 2014–2019 (shown), validation 2020–2023 (hidden), inside dev | the locked final test stays untouched by the loop |
| trial budget | 5 proposals per round, ≤3 changes each, ≤2 retries for format errors only | |
| LLM settings | temperature 0.2, fixed seed, max_tokens 8000 (thinking models spend most on hidden reasoning) | `config/llm.yaml` |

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
  | `rotation` | `enabled`, `lookback_days` 20–252, `top_k` 1–8, `rebalance_days` 5–63, `abs_momentum` | momentum rotation: every N days hold the top-k assets by past return; replaces entry blocks and signal/time exits, stops still apply. Equal weight: each holding is 1/`top_k` of equity, capped by the locked `rotation_max_position_pct` 50 %, so `top_k` ≥ 2. Added after phase 4 (owner's request), so the A–D experiment did not have it |

  Still locked (agent can never touch): costs, 10 % cap (swing mode), 50 % cap (rotation mode), 8 % hard stop, max positions, data split,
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
- **Tools for the model: none** (no web, files or code execution), in all four variants.
- **Cloud model: Claude** (owner's choice), model `claude-opus-5-5`, added as one class,
  `agent/claude_client.py`, using the official Anthropic SDK.

### What went wrong and how I fixed it (so far)

- **The leak test could not fail.** It compared only boolean signals, and an injected 1-day
  look-ahead in the EMA passed. Fix: compare raw indicator floats at ~50 cut points, plus a test
  that injects five look-ahead bugs and requires each to be caught.
- **numpy would not import** on Windows from a very deep folder (260-character path limit). Fix:
  venv on a short path via `UV_PROJECT_ENVIRONMENT`.
- **The local model was 15× too slow and its answers could be cut off.** LM Studio had loaded
  Qwen partly on the CPU (2.4 tokens/s) with an 8,192-token context, smaller than prompt +
  `max_tokens`. A first research round never finished a single proposal. Fix: reload with full GPU
  offload and a 16,384 context (`lms load qwen/qwen3.5-9b --gpu max -c 16384`): 35–38 tokens/s.
- **Thinking models return an empty answer when they run out of tokens** (all budget spent on
  hidden reasoning). Fix: a larger `max_tokens`, and a truncated or empty answer counts as a format
  error that the harness reports back.

- **An unattended overnight run continued on the wrong settings.** Gemma failed to load with full
  GPU offload, and LM Studio then loaded it on request with its defaults (8,192 context, 4 parallel
  slots). My script did not check the load, so answers were cut off and the run died on a timeout.
  I set those logs aside and reloaded with 0.85 offload and a 16,384 context.
- **The headline metric was misleading.** "Accepted share" made B look five times better than A
  until I grouped identical proposals. The report now shows distinct ideas next to the share.

### Transparency notes

- **Human trial, 2026-12-18 (owner's question: "what if the holding limit is removed?").** I
  backtested `exit.max_hold_days` = 20 / 35 / 60 / 120 / 250 / no limit on the whole dev period
  (2012–2023, which includes the agent's validation years), bypassing the 1–60 menu range for
  the last three. Result: −0.6 % / +7.3 % / +9.1 % / +12.3 % / +12.9 % / +12.9 % total
  (no limit ≈ +1.0 % a year), vs. SPY +348 %. Rules were not changed. This is a look at the
  validation years by a human, so it counts as extra trials and weakens validation as evidence
  for hold-length proposals; the locked period was not touched.

- During the one-time data quality check (NaNs, broken bars, split adjustment) I printed
  full-period summary stats, which include the locked period's largest daily moves. No strategy
  results were computed on the locked period.

## Limitations (so far)

- Daily bars only: intraday order of events is unknown (a stop and the day's high can't be ordered).
- Adjusted prices back-fill dividends into old prices; fine for returns, not for exact historical
  fill prices.
- Survivorship: the ETF list was picked today, with hindsight.
