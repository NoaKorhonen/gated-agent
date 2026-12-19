"""Phase 2 evaluation: the rules vs. benchmarks, after costs, on the dev period only.

Produces plain data (dicts / DataFrames); report.py turns it into markdown and charts.
Everything is seeded, so the same data + config gives the same numbers.
"""

import pandas as pd

from gated_agent.backtest import metrics, run_backtest
from gated_agent.benchmarks import buy_and_hold, random_timing, round_trips
from gated_agent.walkforward import evaluate_window, make_windows

N_RANDOM = 1000


def _ret(eq: pd.Series) -> float:
    return float(eq.iloc[-1] / eq.iloc[0] - 1)


def _random_summary(rand: pd.DataFrame, strategy_return: float) -> dict:
    r = rand["total_return"]
    return {
        "random_median": float(r.median()),
        "random_p05": float(r.quantile(0.05)),
        "random_p95": float(r.quantile(0.95)),
        # share of random runs at least as good as the strategy (one-sided empirical p-value)
        "p_value": float((r >= strategy_return).mean()),
    }


def evaluate_dev(dev: dict[str, pd.DataFrame], rules: dict, limits: dict, n_random: int = N_RANDOM) -> dict:
    tickers = sorted(dev)
    bench = limits["universe"]["benchmark"]

    # whole dev period
    res = run_backtest(dev, rules, limits)
    m = metrics(res.equity, res.fills, res.cash)
    spy = buy_and_hold(dev, {bench: 1.0}, limits)
    ew = buy_and_hold(dev, {t: 1 / len(tickers) for t in tickers}, limits)
    trips = round_trips(res.fills, res.equity.index)
    rand = random_timing(dev, trips, rules, limits, n_runs=n_random, seed=0)
    full = {
        "strategy": m,
        "spy_buy_hold": metrics(spy, pd.DataFrame(columns=["side"])),
        "equal_weight_buy_hold": metrics(ew, pd.DataFrame(columns=["side"])),
        "per_asset_buy_hold": {t: _ret(buy_and_hold(dev, {t: 1.0}, limits)) for t in tickers},
        "random_timing": _random_summary(rand, m["total_return"]) | {"n_runs": n_random},
        "costs": {
            "commission": float(res.fills["commission"].sum()),
            "traded_value": float((res.fills["shares"] * res.fills["price"]).sum()),
        },
    }

    # walk-forward windows (each isolated)
    rows = []
    for k, w in enumerate(make_windows(next(iter(dev.values())).index)):
        r = evaluate_window(dev, rules, limits, w)
        data_w = {t: df.loc[w.fit_start : w.test_end] for t, df in dev.items()}
        trips_w = round_trips(r.fills, data_w[tickers[0]].loc[w.fit_start :].index)
        s_ret = _ret(r.equity)
        row = {
            "window": w.name,
            "test_start": str(w.test_start.date()),
            "test_end": str(w.test_end.date()),
            "strategy": s_ret,
            "round_trips": len(trips_w),
            "exposure": float((1 - r.cash / r.equity).mean()),
            "spy": _ret(buy_and_hold(data_w, {bench: 1.0}, limits, trade_from=w.test_start)),
            "equal_weight": _ret(buy_and_hold(data_w, {t: 1 / len(tickers) for t in tickers}, limits,
                                              trade_from=w.test_start)),
        }
        if len(trips_w):
            rw = random_timing(data_w, trips_w, rules, limits, n_runs=n_random, seed=1000 + k,
                               trade_from=w.test_start)
            row |= _random_summary(rw, s_ret)
        rows.append(row)

    return {
        "full": full,
        "windows": pd.DataFrame(rows),
        "equity": pd.DataFrame({"strategy": res.equity, "spy": spy, "equal_weight": ew}),
        "random_full": rand,
    }
