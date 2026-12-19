"""Benchmarks the strategy must beat after costs.

1. buy_and_hold   buy at the first possible open, hold to the end (same costs as the strategy).
                  Used for SPY alone ("the index") and an equal-weight basket of all instruments.
2. random_timing  the SAME trades as the strategy (same instruments, same number, same holding
                  times) but started on random days. If the strategy's timing has skill, it
                  should beat most of these runs. This isolates timing skill from "being in
                  the market" and from the choice of instruments.
"""

import math

import numpy as np
import pandas as pd

from gated_agent.backtest import run_backtest


def buy_and_hold(
    data: dict[str, pd.DataFrame],
    weights: dict[str, float],
    limits: dict,
    trade_from: pd.Timestamp | None = None,
) -> pd.Series:
    """Decide at the close of the first day, buy whole shares at the next open, hold."""
    slip = limits["costs"]["slippage_pct"]
    comm = limits["costs"]["commission_pct"]
    cash0 = limits["capital"]["initial_cash"]
    cal = next(iter(data.values())).index
    if trade_from is not None:
        cal = cal[cal >= trade_from]
    cash = cash0
    shares = {}
    for t, w in weights.items():
        px = data[t].loc[cal[1], "open"] * (1 + slip)
        n = math.floor(cash0 * w / (px * (1 + comm)))
        shares[t] = n
        cash -= n * px * (1 + comm)
    eq = pd.Series(cash, index=cal, name="equity")
    for t, n in shares.items():
        eq += n * data[t]["close"].reindex(cal)
    eq.iloc[0] = cash0  # nothing bought yet on the decision day
    return eq


def round_trips(fills: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Pair each sell with the preceding buy of the same asset. hold_days in trading days."""
    pos = {d: i for i, d in enumerate(calendar)}
    open_buys: dict[str, int] = {}
    rows = []
    for f in fills.itertuples():
        if f.side == "buy":
            open_buys[f.asset] = pos[f.date]
        else:
            start = open_buys.pop(f.asset)
            rows.append({"asset": f.asset, "start_idx": start, "hold_days": pos[f.date] - start, "reason": f.reason})
    return pd.DataFrame(rows, columns=["asset", "start_idx", "hold_days", "reason"])


def _place(rng: np.random.Generator, holds: list[int], first: int, last: int) -> list[tuple[int, int]]:
    """Random non-overlapping (buy_idx, sell_idx) intervals inside [first, last].

    Stars and bars: each trade occupies hold+1 slots (incl. a day gap before the next entry);
    the free slots are spread randomly between the trades. Trade order is shuffled too.
    """
    holds = list(rng.permutation(holds))
    span = last - first + 1
    free = span - sum(h + 1 for h in holds)
    if free < 0:
        raise ValueError("trades do not fit in the period")
    k = len(holds)
    cuts = np.sort(rng.choice(free + k, size=k, replace=False)) - np.arange(k)  # gaps before each trade
    out, cursor = [], first
    prev_cut = 0
    for h, c in zip(holds, cuts):
        cursor += c - prev_cut
        prev_cut = c
        out.append((cursor, cursor + h))
        cursor += h + 1
    return out


def random_timing(
    data: dict[str, pd.DataFrame],
    trips: pd.DataFrame,
    rules: dict,
    limits: dict,
    n_runs: int = 1000,
    seed: int = 0,
    trade_from: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Run `n_runs` backtests with the strategy's trades placed on random days.

    Entries/exits are planted as signals one day before the wanted fill day, so the same
    backtester, costs and locked stop-loss apply. Returns one row per run.
    """
    rng = np.random.default_rng(seed)
    cal = next(iter(data.values())).index
    first = 1 if trade_from is None else int(cal.get_loc(trade_from)) + 1  # earliest fill day
    last = len(cal) - 1
    # Same rules object: planted exits always come on or before the rules' max-hold timer (the
    # template trades obeyed it), and stops (locked 8 %, optional ATR) apply exactly as for the strategy.
    r = rules
    by_asset = trips.groupby("asset")["hold_days"].apply(list).to_dict()

    rows = []
    for run in range(n_runs):
        sig = {t: pd.DataFrame(False, index=cal, columns=["entry", "exit"]) for t in data}
        for asset, holds in by_asset.items():
            for buy_i, sell_i in _place(rng, holds, first, last):
                sig[asset].iat[buy_i - 1, 0] = True
                if sell_i <= last:
                    sig[asset].iat[sell_i - 1, 1] = True
        res = run_backtest(data, r, limits, signals=sig, trade_from=trade_from)
        rows.append({
            "run": run,
            "total_return": float(res.equity.iloc[-1] / res.equity.iloc[0] - 1),
            "n_buys": int((res.fills["side"] == "buy").sum()),
        })
    return pd.DataFrame(rows)
