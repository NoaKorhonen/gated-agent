"""Event-driven daily backtester.

Timeline of one trading day d (index i):
  1. OPEN   fill orders decided at the previous close: sells first, then buys (ticker order).
  2. INTRADAY  stop-loss: if low <= stop, sell at the stop, or at the open if it gapped below.
            The stop starts 8 % below entry (locked) and an optional ATR trailing stop can only
            raise it, updated at each close from data up to that close.
  3. CLOSE  mark equity to market, then read day-d signals and queue orders for day i+1.
Orders decided on the last day are dropped (there is no next open).

Why a loop instead of vectorised returns: it makes "signal at t, fill at t+1 open", stops,
cash limits and costs explicit and easy to test, and the data is small (~4k days x 8 ETFs).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gated_agent.indicators import atr
from gated_agent.portfolio import Portfolio
from gated_agent.rules import compute_signals, rotation_cfg, rotation_signals, validate_rules

FILL_COLUMNS = ["date", "asset", "side", "shares", "price", "commission", "reason"]


@dataclass
class BacktestResult:
    equity: pd.Series  # end-of-day equity
    cash: pd.Series  # end-of-day cash
    fills: pd.DataFrame  # one row per executed order


def _check_limits(limits: dict) -> None:
    risk = limits["risk"]
    if risk.get("allow_short") or risk.get("allow_leverage"):
        raise NotImplementedError("short selling and leverage are not supported")


def run_backtest(
    data: dict[str, pd.DataFrame],
    rules: dict,
    limits: dict,
    signals: dict[str, pd.DataFrame] | None = None,
    trade_from: pd.Timestamp | None = None,
) -> BacktestResult:
    """Run the strategy over `data` (ticker -> OHLCV). `signals` overrides the rule engine.

    trade_from: earlier data is used only to warm up indicators. The first decision is made at
    the close of trade_from (first fill the next open) and the result starts at trade_from.
    """
    validate_rules(rules)
    _check_limits(limits)
    slip = limits["costs"]["slippage_pct"]
    risk = limits["risk"]
    max_hold = rules["exit"]["max_hold_days"]

    assets = sorted(data)
    calendar = data[assets[0]].index
    for a in assets[1:]:
        calendar = calendar.intersection(data[a].index)
    bars = {a: data[a].loc[calendar] for a in assets}
    rot = rotation_cfg(rules)
    if rot["enabled"]:
        max_hold = len(calendar)  # rotation holds until the asset drops out of the top k
    if signals is None:
        if rot["enabled"]:
            signals = rotation_signals(pd.DataFrame({a: bars[a]["close"] for a in assets}), rot)
        else:
            signals = {a: compute_signals(bars[a], rules) for a in assets}
    sig = {a: signals[a].loc[calendar] for a in assets}

    # numpy arrays for speed and to make positional (no look-ahead) access explicit
    o = {a: bars[a]["open"].to_numpy() for a in assets}
    lo = {a: bars[a]["low"].to_numpy() for a in assets}
    c = {a: bars[a]["close"].to_numpy() for a in assets}
    ent = {a: sig[a]["entry"].to_numpy() for a in assets}
    ex = {a: sig[a]["exit"].to_numpy() for a in assets}

    atr_cfg = rules["exit"]["atr_stop"]
    atr_v = {a: atr(bars[a], atr_cfg["period"]).to_numpy() for a in assets} if atr_cfg["enabled"] else None

    pf = Portfolio(
        cash=limits["capital"]["initial_cash"],
        commission_pct=limits["costs"]["commission_pct"],
        # swing mode: the rules may size smaller than the locked cap, never larger.
        # rotation mode: equal weight 1/top_k, never above the locked rotation cap.
        max_position_pct=(min(risk["rotation_max_position_pct"], 1 / rot["top_k"]) if rot["enabled"]
                          else min(risk["max_position_pct"], rules["sizing"]["position_pct"])),
        max_positions=risk["max_positions"],
        stop_loss_pct=risk["stop_loss_pct"],
    )
    fills: list[dict] = []
    equity = np.empty(len(calendar))
    cash = np.empty(len(calendar))
    pending_sells: dict[str, str] = {}  # asset -> reason
    pending_buys: list[str] = []
    prev_equity = pf.cash

    for i, d in enumerate(calendar):
        # 1. open: execute yesterday's decisions
        for a in sorted(pending_sells):
            fills.append(pf.sell(a, o[a][i] * (1 - slip), d, pending_sells[a]))
        for a in pending_buys:
            if len(pf.positions) >= risk["max_positions"]:
                break
            f = pf.buy(a, o[a][i] * (1 + slip), equity_ref=prev_equity, date=d, idx=i)
            if f:
                fills.append(f)
        pending_sells, pending_buys = {}, []

        # 2. intraday stop-loss
        for a in sorted(pf.positions):
            stop = pf.positions[a].stop
            if lo[a][i] <= stop:
                fills.append(pf.sell(a, min(o[a][i], stop) * (1 - slip), d, "stop"))

        # 3. close: mark to market, then decide tomorrow's orders
        prev_equity = equity[i] = pf.equity({a: c[a][i] for a in pf.positions})
        cash[i] = pf.cash
        for a, pos in pf.positions.items():  # trailing stop for tomorrow, from data up to today
            pos.high_close = max(pos.high_close, c[a][i])
            if atr_v is not None and not np.isnan(atr_v[a][i]):
                pos.stop = max(pos.stop, pos.high_close - atr_cfg["multiplier"] * atr_v[a][i])
        if i == len(calendar) - 1:
            break
        if trade_from is not None and d < trade_from:
            continue  # warm-up only: no decisions yet
        for a, pos in pf.positions.items():
            if ex[a][i]:
                pending_sells[a] = "signal"
            elif i - pos.entry_idx >= max_hold:
                pending_sells[a] = "max_hold"
        slots = risk["max_positions"] - (len(pf.positions) - len(pending_sells))
        for a in assets:
            if slots <= 0:
                break
            if ent[a][i] and not ex[a][i] and a not in pf.positions:
                pending_buys.append(a)
                slots -= 1

    fills_df = pd.DataFrame(fills, columns=FILL_COLUMNS)
    eq = pd.Series(equity, index=calendar, name="equity")
    cs = pd.Series(cash, index=calendar, name="cash")
    if trade_from is not None:
        eq, cs = eq.loc[trade_from:], cs.loc[trade_from:]
    return BacktestResult(equity=eq, cash=cs, fills=fills_df)


def metrics(equity: pd.Series, fills: pd.DataFrame, cash: pd.Series | None = None) -> dict:
    """Headline numbers after costs (equity already includes commission and slippage).

    With `cash`, also the average share of equity invested ("exposure"): a strategy that sits
    in cash most of the time cannot be expected to keep up with buy & hold in a bull market.
    """
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    daily = equity.pct_change().dropna()
    dd = equity / equity.cummax() - 1
    out = {
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "total_return": float(total),
        "cagr": float((1 + total) ** (1 / years) - 1),
        "max_drawdown": float(dd.min()),
        "sharpe": float(np.sqrt(252) * daily.mean() / daily.std()) if daily.std() > 0 else 0.0,
        "n_round_trips": int((fills["side"] == "sell").sum()) if len(fills) else 0,
    }
    if cash is not None:
        out["avg_exposure"] = float((1 - cash / equity).mean())
    return out
