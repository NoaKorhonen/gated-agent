import numpy as np
import pandas as pd
import pytest

from gated_agent.backtest import metrics, run_backtest

SLIP = 0.0005
COMM = 0.001


def flat_asset(n=40, price=100.0):
    """Constant price, so P&L comes only from costs unless a test changes it."""
    idx = pd.bdate_range("2020-01-01", periods=n, name="date")
    p = np.full(n, price)
    return pd.DataFrame({"open": p + 1, "high": p + 2, "low": p - 1, "close": p, "volume": 1e6}, index=idx)


def planted(df, entries=(), exits=()):
    s = pd.DataFrame(False, index=df.index, columns=["entry", "exit"])
    s.iloc[list(entries), 0] = True
    s.iloc[list(exits), 1] = True
    return s


def test_signal_fills_at_next_day_open_with_slippage(rules_cfg, limits_cfg):
    df = flat_asset()
    df.loc[df.index[6], "open"] = 107.0
    df.loc[df.index[11], "open"] = 111.0
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [5], [10])})

    buy, sell = res.fills.iloc[0], res.fills.iloc[1]
    assert buy["date"] == df.index[6] and buy["side"] == "buy"
    assert buy["price"] == pytest.approx(107.0 * (1 + SLIP))
    assert sell["date"] == df.index[11] and sell["reason"] == "signal"
    assert sell["price"] == pytest.approx(111.0 * (1 - SLIP))
    assert len(res.fills) == 2


def test_signal_on_last_day_is_never_filled(rules_cfg, limits_cfg):
    df = flat_asset()
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [len(df) - 1])})
    assert res.fills.empty
    assert res.equity.iloc[-1] == pytest.approx(limits_cfg["capital"]["initial_cash"])


def test_stop_loss_intraday_and_gap(rules_cfg, limits_cfg):
    df = flat_asset()
    entry_px = 101.0 * (1 + SLIP)  # open is close + 1
    stop = entry_px * 0.92
    # day 8: low touches the stop, open above it -> fill at stop
    df.loc[df.index[8], "low"] = stop - 0.5
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [5])})
    s = res.fills.iloc[1]
    assert s["date"] == df.index[8] and s["reason"] == "stop"
    assert s["price"] == pytest.approx(stop * (1 - SLIP))

    # gap: day 8 opens below the stop -> fill at the open, not at the stop
    df2 = flat_asset()
    df2.loc[df2.index[8], ["open", "low"]] = [80.0, 79.0]
    res2 = run_backtest({"AAA": df2}, rules_cfg, limits_cfg, signals={"AAA": planted(df2, [5])})
    assert res2.fills.iloc[1]["price"] == pytest.approx(80.0 * (1 - SLIP))


def test_max_hold_days_exit(rules_cfg, limits_cfg):
    df = flat_asset(n=60)
    rules_cfg["exit"]["max_hold_days"] = 10
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [5])})
    sell = res.fills.iloc[1]
    assert sell["reason"] == "max_hold"
    # entry fills on day 6; held 10 days at close of day 16 -> sells at day 17 open
    assert sell["date"] == df.index[17]


def test_atr_trailing_stop_only_tightens(rules_cfg, limits_cfg):
    df = flat_asset(n=60)
    # steady rise after entry, then a drop of ~6 %: above the locked 8 % stop, below the ATR stop
    for k in range(7, 30):
        df.iloc[k, :4] = df.iloc[k, :4] + (k - 6) * 1.0
    df.loc[df.index[30], ["open", "high", "low", "close"]] = [115.0, 116.0, 113.0, 114.0]
    sig = {"AAA": planted(df, [5])}
    rules_cfg["exit"]["max_hold_days"] = 60

    no_atr = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals=sig)
    assert len(no_atr.fills) == 1  # locked stop alone never triggers

    rules_cfg["exit"]["atr_stop"] = {"enabled": True, "period": 5, "multiplier": 2.0}
    with_atr = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals=sig)
    sell = with_atr.fills.iloc[1]
    assert sell["reason"] == "stop" and sell["date"] == df.index[30]
    # the trailing level is high close - 2 * ATR, never below the locked 8 % stop
    assert sell["price"] / (1 - SLIP) > with_atr.fills.iloc[0]["price"] * 0.92


def test_position_pct_from_rules_is_capped_by_limits(rules_cfg, limits_cfg):
    df = flat_asset()
    rules_cfg["sizing"]["position_pct"] = 0.05
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [5])})
    b = res.fills.iloc[0]
    assert b["shares"] * b["price"] + b["commission"] <= 0.05 * 100_000
    assert b["shares"] * b["price"] > 0.04 * 100_000


def test_costs_are_exactly_accounted(rules_cfg, limits_cfg):
    df = flat_asset()
    res = run_backtest({"AAA": df}, rules_cfg, limits_cfg, signals={"AAA": planted(df, [5], [10])})
    b, s = res.fills.iloc[0], res.fills.iloc[1]
    expected = 100_000 - b["shares"] * b["price"] - b["commission"] + s["shares"] * s["price"] - s["commission"]
    assert res.equity.iloc[-1] == pytest.approx(expected)
    assert res.equity.iloc[-1] < 100_000  # flat price: costs only lose money


def test_respects_risk_limits_on_real_rules(universe, rules_cfg, limits_cfg):
    res = run_backtest(universe, rules_cfg, limits_cfg)
    assert len(res.fills) > 0
    buys = res.fills[res.fills["side"] == "buy"]
    eq_prev = res.equity.shift(1).fillna(limits_cfg["capital"]["initial_cash"])
    for _, b in buys.iterrows():
        assert b["shares"] * b["price"] + b["commission"] <= 0.10 * eq_prev.loc[b["date"]] + 1e-6
    assert (res.cash >= -1e-9).all()


def test_deterministic(universe, rules_cfg, limits_cfg):
    a = run_backtest(universe, rules_cfg, limits_cfg)
    b = run_backtest(universe, rules_cfg, limits_cfg)
    pd.testing.assert_series_equal(a.equity, b.equity)
    pd.testing.assert_frame_equal(a.fills, b.fills)


def test_metrics_basic():
    idx = pd.bdate_range("2020-01-01", periods=253)
    eq = pd.Series(np.linspace(100.0, 110.0, 253), index=idx)
    eq.iloc[100] = 90.0
    m = metrics(eq, fills=pd.DataFrame(columns=["side"]))
    assert m["total_return"] == pytest.approx(0.10)
    assert m["max_drawdown"] == pytest.approx(90.0 / eq.iloc[99] - 1)
