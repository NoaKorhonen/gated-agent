import pandas as pd
import pytest

from gated_agent.backtest import run_backtest
from gated_agent.walkforward import evaluate_window, make_windows
from tests.conftest import make_ohlcv


@pytest.fixture
def long_universe():
    return {t: make_ohlcv(n=1300, seed=i + 1) for i, t in enumerate(["AAA", "BBB", "CCC"])}


def test_windows_are_ordered_and_disjoint(long_universe):
    cal = long_universe["AAA"].index  # 2015-01-01 .. ~2019-12
    ws = make_windows(cal, fit_years=2, test_years=1)
    assert [w.name for w in ws] == ["2017", "2018", "2019"]
    for w in ws:
        assert w.fit_start < w.fit_end < w.test_start <= w.test_end
        assert w.fit_start.year == w.test_start.year - 2
    for a, b in zip(ws, ws[1:]):
        assert a.test_end < b.test_start


def test_windows_stay_inside_calendar(long_universe):
    cal = long_universe["AAA"].index
    for w in make_windows(cal):
        assert w.fit_start >= cal[0] and w.test_end <= cal[-1]


def test_trade_from_blocks_earlier_trading(long_universe, rules_cfg, limits_cfg):
    cal = long_universe["AAA"].index
    start = cal[600]
    res = run_backtest(long_universe, rules_cfg, limits_cfg, trade_from=start)
    assert res.equity.index[0] == start
    assert (res.fills["date"] > start).all()
    assert res.equity.iloc[0] == limits_cfg["capital"]["initial_cash"]


def test_evaluate_window_only_trades_in_test_period(long_universe, rules_cfg, limits_cfg):
    w = make_windows(long_universe["AAA"].index)[0]
    out = evaluate_window(long_universe, rules_cfg, limits_cfg, w)
    assert out.equity.index[0] == w.test_start and out.equity.index[-1] == w.test_end
    if len(out.fills):
        assert out.fills["date"].min() > w.test_start
        assert out.fills["date"].max() <= w.test_end


def test_window_result_ignores_data_after_window(long_universe, rules_cfg, limits_cfg):
    w = make_windows(long_universe["AAA"].index)[0]
    a = evaluate_window(long_universe, rules_cfg, limits_cfg, w)
    cut = {t: df.loc[: w.test_end] for t, df in long_universe.items()}
    b = evaluate_window(cut, rules_cfg, limits_cfg, w)
    pd.testing.assert_series_equal(a.equity, b.equity)
