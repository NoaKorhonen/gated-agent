import numpy as np
import pandas as pd
import pytest

from gated_agent.indicators import atr, bollinger_lower, ema, momentum, rsi, volume_ratio


def test_ema_matches_hand_recursion():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    alpha = 2 / (3 + 1)  # span 3
    expected = [1.0]
    for x in s.iloc[1:]:
        expected.append(alpha * x + (1 - alpha) * expected[-1])
    assert np.allclose(ema(s, 3).to_numpy(), expected)


def test_rsi_extremes_and_bounds(ohlcv):
    up = pd.Series(np.arange(1.0, 60.0))
    down = pd.Series(np.arange(60.0, 1.0, -1))
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    r = rsi(ohlcv["close"], 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_rsi_needs_warmup():
    r = rsi(pd.Series(np.linspace(1, 2, 30)), 14)
    assert r.iloc[:14].isna().all()
    assert r.iloc[14:].notna().all()


def test_volume_ratio_constant_volume_is_one():
    v = pd.Series([1000.0] * 30)
    vr = volume_ratio(v, 20)
    assert vr.iloc[:19].isna().all()
    assert np.allclose(vr.iloc[19:], 1.0)


def test_bollinger_lower_matches_definition():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    lb = bollinger_lower(s, 3, 2.0)
    window = np.array([3.0, 4.0, 5.0])
    assert lb.iloc[-1] == pytest.approx(window.mean() - 2.0 * window.std(ddof=0))
    assert lb.iloc[:2].isna().all()


def test_momentum_is_past_return():
    s = pd.Series([100.0, 110.0, 121.0, 133.1])
    m = momentum(s, 2)
    assert m.iloc[2] == pytest.approx(0.21)
    assert m.iloc[:2].isna().all()


def test_atr_constant_range():
    n = 40
    df = pd.DataFrame({"high": [11.0] * n, "low": [9.0] * n, "close": [10.0] * n})
    a = atr(df, 14)
    assert a.iloc[:13].isna().all()
    assert np.allclose(a.iloc[13:], 2.0)


@pytest.mark.parametrize("cut", [60, 150, 399])
def test_indicators_use_only_past(ohlcv, cut):
    """Value at t must not change when data after t is removed."""
    for fn, col, arg in [(ema, "close", 20), (rsi, "close", 14), (volume_ratio, "volume", 20),
                         (momentum, "close", 30), (lambda s, n: bollinger_lower(s, n, 2.0), "close", 20)]:
        full = fn(ohlcv[col], arg).iloc[:cut]
        trunc = fn(ohlcv[col].iloc[:cut], arg)
        pd.testing.assert_series_equal(full, trunc)
    pd.testing.assert_series_equal(atr(ohlcv, 14).iloc[:cut], atr(ohlcv.iloc[:cut], 14))
