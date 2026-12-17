import numpy as np
import pandas as pd
import pytest

from swinglab.indicators import ema, rsi, volume_ratio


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


@pytest.mark.parametrize("cut", [60, 150, 399])
def test_indicators_use_only_past(ohlcv, cut):
    """Value at t must not change when data after t is removed."""
    for fn, col, arg in [(ema, "close", 20), (rsi, "close", 14), (volume_ratio, "volume", 20)]:
        full = fn(ohlcv[col], arg).iloc[:cut]
        trunc = fn(ohlcv[col].iloc[:cut], arg)
        pd.testing.assert_series_equal(full, trunc)
