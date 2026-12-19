"""Technical indicators. Every function is causal: the value on day t uses only days <= t.

Why pandas ewm(adjust=False) / rolling: both are forward recursions, so truncating the
input after day t cannot change any earlier output. tests/test_indicators.py and
tests/test_leakage.py check exactly this.
"""

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average, alpha = 2 / (span + 1), seeded with the first value."""
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (smoothing alpha = 1/period), 0..100.

    Simplification: the average is seeded with the first change rather than an SMA of the
    first `period` changes. Values are NaN until `period` changes exist.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100 - 100 / (1 + rs)
    out = out.where(avg_loss != 0, 100.0)  # only gains -> 100
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)  # flat -> neutral
    return out.where(avg_gain.notna())


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Today's volume divided by the simple average of the last `period` days (incl. today)."""
    return volume / volume.rolling(period).mean()


def bollinger_lower(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.Series:
    """Lower Bollinger band: SMA(period) - num_std * population std over the same window."""
    roll = close.rolling(period)
    return roll.mean() - num_std * roll.std(ddof=0)


def momentum(close: pd.Series, lookback: int) -> pd.Series:
    """Return over the last `lookback` days: close_t / close_{t-lookback} - 1."""
    return close / close.shift(lookback) - 1


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average True Range (needs high, low, close)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
