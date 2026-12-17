"""Shared test fixtures: deterministic synthetic OHLCV data, so tests never need the network."""

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n: int = 400, seed: int = 0, start_price: float = 100.0) -> pd.DataFrame:
    """Random-walk OHLCV with a business-day DatetimeIndex. Same seed -> same data."""
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    volume = rng.integers(500_000, 1_500_000, n).astype(float)
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def universe() -> dict[str, pd.DataFrame]:
    """Three synthetic instruments on the same calendar."""
    return {t: make_ohlcv(seed=i + 1, start_price=50 + 30 * i) for i, t in enumerate(["AAA", "BBB", "CCC"])}


@pytest.fixture
def rules_cfg() -> dict:
    return {
        "entry": {
            "trend": {"enabled": True, "fast_ema": 10, "slow_ema": 30},
            "rsi": {"enabled": True, "period": 14, "min": 30, "max": 60},
            "volume": {"enabled": True, "period": 20, "min_ratio": 0.5},
            "bollinger": {"enabled": False, "period": 20, "num_std": 2.0},
            "momentum": {"enabled": False, "lookback_days": 60, "min_return": 0.0},
        },
        "exit": {
            "rsi_above": 70,
            "trend_break": True,
            "max_hold_days": 15,
            "atr_stop": {"enabled": False, "period": 14, "multiplier": 3.0},
        },
        "sizing": {"position_pct": 0.10},
    }


@pytest.fixture
def limits_cfg() -> dict:
    return {
        "capital": {"initial_cash": 100_000.0},
        "costs": {"commission_pct": 0.001, "slippage_pct": 0.0005},
        "risk": {
            "max_position_pct": 0.10,
            "max_positions": 10,
            "stop_loss_pct": 0.08,
            "allow_short": False,
            "allow_leverage": False,
        },
    }
