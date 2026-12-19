"""Test the test: inject look-ahead bugs and assert the leakage check fails.

A leakage test that cannot fail is worthless, so this keeps it honest.
"""

import pytest

import gated_agent.rules as rules_mod
from tests.test_leakage import check_features_and_signals


@pytest.mark.parametrize(
    "name, bug",
    [
        ("ema peeks 1 day", lambda orig: lambda s, span: orig(s.shift(-1).fillna(s), span)),
        ("rsi uses tomorrow's close", lambda orig: lambda s, n: orig(s.shift(-1).ffill(), n)),
        ("volume centered window", lambda orig: lambda v, n: v / v.rolling(n, center=True, min_periods=1).mean()),
        ("momentum vs future price", lambda orig: lambda s, n: s.shift(-n) / s - 1),
        ("atr uses next high", lambda orig: lambda df, n: orig(df.assign(high=df["high"].shift(-1).fillna(df["high"])), n)),
    ],
)
def test_injected_lookahead_is_detected(monkeypatch, ohlcv, rules_cfg, name, bug):
    target = {"ema peeks 1 day": "ema", "rsi uses tomorrow's close": "rsi", "volume centered window": "volume_ratio",
              "momentum vs future price": "momentum", "atr uses next high": "atr"}[name]
    monkeypatch.setattr(rules_mod, target, bug(getattr(rules_mod, target)))
    with pytest.raises(AssertionError):
        check_features_and_signals(ohlcv, rules_cfg)
