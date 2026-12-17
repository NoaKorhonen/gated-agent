import pytest

from swinglab.indicators import ema, rsi, volume_ratio
from swinglab.rules import RulesError, compute_signals, validate_rules


def test_signals_shape_and_type(ohlcv, rules_cfg):
    sig = compute_signals(ohlcv, rules_cfg)
    assert list(sig.columns) == ["entry", "exit"]
    assert sig.index.equals(ohlcv.index)
    assert sig.dtypes.eq(bool).all()


def test_entry_is_conjunction_of_conditions(ohlcv, rules_cfg):
    sig = compute_signals(ohlcv, rules_cfg)
    e = rules_cfg["entry"]
    fast = ema(ohlcv["close"], e["trend"]["fast_ema"])
    slow = ema(ohlcv["close"], e["trend"]["slow_ema"])
    r = rsi(ohlcv["close"], e["rsi"]["period"])
    vr = volume_ratio(ohlcv["volume"], e["volume"]["period"])
    expected = (fast > slow) & (r >= e["rsi"]["min"]) & (r <= e["rsi"]["max"]) & (vr >= e["volume"]["min_ratio"])
    assert (sig["entry"] == expected.fillna(False)).all()
    assert sig["entry"].any(), "synthetic data should produce at least one entry"


def test_no_signal_during_warmup(ohlcv, rules_cfg):
    sig = compute_signals(ohlcv, rules_cfg)
    warmup = max(rules_cfg["entry"]["rsi"]["period"], rules_cfg["entry"]["volume"]["period"] - 1)
    assert not sig["entry"].iloc[:warmup].any()


@pytest.mark.parametrize(
    "path, value",
    [
        (("entry", "trend", "fast_ema"), 60),  # fast >= slow
        (("entry", "rsi", "min"), 80),  # min > max
        (("entry", "rsi", "period"), 0),
        (("exit", "max_hold_days"), -1),
        (("entry", "volume", "min_ratio"), "high"),
    ],
)
def test_invalid_rules_rejected(rules_cfg, path, value):
    node = rules_cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(RulesError):
        validate_rules(rules_cfg)


def test_unknown_keys_rejected(rules_cfg):
    rules_cfg["entry"]["magic"] = {"x": 1}
    with pytest.raises(RulesError):
        validate_rules(rules_cfg)
