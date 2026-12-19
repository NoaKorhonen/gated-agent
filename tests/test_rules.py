import pytest

from gated_agent.indicators import bollinger_lower, ema, momentum, rsi, volume_ratio
from gated_agent.rules import RulesError, compute_signals, load_rules, validate_rules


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


def test_disabled_block_is_ignored(ohlcv, rules_cfg):
    rules_cfg["entry"]["volume"]["enabled"] = False
    rules_cfg["entry"]["rsi"]["enabled"] = False
    sig = compute_signals(ohlcv, rules_cfg)
    e = rules_cfg["entry"]
    expected = ema(ohlcv["close"], e["trend"]["fast_ema"]) > ema(ohlcv["close"], e["trend"]["slow_ema"])
    assert (sig["entry"] == expected).all()


def test_new_blocks_add_conditions(ohlcv, rules_cfg):
    for k in ("trend", "rsi", "volume"):
        rules_cfg["entry"][k]["enabled"] = False
    rules_cfg["entry"]["bollinger"]["enabled"] = True
    rules_cfg["entry"]["momentum"] = {"enabled": True, "lookback_days": 40, "min_return": -0.05}
    sig = compute_signals(ohlcv, rules_cfg)
    c = ohlcv["close"]
    expected = (c <= bollinger_lower(c, 20, 2.0)) & (momentum(c, 40) >= -0.05)
    assert (sig["entry"] == expected.fillna(False)).all()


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
        (("exit", "max_hold_days"), 61),
        (("entry", "volume", "min_ratio"), "high"),
        (("entry", "bollinger", "num_std"), 9.0),
        (("exit", "atr_stop", "multiplier"), 0.1),
        (("sizing", "position_pct"), 0.25),  # above the locked 10 % cap
        (("entry", "trend", "enabled"), "yes"),
    ],
)
def test_invalid_rules_rejected(rules_cfg, path, value):
    node = rules_cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(RulesError):
        validate_rules(rules_cfg)


def test_at_least_one_entry_condition(rules_cfg):
    for block in rules_cfg["entry"].values():
        block["enabled"] = False
    with pytest.raises(RulesError, match="at least one"):
        validate_rules(rules_cfg)


def test_unknown_keys_rejected(rules_cfg):
    rules_cfg["entry"]["magic"] = {"x": 1}
    with pytest.raises(RulesError):
        validate_rules(rules_cfg)


def test_shipped_rules_file_is_valid():
    load_rules("config/rules.yaml")
