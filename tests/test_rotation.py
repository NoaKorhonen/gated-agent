"""Momentum rotation: hold the top-k assets by past return, re-ranked every N trading days."""

import copy

import numpy as np
import pandas as pd
import pytest

from gated_agent.backtest import run_backtest
from gated_agent.rules import RulesError, rotation_signals, validate_rules
from tests.conftest import make_ohlcv

ROT = {"enabled": True, "lookback_days": 20, "top_k": 2, "rebalance_days": 10, "abs_momentum": True}


def closes(n=120):
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    t = np.arange(n)
    return pd.DataFrame({"UP": 100 * 1.01 ** t, "FLAT": 100 + 0 * t, "DOWN": 100 * 0.99 ** t}, index=idx)


def test_targets_change_only_on_rebalance_days():
    sig = rotation_signals(closes(), ROT)
    rebal = [i for i in range(120) if i >= 20 and (i - 20) % 10 == 0]
    up = sig["UP"]
    assert list(np.flatnonzero(up["entry"].to_numpy())) == rebal
    assert list(np.flatnonzero(sig["DOWN"]["exit"].to_numpy())) == rebal
    assert not up["exit"].any() and not sig["FLAT"]["entry"].any()


def test_absolute_momentum_filter():
    c = closes()[["FLAT", "DOWN"]]
    assert not any(s["entry"].any() for s in rotation_signals(c, ROT).values())  # nothing has risen
    loose = rotation_signals(c, ROT | {"abs_momentum": False})
    assert loose["FLAT"]["entry"].any()  # best of the bad ones


def test_rotation_has_no_look_ahead():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=300, name="date")
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 4)), axis=0)), index=idx,
                     columns=list("ABCD"))
    cfg = ROT | {"top_k": 2}
    full = rotation_signals(c, cfg)
    for cut in range(25, 300, 13):
        part = rotation_signals(c.iloc[:cut], cfg)
        for a in c:
            pd.testing.assert_frame_equal(part[a], full[a].iloc[:cut])


def test_backtest_holds_the_leader_past_max_hold(rules_cfg, limits_cfg):
    n = 200
    data = {"AAA": make_ohlcv(n, seed=1), "BBB": make_ohlcv(n, seed=2)}
    t = np.arange(n)
    for col in ("open", "high", "low", "close"):  # AAA climbs steadily, BBB drifts down
        data["AAA"][col] = 100 * 1.005 ** t * (1.001 if col == "high" else 0.999 if col == "low" else 1)
        data["BBB"][col] = 100 * 0.998 ** t * (1.001 if col == "high" else 0.999 if col == "low" else 1)
    rules = copy.deepcopy(rules_cfg) | {"rotation": ROT}
    limits = copy.deepcopy(limits_cfg)
    limits["risk"]["rotation_max_position_pct"] = 0.50
    res = run_backtest(data, rules, limits)
    buys = res.fills[res.fills["side"] == "buy"]
    assert set(buys["asset"]) == {"AAA"} and len(buys) == 1  # bought once, never rotated out
    assert res.fills[res.fills["side"] == "sell"].empty      # max_hold_days (15) is ignored


def test_validation(rules_cfg):
    r = copy.deepcopy(rules_cfg) | {"rotation": ROT}
    for b in r["entry"].values():
        b["enabled"] = False
    validate_rules(r)  # rotation alone is a valid entry rule
    r["rotation"] = ROT | {"enabled": False}
    with pytest.raises(RulesError, match="at least one"):
        validate_rules(r)
    r["rotation"] = ROT | {"top_k": 9}
    with pytest.raises(RulesError):
        validate_rules(r)


def rising_pair(n=200):
    data = {"AAA": make_ohlcv(n, seed=1), "BBB": make_ohlcv(n, seed=2), "CCC": make_ohlcv(n, seed=3)}
    t = np.arange(n)
    for a, g in (("AAA", 1.004), ("BBB", 1.003), ("CCC", 0.998)):
        for col in ("open", "high", "low", "close"):
            data[a][col] = 100 * g ** t * (1.001 if col == "high" else 0.999 if col == "low" else 1)
    return data


def first_buy_weights(res, limits):
    buys = res.fills[res.fills["side"] == "buy"]
    day = buys["date"].min()
    b = buys[buys["date"] == day]
    return (b["shares"] * b["price"] / limits["capital"]["initial_cash"]).round(2).tolist()


def test_rotation_splits_equity_equally(rules_cfg, limits_cfg):
    limits = copy.deepcopy(limits_cfg)
    limits["risk"]["rotation_max_position_pct"] = 0.50
    rules = copy.deepcopy(rules_cfg) | {"rotation": ROT | {"top_k": 2}}
    res = run_backtest(rising_pair(), rules, limits)
    assert first_buy_weights(res, limits) == [0.50, 0.50]  # 1/top_k each, not the 10 % swing cap


def test_rotation_respects_locked_rotation_cap(rules_cfg, limits_cfg):
    limits = copy.deepcopy(limits_cfg)
    limits["risk"]["rotation_max_position_pct"] = 0.30
    rules = copy.deepcopy(rules_cfg) | {"rotation": ROT | {"top_k": 2}}
    assert first_buy_weights(run_backtest(rising_pair(), rules, limits), limits) == [0.30, 0.30]


def test_rotation_needs_at_least_two_assets(rules_cfg):
    with pytest.raises(RulesError):
        validate_rules(copy.deepcopy(rules_cfg) | {"rotation": ROT | {"top_k": 1}})
