"""Config-driven rule engine: rules.yaml -> daily entry/exit signals per instrument.

The engine only says "on day t the conditions hold". It does not know about positions,
cash or prices tomorrow; that is the backtester's job. Stateful exits that depend on the
position (max holding time, stop-losses) are handled in backtest.py.

rules.yaml is a *menu* of pre-built, tested blocks. Each entry block can be switched on or
off; all enabled entry blocks must hold at once. The LLM (phase 3) may only choose values
inside this menu, never write code.

Validation is a hand-written whitelist on purpose: any unknown key or out-of-range value is
rejected loudly. SCHEMA is also what the agent's JSON schema and prompt are generated from.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gated_agent.indicators import atr, bollinger_lower, ema, momentum, rsi, volume_ratio


class RulesError(ValueError):
    """rules.yaml is malformed or out of the allowed ranges."""


# (type, min, max) for each allowed leaf. Ranges are wide sanity bounds, not tuned values.
BOOL = (bool, None, None)
SCHEMA: dict = {
    "entry": {
        "trend": {"enabled": BOOL, "fast_ema": (int, 2, 200), "slow_ema": (int, 3, 400)},
        "rsi": {"enabled": BOOL, "period": (int, 2, 50), "min": (float, 0, 100), "max": (float, 0, 100)},
        "volume": {"enabled": BOOL, "period": (int, 2, 100), "min_ratio": (float, 0, 5)},
        "bollinger": {"enabled": BOOL, "period": (int, 5, 100), "num_std": (float, 0.5, 4)},
        "momentum": {"enabled": BOOL, "lookback_days": (int, 5, 250), "min_return": (float, -0.5, 0.5)},
    },
    "exit": {
        "rsi_above": (float, 0, 100),
        "trend_break": BOOL,
        "max_hold_days": (int, 1, 60),
        "atr_stop": {"enabled": BOOL, "period": (int, 2, 50), "multiplier": (float, 0.5, 10)},
    },
    "sizing": {"position_pct": (float, 0.02, 0.10)},  # never above the locked 10 % cap
    # Momentum rotation: every rebalance_days, hold the top_k assets by lookback_days return
    # (only those that rose, if abs_momentum). When enabled it REPLACES the entry blocks and the
    # signal/time exits; the locked 8 % stop and the optional ATR stop still apply. Each position is
    # 1/top_k of equity, capped by the locked risk.rotation_max_position_pct (0.50 -> at least 2 assets).
    "rotation": {"enabled": BOOL, "lookback_days": (int, 20, 252), "top_k": (int, 2, 8),
                 "rebalance_days": (int, 5, 63), "abs_momentum": BOOL},
}
# Optional for configs written before the block existed (logs, pending proposals): absent = off.
ROTATION_OFF = {"enabled": False, "lookback_days": 126, "top_k": 3, "rebalance_days": 21, "abs_momentum": True}


def rotation_cfg(cfg: dict) -> dict:
    return cfg.get("rotation", ROTATION_OFF)


def _check(node, schema, path: str) -> None:
    if isinstance(schema, dict):
        if not isinstance(node, dict):
            raise RulesError(f"{path or 'rules'}: expected a mapping")
        unknown = set(node) - set(schema)
        missing = set(schema) - set(node)
        if unknown:
            raise RulesError(f"{path or 'rules'}: unknown keys {sorted(unknown)}")
        if missing:
            raise RulesError(f"{path or 'rules'}: missing keys {sorted(missing)}")
        for key, sub in schema.items():
            _check(node[key], sub, f"{path}.{key}" if path else key)
        return

    typ, lo, hi = schema
    if typ is bool:
        if not isinstance(node, bool):
            raise RulesError(f"{path}: expected true/false, got {node!r}")
        return
    # bool is a subclass of int in Python; never accept it as a number
    ok = isinstance(node, int) if typ is int else isinstance(node, (int, float))
    if isinstance(node, bool) or not ok:
        raise RulesError(f"{path}: expected {typ.__name__}, got {node!r}")
    if not lo <= node <= hi:
        raise RulesError(f"{path}: {node} outside [{lo}, {hi}]")


def validate_rules(cfg: dict) -> dict:
    """Raise RulesError if cfg is not a valid rules config; return it unchanged otherwise."""
    _check({"rotation": ROTATION_OFF} | cfg, SCHEMA, "")
    e = cfg["entry"]
    if e["trend"]["fast_ema"] >= e["trend"]["slow_ema"]:
        raise RulesError("entry.trend: fast_ema must be < slow_ema")
    if e["rsi"]["min"] >= e["rsi"]["max"]:
        raise RulesError("entry.rsi: min must be < max")
    if not rotation_cfg(cfg)["enabled"] and not any(block["enabled"] for block in e.values()):
        raise RulesError("entry: at least one entry block must be enabled (or rotation)")
    return cfg


def load_rules(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate_rules(yaml.safe_load(f))


def compute_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every numeric indicator value the rules can look at (enabled or not).

    Exposed separately so the leakage test can compare raw floats: a small look-ahead bug
    often changes an indicator without flipping any boolean signal. Computing all blocks,
    not just enabled ones, keeps every block under that test.
    """
    e, x = cfg["entry"], cfg["exit"]
    close = df["close"]
    return pd.DataFrame(
        {
            "ema_fast": ema(close, e["trend"]["fast_ema"]),
            "ema_slow": ema(close, e["trend"]["slow_ema"]),
            "rsi": rsi(close, e["rsi"]["period"]),
            "volume_ratio": volume_ratio(df["volume"], e["volume"]["period"]),
            "bb_lower": bollinger_lower(close, e["bollinger"]["period"], e["bollinger"]["num_std"]),
            "momentum": momentum(close, e["momentum"]["lookback_days"]),
            "atr": atr(df, x["atr_stop"]["period"]),
        },
        index=df.index,
    )


def compute_signals(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Boolean entry/exit signals for one instrument (columns: open, high, low, close, volume).

    A signal on day t is computed from the close of day t; the backtester fills it at t+1 open.
    NaN indicator values (warm-up) count as "condition not met".
    """
    validate_rules(cfg)
    e, x = cfg["entry"], cfg["exit"]
    f = compute_features(df, cfg)
    close = df["close"]

    conditions = {
        "trend": f["ema_fast"] > f["ema_slow"],
        "rsi": (f["rsi"] >= e["rsi"]["min"]) & (f["rsi"] <= e["rsi"]["max"]),
        "volume": f["volume_ratio"] >= e["volume"]["min_ratio"],
        "bollinger": close <= f["bb_lower"],
        "momentum": f["momentum"] >= e["momentum"]["min_return"],
    }
    entry = pd.Series(True, index=df.index)
    for name, cond in conditions.items():
        if e[name]["enabled"]:
            entry &= cond.fillna(False)

    exit_ = f["rsi"] > x["rsi_above"]
    if x["trend_break"]:
        exit_ = exit_ | (f["ema_fast"] < f["ema_slow"])

    return pd.DataFrame({"entry": entry.astype(bool), "exit": exit_.fillna(False).astype(bool)}, index=df.index)


def rotation_signals(closes: pd.DataFrame, rot: dict) -> dict[str, pd.DataFrame]:
    """Cross-asset entry/exit signals for momentum rotation (closes: dates x assets).

    Rebalance days are every `rebalance_days` trading days, counted from the first day with a
    full lookback. On a rebalance day t the ranking uses closes up to t only; orders fill at
    t+1 open like every other signal. Between rebalance days nothing changes.
    """
    lb, k = rot["lookback_days"], rot["top_k"]
    mom = closes / closes.shift(lb) - 1
    pos = np.arange(len(closes))
    rebal = (pos >= lb) & ((pos - lb) % rot["rebalance_days"] == 0)
    rank = mom.rank(axis=1, ascending=False, method="first")
    target = (rank <= k) & mom.notna()
    if rot["abs_momentum"]:
        target &= mom > 0
    r = pd.Series(rebal, index=closes.index)
    return {a: pd.DataFrame({"entry": r & target[a], "exit": r & ~target[a]}, index=closes.index)
            for a in closes.columns}
