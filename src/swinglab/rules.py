"""Config-driven rule engine: rules.yaml -> daily entry/exit signals per instrument.

The engine only says "on day t the conditions hold". It does not know about positions,
cash or prices tomorrow; that is the backtester's job. Stateful exits that depend on the
position (max holding time, stop-loss) are handled in backtest.py.

Validation is a hand-written whitelist on purpose: rules.yaml is the file an LLM will
later propose edits to, so any unknown key or out-of-range value must be rejected loudly.
"""

from pathlib import Path

import pandas as pd
import yaml

from swinglab.indicators import ema, rsi, volume_ratio


class RulesError(ValueError):
    """rules.yaml is malformed or out of the allowed ranges."""


# (type, min, max) for each allowed leaf. Ranges are wide sanity bounds, not tuned values.
SCHEMA: dict = {
    "entry": {
        "trend": {"fast_ema": (int, 2, 200), "slow_ema": (int, 3, 400)},
        "rsi": {"period": (int, 2, 50), "min": (float, 0, 100), "max": (float, 0, 100)},
        "volume": {"period": (int, 2, 100), "min_ratio": (float, 0, 5)},
    },
    "exit": {
        "rsi_above": (float, 0, 100),
        "trend_break": (bool, None, None),
        "max_hold_days": (int, 1, 250),
    },
}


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
    _check(cfg, SCHEMA, "")
    e = cfg["entry"]
    if e["trend"]["fast_ema"] >= e["trend"]["slow_ema"]:
        raise RulesError("entry.trend: fast_ema must be < slow_ema")
    if e["rsi"]["min"] >= e["rsi"]["max"]:
        raise RulesError("entry.rsi: min must be < max")
    return cfg


def load_rules(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate_rules(yaml.safe_load(f))


def compute_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The numeric indicator values the rules look at.

    Exposed separately so the leakage test can compare raw floats: a small look-ahead bug
    often changes an indicator without flipping any boolean signal.
    """
    e = cfg["entry"]
    close = df["close"]
    return pd.DataFrame(
        {
            "ema_fast": ema(close, e["trend"]["fast_ema"]),
            "ema_slow": ema(close, e["trend"]["slow_ema"]),
            "rsi": rsi(close, e["rsi"]["period"]),
            "volume_ratio": volume_ratio(df["volume"], e["volume"]["period"]),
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
    fast, slow, r, vr = f["ema_fast"], f["ema_slow"], f["rsi"], f["volume_ratio"]

    entry = (fast > slow) & (r >= e["rsi"]["min"]) & (r <= e["rsi"]["max"]) & (vr >= e["volume"]["min_ratio"])

    exit_ = r > x["rsi_above"]
    if x["trend_break"]:
        exit_ = exit_ | (fast < slow)

    return pd.DataFrame({"entry": entry.fillna(False).astype(bool), "exit": exit_.fillna(False).astype(bool)}, index=df.index)
