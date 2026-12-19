"""Price data: one-time fetch from yfinance, a CSV cache in data/raw/, cleaning, alignment
and anonymisation.

Why a frozen CSV cache (not in the repository, see README): yfinance re-adjusts history when dividends/splits happen, so a
fresh download next month is not byte-identical. Results are reproducible only against a
frozen snapshot, identified by data_hash().
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
RAW_DIR = Path("data/raw")


def fetch_yfinance(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV adjusted for splits and dividends. `end` is inclusive."""
    import yfinance as yf  # imported lazily: tests and offline runs never need it

    end_excl = (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d")
    out = {}
    for t in tickers:
        raw = yf.download(t, start=start, end=end_excl, auto_adjust=True, progress=False,
                          multi_level_index=False, threads=False)
        if raw.empty:
            raise RuntimeError(f"no data returned for {t}")
        df = raw.rename(columns=str.lower)[COLUMNS]
        df.index = pd.DatetimeIndex(df.index.date, name="date")
        out[t] = df.astype(float)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing or non-positive prices; ensure sorted unique dates."""
    df = df[~df.index.duplicated(keep="first")].sort_index()
    prices = df[["open", "high", "low", "close"]]
    ok = prices.notna().all(axis=1) & (prices > 0).all(axis=1) & df["volume"].notna()
    return df[ok]


def align(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Restrict every instrument to the dates where all of them traded."""
    common = None
    for df in data.values():
        common = df.index if common is None else common.intersection(df.index)
    return {t: df.loc[common] for t, df in data.items()}


def save_cache(data: dict[str, pd.DataFrame], raw_dir: Path = RAW_DIR, meta: dict | None = None) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for t, df in data.items():
        # float_format=None keeps full precision (round-trips exactly); LF endings for stable hashes
        df.to_csv(raw_dir / f"{t}.csv", index_label="date", lineterminator="\n")
    if meta is not None:
        meta = {**meta, "sha256": data_hash(sorted(data), raw_dir)}
        (raw_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_cached(tickers: list[str], raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        path = Path(raw_dir) / f"{t}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python -m gated_agent fetch` first")
        df = pd.read_csv(path, index_col="date", parse_dates=["date"])
        out[t] = df[COLUMNS].astype(float)
    return out


def data_hash(tickers: list[str], raw_dir: Path = RAW_DIR) -> str:
    """sha256 over the cached CSV files (sorted by ticker) - identifies the data snapshot."""
    h = hashlib.sha256()
    for t in sorted(tickers):
        h.update(t.encode())
        h.update((Path(raw_dir) / f"{t}.csv").read_bytes())
    return h.hexdigest()


def load_universe(tickers: list[str], raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Cached data, cleaned and aligned to a common calendar. This is what the engine runs on."""
    return align({t: clean(df) for t, df in load_cached(tickers, raw_dir).items()})


def fetch_and_cache(tickers: list[str], start: str, end: str, raw_dir: Path = RAW_DIR) -> dict:
    import yfinance as yf

    data = fetch_yfinance(tickers, start, end)
    meta = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "yfinance",
        "yfinance_version": yf.__version__,
        "auto_adjust": True,
        "tickers": tickers,
        "start": start,
        "end_inclusive": end,
        "rows": {t: len(df) for t, df in data.items()},
    }
    save_cache(data, raw_dir, meta)
    return json.loads((Path(raw_dir) / "manifest.json").read_text(encoding="utf-8"))


def anonymize(data: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Replace tickers with "asset A", "asset B", ... and dates with "day 0", "day 1", ...

    The LLM only ever sees anonymised summaries, so it cannot recall what e.g. SPY did in
    March 2020. Returns (anonymised data, {"asset A": "SPY", ...}); the mapping stays in code.
    """
    mapping = {f"asset {chr(ord('A') + i)}": t for i, t in enumerate(sorted(data))}
    anon = {}
    for alias, t in mapping.items():
        df = data[t].copy()
        df.index = pd.Index([f"day {i}" for i in range(len(df))], name="day")
        anon[alias] = df
    return anon, mapping
