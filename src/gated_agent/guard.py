"""Leakage guards: the locked final-test period.

create_splits() runs once, right after the first data fetch, and writes data/splits.json.
From then on every development run goes through dev_view(), which physically cuts the
data before the locked period. Only final_eval (phase 2+) may open the locked period, and
it logs every opening.

The guard also stores the data hash: if the cached data changes (e.g. a re-fetch), the old
split no longer describes the data and dev runs refuse to start.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SPLITS_PATH = Path("data/splits.json")
LOCAL_PATH = Path("data/local.json")  # only in clones whose download differs; never committed


class GuardError(RuntimeError):
    """A leakage guard was violated."""


def create_splits(calendar: pd.DatetimeIndex, fraction: float, data_sha256: str, path: Path = SPLITS_PATH) -> dict:
    """Lock the last `fraction` of trading days. Refuses to overwrite an existing split."""
    path = Path(path)
    if path.exists():
        raise GuardError(f"{path} already exists; the locked split is created only once")
    n = len(calendar)
    n_locked = round(n * fraction)
    if not 0 < n_locked < n:
        raise GuardError("locked fraction leaves no dev or no test data")
    dev, locked = calendar[: n - n_locked], calendar[n - n_locked :]
    splits = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_sha256": data_sha256,
        "locked_fraction": fraction,
        "dev": {"start": str(dev[0].date()), "end": str(dev[-1].date()), "n_days": len(dev)},
        "locked_test": {"start": str(locked[0].date()), "end": str(locked[-1].date()), "n_days": len(locked)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8", newline="\n")
    return splits


def restore_data(data: dict[str, pd.DataFrame], raw_dir: Path, splits_path: Path = SPLITS_PATH,
                 local_path: Path = LOCAL_PATH) -> bool:
    """Put downloaded prices into a clone that has the split but no price files.

    Returns True if they are byte-identical to the original snapshot. Yahoo re-adjusts old prices,
    so usually they are not; then their hash goes to local.json and load_splits warns every time.
    The split dates are never changed, so the same period stays locked.
    """
    from gated_agent.data import data_hash, save_cache

    raw_dir = Path(raw_dir)
    if any(raw_dir.glob("*.csv")):
        raise GuardError(f"{raw_dir} already has price files")
    save_cache(data, raw_dir)
    sha = data_hash(sorted(data), raw_dir)
    same = sha == json.loads(Path(splits_path).read_text(encoding="utf-8"))["data_sha256"]
    if not same:
        Path(local_path).write_text(json.dumps({"sha256": sha}) + "\n", encoding="utf-8", newline="\n")
    return same


def load_splits(path: Path = SPLITS_PATH, local_path: Path = LOCAL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise GuardError(f"{path} missing: run `python -m gated_agent fetch` first")
    splits = json.loads(path.read_text(encoding="utf-8"))
    if Path(local_path).exists():
        splits["data_sha256"] = json.loads(Path(local_path).read_text(encoding="utf-8"))["sha256"]
        print("note: local price data is not the original snapshot; results will differ slightly "
              "from the published ones", file=sys.stderr)
    return splits


def trial_summary(logs_dir: Path = Path("logs")) -> dict:
    """The over-fitting meter: how many proposals were tried in total (chain-verified)."""
    from gated_agent import logbook

    log = Path(logs_dir) / "proposals.jsonl"
    total = logbook.verify(log)
    rows = logbook.read(log)
    valid = [r for r in rows if r["status"] == "valid"]
    return {
        "total_trials": total,
        "valid": len(valid),
        "accepted": sum(r["evaluation"]["accepted"] for r in valid),
        "approved": logbook.verify(Path(logs_dir) / "approvals.jsonl"),
        "rejected_by_gate": {g: sum(r["evaluation"]["failed_stage"] == g for r in valid)
                             for g in ("research", "validation", "assets", "sensitivity")},
    }


def dev_view(data: dict[str, pd.DataFrame], splits: dict, current_sha256: str) -> dict[str, pd.DataFrame]:
    """Data with everything from the locked period removed. The only door for dev runs."""
    if current_sha256 != splits["data_sha256"]:
        raise GuardError("cached data differs from the data the split was made on")
    end = pd.Timestamp(splits["dev"]["end"])
    out = {t: df.loc[:end] for t, df in data.items()}
    locked_start = pd.Timestamp(splits["locked_test"]["start"])
    for t, df in out.items():  # belt and braces
        if len(df) and df.index.max() >= locked_start:
            raise GuardError(f"{t}: dev view would contain locked days")
    return out
