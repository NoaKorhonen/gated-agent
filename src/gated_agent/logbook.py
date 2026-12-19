"""Append-only, tamper-evident JSONL logs (proposals, approvals, locked-test openings).

Each line stores the sha256 of the previous line's hash plus its own content, like a tiny
blockchain without the hype. Editing or deleting an earlier line breaks every later hash,
and `verify` reports it. The code only ever opens these files in append mode.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


class LogError(RuntimeError):
    """The log chain is broken (a line was edited, removed or reordered)."""


def _digest(prev: str, record: dict) -> str:
    canon = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256((prev + canon).encode("utf-8")).hexdigest()


def _last_hash(path: Path) -> str:
    if not path.exists() or path.stat().st_size == 0:
        return GENESIS
    last = path.read_text(encoding="utf-8").rstrip("\n").split("\n")[-1]
    return json.loads(last)["_hash"]


def append(path: str | Path, record: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    prev = _last_hash(path)
    line = {**rec, "_prev": prev, "_hash": _digest(prev, rec)}
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n")
    return line


def read(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def verify(path: str | Path) -> int:
    """Check the whole chain; return the number of records."""
    prev = GENESIS
    rows = read(path)
    for n, row in enumerate(rows, 1):
        rec = {k: v for k, v in row.items() if k not in ("_prev", "_hash")}
        if row.get("_prev") != prev or row.get("_hash") != _digest(prev, rec):
            raise LogError(f"{path}: chain broken at line {n}")
        prev = row["_hash"]
    return len(rows)
