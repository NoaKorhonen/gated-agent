"""A fresh clone has the split but no prices: `fetch` downloads them without touching the split."""

import json

import pytest

from gated_agent import data as data_mod
from gated_agent import guard
from tests.conftest import make_ohlcv


@pytest.fixture
def clone(tmp_path):
    original = {t: make_ohlcv(n=300, seed=i) for i, t in enumerate(["AAA", "SPY"])}
    data_mod.save_cache(original, tmp_path / "orig")
    sha = data_mod.data_hash(["AAA", "SPY"], tmp_path / "orig")
    splits = tmp_path / "splits.json"
    guard.create_splits(original["SPY"].index, 0.2, sha, path=splits)
    return {"original": original, "splits": splits, "raw": tmp_path / "raw", "local": tmp_path / "local.json"}


def test_identical_download_matches_the_original_snapshot(clone):
    before = clone["splits"].read_bytes()
    assert guard.restore_data(clone["original"], clone["raw"], clone["splits"], clone["local"]) is True
    assert not clone["local"].exists() and clone["splits"].read_bytes() == before


def test_readjusted_download_works_but_is_marked_as_different(clone, capsys):
    changed = {t: df * 1.001 for t, df in clone["original"].items()}
    before = clone["splits"].read_bytes()
    assert guard.restore_data(changed, clone["raw"], clone["splits"], clone["local"]) is False
    assert clone["splits"].read_bytes() == before  # the original split is never rewritten
    s = guard.load_splits(clone["splits"], clone["local"])
    sha = data_mod.data_hash(["AAA", "SPY"], clone["raw"])
    assert s["data_sha256"] == sha and json.loads(clone["local"].read_text())["sha256"] == sha
    assert "not the original" in capsys.readouterr().err
    dev = guard.dev_view(changed, s, sha)
    assert str(dev["SPY"].index[-1].date()) == s["dev"]["end"]  # the locked cut still applies


def test_restore_refuses_to_overwrite_existing_prices(clone):
    guard.restore_data(clone["original"], clone["raw"], clone["splits"], clone["local"])
    with pytest.raises(guard.GuardError, match="already"):
        guard.restore_data(clone["original"], clone["raw"], clone["splits"], clone["local"])
