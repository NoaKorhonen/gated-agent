import json

import numpy as np
import pandas as pd
import pytest

from gated_agent.data import align, anonymize, clean, data_hash, load_cached, save_cache
from gated_agent.guard import GuardError, create_splits, dev_view, load_splits
from tests.conftest import make_ohlcv


def test_cache_round_trip_is_exact(tmp_path, universe):
    save_cache(universe, tmp_path)
    back = load_cached(list(universe), tmp_path)
    for t in universe:
        pd.testing.assert_frame_equal(back[t], universe[t], check_freq=False)


def test_data_hash_changes_when_data_changes(tmp_path, universe):
    save_cache(universe, tmp_path)
    h1 = data_hash(list(universe), tmp_path)
    universe["AAA"].iloc[10, 3] += 0.01
    save_cache(universe, tmp_path)
    assert data_hash(list(universe), tmp_path) != h1


def test_clean_drops_bad_rows():
    df = make_ohlcv(50)
    df.iloc[3, 3] = np.nan
    df.iloc[7, 0] = -1.0
    out = clean(df)
    assert len(out) == 48
    assert (out[["open", "high", "low", "close"]] > 0).all().all()


def test_align_uses_common_calendar():
    a, b = make_ohlcv(50, seed=1), make_ohlcv(50, seed=2)
    b = b.drop(b.index[[5, 6]])
    out = align({"A": a, "B": b})
    assert len(out["A"]) == len(out["B"]) == 48
    assert out["A"].index.equals(out["B"].index)


def test_anonymize_hides_names_and_dates(universe):
    anon, mapping = anonymize(universe)
    assert set(anon) == {"asset A", "asset B", "asset C"}
    assert mapping == {"asset A": "AAA", "asset B": "BBB", "asset C": "CCC"}
    df = anon["asset A"]
    assert list(df.index[:3]) == ["day 0", "day 1", "day 2"]
    assert not isinstance(df.index, pd.DatetimeIndex)


def test_splits_lock_last_20_percent(tmp_path, universe):
    path = tmp_path / "splits.json"
    s = create_splits(universe["AAA"].index, fraction=0.20, data_sha256="abc", path=path)
    n = len(universe["AAA"])
    assert s["locked_test"]["n_days"] == round(n * 0.20)
    assert pd.Timestamp(s["dev"]["end"]) < pd.Timestamp(s["locked_test"]["start"])
    assert load_splits(path) == json.loads(path.read_text())


def test_splits_cannot_be_recreated(tmp_path, universe):
    path = tmp_path / "splits.json"
    create_splits(universe["AAA"].index, 0.20, "abc", path)
    with pytest.raises(GuardError):
        create_splits(universe["AAA"].index, 0.10, "abc", path)


def test_dev_view_never_contains_locked_days(tmp_path, universe):
    path = tmp_path / "splits.json"
    s = create_splits(universe["AAA"].index, 0.20, "abc", path)
    dev = dev_view(universe, s, current_sha256="abc")
    locked_start = pd.Timestamp(s["locked_test"]["start"])
    for df in dev.values():
        assert df.index.max() < locked_start
        assert df.index.max() == pd.Timestamp(s["dev"]["end"])


def test_dev_view_refuses_changed_data(tmp_path, universe):
    s = create_splits(universe["AAA"].index, 0.20, "abc", tmp_path / "splits.json")
    with pytest.raises(GuardError):
        dev_view(universe, s, current_sha256="something-else")
