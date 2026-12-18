"""The locked period: opened once, every opening logged before any number is computed."""

import copy

import pytest

from swinglab import backtest, final_eval, logbook
from swinglab.guard import GuardError, create_splits
from tests.conftest import make_ohlcv

SHA = "f" * 64


@pytest.fixture
def setup(tmp_path, rules_cfg, limits_cfg):
    data = {t: make_ohlcv(n=1000, seed=i + 1) for i, t in enumerate(["AAA", "BBB", "SPY"])}
    splits = create_splits(data["SPY"].index, 0.2, SHA, path=tmp_path / "splits.json")
    limits = copy.deepcopy(limits_cfg)
    limits["universe"] = {"benchmark": "SPY"}
    return {"data": data, "splits": splits, "limits": limits, "rules": rules_cfg,
            "log": tmp_path / "logs" / "locked_openings.jsonl", "out": tmp_path / "final"}


def run(s, candidates=(), sha=SHA):
    return final_eval.run_final(s["data"], s["splits"], sha, s["limits"], s["rules"], list(candidates),
                                log_path=s["log"], out_dir=s["out"], n_random=20)


def test_first_opening_is_logged_and_reported(setup):
    out = run(setup)
    rows = logbook.read(setup["log"])
    assert [r["event"] for r in rows] == ["opened", "result"]
    assert rows[0]["locked_start"] == setup["splits"]["locked_test"]["start"]
    assert (setup["out"] / "report.md").exists()
    s = out["current_rules"]
    assert s["start"] == setup["splits"]["locked_test"]["start"]  # trading only inside the locked period
    assert "spy_buy_hold" in out and "random_timing" in out


def test_second_opening_is_refused(setup):
    run(setup)
    with pytest.raises(GuardError, match="already opened"):
        run(setup)
    assert logbook.verify(setup["log"]) == 2


def test_opening_counts_even_if_evaluation_crashes(setup, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("crash")
    monkeypatch.setattr(final_eval, "run_backtest", boom)
    with pytest.raises(RuntimeError):
        run(setup)
    assert [r["event"] for r in logbook.read(setup["log"])] == ["opened"]
    monkeypatch.undo()
    with pytest.raises(GuardError, match="already opened"):
        run(setup)


def test_wrong_data_is_refused_before_opening(setup):
    with pytest.raises(GuardError):
        run(setup, sha="0" * 64)
    assert not setup["log"].exists()


def test_candidate_survives_only_if_strictly_better_than_its_base(setup):
    same = {"name": "A/rep01/t1", "rules": setup["rules"], "base_rules": setup["rules"]}
    out = run(setup, [same])
    c = out["candidates"][0]
    assert c["return"] == c["base_return"] and c["survives"] is False
