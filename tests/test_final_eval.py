"""The locked period: opened once, every opening logged before any number is computed."""

import copy

import pandas as pd
import pytest

from gated_agent import backtest, final_eval, logbook
from gated_agent.guard import GuardError, create_splits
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


def test_candidate_list_is_applied_to_the_current_rules(tmp_path, rules_cfg):
    p = tmp_path / "c.yaml"
    p.write_text("candidates:\n  - {name: hold 9, changes: [{path: exit.max_hold_days, value: 9}]}\n")
    c = final_eval.load_candidates(p, rules_cfg)
    assert [x["name"] for x in c] == ["hold 9"]
    assert c[0]["rules"]["exit"]["max_hold_days"] == 9 and c[0]["base_rules"] == rules_cfg
    assert rules_cfg["exit"]["max_hold_days"] != 9  # the original is not modified


def test_candidate_list_rejects_duplicates_and_bad_values(tmp_path, rules_cfg):
    p = tmp_path / "c.yaml"
    one = "  - {name: x, changes: [{path: exit.max_hold_days, value: 9}]}\n"
    p.write_text("candidates:\n" + one + one)
    with pytest.raises(ValueError, match="duplicate"):
        final_eval.load_candidates(p, rules_cfg)
    p.write_text("candidates:\n  - {name: x, changes: [{path: exit.max_hold_days, value: 999}]}\n")
    with pytest.raises(ValueError):
        final_eval.load_candidates(p, rules_cfg)


def test_everything_needed_is_saved_in_the_single_opening(setup):
    better = copy.deepcopy(setup["rules"])
    better["exit"]["max_hold_days"] = 9
    out = run(setup, [{"name": "hold 9", "rules": better, "base_rules": setup["rules"]}])
    assert out["candidates"][0]["metrics"]["max_drawdown"] <= 0
    assert out["spy_metrics"]["total_return"] == pytest.approx(out["spy_buy_hold"])
    eq = pd.read_csv(setup["out"] / "equity.csv", index_col=0)
    assert list(eq.columns) == ["current rules", "hold 9", "SPY", "equal weight"]
    assert eq.index[0] == setup["splits"]["locked_test"]["start"]
    assert (setup["out"] / "equity.png").stat().st_size > 0
