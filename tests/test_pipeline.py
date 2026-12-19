import json

import pandas as pd
import pytest
import yaml

from gated_agent import logbook, pipeline
from gated_agent.pipeline import (
    approve, asset_pnl, neighbours, research_context, run_round, stage_assets, stage_sensitivity, stage_windows,
    window_eval,
)
from gated_agent.rules import ROTATION_OFF
from tests.conftest import make_ohlcv
from tests.test_proposer import FakeLLM, prop


@pytest.fixture
def dev():
    return {t: make_ohlcv(n=1300, seed=i + 1) for i, t in enumerate(["AAA", "BBB", "CCC", "SPY"])}


@pytest.fixture
def limits(limits_cfg):
    limits_cfg["universe"] = {"benchmark": "SPY"}
    limits_cfg["agent"] = {"research_years": [2017, 2018], "validation_years": [2019, 2019],
                           "proposals_per_round": 3, "max_changes_per_proposal": 3, "max_retries": 1,
                           "sensitivity_step": 0.10}
    return limits_cfg


def test_stage_windows_needs_mean_gain_and_most_wins():
    assert stage_windows([0.0, 0.0, 0.0, 0.0], [0.02, 0.01, -0.005, 0.01])["passed"]
    assert not stage_windows([0, 0, 0, 0], [0.10, -0.01, -0.01, -0.01])["passed"]  # one lucky window
    assert not stage_windows([0, 0], [0, 0])["passed"]  # no change is not an improvement


def test_stage_assets_needs_majority():
    base = {"A": 0, "B": 0, "C": 0, "D": 0}
    assert stage_assets(base, {"A": 1, "B": 1, "C": 1, "D": -1})["passed"]
    assert not stage_assets(base, {"A": 9, "B": 1, "C": -1, "D": -1})["passed"]


def test_stage_sensitivity():
    assert stage_sensitivity([0.01, 0.002, 0.004])["passed"]
    assert not stage_sensitivity([0.01, -0.03, 0.02])["passed"]  # one neighbour collapses
    assert stage_sensitivity([])["passed"]  # only boolean changes: nothing to perturb


def test_neighbours_move_numbers_and_stay_valid(rules_cfg):
    cand = json.loads(json.dumps(rules_cfg))
    cand["entry"]["rsi"]["period"] = 20
    cand["exit"]["atr_stop"]["enabled"] = True
    changes = [{"path": "entry.rsi.period", "value": 20}, {"path": "exit.atr_stop.enabled", "value": True}]
    ns = neighbours(cand, changes, 0.10)
    assert sorted(n["entry"]["rsi"]["period"] for n in ns) == [18, 22]
    tight = json.loads(json.dumps(cand))
    tight["entry"]["rsi"]["period"] = 2  # 2 - 1 = 1 is out of range -> skipped
    assert [n["entry"]["rsi"]["period"] for n in neighbours(tight, [{"path": "entry.rsi.period", "value": 2}], 0.1)] == [3]


def test_asset_pnl_counts_open_positions():
    fills = pd.DataFrame([("A", "buy", 10, 100.0, 1.0), ("A", "sell", 10, 110.0, 1.1), ("B", "buy", 5, 50.0, 0.5)],
                         columns=["asset", "side", "shares", "price", "commission"])
    pnl = asset_pnl(fills, {"A": 999.0, "B": 60.0})
    assert pnl == pytest.approx({"A": 100 - 2.1, "B": 50 - 0.5})  # B is still held, valued at the last close


@pytest.mark.parametrize("rotation", [False, True])
def test_window_pnl_by_asset_adds_up_to_the_equity_change(dev, rules_cfg, limits, rotation):
    limits["risk"]["rotation_max_position_pct"] = 0.5
    rules = rules_cfg | {"rotation": ROTATION_OFF | {"enabled": rotation, "top_k": 2}}
    for r in window_eval(dev, rules, limits, [2017, 2019]):
        start = limits["capital"]["initial_cash"]
        assert sum(r["pnl"].values()) == pytest.approx(r["ret"] * start, abs=0.01)


def test_context_is_anonymous(dev, rules_cfg, limits):
    text = research_context(dev, rules_cfg, limits, history=[])
    for secret in ["AAA", "BBB", "CCC", "SPY", "2017", "2018", "2019"]:
        assert secret not in text
    assert "asset A" in text and "period 1" in text


def run(tmp_path, dev, rules_cfg, limits, replies, monkeypatch=None, force_accept=False):
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(rules_cfg), encoding="utf-8")
    if force_accept:
        monkeypatch.setattr(pipeline, "evaluate_candidate",
                            lambda *a, **k: {"accepted": True, "failed_stage": None, "stages": {}})
    return run_round(FakeLLM(replies), dev, limits, rules_path=rules_path, logs_dir=tmp_path / "logs",
                     pending_dir=tmp_path / "pending", explain=False)


def test_round_logs_every_proposal_and_counts_trials(tmp_path, dev, rules_cfg, limits):
    out = run(tmp_path, dev, rules_cfg, limits,
              ["junk", "junk", prop([{"path": "entry.rsi.min", "value": 33}]), "x", "y"])
    log = tmp_path / "logs" / "proposals.jsonl"
    assert logbook.verify(log) == out["trials_this_round"] == 3  # budget respected
    rows = logbook.read(log)
    assert rows[0]["status"] == "invalid" and len(rows[0]["attempts"]) == 2
    assert rows[1]["status"] == "valid" and "evaluation" in rows[1]
    assert rows[2]["trial"] == 3
    assert all(r["llm"]["model"] == "fake-1" and "prompt_sha256" in r for r in rows)


def test_accepted_goes_to_pending_and_needs_human_approval(tmp_path, dev, rules_cfg, limits, monkeypatch):
    out = run(tmp_path, dev, rules_cfg, limits, [prop([{"path": "entry.rsi.min", "value": 33}])],
              monkeypatch=monkeypatch, force_accept=True)
    pid = out["pending"]
    pdir = tmp_path / "pending" / pid
    assert (pdir / "rules.yaml").exists() and (pdir / "report.md").exists()
    rules_path = tmp_path / "rules.yaml"
    assert yaml.safe_load(rules_path.read_text())["entry"]["rsi"]["min"] == 30  # not applied yet

    approve(pid, rules_path=rules_path, pending_dir=tmp_path / "pending", logs_dir=tmp_path / "logs")
    assert yaml.safe_load(rules_path.read_text())["entry"]["rsi"]["min"] == 33
    assert logbook.verify(tmp_path / "logs" / "approvals.jsonl") == 1
    with pytest.raises(RuntimeError, match="already approved|stale"):
        approve(pid, rules_path=rules_path, pending_dir=tmp_path / "pending", logs_dir=tmp_path / "logs")
