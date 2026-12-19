"""Smoke test: the phase 2 pipeline runs end to end on synthetic data and is reproducible."""

import json

from gated_agent.evaluate import evaluate_dev
from gated_agent.report import write_report
from tests.conftest import make_ohlcv


def test_phase2_pipeline_end_to_end(tmp_path, rules_cfg, limits_cfg):
    data = {t: make_ohlcv(n=900, seed=i + 1) for i, t in enumerate(["AAA", "BBB", "SPY"])}
    limits_cfg["universe"] = {"benchmark": "SPY"}
    a = evaluate_dev(data, rules_cfg, limits_cfg, n_random=15)
    b = evaluate_dev(data, rules_cfg, limits_cfg, n_random=15)
    assert a["full"] == b["full"]
    assert a["windows"].equals(b["windows"])

    path = write_report(a, tmp_path, {"data_sha256": "0" * 64})
    md = path.read_text(encoding="utf-8")
    assert "Not investment advice" in md and "## Verdict" in md
    for f in ["summary.json", "windows.csv", "equity.png", "random_timing.png", "windows.png"]:
        assert (tmp_path / f).stat().st_size > 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["random_timing"]["n_runs"] == 15
    assert 0 <= summary["random_timing"]["p_value"] <= 1


def test_experiment_report_shows_mean_sd_trials_and_disclaimer(tmp_path):
    from gated_agent.report import write_experiment_report

    rep = {"trials": 5, "valid_share": 1.0, "valid_first_try_share": 0.8, "research_pass_share": 0.2,
           "validation_pass_share": 0.0, "accepted_share": 0.0, "mean_research_gain": -0.004,
           "llm_seconds": 200.0, "cost_usd": 0.0, "output_tokens": 9000, "fallback_used": 0, "models": ["m"]}
    var = {"llm": "local", "harness": True, "repeats": [rep, rep],
           "mean": {k: v for k, v in rep.items() if k not in ("trials", "fallback_used", "models")},
           "sd": {k: 0.0 for k in rep if k not in ("trials", "fallback_used", "models")},
           "llm_settings": {"provider": "openai_compatible", "model": "m"}}
    summary = {"variants": {"A": var}, "total_trials": 10, "research_trials": 5}
    path = write_experiment_report(summary, {"id": "t", "repeats": 2}, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "| A |" in text and "100% ± 0%" in text
    assert "15" in text  # trials counted across experiment + research
    assert "not investment advice" in text.lower()
    assert (tmp_path / "summary.json").exists()


def test_experiment_report_shows_distinct_ideas_and_set_aside_trials(tmp_path):
    from gated_agent.report import write_experiment_report

    var = {"llm": "local", "harness": False, "repeats": [], "mean": {}, "sd": {}, "llm_settings": {"model": "m"},
           "accepted_total": 21, "accepted_repeats": 6,
           "accepted_ideas": [{"changes": {"exit.max_hold_days": 60}, "count": 21}]}
    summary = {"variants": {"B": var}, "total_trials": 10, "research_trials": 5, "set_aside_trials": 7}
    text = write_experiment_report(summary, {"id": "t", "repeats": 2, "note": "gate fixed"}, tmp_path).read_text(encoding="utf-8")
    assert "**Correction:** gate fixed" in text
    assert "| B | 21 | 1 | 6 | `exit.max_hold_days = 60` (21x) |" in text
    assert "Total trials so far: 22" in text  # stopped runs still count as trials
