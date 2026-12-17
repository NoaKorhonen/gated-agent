"""Smoke test: the phase 2 pipeline runs end to end on synthetic data and is reproducible."""

import json

from swinglab.evaluate import evaluate_dev
from swinglab.report import write_report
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
