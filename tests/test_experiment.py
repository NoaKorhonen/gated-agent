"""A-D experiment runner: independent repeats, per-repeat logs, mean and SD, cost."""

import math

import pytest
import yaml

from swinglab import experiment, logbook, pipeline
from swinglab.agent.llm import LLMResponse
from tests.test_pipeline import dev, limits  # noqa: F401  (fixtures)
from tests.test_proposer import FakeLLM, prop

GOOD = prop([{"path": "entry.rsi.min", "value": 33}])


@pytest.fixture
def rules_path(tmp_path, rules_cfg):
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump(rules_cfg), encoding="utf-8")
    return p


def factory(script):
    """script[(variant, rep)] -> replies; records which clients were built."""
    built = []

    def make(variant, cfg, rep):
        built.append((variant, rep))
        return FakeLLM(list(script[(variant, rep)]))
    make.built = built
    return make


VARIANTS = {"A": {"llm": "local", "harness": True}, "B": {"llm": "local", "harness": False}}
LLMS = {"local": {"provider": "fake", "price_in_per_mtok": 0, "price_out_per_mtok": 0}}


def test_each_repeat_is_independent_and_logged_separately(tmp_path, dev, limits, rules_path):
    script = {("A", 1): [GOOD, GOOD, GOOD], ("A", 2): ["junk", "junk", GOOD, GOOD, GOOD],
              ("B", 1): ["junk", GOOD, "junk"], ("B", 2): [GOOD, GOOD, GOOD]}
    make = factory(script)
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, VARIANTS, LLMS, repeats=2,
                              make_client=make)
    for v, rep in script:
        log = tmp_path / "exp" / v / f"rep{rep:02d}" / "proposals.jsonl"
        assert logbook.verify(log) == limits["agent"]["proposals_per_round"]  # all trials run, no early stop
    assert not (tmp_path / "pending").exists()
    b1 = logbook.read(tmp_path / "exp" / "B" / "rep01" / "proposals.jsonl")
    assert all(r["harness"] is False and len(r["attempts"]) == 1 for r in b1)  # no retries without harness


def test_rerun_resumes_and_does_not_repeat_finished_work(tmp_path, dev, limits, rules_path):
    script = {(v, r): [GOOD] * 3 for v in "AB" for r in (1, 2)}
    make = factory(script)
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, VARIANTS, LLMS, 2, make)
    n = len(make.built)
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, VARIANTS, LLMS, 2, make)
    assert len(make.built) == n


def test_summary_mean_and_sample_sd(tmp_path, dev, limits, rules_path):
    script = {("A", 1): [GOOD, GOOD, GOOD], ("A", 2): ["junk", "junk", GOOD, GOOD],
              ("B", 1): ["j", "j", "j"], ("B", 2): ["j", "j", "j"]}
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, VARIANTS, LLMS, 2, factory(script))
    s = experiment.summarize(tmp_path / "exp", VARIANTS, LLMS, repeats=2)
    a = s["variants"]["A"]
    assert [r["valid_share"] for r in a["repeats"]] == [1.0, 2 / 3]
    assert a["mean"]["valid_share"] == pytest.approx(5 / 6)
    assert a["sd"]["valid_share"] == pytest.approx(math.sqrt(((1 - 5 / 6) ** 2 + (2 / 3 - 5 / 6) ** 2) / 1))
    assert s["variants"]["B"]["mean"]["valid_share"] == 0.0
    assert s["total_trials"] == 12


class PricedLLM(FakeLLM):
    def chat(self, messages, json_schema=None):
        self.calls.append(messages)
        return LLMResponse(content=self.replies.pop(0), finish_reason="stop", model="fake-1", latency_s=2.0,
                           usage={"prompt_tokens": 1000, "completion_tokens": 500}, settings=self.settings)


def test_cost_and_time_come_from_usage_and_prices(tmp_path, dev, limits, rules_path):
    llms = {"cloud": {"provider": "fake", "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0}}
    variants = {"C": {"llm": "cloud", "harness": True}}
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, variants, llms, 1,
                              lambda v, cfg, rep: PricedLLM([GOOD] * 3))
    r = experiment.summarize(tmp_path / "exp", variants, llms, 1)["variants"]["C"]["repeats"][0]
    assert r["cost_usd"] == pytest.approx(3 * (1000 * 4 + 500 * 20) / 1e6)
    assert r["llm_seconds"] == pytest.approx(6.0)


def test_accepted_candidates_are_saved_for_the_locked_test(tmp_path, dev, limits, rules_path, monkeypatch):
    monkeypatch.setattr(pipeline, "evaluate_candidate",
                        lambda *a, **k: {"accepted": True, "failed_stage": None, "stages": {}})
    variants = {"A": {"llm": "local", "harness": True}}
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, variants, LLMS, 1,
                              lambda v, cfg, rep: FakeLLM([GOOD] * 3))
    saved = experiment.accepted_candidates(tmp_path / "exp")
    assert len(saved) == 3 and all(c["variant"] == "A" for c in saved)
    assert saved[0]["rules"]["entry"]["rsi"]["min"] == 33


def test_identical_accepted_proposals_count_as_one_idea(tmp_path, dev, limits, rules_path, monkeypatch):
    monkeypatch.setattr(pipeline, "evaluate_candidate",
                        lambda *a, **k: {"accepted": True, "failed_stage": None, "stages": {}})
    other = prop([{"path": "entry.rsi.min", "value": 31}])
    script = {("A", 1): [GOOD, GOOD, other], ("A", 2): [GOOD, GOOD, GOOD]}
    variants = {"A": VARIANTS["A"]}
    experiment.run_experiment(tmp_path / "exp", dev, limits, rules_path, variants, LLMS, 2, factory(script))
    a = experiment.summarize(tmp_path / "exp", variants, LLMS, 2)["variants"]["A"]
    assert a["accepted_total"] == 6 and a["accepted_repeats"] == 2
    assert a["accepted_ideas"] == [{"changes": {"entry.rsi.min": 33}, "count": 5},
                                   {"changes": {"entry.rsi.min": 31}, "count": 1}]


def test_stopped_runs_set_aside_still_count_as_trials(tmp_path):
    for d, n in (("exp/A", 2), ("exp_stopped/C", 3), ("exp_aborted/D", 1), ("other/A", 9)):
        for i in range(n):
            logbook.append(tmp_path / d / "rep01" / "proposals.jsonl", {"trial": i})
    assert experiment.set_aside_trials(tmp_path / "exp") == 4
