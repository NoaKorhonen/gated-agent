"""Look-ahead (leakage) tests. These must ALWAYS pass; CI fails otherwise.

Idea: anything decided on day t may only depend on data up to and including day t.
So cutting the data at t must not change any feature, signal, trade or equity value on or
before t.

Lesson learned: an earlier version compared only boolean signals at 4 cut points and did
NOT catch an injected 1-day look-ahead in the EMA (the peek changed floats on the last row
but flipped no boolean). So we compare raw indicator values exactly, at many cut points.
tests/test_leakage_detector.py injects that bug and asserts this file catches it.
"""

import pandas as pd
import pytest

from gated_agent.rules import compute_features, compute_signals

CUTS = list(range(60, 400, 7)) + [399]


def check_features_and_signals(df, rules_cfg, cuts=CUTS):
    full_f = compute_features(df, rules_cfg)
    full_s = compute_signals(df, rules_cfg)
    for cut in cuts:
        trunc = df.iloc[:cut]
        pd.testing.assert_frame_equal(full_f.iloc[:cut], compute_features(trunc, rules_cfg), check_exact=True)
        pd.testing.assert_frame_equal(full_s.iloc[:cut], compute_signals(trunc, rules_cfg))


def test_features_and_signals_identical_when_future_removed(ohlcv, rules_cfg):
    check_features_and_signals(ohlcv, rules_cfg)


@pytest.mark.parametrize("cut", [80, 200, 333, 399])
def test_backtest_identical_when_future_removed(universe, rules_cfg, limits_cfg, cut):
    from gated_agent.backtest import run_backtest

    full = run_backtest(universe, rules_cfg, limits_cfg)
    trunc = run_backtest({k: v.iloc[:cut] for k, v in universe.items()}, rules_cfg, limits_cfg)

    cut_date = trunc.equity.index[-1]
    pd.testing.assert_series_equal(full.equity.loc[:cut_date], trunc.equity)
    full_fills = full.fills[full.fills["date"] <= cut_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_fills, trunc.fills.reset_index(drop=True))
