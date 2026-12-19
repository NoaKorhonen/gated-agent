import numpy as np
import pandas as pd
import pytest

from gated_agent.backtest import run_backtest
from gated_agent.benchmarks import buy_and_hold, random_timing, round_trips


def test_buy_and_hold_single_asset_costs(universe, limits_cfg):
    df = universe["AAA"]
    eq = buy_and_hold({"AAA": df}, {"AAA": 1.0}, limits_cfg)
    px = df["open"].iloc[1] * 1.0005
    shares = np.floor(100_000 / (px * 1.001))
    cash = 100_000 - shares * px * 1.001
    assert eq.iloc[0] == 100_000  # day 0: decide; fill at day 1 open
    assert eq.iloc[-1] == pytest.approx(cash + shares * df["close"].iloc[-1])


def test_buy_and_hold_equal_weight_and_trade_from(universe, limits_cfg):
    start = universe["AAA"].index[100]
    w = {t: 1 / 3 for t in universe}
    eq = buy_and_hold(universe, w, limits_cfg, trade_from=start)
    assert eq.index[0] == start
    assert eq.iloc[0] == 100_000
    assert eq.iloc[1] < 100_000 * 1.2  # sanity: bought, not leveraged


def test_round_trips_pairs_buys_and_sells(universe, rules_cfg, limits_cfg):
    res = run_backtest(universe, rules_cfg, limits_cfg)
    trips = round_trips(res.fills, res.equity.index)
    assert len(trips) == (res.fills["side"] == "sell").sum()
    assert (trips["hold_days"] >= 0).all()


@pytest.mark.parametrize("seed", range(20))
def test_place_never_overlaps_and_stays_inside(seed):
    from gated_agent.benchmarks import _place

    rng = np.random.default_rng(seed)
    holds = list(rng.integers(0, 30, size=12))
    first, last = 5, 5 + sum(h + 1 for h in holds) + int(rng.integers(0, 50))
    iv = sorted(_place(rng, holds, first, last))
    assert sorted(b - a for a, b in iv) == sorted(holds)
    assert iv[0][0] >= first and iv[-1][1] <= last
    for (a0, b0), (a1, b1) in zip(iv, iv[1:]):
        assert a1 > b0  # next entry strictly after previous exit


def test_random_timing_keeps_trade_count_and_is_seeded(universe, rules_cfg, limits_cfg):
    res = run_backtest(universe, rules_cfg, limits_cfg)
    trips = round_trips(res.fills, res.equity.index)
    a = random_timing(universe, trips, rules_cfg, limits_cfg, n_runs=5, seed=42)
    b = random_timing(universe, trips, rules_cfg, limits_cfg, n_runs=5, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 5
    assert (a["n_buys"] == len(trips)).all()
    assert a["total_return"].nunique() > 1  # different timings -> different outcomes
