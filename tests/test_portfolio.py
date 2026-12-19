import pandas as pd
import pytest

from gated_agent.portfolio import Portfolio, PortfolioError

D0 = pd.Timestamp("2020-01-02")


def make(cash=100_000.0, **kw):
    params = dict(commission_pct=0.001, max_position_pct=0.10, max_positions=10, stop_loss_pct=0.08)
    params.update(kw)
    return Portfolio(cash=cash, **params)


def test_buy_sizes_to_max_position_and_charges_commission():
    p = make()
    fill = p.buy("AAA", price=50.0, equity_ref=100_000.0, date=D0, idx=0)
    # 10 % of 100k = 10k; shares = floor(10000 / (50 * 1.001)) = 199
    assert fill["shares"] == 199
    assert fill["commission"] == pytest.approx(199 * 50.0 * 0.001)
    assert p.cash == pytest.approx(100_000 - 199 * 50.0 * 1.001)
    assert 199 * 50.0 * 1.001 <= 0.10 * 100_000
    assert p.positions["AAA"].stop == pytest.approx(50.0 * 0.92)


def test_buy_limited_by_cash_no_leverage():
    p = make(cash=1_000.0)
    fill = p.buy("AAA", price=30.0, equity_ref=100_000.0, date=D0, idx=0)
    assert fill["shares"] == 33  # floor(1000 / 30.03)
    assert p.cash >= 0


def test_buy_returns_none_if_cannot_afford_one_share():
    p = make(cash=10.0)
    assert p.buy("AAA", price=50.0, equity_ref=100_000.0, date=D0, idx=0) is None
    assert p.positions == {}


def test_cannot_double_buy_or_exceed_max_positions():
    p = make(max_positions=2)
    p.buy("AAA", 10.0, 100_000.0, D0, 0)
    with pytest.raises(PortfolioError):
        p.buy("AAA", 10.0, 100_000.0, D0, 0)
    p.buy("BBB", 10.0, 100_000.0, D0, 0)
    with pytest.raises(PortfolioError):
        p.buy("CCC", 10.0, 100_000.0, D0, 0)


def test_sell_round_trip_pnl():
    p = make()
    p.buy("AAA", 50.0, 100_000.0, D0, 0)
    fill = p.sell("AAA", 55.0, D0 + pd.Timedelta(days=5), reason="signal")
    assert fill["side"] == "sell" and fill["shares"] == 199
    expected_cash = 100_000 - 199 * 50 * 1.001 + 199 * 55 * 0.999
    assert p.cash == pytest.approx(expected_cash)
    assert p.positions == {}


def test_no_short_selling():
    with pytest.raises(PortfolioError):
        make().sell("AAA", 10.0, D0, reason="signal")


def test_equity_marks_to_market():
    p = make()
    p.buy("AAA", 50.0, 100_000.0, D0, 0)
    assert p.equity({"AAA": 60.0}) == pytest.approx(p.cash + 199 * 60.0)
