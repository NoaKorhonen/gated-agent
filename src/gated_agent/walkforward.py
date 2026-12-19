"""Walk-forward windows over the dev period.

Each window has a FIT part (2 calendar years) followed by a TEST part (the next calendar year).
Test parts are disjoint and move forward one year at a time:

    fit 2012-2013 -> test 2014
    fit 2013-2014 -> test 2015
    ...

Phase 2 uses fixed rules, so FIT only serves as indicator warm-up. In phase 3 the agent sees
FIT results and its proposal is judged on TEST, i.e. always on data after what it saw.
Each window is run on its own (fresh 100k, data cut at the window end), so one year's result
cannot leak into another and data after the window is never loaded.
"""

from dataclasses import dataclass

import pandas as pd

from gated_agent.backtest import BacktestResult, run_backtest


@dataclass(frozen=True)
class Window:
    name: str
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_windows(calendar: pd.DatetimeIndex, fit_years: int = 2, test_years: int = 1) -> list[Window]:
    years = sorted(set(calendar.year))
    windows = []
    for i in range(fit_years, len(years), test_years):
        fit_y = years[i - fit_years : i]
        test_y = years[i : i + test_years]
        fit = calendar[calendar.year.isin(fit_y)]
        test = calendar[calendar.year.isin(test_y)]
        name = str(test_y[0]) if test_years == 1 else f"{test_y[0]}-{test_y[-1]}"
        windows.append(Window(name, fit[0], fit[-1], test[0], test[-1]))
    return windows


def evaluate_window(data: dict[str, pd.DataFrame], rules: dict, limits: dict, w: Window) -> BacktestResult:
    """Backtest one window: indicators warm up on FIT, trading happens only in TEST."""
    sliced = {t: df.loc[w.fit_start : w.test_end] for t, df in data.items()}
    return run_backtest(sliced, rules, limits, trade_from=w.test_start)
