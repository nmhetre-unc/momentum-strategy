"""
Out-of-sample Sharpe from a job's stored series.

The service's metrics are full_report() over the whole requested window.
For a strategy that learns from history (out_of_sample_from set), that
window starts with days it holds no position, which pulls its Sharpe
towards zero. The dashboard scores such a strategy on
full_report(result.loc[start:]) instead (app.components.scored_window);
this computes the same number from what GET /backtests/{id}/series
returns, with the same function, qbt.analytics.sharpe_ratio.

The series stores equity = cumprod(1 + strategy_return.fillna(0)), so the
daily returns are recovered as equity / previous equity - 1, with day 0's
return equity[0] - 1. Recovering them costs a few ulps per day, so the
result agrees with the report to ~1e-12, not bit for bit;
full_window_matches() checks that on every job before the tool reports.
"""

import math
from collections.abc import Sequence
from datetime import date

import pandas as pd

from qbt.analytics import sharpe_ratio

# How far a Sharpe recomputed from the stored equity may be from the
# stored metric. Reconstruction error is ~1e-13; anything near this bound
# means the series and the metrics don't describe the same run.
TOLERANCE = 1e-9


def daily_returns(dates: Sequence[date | str], equity: Sequence[float]) -> pd.Series:
    """The strategy's daily returns, as full_report() saw them, from its equity curve."""
    curve = pd.Series(list(equity), index=pd.DatetimeIndex(list(dates)), dtype=float)
    if curve.empty:
        raise ValueError("the series is empty")
    returns = curve / curve.shift(1) - 1
    returns.iloc[0] = curve.iloc[0] - 1
    return returns


def window_sharpe(dates: Sequence[date | str], equity: Sequence[float],
                  start: date | str | None = None) -> float:
    """
    sharpe_ratio() of the daily returns from `start` (inclusive) to the end,
    or over every day when `start` is None.
    """
    returns = daily_returns(dates, equity)
    if start is not None:
        returns = returns.loc[pd.Timestamp(start):]
        if returns.empty:
            raise ValueError(f"no trading days on or after {start}")
    return float(sharpe_ratio(returns))


def full_window_matches(dates: Sequence[date | str], equity: Sequence[float],
                        reported: float) -> bool:
    """Whether the series reproduces the stored full-window Sharpe."""
    return math.isclose(window_sharpe(dates, equity), reported,
                        rel_tol=TOLERANCE, abs_tol=TOLERANCE)
