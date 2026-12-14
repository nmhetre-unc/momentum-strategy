"""
qbt_agent.sharpe: the out-of-sample Sharpe the tools report must be the
number the repo's own Sharpe gives -- full_report(result.loc[start:]),
the dashboard's scored window -- computed from nothing but what
GET /backtests/{id}/series returns.
"""

import pytest

from qbt.analytics import full_report
from qbt_agent.sharpe import TOLERANCE, daily_returns, full_window_matches, window_sharpe

EXACT = 1e-12  # reconstruction error from equity ratios is ~1e-13


def test_learning_fixture_has_an_out_of_sample_window(ml_run):
    assert ml_run.out_of_sample_from is not None
    assert ml_run.frame.index[0] < ml_run.out_of_sample_from < ml_run.frame.index[-1]


def test_full_window_matches_the_stored_metric(ml_run, rule_run):
    for fixture in (ml_run, rule_run):
        series = fixture.series()
        assert window_sharpe(series["dates"], series["equity"]) == pytest.approx(
            fixture.metrics["sharpe_ratio"], abs=EXACT, rel=EXACT)
        assert full_window_matches(series["dates"], series["equity"],
                                   fixture.metrics["sharpe_ratio"])


def test_out_of_sample_matches_the_scored_window_report(ml_run):
    series = ml_run.series()
    start = ml_run.out_of_sample_from
    expected = full_report(ml_run.result.loc[start:])["sharpe_ratio"]
    got = window_sharpe(series["dates"], series["equity"], series["out_of_sample_from"])
    assert got == pytest.approx(expected, abs=EXACT, rel=EXACT)
    # And it is a different number from the full window's: the flat
    # in-sample days dilute the latter, which is why the tool reports both.
    assert abs(got - ml_run.metrics["sharpe_ratio"]) > 0.01


def test_recovered_returns_are_the_strategy_returns(ml_run):
    series = ml_run.series()
    returns = daily_returns(series["dates"], series["equity"])
    expected = ml_run.result["strategy_return"].fillna(0).to_numpy()
    assert returns.to_numpy() == pytest.approx(expected, abs=EXACT)


def test_a_series_from_another_run_does_not_match(ml_run, rule_run):
    series = rule_run.series()
    assert not full_window_matches(series["dates"], series["equity"],
                                   ml_run.metrics["sharpe_ratio"])
    perturbed = list(series["equity"])
    perturbed[100] *= 1 + 1e-3
    assert not full_window_matches(series["dates"], perturbed,
                                   rule_run.metrics["sharpe_ratio"])
    assert TOLERANCE < 1e-6


def test_empty_window_and_empty_series_are_errors():
    with pytest.raises(ValueError, match="no trading days"):
        window_sharpe(["2020-01-01", "2020-01-02"], [1.0, 1.01], "2021-01-01")
    with pytest.raises(ValueError, match="empty"):
        window_sharpe([], [])
