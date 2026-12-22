"""Tests de la estadística con series de resultado conocido."""

import math

import numpy as np
import pandas as pd
import pytest

from neuroevo.stats import autocorrelation, gap_returns, log_returns, tail_table


def make_candles(times, closes, opens=None) -> pd.DataFrame:
    """Velas con BID y ASK a 0.01 del precio medio."""
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    closes = np.asarray(closes, dtype=float)
    opens = closes if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame(
        {"bid_open": opens - 0.01, "ask_open": opens + 0.01,
         "bid_close": closes - 0.01, "ask_close": closes + 0.01}, index=index)


def series(values: np.ndarray) -> pd.Series:
    index = pd.date_range("2015-01-01", periods=len(values), freq="30min", tz="UTC")
    return pd.Series(values, index=index)


def test_returns_by_hand_and_gap_is_separate() -> None:
    candles = make_candles(
        ["2015-01-16 21:00", "2015-01-16 21:30", "2015-01-18 22:00", "2015-01-18 22:30"],
        closes=[100.0, 101.0, 103.0, 102.0], opens=[100.0, 100.0, 102.5, 103.0])
    returns = log_returns(candles, 30)
    assert returns.tolist() == pytest.approx([math.log(101 / 100), math.log(102 / 103)])
    jumps = gap_returns(candles, 30)
    assert jumps.tolist() == pytest.approx([math.log(102.5 / 101)])


def test_wider_spread_is_not_a_movement() -> None:
    candles = make_candles(["2015-01-05 00:00", "2015-01-05 00:30"], [100.0, 100.0])
    candles.iloc[1] += [-0.05, 0.05, -0.05, 0.05]
    assert log_returns(candles, 30).tolist() == pytest.approx([0.0])


def test_returns_do_not_use_later_candles() -> None:
    times = pd.date_range("2015-01-05", periods=50, freq="30min")
    closes = 100 + np.random.default_rng(1).normal(size=50).cumsum() * 0.1
    changed = closes.copy()
    changed[30:] = 500.0
    before, after = (log_returns(make_candles(times, c), 30) for c in (closes, changed))
    pd.testing.assert_series_equal(before.iloc[:29], after.iloc[:29])


def test_gaussian_expectation_and_counts() -> None:
    table = tail_table(series(np.random.default_rng(42).normal(size=100_000)), [2, 4])
    assert table.loc[4, "gaussiana"] == pytest.approx(6.33, abs=0.01)
    assert table.loc[2, "observados"] == pytest.approx(table.loc[2, "gaussiana"], rel=0.05)


def test_recovers_known_autocorrelation() -> None:
    noise = np.random.default_rng(42).normal(size=50_000)
    values = noise.copy()
    for i in range(1, len(values)):
        values[i] = 0.3 * values[i - 1] + noise[i]
    result = autocorrelation(series(values), [1, 2], 30)
    assert result.loc[1, "rho"] == pytest.approx(0.30, abs=0.02)
    assert result.loc[2, "rho"] == pytest.approx(0.09, abs=0.02)


def test_random_walk_shows_no_signal() -> None:
    result = autocorrelation(
        series(np.random.default_rng(42).normal(size=50_000)), range(1, 21), 30)
    assert result["error"].mean() == pytest.approx(1 / math.sqrt(50_000), rel=0.05)
    assert (result["rho"].abs() < 4 * result["error"]).all()


def test_error_grows_when_volatility_comes_in_bursts() -> None:
    noise = np.random.default_rng(42).normal(size=20_000)
    bursts = noise * np.where((np.arange(20_000) // 500) % 10 == 0, 5.0, 1.0)
    result = autocorrelation(series(bursts), [1], 30)
    assert result.loc[1, "error"] > 2 / math.sqrt(20_000)


def test_pairs_never_cross_a_gap() -> None:
    index = pd.DatetimeIndex(pd.to_datetime(
        ["2015-01-16 21:00", "2015-01-16 21:30", "2015-01-18 22:00", "2015-01-18 22:30"],
        utc=True))
    result = autocorrelation(pd.Series([1.0, -1.0, 2.0, -2.0], index=index), [1], 30)
    assert result.loc[1, "parejas"] == 2
