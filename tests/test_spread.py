"""Tests del perfil de spread y de su valor normal reciente."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.spread import exceeds_normal, normal_spread, spread_pips, spread_profile


def make_candles(times, pips) -> pd.DataFrame:
    """Velas con BID fijo en 150 y el spread dado, en pips."""
    index = pd.DatetimeIndex(times)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return pd.DataFrame(
        {"bid_open": 150.0, "ask_open": 150.0 + np.asarray(pips, dtype=float) * 0.01},
        index=index)


def mondays(count: int) -> pd.DatetimeIndex:
    """Lunes consecutivos a las 10:00 de Nueva York (cruzan el cambio de horario)."""
    return pd.date_range("2015-01-05 10:00", periods=count, freq="7D", tz="America/New_York")


def test_spread_is_measured_in_pips() -> None:
    candles = make_candles(["2015-01-05 00:00"], [0.8])
    assert spread_pips(candles).tolist() == pytest.approx([0.8])


def test_profile_uses_new_york_time_all_year() -> None:
    # Lunes 17:00 de Nueva York: 22:00 UTC en invierno, 21:00 UTC en verano.
    candles = make_candles(["2015-01-05 22:00", "2015-07-06 21:00"], [2.0, 4.0])
    profile = spread_profile(candles)
    assert list(profile.index) == [(0, 17)]
    assert profile.loc[(0, 17), "median"] == pytest.approx(3.0)
    assert profile.loc[(0, 17), "count"] == 2


def test_normal_spread_by_hand() -> None:
    # Spreads 1, 2, …, 13. El día 13 usa los 12 anteriores: mediana de 1…12 = 6.5.
    candles = make_candles(mondays(13), range(1, 14))
    normal = normal_spread(candles, candles.index)
    assert normal.iloc[12] == pytest.approx(6.5)
    # El séptimo lunes solo tiene 6 días previos (1…6): alcanza justo la mitad.
    assert normal.iloc[6] == pytest.approx(3.5)


def test_without_enough_history_there_is_no_value() -> None:
    candles = make_candles(mondays(13), range(1, 14))
    assert normal_spread(candles, candles.index).iloc[:6].isna().all()


def test_old_weeks_leave_the_window() -> None:
    # 5 lunes caros y luego 12 baratos: los caros ya no cuentan.
    candles = make_candles(mondays(18), [50.0] * 5 + [1.0] * 13)
    assert normal_spread(candles, candles.index).iloc[17] == pytest.approx(1.0)


def test_current_day_and_future_are_not_used() -> None:
    candles = make_candles(mondays(20), [1.0] * 20)
    changed = candles.copy()
    changed.iloc[14:, changed.columns.get_loc("ask_open")] = 160.0
    before = normal_spread(candles, candles.index)
    after = normal_spread(changed, candles.index)
    # El día 14 ya tiene el spread alterado, pero su valor normal no lo ve.
    pd.testing.assert_series_equal(before.iloc[:15], after.iloc[:15])


def test_other_hours_and_days_do_not_mix() -> None:
    same = mondays(13)
    cheap = make_candles(same, [1.0] * 13)
    other_hour = make_candles(same + pd.Timedelta(hours=1), [30.0] * 13)
    other_day = make_candles(same + pd.Timedelta(days=1), [30.0] * 13)
    history = pd.concat([cheap, other_hour, other_day]).sort_index()
    normal = normal_spread(history, cheap.index[-1:])
    assert normal.tolist() == pytest.approx([1.0])


def test_spread_equal_to_the_limit_does_not_exceed_it() -> None:
    # Bug corregido: 0.9 > 3 * 0.3 es True en punto flotante.
    times = pd.date_range("2015-01-05", periods=3, freq="15min")
    spread = spread_pips(make_candles(times, [0.9, 1.0, 5.0]))
    normal = pd.Series([0.3, 0.3, np.nan], index=spread.index)
    assert exceeds_normal(spread, normal, k=3).tolist() == [False, True, False]
