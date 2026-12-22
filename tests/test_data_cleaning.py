"""Tests de la limpieza: agrupación, mercado cerrado, huecos y test sellado."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from neuroevo.data import (
    COLUMNS,
    PARTITIONS,
    PRICES,
    aggregate,
    build_partition,
    check_quality,
    load_candles,
    merge_sides,
    processed_path,
    raw_path,
    remove_closed_market,
    split_months,
)

UTC = timezone.utc


def make_side(times, price: float = 150.0) -> pd.DataFrame:
    """Velas M15 constantes en las horas dadas."""
    index = pd.DatetimeIndex(times, name="timestamp")
    return pd.DataFrame(price, index=index, columns=COLUMNS)


def open_week() -> tuple[datetime, datetime, pd.DatetimeIndex]:
    """Lunes a jueves de una semana normal, sin fin de semana."""
    start, end = datetime(2015, 3, 2, tzinfo=UTC), datetime(2015, 3, 6, tzinfo=UTC)
    return start, end, pd.date_range(start, end, freq="15min", inclusive="left")


def test_m30_matches_hand_calculation() -> None:
    times = pd.to_datetime(["2015-03-02 10:00", "2015-03-02 10:15"], utc=True)
    bid = pd.DataFrame(
        [[150.00, 150.10, 149.95, 150.05], [150.05, 150.20, 150.02, 150.15]],
        index=times, columns=PRICES)
    m30 = aggregate(merge_sides(bid, bid + 0.01), "M30")
    assert list(m30.index) == [times[0]]
    assert m30.iloc[0].tolist() == pytest.approx(
        [150.00, 150.20, 149.95, 150.15, 150.01, 150.21, 149.96, 150.16])


@pytest.mark.parametrize(
    ("friday_close", "sunday_open"),
    [
        ("2015-01-16 22:00", "2015-01-18 22:00"),  # invierno: 17:00 NY = 22:00 UTC
        ("2015-07-17 21:00", "2015-07-19 21:00"),  # verano:   17:00 NY = 21:00 UTC
    ],
)
def test_ghost_candles_are_removed(friday_close: str, sunday_open: str) -> None:
    close, opening = (pd.Timestamp(t, tz="UTC") for t in (friday_close, sunday_open))
    step = pd.Timedelta(minutes=15)
    kept = remove_closed_market(make_side([close - step, close, opening - step, opening]))
    assert list(kept.index) == [close - step, opening]


def test_gaps_are_not_filled() -> None:
    times = pd.to_datetime(
        ["2015-03-02 10:00", "2015-03-02 10:15", "2015-03-02 11:45"], utc=True)
    side = make_side(times)
    m30 = aggregate(merge_sides(side, side), "M30")
    # 10:30 y 11:00 no existen; 11:30 se construye con la única M15 disponible.
    assert [f"{t:%H:%M}" for t in m30.index] == ["10:00", "11:30"]


def test_aggregation_does_not_use_later_candles() -> None:
    _, _, times = open_week()
    side = make_side(times)
    changed = side.copy()
    cut = times[100]  # inicio de una vela M30
    changed.loc[cut:] = 999.0
    before = aggregate(merge_sides(side, side), "M30")
    after = aggregate(merge_sides(changed, changed), "M30")
    past = before.index < cut
    pd.testing.assert_frame_equal(before[past], after[past])
    assert (after[~past] == 999.0).all().all()


def test_quality_accepts_good_data() -> None:
    start, end, times = open_week()
    assert check_quality(make_side(times), make_side(times, 150.01), start, end).passed


def test_quality_detects_each_problem() -> None:
    start, end, times = open_week()
    bid, ask = make_side(times), make_side(times, 150.01)
    incoherent = bid.copy()
    incoherent.iloc[5, incoherent.columns.get_loc("high")] = 149.0
    cases = {
        "ASK >= BID": (ask, bid),
        "sin duplicados": (pd.concat([bid.iloc[:1], bid]), ask),
        "mismas horas en BID y ASK": (bid, ask.iloc[1:]),
        "precios coherentes": (incoherent, ask),
        "sin huecos inesperados": (bid.drop(times[50:70]), ask.drop(times[50:70])),
    }
    for name, (bad_bid, bad_ask) in cases.items():
        assert name in check_quality(bad_bid, bad_ask, start, end).failed_checks, name


def test_sealed_partition_cannot_be_loaded_by_accident(tmp_path) -> None:
    with pytest.raises(PermissionError, match="sellado"):
        load_candles(tmp_path, "USDJPY", "M30", "test")


def test_build_saves_test_only_in_sealed_folder(tmp_path) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    start, end = PARTITIONS["test"]
    for month, following in split_months(start, end):
        times = pd.date_range(month, following, freq="15min", inclusive="left")
        for side, price in (("bid", 150.0), ("ask", 150.01)):
            path = raw_path(raw, "USDJPY", "M15", side, month)
            path.parent.mkdir(parents=True, exist_ok=True)
            make_side(times, price).to_parquet(path)

    assert build_partition(raw, processed, "USDJPY", "test").passed
    files = [p for p in processed.rglob("*") if p.is_file()]
    assert len(files) == 3
    assert all(p.parent.name == "sealed" for p in files)
    assert processed_path(processed, "USDJPY", "H1", "test") in files
    loaded = load_candles(processed, "USDJPY", "H1", "test", unlock_sealed=True)
    assert loaded.index[0] >= start and loaded.index[-1] < end
    assert loaded.index[1] - loaded.index[0] == timedelta(hours=1)
