"""Tests de la descarga con un proveedor simulado: no usan internet."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from neuroevo.data import (
    COLUMNS,
    check_month,
    download_month,
    download_range,
    raw_path,
    split_months,
)

UTC = timezone.utc


def utc(year: int, month: int, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def make_candles(start: datetime, end: datetime) -> pd.DataFrame:
    """Velas M15 constantes que cubren [start, end)."""
    index = pd.date_range(start, end, freq="15min", inclusive="left", name="timestamp")
    return pd.DataFrame(1.0, index=index, columns=COLUMNS)


class FakeFeed:
    """Proveedor simulado que cuenta sus llamadas y puede fallar al principio."""

    def __init__(self, failures: int = 0) -> None:
        self.calls = 0
        self.failures = failures

    def __call__(self, pair, timeframe, side, start, end) -> pd.DataFrame:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("sin conexión")
        return make_candles(start, end)


def test_months_have_no_gaps_or_overlaps() -> None:
    months = split_months(utc(2015, 1), utc(2026, 12))
    assert len(months) == 143
    assert months[0][0] == utc(2015, 1)
    assert months[-1][1] == utc(2026, 12)
    for (_, previous_end), (next_start, _) in zip(months, months[1:]):
        assert previous_end == next_start


def test_dates_must_be_explicit_utc() -> None:
    bogota = timezone(timedelta(hours=-5))
    with pytest.raises(ValueError, match="UTC"):
        split_months(datetime(2015, 1, 1), datetime(2015, 2, 1))
    with pytest.raises(ValueError, match="UTC"):
        split_months(datetime(2015, 1, 1, tzinfo=bogota), utc(2015, 2))


def test_partial_months_are_rejected() -> None:
    with pytest.raises(ValueError, match="meses completos"):
        split_months(utc(2015, 1), utc(2015, 2, 15))


def test_test_period_goes_to_sealed_folder(tmp_path) -> None:
    results = list(download_range(
        FakeFeed(), tmp_path, "USDJPY", "M15", utc(2024, 12), utc(2025, 2)))
    assert len(results) == 4
    for side in ("bid", "ask"):
        assert (tmp_path / "USDJPY_M15" / side / "2024-12.parquet").exists()
        assert (tmp_path / "sealed" / "USDJPY_M15" / side / "2025-01.parquet").exists()
        assert not (tmp_path / "USDJPY_M15" / side / "2025-01.parquet").exists()
    # Del periodo sellado no se informa ni siquiera el número de velas.
    assert all((r.rows is None) == (r.month >= utc(2025, 1)) for r in results)


def test_existing_months_are_not_downloaded_again(tmp_path) -> None:
    feed = FakeFeed()
    args = (feed, tmp_path, "USDJPY", "M15", utc(2015, 1), utc(2015, 3))
    list(download_range(*args))
    assert feed.calls == 4
    assert {r.status for r in download_range(*args)} == {"skipped"}
    assert feed.calls == 4


def test_retries_and_then_saves_same_candles(tmp_path) -> None:
    result = download_month(FakeFeed(failures=2), tmp_path, "USDJPY", "M15", "bid",
                            utc(2015, 1), utc(2015, 2), wait_seconds=0)
    assert result.status == "downloaded"
    saved = pd.read_parquet(raw_path(tmp_path, "USDJPY", "M15", "bid", utc(2015, 1)))
    expected = make_candles(utc(2015, 1), utc(2015, 2))
    pd.testing.assert_frame_equal(saved, expected, check_freq=False)
    assert str(saved.index.tz) == "UTC"


def test_failed_month_leaves_no_file(tmp_path) -> None:
    result = download_month(FakeFeed(failures=99), tmp_path, "USDJPY", "M15", "bid",
                            utc(2015, 1), utc(2015, 2), wait_seconds=0)
    assert result.status == "failed"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_stops_after_too_many_failures(tmp_path) -> None:
    results = list(download_range(
        FakeFeed(failures=10_000), tmp_path, "USDJPY", "M15", utc(2015, 1), utc(2020, 1),
        max_failures=3, wait_seconds=0))
    assert len(results) == 3


def test_incomplete_or_disordered_months_are_rejected() -> None:
    start, end = utc(2015, 1), utc(2015, 2)
    good = make_candles(start, end)
    check_month(good, start, end)
    bad_cases = {
        "vacía": good.iloc[:0],
        "incompleta": good.iloc[: len(good) // 2],
        "duplicadas": pd.concat([good.iloc[:1], good]),
        "fuera del mes": make_candles(start, end + timedelta(hours=1)),
    }
    for message, candles in bad_cases.items():
        with pytest.raises(ValueError, match=message):
            check_month(candles, start, end)
