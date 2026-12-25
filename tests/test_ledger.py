"""Tests de las cuentas por periodo (Fase 7)."""

import re

import numpy as np
import pandas as pd
import pytest

from neuroevo.ledger import ledger, ledger_block, month_periods, total_range, week_periods


def make_trades(*rows: tuple[str, str, float]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["entry_time", "exit_time", "pips"])
    for name in ("entry_time", "exit_time"):
        table[name] = pd.to_datetime(table[name], utc=True)
    return table.assign(**{"return": table["pips"] * 0.01 / 150})


def test_trades_belong_to_the_period_where_they_close() -> None:
    trades = make_trades(
        ("2026-01-31 12:00", "2026-02-02 12:00", 100.0),  # entró antes del grupo: no cuenta
        ("2026-02-03 12:00", "2026-02-04 12:00", 15.0),
        ("2026-02-27 12:00", "2026-03-01 04:00", -30.0),  # en Nueva York aún es febrero
        ("2026-02-27 12:00", "2026-03-01 05:00", 7.5),  # medianoche exacta: ya es marzo
        ("2026-03-30 12:00", "2026-04-02 12:00", 100.0))  # cierra después del último mes
    table = ledger(trades, month_periods("2026-02", "2026-03"), capital=1000)
    assert table["trades"].tolist() == [2, 1, 3]
    assert table["wins"].tolist() == [1, 1, 2]
    assert table["pips"].tolist() == pytest.approx([-15.0, 7.5, -7.5])
    assert table["usd"].tolist() == pytest.approx([-1.0, 0.5, -0.5])


def test_weeks_cover_the_forward_test_without_gaps() -> None:
    *weeks, total = week_periods("2026-12-27", 6)
    assert all(a.end == b.start for a, b in zip(weeks, weeks[1:]))
    friday = pd.Timestamp("2027-02-05 17:00", tz="America/New_York")
    assert weeks[-1].start < friday < weeks[-1].end == total.end
    # Una posición tomada antes de Navidad no entra en la semana 1.
    trades = make_trades(("2026-12-24 15:00", "2026-12-28 03:00", 50.0))
    assert ledger(trades, [*weeks, total], 1000)["trades"].sum() == 0


def test_forward_must_start_on_sunday() -> None:
    with pytest.raises(ValueError, match="domingo"):
        week_periods("2026-12-28", 6)


def test_pine_uses_the_same_periods() -> None:
    periods = month_periods("2026-02", "2026-11") + week_periods("2026-12-27", 6)
    script = ledger_block(periods)
    for name, field in (("rowStarts", "start"), ("rowEnds", "end"), ("rowGroups", "group")):
        found = [int(v) for v in re.findall(rf"array\.push\({name}, (\d+)\)", script)]
        assert pd.to_datetime(found, unit="ms", utc=True).tolist() == [
            getattr(p, field).tz_convert("UTC") for p in periods]
    assert re.findall(r'array\.push\(rowNames, "(.+?)"\)', script) == [p.label for p in periods]
    assert f"5, {len(periods) + 1}," in script


def test_total_range_grows_like_a_random_walk() -> None:
    values = np.random.default_rng(0).normal(0, 1, 4000)
    low, high = total_range(values, 9, 40_000, 0.90, np.random.default_rng(1))
    # La suma de 9 periodos tiene desviación 3; el 90 % central son ±1.645 desviaciones.
    assert low == pytest.approx(-1.645 * 3, abs=0.25) and high == pytest.approx(1.645 * 3, abs=0.25)


def test_moved_prices_keep_the_spread_and_the_order() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_ledger import move_prices
    rng = np.random.default_rng(0)
    close = 150 + rng.normal(0, 0.1, 5000).cumsum()
    middle = {"open": close, "high": close + 0.001, "low": close - 0.001, "close": close}
    candles = pd.DataFrame({f"{side}_{name}": values + half for side, half in
                            (("bid", -0.004), ("ask", 0.004)) for name, values in middle.items()})
    moved = move_prices(candles, 0.42, rng)
    for name in middle:
        assert (moved[f"ask_{name}"] - moved[f"bid_{name}"]).to_numpy() == pytest.approx(0.008)
    assert (moved["bid_high"] >= moved[["bid_open", "bid_close", "bid_low"]].max(axis=1)).all()
    assert (moved["bid_low"] <= moved[["bid_open", "bid_close"]].min(axis=1)).all()
    assert (moved["bid_close"] - candles["bid_close"]).std() == pytest.approx(0.0042, rel=0.05)
