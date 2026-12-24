"""Tests de las reglas de horario y spread R1–R3 (Fase 2.2)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import fixed_decisions, run_backtest
from neuroevo.rules import ExecutionMask, execution_mask, load_rules

CONFIG = Path(__file__).parents[1] / "configs" / "session_rules.yaml"
RULES = load_rules(CONFIG)
ALL_OFF = replace(RULES, r1_enabled=False, r2_enabled=False, r3_enabled=False)
ONLY_R1 = replace(ALL_OFF, r1_enabled=True)
ONLY_R2 = replace(ALL_OFF, r2_enabled=True, r2_k=3.0)
ONLY_R3 = replace(ALL_OFF, r3_enabled=True)

WINTER, SUMMER = "2015-01-07", "2015-07-08"  # miércoles


def make_candles(start: str, end: str, minutes: int, pips: float = 0.3) -> pd.DataFrame:
    """Velas con precio quieto; `start` y `end` en hora de Nueva York."""
    index = pd.date_range(start, end, freq=f"{minutes}min", tz="America/New_York")
    ask = 150.0 + pips * 0.01
    return pd.DataFrame(
        {"bid_open": 150.0, "ask_open": ask, "bid_close": 150.0, "ask_close": ask},
        index=index.tz_convert("UTC"))


def hours(candles: pd.DataFrame, marked: np.ndarray) -> list[str]:
    return list(candles.index[marked].tz_convert("America/New_York").strftime("%H:%M"))


# --- Archivo de configuración ---

def test_config_matches_the_plan() -> None:
    assert (RULES.r1_start, RULES.r1_end) == (16 * 60 + 45, 18 * 60 + 15)
    assert (RULES.r2_k, RULES.r2_weeks) == (4.0, 12)
    assert RULES.r3_time == 16 * 60 + 30
    assert RULES.r1_enabled and RULES.r2_enabled and RULES.r3_enabled


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"16:45"', "16:45"),  # sin comillas YAML lo lee como número
        ('"16:45"', '"25:00"'),
        ('"16:45"', '"19:00"'),  # empieza después de terminar
        ("k: 4.0", "kk: 4.0"),
        ("k: 4.0", "k: -1"),
        ("America/New_York", "UTC"),
        ("enabled: true", 'enabled: "no"'),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "rules.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rules(path)


# --- R1: ventana bloqueada ---

@pytest.mark.parametrize("day", [WINTER, SUMMER])
def test_r1_blocks_the_same_new_york_hours_all_year(day: str) -> None:
    m15 = make_candles(f"{day} 16:00", f"{day} 19:00", 15)
    blocked = ~execution_mask(m15, 15, ONLY_R1).can_enter
    assert hours(m15, blocked) == ["16:45", "17:00", "17:15", "17:30", "17:45", "18:00"]

    m30 = make_candles(f"{day} 16:00", f"{day} 19:00", 30)
    blocked = ~execution_mask(m30, 30, ONLY_R1).can_enter
    assert hours(m30, blocked) == ["17:00", "17:30", "18:00"]


# --- R2: filtro de spread ---

def spread_history(last_pips: float, days: int = 13) -> pd.DataFrame:
    """Miércoles a las 10:00 con spread de 0.3 pips, y el último con `last_pips`."""
    index = pd.date_range(f"{WINTER} 10:00", periods=days, freq="7D", tz="America/New_York")
    pips = np.array([0.3] * (days - 1) + [last_pips])
    return pd.DataFrame({"bid_open": 150.0, "ask_open": 150.0 + pips * 0.01},
                        index=index.tz_convert("UTC"))


@pytest.mark.parametrize(("pips", "allowed"), [(0.3, True), (0.9, True), (1.0, False)])
def test_r2_cancels_above_three_times_normal(pips: float, allowed: bool) -> None:
    candles = spread_history(pips)
    mask = execution_mask(candles, 15, ONLY_R2, history_m15=candles)
    assert mask.can_enter[-1] == allowed


def test_r2_does_not_act_without_history() -> None:
    candles = spread_history(50.0, days=6)  # solo 5 días anteriores
    assert execution_mask(candles, 15, ONLY_R2, history_m15=candles).can_enter.all()
    with pytest.raises(ValueError, match="history_m15"):
        execution_mask(candles, 15, ONLY_R2)


def test_r2_ignores_future_spreads() -> None:
    candles = spread_history(1.0, days=20)
    changed = candles.copy()
    changed.iloc[15:, 1] += 0.5
    before = execution_mask(candles, 15, ONLY_R2, history_m15=candles).can_enter
    after = execution_mask(changed, 15, ONLY_R2, history_m15=changed).can_enter
    assert (before[:15] == after[:15]).all()
    assert (before[15:] != after[15:]).any()


# --- R3: cierre antes del fin de semana ---

@pytest.mark.parametrize("friday", ["2015-01-09", "2015-07-10"])
@pytest.mark.parametrize(("minutes", "first"), [(15, "16:15"), (30, "16:00"), (60, "16:00")])
def test_r3_closes_before_the_weekend(friday: str, minutes: int, first: str) -> None:
    candles = make_candles(f"{friday} 12:00", f"{friday} 16:45", minutes)
    marked = hours(candles, execution_mask(candles, minutes, ONLY_R3).must_close)
    assert marked[0] == first
    assert marked == [h for h in hours(candles, np.ones(len(candles), bool)) if h >= first]


def test_r3_only_acts_on_fridays() -> None:
    candles = make_candles("2015-01-04 17:00", "2015-01-08 23:30", 30)  # domingo a jueves
    assert not execution_mask(candles, 30, ONLY_R3).must_close.any()


# --- Las reglas dentro del backtester ---

def run_with_mask(targets, blocked=(), closing=()):
    candles = make_candles(f"{WINTER} 10:00", f"{WINTER} 13:00", 30)[: len(targets)]
    can_enter, must_close = np.ones(len(targets), bool), np.zeros(len(targets), bool)
    can_enter[list(blocked)] = False
    must_close[list(closing)] = True
    return run_backtest(candles, fixed_decisions(targets),
                        mask=ExecutionMask(can_enter, must_close))


@pytest.mark.parametrize(
    ("targets", "expected", "cancelled"),
    [
        ([0, 1, 1, 1], [0, 0, 0, 1], 1),  # entrada cancelada; vuelve a decidir y entra
        ([0, 1, 0, 0], [0, 0, 0, 0], 1),  # cancelada y ya no quiere: no entra tarde
        ([1, 0, 0, 0], [0, 1, 0, 0], 0),  # la salida sí se ejecuta
        ([1, -1, 0, 0], [0, 1, 0, 0], 1),  # giro: sale, pero no abre el corto
        ([1, 1, 1, 0], [0, 1, 1, 1], 0),  # mantener no es entrar
    ],
)
def test_blocked_candle_stops_entries_but_not_exits(targets, expected, cancelled) -> None:
    result = run_with_mask(targets, blocked=[2])
    assert result.position[:, 0].tolist() == expected
    assert result.cancelled.tolist() == [cancelled]


@pytest.mark.parametrize("wanted", [1, 0, -1])
def test_must_close_wins_over_the_network(wanted: int) -> None:
    result = run_with_mask([1, wanted, wanted, 0, 0], closing=[2, 3])
    assert result.position[:, 0].tolist() == [0, 1, 0, 0, 0]
    assert result.trades["pips"].tolist() == pytest.approx([-0.7])


def test_position_is_flat_over_the_weekend() -> None:
    friday = make_candles("2015-01-09 12:00", "2015-01-09 16:30", 30)
    sunday = make_candles("2015-01-11 17:00", "2015-01-11 20:00", 30)
    sunday += 1.0  # salto de 100 pips que nadie debe ganar
    candles = pd.concat([friday, sunday])
    rules = replace(RULES, r2_enabled=False)
    result = run_backtest(candles, fixed_decisions(np.ones(len(candles))),
                          mask=execution_mask(candles, 30, rules))
    assert result.trades["pips"].tolist() == pytest.approx([-0.7, -0.7])
    exit_time, entry_time = result.trades["exit_time"][0], result.trades["entry_time"][1]
    assert exit_time.tz_convert("America/New_York").strftime("%a %H:%M") == "Fri 16:00"
    assert entry_time.tz_convert("America/New_York").strftime("%a %H:%M") == "Sun 18:30"


def test_rules_switched_off_change_nothing() -> None:
    candles = make_candles("2015-01-08 00:00", "2015-01-09 16:30", 30)
    targets = np.random.default_rng(0).integers(-1, 2, len(candles))
    mask = execution_mask(candles, 30, ALL_OFF)
    plain = run_backtest(candles, fixed_decisions(targets))
    masked = run_backtest(candles, fixed_decisions(targets), mask=mask)
    assert (plain.equity == masked.equity).all()
    assert masked.cancelled.tolist() == [0]


def test_mask_from_other_candles_is_rejected() -> None:
    candles = make_candles(f"{WINTER} 10:00", f"{WINTER} 13:00", 30)
    mask = execution_mask(candles, 30, ONLY_R1)
    with pytest.raises(ValueError, match="no corresponden"):
        run_backtest(candles[1:], fixed_decisions(np.zeros(len(candles))), mask=mask)
