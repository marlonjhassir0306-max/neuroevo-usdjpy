"""Tests del swap nocturno (Fase 5.3)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import Costs, fixed_decisions, run_backtest
from neuroevo.evaluate import tide_and_skill
from neuroevo.features import PRICE_INPUTS, PriceFeatures
from neuroevo.fitness import Market, population_fitness
from neuroevo.network import network_policy, random_population
from neuroevo.rules import ExecutionMask
from neuroevo.swap import RATE_FILES, add_swap, load_rate_gap, swap_per_candle

# 5 % de diferencia y 1 % de comisión: el largo cobra 4 % y el corto paga 6 %.
GAP = pd.Series(0.05, index=pd.date_range("2015-01-01", "2015-12-31"))
FEE = 0.01


def make_candles(start: str, end: str, minutes: int = 60) -> pd.DataFrame:
    """Velas con precio quieto, solo con el mercado abierto; horas de Nueva York."""
    index = pd.date_range(start, end, freq=f"{minutes}min", tz="America/New_York")
    day, hour = index.day_of_week, index.hour
    closed = (day == 5) | ((day == 4) & (hour >= 17)) | ((day == 6) & (hour < 17))
    index = index[~closed].tz_convert("UTC")
    return pd.DataFrame({"bid_open": 100.0, "ask_open": 100.0, "bid_close": 100.0,
                         "ask_close": 100.0}, index=index)


def swap_of(candles: pd.DataFrame, targets) -> np.ndarray:
    """Swap total de cada agente."""
    targets = np.asarray(targets)
    result = run_backtest(candles, fixed_decisions(targets), targets.shape[1])
    return (add_swap(result, swap_per_candle(candles.index, GAP, FEE)).equity - result.equity)[-1]


def always(candles: pd.DataFrame) -> np.ndarray:
    """Un agente siempre largo, uno siempre corto y uno fuera."""
    return np.tile([1, -1, 0], (len(candles), 1))


@pytest.mark.parametrize("day", ["2015-01-05", "2015-07-06"])  # lunes, invierno y verano
def test_one_night_by_hand(day: str) -> None:
    candles = make_candles(f"{day} 10:00", f"{day} 20:00")
    assert swap_of(candles, always(candles)) == pytest.approx([0.04 / 365, -0.06 / 365, 0.0])


def test_wednesday_counts_three_nights() -> None:
    candles = make_candles("2015-01-07 10:00", "2015-01-07 20:00")
    assert swap_of(candles, always(candles))[0] == pytest.approx(3 * 0.04 / 365)


def test_a_whole_week_has_seven_nights() -> None:
    candles = make_candles("2015-01-05 10:00", "2015-01-12 10:00")
    assert swap_of(candles, always(candles))[:2] == pytest.approx(
        [7 * 0.04 / 365, -7 * 0.06 / 365])


def test_holiday_without_candles_still_counts() -> None:
    candles = make_candles("2015-01-05 10:00", "2015-01-08 10:00")
    local = candles.index.tz_convert("America/New_York")
    holiday = (local >= "2015-01-06 12:00") & (local < "2015-01-07 18:00")
    assert swap_of(candles[~holiday], always(candles[~holiday])) == pytest.approx(
        swap_of(candles, always(candles)))  # lunes 1, martes 1 y miércoles 3


def test_only_positions_held_at_five_pay() -> None:
    # Velas de 14:00 a 19:00. La orden decidida en una vela se ejecuta en la siguiente.
    candles = make_candles("2015-01-05 14:00", "2015-01-05 19:00")
    closes_at_16 = [1, 0, 0, 0, 0, 0]  # dentro de 15:00 a 16:00
    closes_at_17 = [1, 1, 0, 0, 0, 0]  # sale justo a las 17:00: ya cruzó
    enters_at_17 = [0, 0, 1, 1, 1, 1]  # entra a las 17:00: no cruzó
    swaps = swap_of(candles, np.column_stack([closes_at_16, closes_at_17, enters_at_17]))
    assert swaps == pytest.approx([0.0, 0.04 / 365, 0.0])


def test_payment_arrives_with_the_five_pm_candle() -> None:
    candles = make_candles("2015-07-06 10:00", "2015-07-06 20:00", minutes=30)
    swap = swap_per_candle(candles.index, GAP, FEE)
    paid = candles.index[swap.long != 0].tz_convert("America/New_York")
    assert paid.strftime("%H:%M").tolist() == ["17:00"]


def test_missing_rate_is_rejected() -> None:
    candles = make_candles("2015-01-05 10:00", "2015-01-08 10:00")
    with pytest.raises(ValueError, match="2015-01-07"):
        swap_per_candle(candles.index, GAP[:"2015-01-06"], FEE)


def test_rate_gap_uses_the_month_average_for_japan(tmp_path: Path) -> None:
    (tmp_path / RATE_FILES["us"]).write_text(
        "observation_date,DFF\n2023-01-31,4.33\n2023-02-01,4.33\n2023-02-02,4.58\n")
    (tmp_path / RATE_FILES["japan"]).write_text(
        "observation_date,X\n2023-01-01,-0.02\n2023-02-01,0.08\n")
    assert load_rate_gap(tmp_path).tolist() == pytest.approx([0.0435, 0.0425, 0.0450])


# --- El swap dentro de la nota ---

def make_market(candles: pd.DataFrame, with_swap: bool) -> Market:
    count = len(candles)
    values = np.random.default_rng(0).normal(0, 1, (count, len(PRICE_INPUTS)))
    return Market(candles, PriceFeatures(values, np.full(count, 11.0)),
                  ExecutionMask(np.ones(count, bool), np.zeros(count, bool)),
                  swap_per_candle(candles.index, GAP, FEE) if with_swap else None)


def test_fitness_includes_the_swap_of_each_window() -> None:
    candles = make_candles("2015-01-05 10:00", "2015-03-05 10:00")
    genomes = random_population(6, np.random.default_rng(1))
    plain, full = make_market(candles, False), make_market(candles, True)
    windows = [slice(0, 400), slice(500, 900)]
    without, with_swap = (population_fitness(genomes, m, windows) for m in (plain, full))
    assert (without.trades == with_swap.trades).all()  # las decisiones no cambian
    for k, rows in enumerate(windows):
        # Lo mismo que simular sin swap y sumarlo aparte, como en EXP-008.
        part = plain.window(rows)
        result = part.run(network_policy(genomes, part.features), len(genomes), Costs())
        apart = add_swap(result, swap_per_candle(part.candles.index, GAP, FEE))
        assert with_swap.returns[k] == pytest.approx(apart.equity[-1] - 1, abs=1e-12)
        assert (with_swap.returns[k] != without.returns[k]).any()


def test_always_long_has_no_skill_even_with_interest() -> None:
    # Precio quieto: todo lo que gana es interés, y eso es marea, no habilidad.
    candles = make_candles("2015-01-05 10:00", "2015-06-05 10:00")
    market = make_market(candles, True)
    result = market.run(fixed_decisions(np.ones(len(candles))), 1, Costs(slippage_pips=0))
    tide, skill = tide_and_skill(result, candles, market.swap.carry())
    nights = (market.swap.long[1:] != 0).sum()
    assert tide[0] == pytest.approx(151 * 0.05 / 365, rel=0.02)  # 151 noches al 5 %
    assert skill[0] == pytest.approx(-151 * 0.01 / 365, rel=0.02)  # la comisión
    assert nights == 109 and tide[0] + skill[0] == pytest.approx(result.equity[-1, 0] - 1)
