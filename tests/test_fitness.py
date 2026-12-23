"""Tests del fitness (Fase 4.1)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import Costs
from neuroevo.features import N_INPUTS, PRICE_INPUTS, PriceFeatures
from neuroevo.fitness import (
    FitnessConfig, Market, ParallelFitness, consecutive_windows, fitness_score,
    population_fitness, sample_windows,
)
from neuroevo.network import N_PARAMS, random_population
from neuroevo.rules import ExecutionMask

CONFIG = FitnessConfig()


def score(returns, drawdowns=(0, 0, 0, 0), trades=(20, 20, 20, 20)) -> float:
    """Nota de una sola red a partir de sus 4 ventanas."""
    columns = [np.array(values, dtype=float)[:, None] for values in (returns, drawdowns, trades)]
    return float(fitness_score(*columns, CONFIG)[0])


# --- La nota ---

def test_score_by_hand() -> None:
    # Media 2 %, desviación 1.414 %, caída media 3 % y una ventana con la mitad
    # de las operaciones: 0.02 − 0.2·0.01414 − 0.1·0.03 − 0.10·0.5/4.
    value = score([0.04, 0.00, 0.02, 0.02], [0.02, 0.04, 0.03, 0.03], [30, 30, 10, 30])
    assert value == pytest.approx(0.02 - 0.0028284 - 0.003 - 0.0125, abs=1e-7)


def test_inactivity_penalty() -> None:
    flat = [0.0] * 4
    assert score(flat, trades=[0] * 4) == pytest.approx(-0.10)
    assert score(flat, trades=[10] * 4) == pytest.approx(-0.05)
    assert score(flat, trades=[20] * 4) == 0.0
    assert score(flat, trades=[500] * 4) == 0.0


def test_regular_network_beats_a_lucky_one() -> None:
    assert score([0.02] * 4) > score([0.14, -0.02, -0.02, -0.02])


def test_each_network_is_scored_separately() -> None:
    returns = np.array([[0.01, -0.02]] * 4)
    zeros, enough = np.zeros((4, 2)), np.full((4, 2), 20)
    assert fitness_score(returns, zeros, enough, CONFIG) == pytest.approx([0.01, -0.02])


def test_positive_score_needs_a_sharpe_of_about_half() -> None:
    # Estrategias simuladas de 63 días por ventana, con Sharpe verdadero conocido.
    noise = np.random.default_rng(0).normal(0, 0.006, (63, 4, 5000))

    def expected(sharpe: float) -> float:
        equity = np.cumsum(noise + 0.006 * sharpe / np.sqrt(252), axis=0)
        peak = np.maximum(np.maximum.accumulate(equity, axis=0), 0)
        drawdowns = (peak - equity).max(axis=0)
        return fitness_score(equity[-1], drawdowns, np.full((4, 5000), 50), CONFIG).mean()

    assert expected(0.25) < 0 < expected(0.8)


# --- Las ventanas ---

INDEX = pd.date_range("2015-01-01", "2022-12-31", freq="30min", tz="UTC")


@pytest.mark.parametrize("seed", range(20))
def test_windows_do_not_overlap_and_stay_inside(seed: int) -> None:
    windows = sample_windows(INDEX, CONFIG, np.random.default_rng(seed), first=700)
    assert len(windows) == 4
    assert windows[0].start >= 700 and windows[-1].stop <= len(INDEX)
    for left, right in zip(windows, windows[1:]):
        assert left.stop <= right.start
    for rows in windows:
        start = INDEX[rows.start]
        assert INDEX[rows.stop - 1] < start + pd.DateOffset(months=3) <= INDEX[rows.stop]


def test_windows_are_reproducible_and_change() -> None:
    first, again, other = (
        sample_windows(INDEX, CONFIG, np.random.default_rng(seed)) for seed in (1, 1, 2))
    assert first == again != other


def test_windows_reach_the_whole_period() -> None:
    rng = np.random.default_rng(0)
    years = {INDEX[rows.start].year for _ in range(100)
             for rows in sample_windows(INDEX, CONFIG, rng)}
    assert years == set(range(2015, 2023))


def test_period_too_short_is_rejected() -> None:
    with pytest.raises(ValueError, match="corto"):
        sample_windows(INDEX[:3000], CONFIG, np.random.default_rng(0))
    with pytest.raises(ValueError, match="solaparse"):
        sample_windows(INDEX[: 48 * 200], CONFIG, np.random.default_rng(0))


# --- La población completa ---

def make_market(count: int = 48 * 40) -> Market:
    rng = np.random.default_rng(0)
    mid = 150 + np.cumsum(rng.normal(0, 0.05, count))
    index = pd.date_range("2015-01-05", periods=count, freq="30min", tz="UTC")
    candles = pd.DataFrame({"bid_open": mid, "ask_open": mid + 0.003,
                            "bid_close": mid, "ask_close": mid + 0.003}, index=index)
    features = PriceFeatures(rng.normal(0, 1, (count, len(PRICE_INPUTS))), np.full(count, 11.0))
    return Market(candles, features, ExecutionMask(np.ones(count, bool), np.zeros(count, bool)))


def always(output: int) -> np.ndarray:
    """Red que siempre elige la misma salida: 0 = largo, 1 = fuera, 2 = corto."""
    genome = np.zeros(N_PARAMS)
    genome[240 + output] = 1.0
    return genome


def test_network_that_never_trades_gets_the_full_penalty() -> None:
    windows = [slice(0, 500), slice(500, 1000)]
    result = population_fitness(np.array([always(1)]), make_market(), windows)
    assert result.trades.tolist() == [[0], [0]]
    assert result.score.tolist() == pytest.approx([-0.10])


def test_windows_are_independent_backtests() -> None:
    market, windows = make_market(), [slice(0, 500), slice(900, 1400)]
    result = population_fitness(np.array([always(0), always(2)]), market, windows)
    for k, rows in enumerate(windows):
        # Compra en la segunda vela de la ventana y vende en la última.
        entry = market.candles["ask_open"].iloc[rows.start + 1] + 0.002
        exit_ = market.candles["bid_close"].iloc[rows.stop - 1] - 0.002
        assert result.returns[k, 0] == pytest.approx(exit_ / entry - 1)
        assert result.trades[k].tolist() == [1, 1]


def test_score_does_not_depend_on_the_rest_of_the_population() -> None:
    genomes = random_population(6, np.random.default_rng(0))
    market, windows = make_market(), [slice(0, 400), slice(600, 1000)]
    together = population_fitness(genomes, market, windows)
    alone = population_fitness(genomes[4:5], market, windows)
    assert together.score[4] == alone.score[0]


def test_misaligned_market_is_rejected() -> None:
    market = make_market()
    with pytest.raises(ValueError, match="mismo largo"):
        replace(market, candles=market.candles[1:])
    assert market.features.values.shape[1] == N_INPUTS - 2


# --- Ventanas seguidas y evaluación en paralelo ---

def test_consecutive_windows_cover_the_period() -> None:
    windows = consecutive_windows(INDEX, CONFIG)
    assert len(windows) == 8 * 4  # 8 años; la última termina un día antes y cuenta
    assert windows[0].start == 0
    assert all(a.stop == b.start for a, b in zip(windows, windows[1:]))
    assert INDEX[windows[5].start] == pd.Timestamp("2016-04-01", tz="UTC")
    # Con un mes menos, la última ventana queda corta y se omite.
    assert len(consecutive_windows(INDEX[: -48 * 30], CONFIG)) == 31


def test_parallel_gives_exactly_the_same() -> None:
    genomes = random_population(8, np.random.default_rng(0))
    market, windows = make_market(), [slice(0, 400), slice(600, 1000), slice(1100, 1500)]
    serial = population_fitness(genomes, market, windows)
    with ParallelFitness(market, CONFIG, Costs(), workers=2) as score:
        parallel = score(genomes, windows)
    assert (serial.score == parallel.score).all()
    assert (serial.returns == parallel.returns).all()
    assert (serial.trades == parallel.trades).all()
