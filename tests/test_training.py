"""Tests del entrenamiento y del walk-forward (Fase 5.1)."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import Costs
from neuroevo.features import PRICE_INPUTS, PriceFeatures
from neuroevo.fitness import FitnessConfig, Market, ParallelFitness, consecutive_windows
from neuroevo.ga import GAConfig
from neuroevo.rules import ExecutionMask
from neuroevo.training import split_years, train_seed

INDEX = pd.date_range("2015-01-01 22:00", "2022-12-30 21:30", freq="30min", tz="UTC")
WARMUP = 700


@pytest.mark.parametrize("year", [2019, 2020, 2021, 2022])
def test_exam_starts_after_the_training_data(year: int) -> None:
    train, exam = split_years(INDEX, year, 4, WARMUP)
    assert train.stop == exam.start  # seguidos y sin compartir ninguna vela
    assert INDEX[train.stop - 1] < pd.Timestamp(year, 1, 1, tz="UTC") <= INDEX[exam.start]
    assert set(INDEX[exam].year) == {year}
    assert set(INDEX[train].year) == set(range(year - 4, year))
    assert train.start >= WARMUP
    assert len(consecutive_windows(INDEX[exam], FitnessConfig())) == 4


@pytest.mark.parametrize("year", [2019, 2020, 2021, 2022])
def test_shorter_training_keeps_the_same_exam(year: int) -> None:
    long_train, long_exam = split_years(INDEX, year, 4, WARMUP)
    short_train, short_exam = split_years(INDEX, year, 2, WARMUP)
    assert short_exam == long_exam
    assert short_train.stop == long_train.stop == short_exam.start
    assert set(INDEX[short_train].year) == {year - 2, year - 1}


def test_exam_without_enough_data_is_rejected() -> None:
    for year in (2018, 2023):
        with pytest.raises(ValueError, match="suficientes"):
            split_years(INDEX, year, 4, WARMUP)


def test_same_seed_gives_the_same_training() -> None:
    count = 48 * 60
    rng = np.random.default_rng(0)
    mid = 150 + np.cumsum(rng.normal(0, 0.05, count))
    candles = pd.DataFrame(
        {"bid_open": mid, "ask_open": mid + 0.003, "bid_close": mid, "ask_close": mid + 0.003},
        index=INDEX[:count])
    values = rng.normal(0, 1, (count, len(PRICE_INPUTS)))
    market = Market(candles, PriceFeatures(values, np.full(count, 11.0)),
                    ExecutionMask(np.ones(count, bool), np.zeros(count, bool)))
    config = FitnessConfig(n_windows=1, window_months=1)
    ga = GAConfig(population=8, generations=3, elites=2)
    with ParallelFitness(market, config, Costs(), workers=1) as score:
        first, history, photos = train_seed(5, market, score, ga, 0.3, snapshot_every=2)
        again, _, _ = train_seed(5, market, score, ga, 0.3)
        other, _, _ = train_seed(6, market, score, ga, 0.3)
        small, _, _ = train_seed(5, market, score, ga, 0.3, n_hidden=4)
    assert (first == again).all()  # guardar fotos tampoco cambia el resultado
    assert (first != other).any()
    assert first.shape == (8, 243) and small.shape == (8, 83)
    assert [row["generation"] for row in history] == [0, 1, 2]
    assert list(photos) == [0, 2]
