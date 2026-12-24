"""Tests del entrenamiento, el walk-forward y la carga de particiones (Fase 5)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import Costs
from neuroevo.data import processed_path
from neuroevo.features import PRICE_INPUTS, PriceFeatures, price_features
from neuroevo.fitness import FitnessConfig, Market, ParallelFitness, consecutive_windows
from neuroevo.ga import GAConfig
from neuroevo.rules import ExecutionMask, load_rules
from neuroevo.training import load_market, split_years, train_seed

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


def test_sealed_market_uses_all_earlier_candles_as_history(tmp_path: Path) -> None:
    starts = {"dev": "2022-11-07", "val": "2024-11-04", "test": "2025-01-06"}  # lunes
    rng, parts = np.random.default_rng(0), {}
    for name, start in starts.items():
        for timeframe, minutes in (("H1", 60), ("M15", 15)):
            index = pd.date_range(start, periods=20 * 24 * 60 // minutes, freq=f"{minutes}min",
                                  tz="UTC", name="timestamp")
            close = 150 + np.cumsum(rng.normal(0, 0.05, len(index)))
            prices = {"open": close, "high": close + 0.02, "low": close - 0.02, "close": close}
            table = pd.DataFrame({f"{side}_{column}": values + shift
                                  for side, shift in (("bid", 0.0), ("ask", 0.003))
                                  for column, values in prices.items()}, index=index)
            path = processed_path(tmp_path, "USDJPY", timeframe, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path)
            parts[name, timeframe] = table

    rules = load_rules(Path(__file__).resolve().parents[1] / "configs" / "session_rules.yaml")
    with pytest.raises(PermissionError, match="sellado"):
        load_market(tmp_path, "USDJPY", "H1", "test", rules)
    market = load_market(tmp_path, "USDJPY", "H1", "test", rules, unlock_sealed=True)
    test = parts["test", "H1"]
    assert (market.candles.index == test.index).all()
    history = pd.concat([parts["dev", "H1"], parts["val", "H1"]])
    assert (market.features.values == price_features(test, 60, history).values).all()
    assert np.isfinite(market.features.values).all()  # 960 velas previas: ya hay calentamiento
