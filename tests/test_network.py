"""Tests de la red (Fase 3.2)."""

import math

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import run_backtest
from neuroevo.features import WARMUP, price_features
from neuroevo.network import (
    N_PARAMS, choose_position, forward, network_policy, random_population, split_genomes,
)


def population(size: int, seed: int = 0) -> np.ndarray:
    return random_population(size, np.random.default_rng(seed))


def make_candles(count: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 150 + np.cumsum(rng.normal(0, 0.05, count))
    open_ = np.concatenate([[150.0], close[:-1]])
    prices = {"open": open_, "high": np.maximum(open_, close) + 0.02,
              "low": np.minimum(open_, close) - 0.02, "close": close}
    index = pd.date_range("2015-01-05", periods=count, freq="30min", tz="UTC")
    return pd.DataFrame({f"{side}_{name}": values + shift
                         for side, shift in (("bid", 0.0), ("ask", 0.003))
                         for name, values in prices.items()}, index=index)


def simulate(genomes: np.ndarray, candles: pd.DataFrame):
    """Usa las primeras velas como calentamiento y simula el resto."""
    history, window = candles[:WARMUP], candles[WARMUP:]
    features = price_features(window, 30, history)
    return run_backtest(window, network_policy(genomes, features), len(genomes))


def plain_forward(genome: list[float], inputs: list[float]) -> list[float]:
    """El mismo cálculo con bucles simples, leyendo el genoma en orden, como en Pine."""
    hidden = []
    for h in range(12):
        total = genome[192 + h]
        for i in range(16):
            total += genome[h * 16 + i] * inputs[i]
        hidden.append(math.tanh(total))
    scores = []
    for o in range(3):
        total = genome[240 + o]
        for h in range(12):
            total += genome[204 + o * 12 + h] * hidden[h]
        scores.append(total)
    return scores


def test_genome_has_243_numbers() -> None:
    assert N_PARAMS == 16 * 12 + 12 + 12 * 3 + 3 == 243


def test_forward_by_hand() -> None:
    # Una sola neurona conectada: 0.8·1.0 − 0.5·0.6 + 0.1 = 0.6, y tanh(0.6) = 0.537.
    genome, inputs = np.zeros((1, 243)), np.zeros((1, 16))
    genome[0, [0, 8, 192]] = [1.0, 0.6, 0.1]
    genome[0, [204, 216, 228]] = [1.2, 0.1, -1.0]
    inputs[0, [0, 8]] = [0.8, -0.5]
    scores = forward(split_genomes(genome), inputs)
    assert scores[0] == pytest.approx([0.6445, 0.0537, -0.5370], abs=1e-4)
    assert choose_position(scores).tolist() == [1]


def test_highest_score_wins() -> None:
    scores = np.array([[3.0, 1.0, 2.0], [0.0, 0.5, 0.1], [-3.0, -2.0, -1.0]])
    assert choose_position(scores).tolist() == [1, 0, -1]


def test_matches_plain_loops() -> None:
    genomes = population(20)
    inputs = np.random.default_rng(1).normal(0, 1, (20, 16))
    expected = [plain_forward(g, x) for g, x in zip(genomes.tolist(), inputs.tolist())]
    assert forward(split_genomes(genomes), inputs) == pytest.approx(np.array(expected))


def test_batch_matches_each_network_alone() -> None:
    genomes, candles = population(12), make_candles(WARMUP + 400)
    together = simulate(genomes, candles)
    assert len(np.unique(together.equity[-1])) == 12  # de verdad son redes distintas
    for n in range(12):
        alone = simulate(genomes[n:n + 1], candles)
        assert (together.position[:, n] == alone.position[:, 0]).all()
        assert (together.equity[:, n] == alone.equity[:, 0]).all()


def test_future_prices_do_not_change_past_decisions() -> None:
    candles, cut = make_candles(WARMUP + 400), WARMUP + 250
    changed = candles.copy()
    changed.iloc[cut:] = make_candles(len(candles), seed=5).iloc[cut:].to_numpy() + 4.0
    before, after = simulate(population(8), candles), simulate(population(8), changed)
    kept = cut - WARMUP
    # La posición de la vela `cut` ya estaba decidida al cierre de la anterior.
    assert (before.position[:kept + 1] == after.position[:kept + 1]).all()
    assert (before.equity[:kept] == after.equity[:kept]).all()
    assert (before.position[kept + 1:] != after.position[kept + 1:]).any()


def test_network_feels_its_own_position() -> None:
    # Solo mira la posición: si está fuera compra y si está largo sale.
    genome = np.zeros((1, 243))
    genome[0, 14] = 1.0  # entrada 15 → primera neurona
    genome[0, 204] = -1.0  # la neurona resta puntaje a largo
    genome[0, [240, 241, 242]] = [0.5, 0.0, -1.0]
    result = simulate(genome, make_candles(WARMUP + 7))
    assert result.position[:, 0].tolist() == [0, 1, 0, 1, 0, 1, 0]


def test_population_is_reproducible() -> None:
    assert (population(5, seed=7) == population(5, seed=7)).all()
    assert (population(5, seed=7) != population(5, seed=8)).any()
    assert population(2000).std() == pytest.approx(0.3, abs=0.005)


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="243"):
        split_genomes(np.zeros((2, 242)))
    with pytest.raises(ValueError, match="pesos"):
        split_genomes(np.full((2, 243), np.nan))
    candles = make_candles(WARMUP + 10)
    with pytest.raises(ValueError, match="calentamiento"):
        network_policy(population(2), price_features(candles, 30))
