"""Entrenamiento de una semilla y elección de su campeona (Fases 4.3 y 5.1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from neuroevo.data import AGGREGATED_MINUTES, load_candles
from neuroevo.features import price_features
from neuroevo.fitness import Market, ParallelFitness, sample_windows
from neuroevo.ga import GAConfig, elite_indices, evolve
from neuroevo.network import N_HIDDEN, random_population
from neuroevo.rules import SessionRules, execution_mask
from neuroevo.swap import load_rate_gap, swap_per_candle

# Particiones anteriores a cada una: dan la historia para que los indicadores
# lleguen ya formados a la primera vela.
EARLIER = {"dev": [], "val": ["dev"], "test": ["dev", "val"]}


def load_history(
    processed: Path, pair: str, timeframe: str, partition: str
) -> pd.DataFrame | None:
    """Todas las velas anteriores a la partición, o None si no hay."""
    parts = [load_candles(processed, pair, timeframe, name) for name in EARLIER[partition]]
    return pd.concat(parts) if parts else None


def load_market(
    processed: Path,
    pair: str,
    timeframe: str,
    partition: str,
    rules: SessionRules,
    rates: Path | None = None,
    broker_fee: float = 0.0,
    unlock_sealed: bool = False,
) -> Market:
    """Velas, entradas y reglas de una partición, con las particiones anteriores como historia.

    Con `rates`, la carpeta de las tasas de interés, también incluye el swap.
    `unlock_sealed` abre el test: solo lo usan `final_test.py` y la prueba de paridad.
    """
    minutes = AGGREGATED_MINUTES[timeframe]
    candles = load_candles(processed, pair, timeframe, partition, unlock_sealed)
    history = load_history(processed, pair, timeframe, partition)
    m15 = pd.concat([load_history(processed, pair, "M15", partition),
                     load_candles(processed, pair, "M15", partition, unlock_sealed)])
    swap = None
    if rates is not None:
        swap = swap_per_candle(candles.index, load_rate_gap(rates), broker_fee)
    return Market(candles, price_features(candles, minutes, history),
                  execution_mask(candles, minutes, rules, m15), swap)


def train_seed(
    seed: int,
    market: Market,
    score_market: ParallelFitness,
    ga: GAConfig,
    sigma: float,
    first: int = 0,
    snapshot_every: int | None = None,
    n_hidden: int = N_HIDDEN,
) -> tuple[np.ndarray, list[dict], dict[int, np.ndarray]]:
    """Un entrenamiento: población final, historial y fotos de la élite.

    `score_market` debe calificar sobre `market`. Las ventanas empiezan desde la
    vela `first`, para saltar el calentamiento.
    """
    # Tres fuentes de azar separadas: cambiar un operador no cambia las ventanas.
    start_rng, window_rng, ga_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    history: list[dict] = []
    snapshots: dict[int, np.ndarray] = {}
    trades_per_network = np.empty(0)

    def evaluate(genomes: np.ndarray, generation: int) -> np.ndarray:
        nonlocal trades_per_network
        windows = sample_windows(market.candles.index, score_market.config, window_rng, first)
        result = score_market(genomes, windows)
        trades_per_network = result.trades.mean(axis=0)
        return result.score

    def observe(generation: int, genomes: np.ndarray, score: np.ndarray) -> None:
        elite = elite_indices(score, ga.elites)
        history.append({
            "seed": seed, "generation": generation,
            "median_score": np.median(score), "elite_score": score[elite].mean(),
            "median_trades": np.median(trades_per_network),
            "elite_trades": trades_per_network[elite].mean(),
        })
        is_last = generation == ga.generations - 1
        if snapshot_every and (generation % snapshot_every == 0 or is_last):
            snapshots[generation] = genomes[elite]

    genomes = random_population(ga.population, start_rng, sigma, n_hidden)
    return evolve(genomes, evaluate, ga, ga_rng, observe), history, snapshots


def split_years(
    index: pd.DatetimeIndex, exam_year: int, train_years: int, warmup: int
) -> tuple[slice, slice]:
    """Velas de entrenamiento (los `train_years` años previos) y del examen (ese año)."""
    def january(year: int) -> int:
        return int(index.searchsorted(pd.Timestamp(year, 1, 1, tz="UTC")))

    if index[0].year > exam_year - train_years or index[-1].year < exam_year:
        raise ValueError(f"No hay datos suficientes para el examen de {exam_year}")
    start = max(january(exam_year - train_years), warmup)
    return slice(start, january(exam_year)), slice(january(exam_year), january(exam_year + 1))
