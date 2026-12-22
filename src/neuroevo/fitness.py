"""Nota de cada red: lo único que ve la evolución (PLAN.md §6.4).

F = media(R) − κ · desviación(R) − λ · media(caída máxima) − penalización

R es el retorno neto en cada ventana. κ y λ son el precio del riesgo: con los
valores por defecto, F es positiva a partir de un Sharpe cercano a 0.5.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.backtest import Costs, run_backtest
from neuroevo.evaluate import summarize
from neuroevo.features import PriceFeatures
from neuroevo.network import network_policy
from neuroevo.rules import ExecutionMask

MAX_ATTEMPTS = 1000


@dataclass(frozen=True)
class FitnessConfig:
    """Parámetros de la nota y de las ventanas donde se mide."""

    kappa: float = 0.2  # castigo a la dispersión entre ventanas
    lambda_: float = 0.1  # castigo a la caída máxima
    min_trades: int = 20  # por ventana
    inactivity_penalty: float = 0.10  # lo que resta no operar nada
    n_windows: int = 4
    window_months: int = 3


@dataclass(frozen=True)
class Market:
    """Todo lo que se calcula una sola vez por serie, vela por vela."""

    candles: pd.DataFrame
    features: PriceFeatures
    mask: ExecutionMask

    def __post_init__(self) -> None:
        sizes = {len(self.candles), len(self.features.values), len(self.features.atr_pips),
                 len(self.mask.can_enter), len(self.mask.must_close)}
        if len(sizes) != 1:
            raise ValueError("Velas, entradas y reglas deben tener el mismo largo")

    def window(self, rows: slice) -> "Market":
        """El mismo mercado, solo en esas velas."""
        return Market(
            self.candles.iloc[rows],
            PriceFeatures(self.features.values[rows], self.features.atr_pips[rows]),
            ExecutionMask(self.mask.can_enter[rows], self.mask.must_close[rows]),
        )


@dataclass(frozen=True)
class PopulationFitness:
    """Nota de cada red y sus componentes por ventana, (ventanas, redes)."""

    score: np.ndarray  # (redes,)
    returns: np.ndarray
    drawdowns: np.ndarray
    trades: np.ndarray


def sample_windows(
    index: pd.DatetimeIndex, config: FitnessConfig, rng: np.random.Generator, first: int = 0
) -> list[slice]:
    """Ventanas al azar, sin solaparse, entre la vela `first` y el final de `index`."""
    length = pd.DateOffset(months=config.window_months)
    end_of_data = index[-1]
    last = index.searchsorted(end_of_data - length, side="right")  # último inicio posible
    if first >= last:
        raise ValueError("El periodo es más corto que una ventana")
    for _ in range(MAX_ATTEMPTS):
        starts = np.sort(rng.integers(first, last, config.n_windows))
        stops = [index.searchsorted(index[start] + length) for start in starts]
        if all(stop <= start for stop, start in zip(stops, starts[1:])):
            return [slice(int(start), int(stop)) for start, stop in zip(starts, stops)]
    raise ValueError("No caben tantas ventanas sin solaparse en el periodo")


def fitness_score(
    returns: np.ndarray, drawdowns: np.ndarray, trades: np.ndarray, config: FitnessConfig
) -> np.ndarray:
    """Combina los resultados por ventana, (ventanas, redes), en una nota por red."""
    missing = np.maximum(0.0, 1 - trades / config.min_trades)  # fracción que faltó operar
    return (
        returns.mean(axis=0)
        - config.kappa * returns.std(axis=0)
        - config.lambda_ * drawdowns.mean(axis=0)
        - config.inactivity_penalty * missing.mean(axis=0)
    )


def population_fitness(
    genomes: np.ndarray,
    market: Market,
    windows: list[slice],
    config: FitnessConfig = FitnessConfig(),
    costs: Costs = Costs(),
) -> PopulationFitness:
    """Simula toda la población en cada ventana y la califica."""
    tables = []
    for rows in windows:
        part = market.window(rows)
        policy = network_policy(genomes, part.features)
        result = run_backtest(part.candles, policy, len(genomes), costs, part.mask)
        tables.append(summarize(result, part.candles.index))
    returns, drawdowns, trades = (
        np.array([table[name].to_numpy() for table in tables])
        for name in ("net_return", "max_drawdown", "trades")
    )
    score = fitness_score(returns, drawdowns, trades, config)
    return PopulationFitness(score, returns, drawdowns, trades)
