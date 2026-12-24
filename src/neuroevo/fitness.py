"""Nota de cada red: lo único que ve la evolución (PLAN.md §6.4).

F = media(R) − κ · desviación(R) − λ · media(caída máxima) − penalización

R es el retorno neto en cada ventana. κ y λ son el precio del riesgo: con los
valores por defecto, F es positiva a partir de un Sharpe cercano a 0.5.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.backtest import BacktestResult, Costs, Decide, run_backtest
from neuroevo.evaluate import summarize
from neuroevo.features import PriceFeatures
from neuroevo.network import network_policy
from neuroevo.rules import ExecutionMask
from neuroevo.swap import SwapAmounts, add_swap

MAX_ATTEMPTS = 1000
EDGE = pd.Timedelta(days=5)  # lo que puede faltarle a la última ventana (festivos)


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
    swap: SwapAmounts | None = None  # sin swap, los intereses no se cuentan

    def __post_init__(self) -> None:
        sizes = {len(self.candles), len(self.features.values), len(self.features.atr_pips),
                 len(self.mask.can_enter), len(self.mask.must_close)}
        if self.swap is not None:
            sizes |= {len(self.swap.long), len(self.swap.short)}
        if len(sizes) != 1:
            raise ValueError("Velas, entradas y reglas deben tener el mismo largo")

    def window(self, rows: slice) -> "Market":
        """El mismo mercado, solo en esas velas."""
        return Market(
            self.candles.iloc[rows],
            PriceFeatures(self.features.values[rows], self.features.atr_pips[rows]),
            ExecutionMask(self.mask.can_enter[rows], self.mask.must_close[rows]),
            None if self.swap is None else SwapAmounts(
                self.swap.long[rows], self.swap.short[rows]),
        )

    def run(self, decide: Decide, n_agents: int, costs: Costs) -> BacktestResult:
        """Simula con las reglas y, si está incluido, el swap."""
        result = run_backtest(self.candles, decide, n_agents, costs, self.mask)
        return result if self.swap is None else add_swap(result, self.swap)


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


def consecutive_windows(
    index: pd.DatetimeIndex, config: FitnessConfig, first: int = 0
) -> list[slice]:
    """Ventanas seguidas que cubren todo el periodo. Si la última queda corta, se omite."""
    windows, start, number = [], first, 0
    while True:
        number += 1
        end = index[first] + pd.DateOffset(months=config.window_months * number)
        if start >= len(index) or end > index[-1] + EDGE:
            return windows
        stop = int(index.searchsorted(end))
        windows.append(slice(int(start), stop))
        start = stop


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


def _simulate_window(
    genomes: np.ndarray, market: Market, rows: slice, costs: Costs
) -> np.ndarray:
    """Retorno, caída máxima y operaciones de cada red en una ventana, (3, redes)."""
    part = market.window(rows)
    result = part.run(network_policy(genomes, part.features), len(genomes), costs)
    table = summarize(result, part.candles.index)
    return table[["net_return", "max_drawdown", "trades"]].to_numpy(dtype=float).T


def _combine(windows: list[np.ndarray], config: FitnessConfig) -> PopulationFitness:
    returns, drawdowns, trades = np.stack(windows, axis=1)
    score = fitness_score(returns, drawdowns, trades, config)
    return PopulationFitness(score, returns, drawdowns, trades)


def population_fitness(
    genomes: np.ndarray,
    market: Market,
    windows: list[slice],
    config: FitnessConfig = FitnessConfig(),
    costs: Costs = Costs(),
) -> PopulationFitness:
    """Simula toda la población en cada ventana y la califica."""
    return _combine([_simulate_window(genomes, market, w, costs) for w in windows], config)


_worker_market: Market | None = None  # cada proceso guarda su copia del mercado


def _start_worker(market: Market) -> None:
    global _worker_market
    _worker_market = market


def _worker_window(genomes: np.ndarray, rows: slice, costs: Costs) -> np.ndarray:
    return _simulate_window(genomes, _worker_market, rows, costs)


class ParallelFitness:
    """Igual que `population_fitness`, con cada ventana en un proceso distinto.

    Se usa con `with`, para que los procesos se cierren al terminar.
    """

    def __init__(
        self, market: Market, config: FitnessConfig, costs: Costs, workers: int
    ) -> None:
        self.config, self.costs = config, costs
        self._pool = ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(market,))

    def __enter__(self) -> "ParallelFitness":
        return self

    def __exit__(self, *error: object) -> None:
        self._pool.shutdown(cancel_futures=True)

    def __call__(self, genomes: np.ndarray, windows: list[slice]) -> PopulationFitness:
        jobs = [self._pool.submit(_worker_window, genomes, w, self.costs) for w in windows]
        return _combine([job.result() for job in jobs], self.config)
