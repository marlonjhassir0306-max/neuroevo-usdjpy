"""Swap nocturno: los intereses de mantener una posición (PLAN.md §6.5).

Un largo en USD/JPY tiene dólares y debe yenes: cada noche cobra la diferencia de
tasas, menos la comisión del bróker. Un corto la paga, más la comisión. No cambia
las decisiones de la red, así que se suma después de simular.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from neuroevo.backtest import BacktestResult
from neuroevo.evaluate import trading_day

RATE_FILES = {"us": "us_fed_funds.csv", "japan": "japan_call_rate.csv"}
# Noches que se liquidan a las 17:00 NY de cada día, de lunes a domingo. El miércoles
# cuenta 3 porque cubre el fin de semana.
NIGHTS = np.array([1, 1, 3, 1, 1, 0, 0])
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class SwapAmounts:
    """Lo que recibe cada lado al empezar cada vela, en fracción del capital."""

    long: np.ndarray
    short: np.ndarray

    def carry(self) -> float:
        """Interés de estar largo todo el periodo, sin la comisión del bróker."""
        # La vela 0 no cuenta: aún no se puede tener posición.
        return float((self.long[1:] - self.short[1:]).sum() / 2)


def load_rate_gap(folder: Path) -> pd.Series:
    """Tasa de EE. UU. menos la de Japón, en fracción anual, para cada día."""
    rates = {}
    for country, name in RATE_FILES.items():
        table = pd.read_csv(folder / name, index_col=0, parse_dates=True)
        rates[country] = table.iloc[:, 0].astype(float) / 100
    # Japón es un promedio mensual: vale para todos los días de ese mes.
    japan = rates["japan"].reindex(rates["us"].index, method="ffill")
    return (rates["us"] - japan).rename("rate_gap")


def swap_per_candle(
    index: pd.DatetimeIndex, rate_gap: pd.Series, broker_fee: float
) -> SwapAmounts:
    """Swap de cada vela.

    Suma todas las 17:00 de Nueva York que pasaron desde la vela anterior, también
    las de festivos sin velas. Un número negativo es un pago.
    """
    days = trading_day(index)
    calendar = pd.date_range(days[0], days[-1], freq="D")
    gap = rate_gap.reindex(calendar[:-1])
    if gap.isna().any():
        raise ValueError(f"Falta la tasa de {gap.index[gap.isna()][0]:%Y-%m-%d}")
    nights = NIGHTS[calendar[:-1].day_of_week] / DAYS_PER_YEAR
    where = calendar.get_indexer(days)
    amounts = []
    for yearly in (gap.to_numpy() - broker_fee, -gap.to_numpy() - broker_fee):
        # Acumulado hasta el inicio de cada día; la diferencia es lo ocurrido entre velas.
        total = np.concatenate([[0.0], np.cumsum(nights * yearly)])[where]
        amounts.append(np.diff(total, prepend=total[0]))
    return SwapAmounts(*amounts)


def add_swap(result: BacktestResult, swap: SwapAmounts) -> BacktestResult:
    """El mismo resultado con el swap sumado al capital.

    Solo cambia `equity`; los pips y la tabla de operaciones siguen sin swap.
    """
    # Cuenta la posición que venía de la vela anterior: la que cruzó las 17:00.
    held = np.vstack([np.zeros_like(result.position[:1]), result.position[:-1]])
    received = (held > 0) * swap.long[:, None] + (held < 0) * swap.short[:, None]
    return replace(result, equity=result.equity + np.cumsum(received, axis=0))
