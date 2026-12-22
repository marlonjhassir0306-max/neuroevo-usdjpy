"""Entradas de la red (PLAN.md §6.1), portables a Pine Script.

Las entradas 1–14 dependen solo del precio y la hora: se calculan una vez para
toda la serie. Las 15–16 dependen de cada agente y se calculan vela a vela.
Todas usan el precio medio y solo datos hasta el cierre de la vela actual.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.data import NEW_YORK
from neuroevo.spread import PIP
from neuroevo.stats import mid_price

N_CHANGES = 8
# Velas iniciales sin entradas válidas: tras 700, el valor con que arrancó el
# ATR(100) pesa menos del 0.1 %, así que no importa cómo lo inicie Pine.
WARMUP = 700
LIMIT = 5.0  # ninguna entrada pasa de ±LIMIT

# Factores fijos para que todas varíen más o menos lo mismo (σ ≈ 1). Se midieron
# en desarrollo (M30) y se copian tal cual a Pine.
CHANGE_SCALE = 1.5
EMA20_SCALE = 1 / 1.5
EMA50_SCALE = 1 / 2.5
ATR_RATIO_SCALE = 5.0
RSI_SCALE = 4.0
PROFIT_SCALE = 1 / 3  # valor inicial: aún no hay redes con qué medirlo

PRICE_INPUTS = [f"change_{k}" for k in range(N_CHANGES)] + [
    "ema20_distance", "ema50_distance", "atr_ratio", "rsi", "hour_sin", "hour_cos",
]
STATE_INPUTS = ["position", "open_profit"]
N_INPUTS = len(PRICE_INPUTS) + len(STATE_INPUTS)


@dataclass(frozen=True)
class PriceFeatures:
    """Entradas 1–14 por vela. Durante el calentamiento son NaN."""

    values: np.ndarray  # (velas, 14)
    atr_pips: np.ndarray  # ATR(14) en pips, para la entrada 16


def ema(series: pd.Series, span: int) -> pd.Series:
    """Media móvil exponencial: cada valor nuevo pesa 2 / (span + 1), como en Pine."""
    return series.ewm(span=span, adjust=False).mean()


def rma(series: pd.Series, length: int) -> pd.Series:
    """Media de Wilder: cada valor nuevo pesa 1 / length. Es `ta.rma` en Pine."""
    return series.ewm(alpha=1 / length, adjust=False).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Recorrido de la vela, contando el salto desde el cierre anterior."""
    previous = close.shift().fillna(close)
    return np.maximum(high, previous) - np.minimum(low, previous)


def rsi(close: pd.Series, length: int) -> pd.Series:
    """RSI llevado a [−1, 1]: 1 si todo fue subida y −1 si todo fue bajada."""
    change = close.diff().fillna(0.0)
    up, down = rma(change.clip(lower=0), length), rma((-change).clip(lower=0), length)
    total = up + down
    return ((up - down) / total.where(total > 0)).fillna(0.0)


def price_features(
    candles: pd.DataFrame, minutes: int, history: pd.DataFrame | None = None
) -> PriceFeatures:
    """Entradas 1–14 al cierre de cada vela de `minutes` minutos.

    `history` son velas anteriores a `candles`: cubren el calentamiento.
    """
    series = candles
    if history is not None:
        if history.index[-1] >= candles.index[0]:
            raise ValueError("La historia debe terminar antes de la primera vela")
        series = pd.concat([history, candles])

    close = mid_price(series, "close")
    ranges = true_range(mid_price(series, "high"), mid_price(series, "low"), close)
    atr = rma(ranges, 14)
    change = close.diff()

    # La hora es la del cierre de la vela: el momento en que se decide.
    local = (series.index + pd.Timedelta(minutes=minutes)).tz_convert(NEW_YORK)
    angle = 2 * np.pi * np.asarray(local.hour + local.minute / 60) / 24

    columns = [change.shift(k) / atr * CHANGE_SCALE for k in range(N_CHANGES)] + [
        (close - ema(close, 20)) / atr * EMA20_SCALE,
        (close - ema(close, 50)) / atr * EMA50_SCALE,
        (atr / rma(ranges, 100) - 1) * ATR_RATIO_SCALE,
        rsi(close, 14) * RSI_SCALE,
        np.sin(angle),
        np.cos(angle),
    ]
    values = np.column_stack(columns)
    if not np.isfinite(values[WARMUP:]).all():
        raise ValueError("Hay entradas sin valor después del calentamiento")
    values = np.clip(values, -LIMIT, LIMIT)
    values[:WARMUP] = np.nan
    atr_pips = atr.to_numpy() / PIP
    return PriceFeatures(values[-len(candles):], atr_pips[-len(candles):])


def state_features(
    position: np.ndarray, unrealized_pips: np.ndarray, atr_pips: float
) -> np.ndarray:
    """Entradas 15–16 de cada agente en una vela, (agentes, 2)."""
    profit = np.clip(unrealized_pips / atr_pips * PROFIT_SCALE, -LIMIT, LIMIT)
    return np.column_stack([position, profit])
