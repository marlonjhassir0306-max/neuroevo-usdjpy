"""Estadística de retornos para la exploración (Fase 1.3)."""

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def mid_price(candles: pd.DataFrame, price: str) -> pd.Series:
    """Precio medio entre BID y ASK: el spread no debe parecer un movimiento."""
    return (candles[f"bid_{price}"] + candles[f"ask_{price}"]) / 2


def _follows_gap(index: pd.DatetimeIndex, minutes: int) -> np.ndarray:
    """True en las velas que no siguen inmediatamente a la anterior."""
    step = index.to_series().diff()
    return (step > pd.Timedelta(minutes=minutes)).to_numpy()


def log_returns(candles: pd.DataFrame, minutes: int) -> pd.Series:
    """Retorno logarítmico de cierre a cierre, sin los saltos sobre huecos."""
    returns = np.log(mid_price(candles, "close")).diff()
    return returns[~_follows_gap(candles.index, minutes)].dropna()


def gap_returns(candles: pd.DataFrame, minutes: int) -> pd.Series:
    """Salto logarítmico entre el último cierre y la apertura tras cada hueco."""
    jumps = np.log(mid_price(candles, "open") / mid_price(candles, "close").shift())
    return jumps[_follows_gap(candles.index, minutes)]


def tail_table(returns: pd.Series, thresholds: Iterable[float]) -> pd.DataFrame:
    """Cuántos retornos superan k desviaciones estándar y cuántos daría una gaussiana."""
    size = ((returns - returns.mean()) / returns.std()).abs()
    rows = [
        {
            "sigmas": k,
            "observados": int((size > k).sum()),
            "gaussiana": len(returns) * math.erfc(k / math.sqrt(2)),
        }
        for k in thresholds
    ]
    return pd.DataFrame(rows).set_index("sigmas")


def autocorrelation(series: pd.Series, lags: Iterable[int], minutes: int) -> pd.DataFrame:
    """Autocorrelación con su error estándar.

    Las parejas se forman por hora, no por posición: así nunca se compara el
    viernes con el domingo como si fueran velas vecinas. El error admite que la
    volatilidad cambie en el tiempo (con 1/√N quedaría subestimado).
    """
    centered = series - series.mean()
    rows = []
    for lag in lags:
        earlier = centered.index - pd.Timedelta(minutes=minutes * lag)
        past = centered.reindex(earlier).to_numpy()
        valid = ~np.isnan(past)
        now, past = centered.to_numpy()[valid], past[valid]
        scale = math.sqrt((now**2).sum() * (past**2).sum())
        rows.append(
            {
                "lag": lag,
                "rho": (now * past).sum() / scale,
                "error": math.sqrt((now**2 * past**2).sum()) / scale,
                "parejas": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("lag")
