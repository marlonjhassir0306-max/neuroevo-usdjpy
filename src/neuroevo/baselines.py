"""Referencias que la red debe superar (PLAN.md §7, Fase 2).

Cada función devuelve la posición deseada al cierre de cada vela: 1, 0 o -1.
"""

import numpy as np
import pandas as pd

from neuroevo.stats import mid_price


def buy_and_hold(n_candles: int) -> np.ndarray:
    """Siempre largo."""
    return np.ones(n_candles, dtype=np.int8)


def ema(series: pd.Series, span: int) -> pd.Series:
    """Media móvil exponencial: cada valor nuevo pesa 2 / (span + 1), como en Pine."""
    return series.ewm(span=span, adjust=False).mean()


def ema_cross(
    candles: pd.DataFrame, fast: int, slow: int, history: pd.DataFrame | None = None
) -> np.ndarray:
    """Largo si la EMA rápida está sobre la lenta y corto si no.

    `history` son velas anteriores, para que las medias lleguen ya formadas. Las
    primeras `slow` - 1 velas de toda la serie quedan fuera: aún no hay media.
    """
    if fast >= slow:
        raise ValueError("La EMA rápida debe tener menos velas que la lenta")
    close = mid_price(candles, "close")
    if history is not None:
        if history.index[-1] >= candles.index[0]:
            raise ValueError("La historia debe terminar antes de la primera vela")
        close = pd.concat([mid_price(history, "close"), close])
    targets = np.where(ema(close, fast) > ema(close, slow), 1, -1)
    targets[: slow - 1] = 0
    return targets[-len(candles):].astype(np.int8)


def random_agents(
    n_candles: int, agents: range, mean_hold: int, seed: int
) -> np.ndarray:
    """Posiciones al azar, (velas, agentes), sorteadas cada `mean_hold` velas en promedio.

    Cada agente tiene su propia semilla: su resultado no depende de con cuántos
    otros se simule.
    """
    if mean_hold < 1:
        raise ValueError("mean_hold debe ser al menos 1")
    targets = np.empty((n_candles, len(agents)), dtype=np.int8)
    for column, agent in enumerate(agents):
        rng = np.random.default_rng([seed, mean_hold, agent])
        draws = rng.integers(-1, 2, n_candles, dtype=np.int8)
        new = rng.random(n_candles) < 1 / mean_hold
        new[0] = True
        latest = np.maximum.accumulate(np.where(new, np.arange(n_candles), 0))
        targets[:, column] = draws[latest]
    return targets
