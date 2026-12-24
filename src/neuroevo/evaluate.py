"""Métricas de un backtest, siempre netas de costos (PLAN.md §6.4)."""

import math

import numpy as np
import pandas as pd

from neuroevo.backtest import BacktestResult
from neuroevo.data import NEW_YORK
from neuroevo.stats import mid_price

TRADING_DAYS = 252  # días de mercado por año, la convención para anualizar


def trading_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Día de mercado de cada vela: cambia a las 17:00 de Nueva York.

    La tarde del domingo pertenece al lunes, así que cada semana tiene 5 días.
    """
    local = index.tz_convert(NEW_YORK).tz_localize(None)
    return (local + pd.Timedelta(hours=7)).normalize()


def daily_returns(equity: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Cambio del capital en cada día de mercado, (días, agentes). Sin operar es 0."""
    days = trading_day(index)
    is_last = np.append(days[1:] != days[:-1], True)
    return np.diff(equity[is_last], axis=0, prepend=1.0)


def max_drawdown(equity: np.ndarray) -> np.ndarray:
    """Peor caída desde un máximo previo, como fracción del capital inicial."""
    peak = np.maximum(np.maximum.accumulate(equity, axis=0), 1.0)
    return (peak - equity).max(axis=0)


def sharpe(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sharpe anualizado y su error estándar. Sin variación, es NaN."""
    n_days = len(returns)
    if n_days < 2:  # con un solo día no hay dispersión que medir
        undefined = np.full(returns.shape[1], np.nan)
        return undefined, undefined
    deviation = returns.std(axis=0, ddof=1)
    flat = deviation == 0
    daily = np.where(flat, np.nan, returns.mean(axis=0) / np.where(flat, 1.0, deviation))
    error = np.sqrt((1 + daily**2 / 2) / n_days)
    return daily * np.sqrt(TRADING_DAYS), error * np.sqrt(TRADING_DAYS)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """División que da inf si solo falta el denominador y NaN si faltan los dos."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return top / bottom


def market_return(candles: pd.DataFrame) -> float:
    """Lo que subió el mercado, desde la primera apertura en que se pudo operar."""
    start = mid_price(candles, "open").iloc[1]
    return float(mid_price(candles, "close").iloc[-1] / start - 1)


def tide_and_skill(
    result: BacktestResult, candles: pd.DataFrame, carry: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Separa el retorno neto de cada agente en marea y habilidad.

    Marea: lo que daría mantener siempre su posición media (largo − corto).
    Habilidad: el resto, es decir, elegir cuándo entrar y salir, menos los costos.
    `carry` es el interés de estar largo todo el periodo: también es marea.
    """
    # La vela 0 no cuenta: aún no se puede tener posición.
    tide = result.position[1:].mean(axis=0) * (market_return(candles) + carry)
    return tide, result.equity[-1] - 1 - tide


def percentile_rank(value: float, rivals: np.ndarray) -> float:
    """Porcentaje de rivales que quedan por debajo de `value`. Un empate vale medio."""
    return float(100 * ((rivals < value).mean() + (rivals == value).mean() / 2))


def shifted_decisions(position: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Decisiones de copias de un agente corridas en el tiempo, (velas, copias).

    `position` es la posición que mantuvo en cada vela. Cada copia hace lo mismo
    `shift` velas después, y lo que sale por el final entra por el principio. Se
    conserva cómo opera, pero no en qué momento del mercado.

    Cuidado: si el agente solo entra en momentos muy volátiles, sus copias caen en
    momentos más tranquilos y tienen menos ruido, así que el percentil exagera.
    """
    # La posición de una vela se decidió al cierre de la anterior.
    decisions = np.roll(position, -1)
    rows = (np.arange(len(position))[:, None] - np.asarray(shifts)) % len(position)
    return decisions[rows]


def gate(candidate: dict, hold: dict, ema: dict, random_p95: float, limits: dict) -> dict:
    """Los criterios de la Puerta 1, uno por uno (PLAN.md §8). También se usan en el test."""
    if candidate["sharpe"] is None:  # no operó: no hay nada que medir
        candidate = {**candidate, "sharpe": float("-inf")}
    value = candidate["net_return"]
    checks = {
        "net_return_positive": value > 0,
        "sharpe": candidate["sharpe"] > limits["min_sharpe"],
        "beats_buy_and_hold": value > hold["net_return"],
        "beats_ema_cross": value > ema["net_return"],
        "beats_random_p95": value > random_p95,
        "enough_trades": candidate["trades"] >= limits["min_trades"],
    }
    return {**checks, "passes": all(checks.values())}


def json_number(value: float) -> float | None:
    """Número listo para JSON, que no admite NaN ni infinito."""
    return round(float(value), 6) if math.isfinite(value) else None


def summarize(result: BacktestResult, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Una fila por agente, con todas las métricas."""
    n_agents = result.equity.shape[1]
    agent = result.trades["agent"].to_numpy()
    gain = result.trades["return"].to_numpy()

    def per_agent(values: np.ndarray) -> np.ndarray:
        return np.bincount(agent, weights=values, minlength=n_agents)

    trades = np.bincount(agent, minlength=n_agents)
    annual_sharpe, sharpe_error = sharpe(daily_returns(result.equity, index))
    return pd.DataFrame(
        {
            "net_return": result.equity[-1] - 1,
            "net_pips": result.pnl_pips[-1],
            "max_drawdown": max_drawdown(result.equity),
            "sharpe": annual_sharpe,
            "sharpe_error": sharpe_error,
            "profit_factor": _ratio(per_agent(np.maximum(gain, 0)),
                                    per_agent(np.maximum(-gain, 0))),
            "win_rate": _ratio(per_agent((gain > 0).astype(float)), trades),
            "trades": trades,
            "pips_per_trade": _ratio(result.pnl_pips[-1], trades),
            "exposure": (result.position != 0).mean(axis=0),
            "ruined": (result.equity <= 0).any(axis=0),
        }
    ).rename_axis("agent")
