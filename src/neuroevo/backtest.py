"""Simulador de operaciones vela a vela, con costos (PLAN.md §6.5).

En cada vela, en este orden:
    1. abre: se ejecuta lo que se decidió al cerrar la vela anterior, si las
       reglas R1–R3 lo permiten (rules.py);
    2. cierra: se actualiza cuánto vale la cuenta;
    3. se decide: la orden queda pendiente para la apertura siguiente.

Simula N agentes a la vez, independientes entre sí. No lee archivos ni imprime.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.rules import ExecutionMask
from neuroevo.spread import PIP

# decide(t, posición, ganancia abierta en pips) -> posición deseada de cada agente:
# 1 = largo, 0 = fuera, -1 = corto. Solo puede usar datos de las velas 0…t.
Decide = Callable[[int, np.ndarray, np.ndarray], np.ndarray]

PRICE_COLUMNS = ["bid_open", "ask_open", "bid_close", "ask_close"]


@dataclass(frozen=True)
class Costs:
    """Costos por lado, en pips. El spread no va aquí: sale de los datos."""

    slippage_pips: float = 0.2
    commission_pips: float = 0.0

    @property
    def per_side(self) -> float:
        """Cuánto empeora cada ejecución, en precio (yenes)."""
        return (self.slippage_pips + self.commission_pips) * PIP


@dataclass(frozen=True)
class BacktestResult:
    """Resultado neto de costos. Las matrices son (velas, agentes)."""

    position: np.ndarray  # posición mantenida durante cada vela
    pnl_pips: np.ndarray  # ganancia acumulada al cierre, incluida la abierta
    equity: np.ndarray  # capital al cierre; empieza en 1, tamaño fijo
    trades: pd.DataFrame  # una fila por operación cerrada
    cancelled: np.ndarray  # entradas que las reglas cancelaron a cada agente


def fixed_decisions(targets: np.ndarray) -> Decide:
    """Convierte decisiones ya calculadas, (velas,) o (velas, agentes), en `decide`."""
    table = np.asarray(targets)
    if table.ndim == 1:
        table = table[:, None]
    return lambda t, position, unrealized: table[t]


def _check_candles(candles: pd.DataFrame) -> None:
    if len(candles) < 2:
        raise ValueError("Se necesitan al menos 2 velas: decidir en una y ejecutar en otra")
    if not (candles.index.is_monotonic_increasing and candles.index.is_unique):
        raise ValueError("Las velas deben estar en orden y sin horas repetidas")
    if candles[PRICE_COLUMNS].isna().any(axis=None):
        raise ValueError("Hay precios vacíos en las velas")


def _check_target(target: np.ndarray, n_agents: int) -> np.ndarray:
    target = np.array(target)  # copia: nadie más puede modificar la orden pendiente
    if target.shape != (n_agents,):
        raise ValueError(f"Se esperaban {n_agents} decisiones y llegó {target.shape}")
    if not ((target == 1) | (target == 0) | (target == -1)).all():
        raise ValueError("Las decisiones deben ser 1, 0 o -1")
    return target.astype(np.int8)


def _check_mask(mask: ExecutionMask, n_candles: int) -> None:
    if not mask.can_enter.shape == mask.must_close.shape == (n_candles,):
        raise ValueError("Las marcas de las reglas no corresponden a estas velas")


def run_backtest(
    candles: pd.DataFrame,
    decide: Decide,
    n_agents: int = 1,
    costs: Costs = Costs(),
    mask: ExecutionMask | None = None,
) -> BacktestResult:
    """Recorre las velas en orden y devuelve el resultado neto de cada agente.

    `mask` trae las reglas R1–R3 ya evaluadas; sin ella, no se aplica ninguna.
    """
    _check_candles(candles)
    if mask is not None:
        _check_mask(mask, len(candles))
    bid_open, ask_open, bid_close, ask_close = candles[PRICE_COLUMNS].to_numpy(dtype=float).T
    n_candles = len(candles)
    last = n_candles - 1
    agents = np.arange(n_agents)

    position = np.zeros(n_agents, dtype=np.int8)
    target = position  # orden pendiente; antes de la primera vela no hay ninguna
    entry_price = np.ones(n_agents)
    entry_candle = np.zeros(n_agents, dtype=int)
    realized = np.zeros(n_agents)  # ganancia cerrada, en precio
    realized_return = np.zeros(n_agents)  # la misma, como fracción del capital

    positions = np.zeros((n_candles, n_agents), dtype=np.int8)
    pnl_pips = np.zeros((n_candles, n_agents))
    equity = np.ones((n_candles, n_agents))
    closed: list[tuple[np.ndarray, ...]] = []
    cancelled = np.zeros(n_agents, dtype=int)

    def close_positions(mask: np.ndarray, t: int, bid: float, ask: float) -> None:
        """Cierra las posiciones marcadas: el largo vende al BID, el corto compra al ASK."""
        who = agents[mask]
        if who.size == 0:
            return
        side, entry = position[who], entry_price[who]
        exit_price = np.where(side > 0, bid - costs.per_side, ask + costs.per_side)
        gain = side * (exit_price - entry)
        realized[who] += gain
        realized_return[who] += gain / entry
        times = np.full(who.size, t)
        closed.append((who, side, entry_candle[who], times, entry, exit_price, gain))

    for t in range(n_candles):
        # 1. Apertura: se ejecuta la orden pendiente. Sin cambio, no hay costo.
        if mask is not None and (mask.must_close[t] or not mask.can_enter[t]):
            blocked = (target != position) & (target != 0)
            cancelled += blocked
            # Un giro bloqueado termina fuera: la salida sí se ejecuta.
            target = np.where(blocked | mask.must_close[t], 0, target).astype(np.int8)
        changed = target != position
        if changed.any():
            close_positions(changed & (position != 0), t, bid_open[t], ask_open[t])
            opening = changed & (target != 0)
            buy, sell = ask_open[t] + costs.per_side, bid_open[t] - costs.per_side
            entry_price = np.where(opening, np.where(target > 0, buy, sell), entry_price)
            entry_candle = np.where(opening, t, entry_candle)
            position = target
        positions[t] = position

        # 2. Cierre: lo abierto vale lo que se obtendría al salir ahora.
        if t == last:
            close_positions(position != 0, t, bid_close[t], ask_close[t])
            position = np.zeros_like(position)
        exit_value = np.where(position > 0, bid_close[t], ask_close[t])
        unrealized = position * (exit_value - entry_price)
        pnl_pips[t] = (realized + unrealized) / PIP
        equity[t] = 1 + realized_return + unrealized / entry_price

        # 3. Decisión: en la última vela ya no hay apertura donde ejecutarla.
        if t < last:
            target = _check_target(decide(t, position.copy(), unrealized / PIP), n_agents)

    trades = _trades_table(closed, candles.index)
    return BacktestResult(positions, pnl_pips, equity, trades, cancelled)


def _trades_table(closed: list[tuple[np.ndarray, ...]], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Tabla de operaciones. Las horas son el inicio de la vela de entrada y de salida."""
    if closed:
        columns = [np.concatenate(parts) for parts in zip(*closed)]
    else:
        columns = [np.array([], dtype=int)] * 4 + [np.array([], dtype=float)] * 3
    agent, side, entry, exit_, entry_price, exit_price, gain = columns
    return pd.DataFrame(
        {
            "agent": agent,
            "side": side,
            "entry_time": index[entry],
            "exit_time": index[exit_],
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pips": gain / PIP,
            "return": gain / entry_price,
        }
    )
