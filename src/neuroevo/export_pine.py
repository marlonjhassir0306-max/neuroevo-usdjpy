"""Traduce una red entrenada a una estrategia de Pine Script v6 (Fase 6.1).

El script generado calcula por sí mismo las entradas, la red y las reglas R1 y R3.
Pine no tiene historial de BID y ASK, así que el spread es un costo fijo por lado
y R2 no existe allá. `single_price_market` recrea esas diferencias en Python, para
medir cuánto cambian las decisiones antes de ir a TradingView.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.backtest import Costs
from neuroevo.data import NEW_YORK
from neuroevo.features import (
    ATR_RATIO_SCALE, CHANGE_SCALE, EMA20_SCALE, EMA50_SCALE, LIMIT, N_CHANGES, PRICE_INPUTS,
    PROFIT_SCALE, RSI_SCALE, STATE_INPUTS, WARMUP,
)
from neuroevo.fitness import Market
from neuroevo.network import split_genomes
from neuroevo.rules import FRIDAY, ExecutionMask, SessionRules
from neuroevo.spread import PIP
from neuroevo.stats import mid_price

TICK = 0.001  # paso mínimo del precio de USD/JPY en TradingView: 0.1 pips


@dataclass(frozen=True)
class PineConfig:
    """Lo que Pine necesita fijar de antemano."""

    source: str  # de qué experimento viene la red, para dejarlo escrito
    minutes: int  # duración de la vela
    half_spread_pips: float  # para valorar la ganancia abierta
    cost_pips: float  # por lado: medio spread más deslizamiento
    capital: int = 1000  # dólares; también es el tamaño de cada operación
    margin_percent: int = 50  # con 100, una pérdida mínima impediría operar

    def __post_init__(self) -> None:
        if not 0 <= self.half_spread_pips <= self.cost_pips:
            raise ValueError("El costo por lado debe incluir al menos medio spread")
        if abs(self.ticks - self.cost_pips * PIP / TICK) > 1e-9:
            raise ValueError("Pine solo admite costos en pasos de 0.1 pips")

    @property
    def ticks(self) -> int:
        """El costo por lado en pasos mínimos de precio, como lo pide Pine."""
        return round(self.cost_pips * PIP / TICK)


def _number(value: float) -> str:
    """El número con todos sus decimales y sin notación científica."""
    return np.format_float_positional(value, trim="0")


def _rows(name: str, weights: np.ndarray, bias: np.ndarray) -> str:
    """Una fila de pesos por neurona, con el sesgo al final."""
    lines = []
    for k, row in enumerate(np.column_stack([weights, bias])):
        numbers = ", ".join(_number(value) for value in row)
        lines.append(f"    matrix.add_row({name}, {k}, array.from({numbers}))")
    return "\n".join(lines)


def _rules(rules: SessionRules, minutes: int) -> str:
    blocked = (f"nextClock >= {rules.r1_start} and nextClock < {rules.r1_end}"
               if rules.r1_enabled else "false")
    close = (f"dayofweek(time_close, NY) == dayofweek.friday and "
             f"nextClock + {minutes} >= {rules.r3_time}" if rules.r3_enabled else "false")
    return f"bool entryBlocked = {blocked}  // R1\nbool mustClose = {close}  // R3"


def pine_script(
    genome: np.ndarray, rules: SessionRules, config: PineConfig,
    title: str = "Neuroevolución USD/JPY", script: str = "export_pine.py", extra: str = "",
) -> str:
    """El código completo de la estrategia para una sola red. `extra` va al final."""
    layers = split_genomes(np.atleast_2d(genome))
    if len(layers.hidden_bias) != 1:
        raise ValueError("Se exporta una sola red")
    n_hidden, n_inputs = layers.hidden_weights.shape[1:]
    changes = "\n".join(
        f"float x{k + 1} = clip((close[{k}] - close[{k + 1}]) / atr * {_number(CHANGE_SCALE)})"
        for k in range(N_CHANGES))
    names = PRICE_INPUTS + STATE_INPUTS
    inputs = ", ".join(f"x{k + 1}" for k in range(len(names)))
    plots = "\n".join(
        f'plot(x{k + 1}, "{k + 1:02d} {name}", display = display.data_window)'
        for k, name in enumerate(names))
    return f"""//@version=6
// Archivo generado por scripts/{script}: no editar a mano.
// Red: {config.source}, {n_inputs} entradas, {n_hidden} neuronas ocultas y 3 salidas.
// Proyecto de aprendizaje: solo Strategy Tester y cuentas demo, nunca dinero real.
// No incluye el filtro de spread (R2) ni los intereses nocturnos.
strategy("{title}", overlay = true, initial_capital = {config.capital},
     currency = currency.USD, default_qty_type = strategy.fixed,
     default_qty_value = {config.capital}, pyramiding = 0, slippage = {config.ticks},
     commission_value = 0, margin_long = {config.margin_percent},
     margin_short = {config.margin_percent}, calc_on_every_tick = false,
     process_orders_on_close = false)

const string NY = "{NEW_YORK}"
const float PIP = {_number(PIP)}
const float HALF_SPREAD = {_number(config.half_spread_pips)}  // pips, fijo

if barstate.isfirst
    if timeframe.period != "{config.minutes}"
        runtime.error("Usa este script en velas de {config.minutes} minutos")
    if syminfo.basecurrency != "USD" or syminfo.currency != "JPY"
        runtime.error("Usa este script en USD/JPY")
    if math.abs(syminfo.mintick - {_number(TICK)}) > 0.0000001
        runtime.error("Este símbolo no cotiza en pasos de {_number(TICK)}: el costo sería otro")

// --- Pesos: una fila por neurona, con el sesgo al final ---
var matrix<float> hiddenLayer = matrix.new<float>(0, {n_inputs + 1})
var matrix<float> outputLayer = matrix.new<float>(0, {n_hidden + 1})
if barstate.isfirst
{_rows("hiddenLayer", layers.hidden_weights[0], layers.hidden_bias[0])}
{_rows("outputLayer", layers.output_weights[0], layers.output_bias[0])}

clip(float x) => math.max(-{_number(LIMIT)}, math.min({_number(LIMIT)}, x))
tanh(float x) => 1.0 - 2.0 / (1.0 + math.exp(2.0 * x))

// Puntajes de largo, fuera y corto. `x` son las {n_inputs} entradas y un 1 para el sesgo.
network(array<float> x) =>
    array<float> hidden = matrix.mult(hiddenLayer, x)
    for i = 0 to array.size(hidden) - 1
        array.set(hidden, i, tanh(array.get(hidden, i)))
    array.push(hidden, 1.0)
    matrix.mult(outputLayer, hidden)

// --- Entradas 1 a 14: precio y hora ---
float range1 = ta.tr(true)
float atr = ta.rma(range1, 14)
float atrSlow = ta.rma(range1, 100)
float move = nz(close - close[1])
float up = ta.rma(math.max(move, 0.0), 14)
float down = ta.rma(math.max(-move, 0.0), 14)
float ema20 = ta.ema(close, 20)
float ema50 = ta.ema(close, 50)
// La hora es la del cierre de la vela, en Nueva York: el momento en que se decide.
int nextClock = hour(time_close, NY) * 60 + minute(time_close, NY)
float angle = 2.0 * math.pi * nextClock / 1440.0

{changes}
float x9 = clip((close - ema20) / atr * {_number(EMA20_SCALE)})
float x10 = clip((close - ema50) / atr * {_number(EMA50_SCALE)})
float x11 = clip((atr / atrSlow - 1.0) * {_number(ATR_RATIO_SCALE)})
float x12 = up + down > 0 ? clip((up - down) / (up + down) * {_number(RSI_SCALE)}) : 0.0
float x13 = math.sin(angle)
float x14 = math.cos(angle)

// --- Entradas 15 y 16: la propia posición ---
int side = strategy.position_size > 0 ? 1 : strategy.position_size < 0 ? -1 : 0
float openPips = side == 0 ? 0.0 :
     side * (close - strategy.position_avg_price) / PIP - HALF_SPREAD
float x15 = side
float x16 = clip(openPips / (atr / PIP) * {_number(PROFIT_SCALE)})

// --- Red ---
bool ready = bar_index >= {WARMUP}  // calentamiento de los indicadores
float scoreLong = na
float scoreFlat = na
float scoreShort = na
if ready
    array<float> scores = network(array.from({inputs}, 1.0))
    scoreLong := array.get(scores, 0)
    scoreFlat := array.get(scores, 1)
    scoreShort := array.get(scores, 2)
int decision = not ready ? 0 :
     scoreLong >= scoreFlat and scoreLong >= scoreShort ? 1 :
     scoreFlat >= scoreShort ? 0 : -1

// --- Reglas: se evalúan a la hora en que se ejecutaría la orden ---
{_rules(rules, config.minutes)}
int target = mustClose or (entryBlocked and decision != side) ? 0 : decision

// La orden se llena en la apertura de la vela siguiente.
if barstate.isconfirmed and target != side
    if target == 0
        strategy.close_all()
    else
        strategy.entry(target > 0 ? "Largo" : "Corto", target > 0 ? strategy.long : strategy.short)

// --- Para la prueba de paridad: visibles en la ventana de datos ---
{plots}
plot(scoreLong, "puntaje largo", display = display.data_window)
plot(scoreFlat, "puntaje fuera", display = display.data_window)
plot(scoreShort, "puntaje corto", display = display.data_window)
plot(decision, "decisión de la red", display = display.data_window)
{extra}"""


def close_time_mask(
    index: pd.DatetimeIndex, minutes: int, rules: SessionRules
) -> ExecutionMask:
    """R1 y R3 como las ve Pine: con la hora de cierre de la vela anterior.

    Pine decide al cierre y no sabe a qué hora abrirá la vela siguiente. Solo se
    nota después de un hueco (festivos o fin de semana).
    """
    opening = (index[:-1] + pd.Timedelta(minutes=minutes)).tz_convert(NEW_YORK)
    clock = np.asarray(opening.hour * 60 + opening.minute)
    blocked = (clock >= rules.r1_start) & (clock < rules.r1_end) & rules.r1_enabled
    friday = np.asarray(opening.day_of_week == FRIDAY)
    close = friday & (clock + minutes >= rules.r3_time) & rules.r3_enabled
    # En la primera vela no hay orden pendiente: da igual lo que se permita.
    return ExecutionMask(np.append(True, ~blocked), np.append(False, close))


def single_price_market(
    market: Market, rules: SessionRules, config: PineConfig
) -> tuple[Market, Costs]:
    """El mercado como lo ve Pine: un solo precio, costo fijo, sin R2 y sin swap."""
    half = config.half_spread_pips * PIP
    prices = {f"{side}_{moment}": mid_price(market.candles, moment) + shift
              for side, shift in (("bid", -half), ("ask", half))
              for moment in ("open", "close")}
    candles = pd.DataFrame(prices, index=market.candles.index)
    mask = close_time_mask(candles.index, config.minutes, rules)
    costs = Costs(slippage_pips=config.cost_pips - config.half_spread_pips)
    return Market(candles, market.features, mask), costs
