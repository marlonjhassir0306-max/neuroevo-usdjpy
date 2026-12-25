"""Cuentas por mes y por semana, iguales en Python y en TradingView (Fase 7).

Una operación pertenece al periodo en que se cierra. Solo cuenta si además se abrió
después del inicio de su grupo: así, una posición tomada antes de empezar la prueba
en vivo no le suma ni le resta nada.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroevo.data import NEW_YORK
from neuroevo.features import WARMUP
from neuroevo.parity import SETTLE


@dataclass(frozen=True)
class Period:
    """Desde `start` hasta antes de `end`. `group` es el inicio de todo su grupo."""

    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    group: pd.Timestamp


def _periods(names: list[str], edges: list[pd.Timestamp], total: str) -> list[Period]:
    rows = [Period(name, a, b, edges[0]) for name, a, b in zip(names, edges, edges[1:])]
    return rows + [Period(total, edges[0], edges[-1], edges[0])]


def month_periods(first: str, last: str) -> list[Period]:
    """Un periodo por mes de Nueva York, de `first` a `last` incluidos, y el total."""
    months = pd.period_range(first, last, freq="M")
    edges = [m.start_time.tz_localize(NEW_YORK) for m in [*months, months[-1] + 1]]
    return _periods([str(m) for m in months], edges, f"Total {len(months)} meses")


def week_periods(start: str, weeks: int) -> list[Period]:
    """Semanas de domingo a sábado en Nueva York, y el total."""
    sunday = pd.Timestamp(start, tz=NEW_YORK)
    if sunday.day_of_week != 6:
        raise ValueError("La prueba en vivo debe empezar en domingo")
    edges = [sunday + pd.DateOffset(weeks=k) for k in range(weeks + 1)]
    names = [f"Semana {k + 1} (desde {day:%d-%m})" for k, day in enumerate(edges[:-1])]
    return _periods(names, edges, f"Total {weeks} semanas")


def ledger(trades: pd.DataFrame, periods: list[Period], capital: float) -> pd.DataFrame:
    """Operaciones cerradas, aciertos, pips y dólares de cada periodo, con costos."""
    rows = []
    for period in periods:
        chosen = trades[(trades["exit_time"] >= period.start) & (trades["exit_time"] < period.end)
                        & (trades["entry_time"] >= period.group)]
        rows.append({"period": period.label, "trades": len(chosen),
                     "wins": int((chosen["pips"] > 0).sum()), "pips": chosen["pips"].sum(),
                     "usd": chosen["return"].sum() * capital})
    return pd.DataFrame(rows).set_index("period")


def total_range(values: np.ndarray, count: int, draws: int, level: float,
                rng: np.random.Generator) -> tuple[float, float]:
    """Rango central de la suma de `count` periodos elegidos al azar, con repetición."""
    totals = rng.choice(values, (draws, count)).sum(axis=1)
    low, high = np.quantile(totals, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def ledger_block(periods: list[Period]) -> str:
    """Código de Pine que dibuja la misma tabla al final del gráfico."""
    def stamp(moment: pd.Timestamp) -> int:
        return int(moment.timestamp() * 1000)

    rows = "\n".join(
        f'    array.push(rowNames, "{p.label}")\n'
        f"    array.push(rowStarts, {stamp(p.start)})\n"
        f"    array.push(rowEnds, {stamp(p.end)})\n"
        f"    array.push(rowGroups, {stamp(p.group)})" for p in periods)
    titles = "\n".join(
        f'    table.cell(ledger, {k}, 0, "{title}", bgcolor = color.silver)'
        for k, title in enumerate(["Periodo", "Operaciones", "Aciertos", "Pips", "Dólares"]))
    return f"""
// --- Cuentas por periodo: operaciones cerradas, con costos y sin intereses nocturnos ---
var array<string> rowNames = array.new<string>()
var array<int> rowStarts = array.new<int>()
var array<int> rowEnds = array.new<int>()
var array<int> rowGroups = array.new<int>()
var int readyTime = na  // desde aquí la red ya olvidó que empezó sin posición
if barstate.isfirst
{rows}
if bar_index == {WARMUP + SETTLE}
    readyTime := time

var table ledger = table.new(position.middle_center, 5, {len(periods) + 1}, border_width = 1, border_color = color.gray)
if barstate.islast
{titles}
    int r = 0
    while r < array.size(rowNames)
        int rowStart = array.get(rowStarts, r)
        int rowEnd = array.get(rowEnds, r)
        int rowGroup = array.get(rowGroups, r)
        int trades = 0
        int wins = 0
        float pips = 0.0
        float dollars = 0.0
        int i = 0
        while i < strategy.closedtrades
            int closedAt = strategy.closedtrades.exit_time(i)
            if closedAt >= rowStart and closedAt < rowEnd and strategy.closedtrades.entry_time(i) >= rowGroup
                float gain = math.sign(strategy.closedtrades.size(i)) * (strategy.closedtrades.exit_price(i) - strategy.closedtrades.entry_price(i)) / PIP
                trades += 1
                wins += gain > 0 ? 1 : 0
                pips += gain
                dollars += strategy.closedtrades.profit(i)
            i += 1
        bool missing = na(readyTime) or readyTime > rowStart
        bool waiting = timenow < rowStart
        bool running = not waiting and timenow < rowEnd
        string note = waiting ? " · no empieza" : missing ? " · falta historia" : running ? " · en curso" : ""
        bool show = not waiting and not missing
        color shade = running ? color.yellow : color.white
        table.cell(ledger, 0, r + 1, array.get(rowNames, r) + note, text_halign = text.align_left, bgcolor = shade)
        table.cell(ledger, 1, r + 1, show ? str.tostring(trades) : "-", bgcolor = shade)
        table.cell(ledger, 2, r + 1, show ? str.tostring(wins) : "-", bgcolor = shade)
        table.cell(ledger, 3, r + 1, show ? str.tostring(pips, "0.0") : "-", bgcolor = shade)
        table.cell(ledger, 4, r + 1, show ? str.tostring(dollars, "0.00") : "-", bgcolor = shade)
        r += 1
"""
