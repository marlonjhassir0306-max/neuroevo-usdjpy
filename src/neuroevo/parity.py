"""Prueba de paridad entre Python y TradingView (Fase 6.2).

Mete las respuestas de Python dentro del script de Pine, para que TradingView haga la
comparación y muestre una tabla: no hace falta exportar datos.

Cada vela es un renglón de números pegados, siempre del mismo ancho:
    hora (3) · posición (1) · cierre (6) · entradas 1–12 (4 cada una) · entradas 13–14 (5)
Ninguno empieza por cero, para que leerlos no dependa de cómo trate Pine los ceros.
"""

import numpy as np
import pandas as pd

from neuroevo.features import N_INPUTS, WARMUP
from neuroevo.network import forward, split_genomes

N_PRICE = 12  # entradas que dependen del precio; la 13 y la 14 son la hora
WIDTH = 3 + 1 + 6 + 4 * N_PRICE + 5 * 2
PER_CHUNK = 50  # renglones por texto: 3400 letras, por debajo del límite de Pine
SETTLE = 100  # velas para que la red olvide que empezó sin posición (EXP-013)
HOUR_MS = 3_600_000

# Criterios fijados antes de comparar (PLAN.md §7, Fase 6).
MAX_SCORE_ERROR = 0.000001
MAX_CLOCK_ERROR = 0.001
MAX_INPUT_MEDIAN = 0.05
MIN_SAME_POSITION = 90.0  # %


def encode_rows(
    index: pd.DatetimeIndex, start: pd.Timestamp, position: np.ndarray, close: np.ndarray,
    inputs: np.ndarray,
) -> list[str]:
    """Un renglón de números por vela. `inputs` son las entradas 1–14."""
    slots = ((index - start) / pd.Timedelta(hours=1)).to_numpy()
    if (slots != slots.astype(int)).any() or slots.min() < 0 or slots.max() > 899:
        raise ValueError("Las velas deben ser de 1 hora y caber en 900 horas desde el inicio")
    if close.min() < 100 or close.max() >= 1000:
        raise ValueError("El precio debe tener 3 cifras enteras")
    rows = []
    for slot, side, price, values in zip(slots, position, close, inputs):
        numbers = [100 + int(slot), int(side) + 2, round(price * 1000)]
        numbers += [1000 + round((v + 5) * 100) for v in values[:N_PRICE]]
        numbers += [10000 + round((v + 1) * 10000) for v in values[N_PRICE:]]
        row = "".join(str(n) for n in numbers)
        assert len(row) == WIDTH
        rows.append(row)
    return rows


def network_cases(genome: np.ndarray, count: int = 5, seed: int = 0) -> tuple:
    """Entradas inventadas y los puntajes que les da la red en Python."""
    inputs = np.random.default_rng(seed).normal(0, 1.5, (count, N_INPUTS)).round(3)
    layers = split_genomes(np.repeat(np.atleast_2d(genome), count, axis=0))
    return inputs, forward(layers, inputs)


def _numbers(values: np.ndarray) -> str:
    return ", ".join(np.format_float_positional(v, trim="0") for v in values)


def parity_block(
    genome: np.ndarray, rows: list[str], start: pd.Timestamp, end: pd.Timestamp,
    half_spread_pips: float,
) -> str:
    """Código de Pine que compara cada vela y dibuja la tabla con las 4 pruebas."""
    chunks = "\n".join(
        f'    array.push(chunks, "{"".join(rows[i:i + PER_CHUNK])}")'
        for i in range(0, len(rows), PER_CHUNK))
    cases = "\n".join(
        f"    scoreError := math.max(scoreError, caseError(array.from({_numbers(x)}, 1.0), "
        f"array.from({_numbers(y)})))" for x, y in zip(*network_cases(genome)))
    price = ", ".join(
        f"math.abs(x{k + 1} - (number(row, {10 + 4 * k}, 4) - 1000) / 100.0 + 5.0)"
        for k in range(N_PRICE))
    clock = 10 + 4 * N_PRICE
    return f"""
// --- Prueba de paridad: respuestas de Python, {start:%Y-%m-%d} a {end:%Y-%m-%d} ---
// No mide ganancias: solo compara decisiones.
const int START = {int(start.timestamp() * 1000)}
const int END = {int(end.timestamp() * 1000)}
const int ROWS = {len(rows)}
const int WIDTH = {WIDTH}
const int PER_CHUNK = {PER_CHUNK}
const float REAL_HALF_SPREAD = {half_spread_pips:.3f}  // pips, promedio de esas velas en Dukascopy

var array<string> chunks = array.new<string>()
if barstate.isfirst
{chunks}

rowText(int r) =>
    int first = (r % PER_CHUNK) * WIDTH
    str.substring(array.get(chunks, int(math.floor(r / PER_CHUNK))), first, first + WIDTH)
number(string row, int first, int size) =>
    str.tonumber(str.substring(row, first, first + size))
caseError(array<float> x, array<float> expected) =>
    array<float> found = network(x)
    float worst = 0.0
    for i = 0 to 2
        worst := math.max(worst, math.abs(array.get(found, i) - array.get(expected, i)))
    worst

// Prueba 1: la red con entradas inventadas.
var float scoreError = 0.0
if barstate.isfirst
{cases}

// Pruebas 2 a 4: vela por vela.
var int nextRow = 0
var int compared = 0
var int samePosition = 0
var float clockError = 0.0
var matrix<float> inputGaps = matrix.new<float>(0, {N_PRICE})
var array<float> priceGaps = array.new<float>()
int slot = int(math.round((time - START) / {HOUR_MS}.0))
if time >= START and time < END and bar_index >= {WARMUP + SETTLE}
    while nextRow < ROWS and number(rowText(math.min(nextRow, ROWS - 1)), 0, 3) - 100 < slot
        nextRow += 1
    if nextRow < ROWS
        string row = rowText(nextRow)
        if number(row, 0, 3) - 100 == slot
            samePosition += number(row, 3, 1) - 2 == side ? 1 : 0
            array.push(priceGaps, (close - number(row, 4, 6) / 1000.0) / PIP)
            matrix.add_row(inputGaps, compared, array.from({price}))
            float gap13 = math.abs(x13 - (number(row, {clock}, 5) - 10000) / 10000.0 + 1.0)
            float gap14 = math.abs(x14 - (number(row, {clock + 5}, 5) - 10000) / 10000.0 + 1.0)
            clockError := math.max(clockError, math.max(gap13, gap14))
            compared += 1

showRow(table t, int r, string name, string value, bool ok) =>
    table.cell(t, 0, r, name, text_halign = text.align_left, bgcolor = color.white)
    table.cell(t, 1, r, value, text_halign = text.align_left, bgcolor = color.white)
    table.cell(t, 2, r, ok ? "PASA" : "FALLA", bgcolor = ok ? color.lime : color.red)

var table board = table.new(position.middle_center, 3, 9, border_width = 1, border_color = color.gray)
var bool finished = false
if not finished and (time >= END or barstate.islastconfirmedhistory)
    finished := true
    if compared == 0
        table.cell(board, 0, 0, "No hay velas para comparar: falta historia", bgcolor = color.orange)
    else
        string detail = ""
        float worstMedian = 0.0
        for k = 0 to {N_PRICE - 1}
            float middle = array.median(matrix.col(inputGaps, k))
            worstMedian := math.max(worstMedian, middle)
            detail += str.tostring(middle, "0.000") + (k == 5 ? "\\n" : "  ")
        float same = 100.0 * samePosition / compared
        float bias = array.avg(priceGaps)
        string kind = bias < -REAL_HALF_SPREAD / 2 ? "BID" : bias > REAL_HALF_SPREAD / 2 ? "ASK" : "precio medio"
        showRow(board, 0, "Velas comparadas", str.tostring(compared) + " de " + str.tostring(ROWS), compared >= 200)
        showRow(board, 1, "1. Red: error máximo", str.tostring(scoreError, "0.000000000"), scoreError < {_numbers([MAX_SCORE_ERROR])})
        showRow(board, 2, "2. Reloj: error máximo", str.tostring(clockError, "0.00000"), clockError < {MAX_CLOCK_ERROR})
        showRow(board, 3, "3. Precio: peor mediana", str.tostring(worstMedian, "0.000"), worstMedian < {MAX_INPUT_MEDIAN})
        showRow(board, 4, "4. Misma posición", str.tostring(same, "0.0") + " %", same >= {MIN_SAME_POSITION})
        table.cell(board, 0, 5, "Medianas, entradas 1 a 12", text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 1, 5, detail, text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 0, 6, "TradingView menos Dukascopy", text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 1, 6, str.tostring(bias, "0.00") + " pips, dispersión " + str.tostring(array.stdev(priceGaps), "0.00"), text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 0, 7, "El gráfico parece mostrar", text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 1, 7, kind + " (medio spread: " + str.tostring(REAL_HALF_SPREAD, "0.00") + ")", text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 0, 8, "Símbolo", text_halign = text.align_left, bgcolor = color.white)
        table.cell(board, 1, 8, syminfo.tickerid + ", velas previas: " + str.tostring(bar_index - compared), text_halign = text.align_left, bgcolor = color.white)
"""
