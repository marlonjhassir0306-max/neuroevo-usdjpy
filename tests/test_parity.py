"""Tests de la prueba de paridad con TradingView (Fase 6.2)."""

import re

import numpy as np
import pandas as pd
import pytest

from neuroevo.network import forward, random_population, split_genomes
from neuroevo.parity import N_PRICE, PER_CHUNK, WIDTH, encode_rows, network_cases, parity_block

START, END = (pd.Timestamp(day, tz="UTC") for day in ("2020-01-01", "2020-02-01"))
GENOME = random_population(1, np.random.default_rng(0))[0]


def make_rows(count: int = 120) -> tuple:
    rng = np.random.default_rng(1)
    index = START + pd.to_timedelta(np.sort(rng.choice(700, count, replace=False)), unit="h")
    inputs = np.clip(rng.normal(0, 2, (count, 14)), -5, 5)
    inputs[0, :N_PRICE], inputs[1, :N_PRICE] = -5, 5  # los extremos caben en su ancho
    inputs[:, N_PRICE:] = rng.uniform(-1, 1, (count, 2))
    inputs[0, N_PRICE:], inputs[1, N_PRICE:] = -1, 1
    position, close = rng.integers(-1, 2, count), rng.uniform(100, 199, count).round(4)
    return index, position, close, inputs


def test_pine_reads_back_what_python_wrote() -> None:
    index, position, close, inputs = make_rows()
    script = parity_block(GENOME, encode_rows(index, START, position, close, inputs), START, END, 0.3)
    chunks = re.findall(r'array\.push\(chunks, "(\d+)"\)', script)
    assert max(len(chunk) for chunk in chunks) <= 4000
    reads = re.findall(  # las mismas posiciones y fórmulas que usa el script
        r"x(\d+) - \(number\(row, (\d+), (\d)\) - (\d+)\) / (\d+)\.0 \+ (\d)\.0", script)
    assert [int(r[0]) for r in reads] == list(range(1, 15))
    for k in range(len(index)):
        chunk, first = chunks[k // PER_CHUNK], (k % PER_CHUNK) * WIDTH
        row = chunk[first:first + WIDTH]
        assert not any(row[a] == "0" for a in (0, 3, 4, *range(10, 58, 4), 58, 63))
        assert START + pd.Timedelta(hours=int(row[:3]) - 100) == index[k]
        assert int(row[3]) - 2 == position[k]
        assert int(row[4:10]) / 1000 == pytest.approx(close[k], abs=0.00051)
        for name, begin, size, zero, scale, shift in (map(int, r) for r in reads):
            value = (int(row[begin:begin + size]) - zero) / scale - shift
            assert value == pytest.approx(inputs[k, name - 1], abs=0.51 / scale)


def test_expected_scores_are_those_of_the_network() -> None:
    inputs, scores = network_cases(GENOME)
    for x, y in zip(inputs, scores):
        assert forward(split_genomes(GENOME[None]), x[None])[0] == pytest.approx(y, abs=1e-12)
    script = parity_block(GENOME, encode_rows(*[make_rows()[0], START, *make_rows()[1:]]),
                          START, END, 0.3)
    found = re.findall(r"caseError\(array\.from\((.+?), 1\.0\), array\.from\((.+?)\)\)", script)
    assert len(found) == len(inputs)
    for (x_text, y_text), x, y in zip(found, inputs, scores):
        assert [float(v) for v in x_text.split(", ")] == x.tolist()
        assert [float(v) for v in y_text.split(", ")] == y.tolist()


def test_bad_rows_are_rejected() -> None:
    index, position, close, inputs = make_rows()
    with pytest.raises(ValueError, match="1 hora"):
        encode_rows(index + pd.Timedelta(minutes=30), START, position, close, inputs)
    with pytest.raises(ValueError, match="3 cifras"):
        encode_rows(index, START, position, close - 100, inputs)
