"""Red neuronal pequeña en NumPy: 16 entradas → 12 tanh → 3 salidas (PLAN.md §6.2).

Una población es una matriz (redes, 243): cada fila es el genoma de una red, con
los pesos en este orden, el mismo que recibirá Pine:
    192 pesos entrada → oculta (neurona por neurona), 12 sesgos ocultos,
     36 pesos oculta → salida (salida por salida),     3 sesgos de salida.
"""

from typing import NamedTuple

import numpy as np

from neuroevo.backtest import Decide
from neuroevo.features import N_INPUTS, PRICE_INPUTS, PriceFeatures, state_features

N_HIDDEN = 12
N_OUTPUTS = 3  # puntajes de largo, fuera y corto, en ese orden
N_PARAMS = N_HIDDEN * N_INPUTS + N_HIDDEN + N_OUTPUTS * N_HIDDEN + N_OUTPUTS

# Con 16 entradas de tamaño ~1, la suma de cada neurona varía cerca de
# 0.3 · √16 = 1.2: la zona donde tanh responde sin saturarse.
INITIAL_SIGMA = 0.3


class Layers(NamedTuple):
    """Genomas de N redes, separados por capa."""

    hidden_weights: np.ndarray  # (N, 12, 16)
    hidden_bias: np.ndarray  # (N, 12)
    output_weights: np.ndarray  # (N, 3, 12)
    output_bias: np.ndarray  # (N, 3)


def random_population(
    size: int, rng: np.random.Generator, sigma: float = INITIAL_SIGMA
) -> np.ndarray:
    """Genomas al azar, (size, 243), con pesos gaussianos."""
    return rng.normal(0.0, sigma, (size, N_PARAMS))


def split_genomes(genomes: np.ndarray) -> Layers:
    """Separa cada genoma en los pesos y sesgos de sus dos capas."""
    if genomes.ndim != 2 or genomes.shape[1] != N_PARAMS:
        raise ValueError(f"Se esperaba (redes, {N_PARAMS}) y llegó {genomes.shape}")
    if not np.isfinite(genomes).all():
        raise ValueError("Hay pesos sin valor o infinitos")
    ends = np.cumsum([N_HIDDEN * N_INPUTS, N_HIDDEN, N_OUTPUTS * N_HIDDEN])
    hidden_weights, hidden_bias, output_weights, output_bias = np.split(genomes, ends, axis=1)
    return Layers(
        hidden_weights.reshape(-1, N_HIDDEN, N_INPUTS),
        hidden_bias,
        output_weights.reshape(-1, N_OUTPUTS, N_HIDDEN),
        output_bias,
    )


def forward(layers: Layers, inputs: np.ndarray) -> np.ndarray:
    """Puntajes (N, 3) de N redes, cada una con su propia fila de `inputs` (N, 16)."""
    hidden = np.tanh(
        np.einsum("nhi,ni->nh", layers.hidden_weights, inputs) + layers.hidden_bias)
    return np.einsum("noh,nh->no", layers.output_weights, hidden) + layers.output_bias


def choose_position(scores: np.ndarray) -> np.ndarray:
    """Gana el puntaje más alto: 1 = largo, 0 = fuera, −1 = corto."""
    return 1 - scores.argmax(axis=1)


def network_policy(genomes: np.ndarray, features: PriceFeatures) -> Decide:
    """Conecta una población con el backtester.

    `features` debe corresponder a las mismas velas que se van a simular.
    """
    if np.isnan(features.values).any():
        raise ValueError("Hay velas sin entradas válidas: faltan datos de calentamiento")
    layers = split_genomes(genomes)
    n_price = len(PRICE_INPUTS)

    def decide(t: int, position: np.ndarray, unrealized: np.ndarray) -> np.ndarray:
        inputs = np.empty((len(genomes), N_INPUTS))
        inputs[:, :n_price] = features.values[t]
        inputs[:, n_price:] = state_features(position, unrealized, features.atr_pips[t])
        return choose_position(forward(layers, inputs))

    return decide
