"""Red neuronal pequeña en NumPy: 16 entradas → H tanh → 3 salidas (PLAN.md §6.2).

Una población es una matriz (redes, pesos): cada fila es el genoma de una red, con
los pesos en este orden, el mismo que recibirá Pine:
    16·H pesos entrada → oculta (neurona por neurona), H sesgos ocultos,
     3·H pesos oculta → salida (salida por salida),    3 sesgos de salida.

Son 20·H + 3 números: 243 con H = 12 y 83 con H = 4. H se deduce de ese largo.
"""

from typing import NamedTuple

import numpy as np

from neuroevo.backtest import Decide
from neuroevo.features import N_INPUTS, PRICE_INPUTS, PriceFeatures, state_features

N_HIDDEN = 12  # por defecto
N_OUTPUTS = 3  # puntajes de largo, fuera y corto, en ese orden

# Con 16 entradas de tamaño ~1, la suma de cada neurona varía cerca de
# 0.3 · √16 = 1.2: la zona donde tanh responde sin saturarse.
INITIAL_SIGMA = 0.3


def genome_size(n_hidden: int) -> int:
    """Cuántos números tiene una red con `n_hidden` neuronas ocultas."""
    if n_hidden < 1:
        raise ValueError("La red necesita al menos una neurona oculta")
    return n_hidden * (N_INPUTS + 1 + N_OUTPUTS) + N_OUTPUTS


N_PARAMS = genome_size(N_HIDDEN)


class Layers(NamedTuple):
    """Genomas de N redes, separados por capa."""

    hidden_weights: np.ndarray  # (N, H, 16)
    hidden_bias: np.ndarray  # (N, H)
    output_weights: np.ndarray  # (N, 3, H)
    output_bias: np.ndarray  # (N, 3)


def random_population(
    size: int,
    rng: np.random.Generator,
    sigma: float = INITIAL_SIGMA,
    n_hidden: int = N_HIDDEN,
) -> np.ndarray:
    """Genomas al azar, (size, pesos), con pesos gaussianos."""
    return rng.normal(0.0, sigma, (size, genome_size(n_hidden)))


def split_genomes(genomes: np.ndarray) -> Layers:
    """Separa cada genoma en los pesos y sesgos de sus dos capas."""
    if genomes.ndim != 2:
        raise ValueError(f"Se esperaba (redes, pesos) y llegó {genomes.shape}")
    n_hidden = (genomes.shape[1] - N_OUTPUTS) // (N_INPUTS + 1 + N_OUTPUTS)
    if genomes.shape[1] != genome_size(max(n_hidden, 1)):
        raise ValueError(f"Ninguna red tiene {genomes.shape[1]} pesos: deben ser 20·H + 3")
    if not np.isfinite(genomes).all():
        raise ValueError("Hay pesos sin valor o infinitos")
    ends = np.cumsum([n_hidden * N_INPUTS, n_hidden, N_OUTPUTS * n_hidden])
    hidden_weights, hidden_bias, output_weights, output_bias = np.split(genomes, ends, axis=1)
    return Layers(
        hidden_weights.reshape(-1, n_hidden, N_INPUTS),
        hidden_bias,
        output_weights.reshape(-1, N_OUTPUTS, n_hidden),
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
