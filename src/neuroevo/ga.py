"""Operadores del algoritmo genético: elitismo, torneo y mutación (PLAN.md §6.3).

No saben nada de trading: reciben genomas y notas, y devuelven la generación
siguiente. Toda la aleatoriedad viene del generador `rng` que se les pasa.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GAConfig:
    """Parámetros de la evolución."""

    population: int = 150
    generations: int = 300
    elites: int = 5
    tournament_size: int = 3
    sigma_start: float = 0.1  # un hijo decide distinto ~21 % de las veces
    sigma_end: float = 0.02  # ~5 % de las veces
    crossover_rate: float = 0.0  # fracción de hijos con dos padres (experimento)

    def __post_init__(self) -> None:
        if not 0 <= self.elites < self.population:
            raise ValueError("La élite debe ser menor que la población")
        if not 1 <= self.tournament_size <= self.population:
            raise ValueError("El torneo debe tener entre 1 y toda la población")
        if not 0 < self.sigma_end <= self.sigma_start:
            raise ValueError("La mutación debe ser positiva y no crecer")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate debe estar entre 0 y 1")
        if self.generations < 1:
            raise ValueError("Se necesita al menos una generación")


def mutation_sigma(generation: int, config: GAConfig) -> float:
    """σ de la mutación: baja el mismo porcentaje en cada generación (desde 0)."""
    progress = generation / max(config.generations - 1, 1)
    return config.sigma_start * (config.sigma_end / config.sigma_start) ** progress


def elite_indices(score: np.ndarray, count: int) -> np.ndarray:
    """Posiciones de las `count` mejores notas, de mayor a menor."""
    return np.argsort(-score, kind="stable")[:count]


def tournament(
    score: np.ndarray, winners: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Para cada ganador saca `size` redes al azar (con repetición) y elige la mejor."""
    contenders = rng.integers(0, len(score), (winners, size))
    best = score[contenders].argmax(axis=1)
    return contenders[np.arange(winners), best]


def crossover(
    children: np.ndarray, other_parents: np.ndarray, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Cruce uniforme: una fracción `rate` de hijos toma cada peso de uno u otro padre."""
    mixed = rng.random((len(children), 1)) < rate
    from_other = rng.random(children.shape) < 0.5
    return np.where(mixed & from_other, other_parents, children)


def next_generation(
    genomes: np.ndarray,
    score: np.ndarray,
    generation: int,
    config: GAConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Nueva población: la élite intacta en las primeras filas y luego los hijos mutados."""
    if score.shape != (len(genomes),) or len(genomes) != config.population:
        raise ValueError("Se necesita una nota por red y una población completa")
    if not np.isfinite(score).all():
        raise ValueError("Hay notas sin valor: no se puede seleccionar")
    n_children = config.population - config.elites
    children = genomes[tournament(score, n_children, config.tournament_size, rng)]
    if config.crossover_rate > 0:
        others = genomes[tournament(score, n_children, config.tournament_size, rng)]
        children = crossover(children, others, config.crossover_rate, rng)
    noise = rng.normal(0.0, mutation_sigma(generation, config), children.shape)
    return np.concatenate([genomes[elite_indices(score, config.elites)], children + noise])


def evolve(
    genomes: np.ndarray,
    evaluate: Callable[[np.ndarray, int], np.ndarray],
    config: GAConfig,
    rng: np.random.Generator,
    observe: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> np.ndarray:
    """El ciclo completo: calificar, seleccionar y mutar, generación por generación.

    `evaluate(genomas, generación)` devuelve las notas. `observe(generación, genomas,
    notas)` permite guardar el historial. Devuelve la última población calificada.
    """
    for generation in range(config.generations):
        score = evaluate(genomes, generation)
        if observe is not None:
            observe(generation, genomes, score)
        if generation < config.generations - 1:
            genomes = next_generation(genomes, score, generation, config, rng)
    return genomes
