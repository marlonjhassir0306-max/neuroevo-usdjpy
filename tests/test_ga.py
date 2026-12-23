"""Tests de los operadores genéticos (Fase 4.2)."""

import numpy as np
import pytest

from neuroevo.ga import (
    GAConfig, crossover, elite_indices, evolve, mutation_sigma, next_generation, tournament,
)
from neuroevo.network import N_PARAMS, random_population, split_genomes

CONFIG = GAConfig()


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_sigma_goes_from_start_to_end() -> None:
    sigmas = [mutation_sigma(g, CONFIG) for g in range(CONFIG.generations)]
    assert sigmas[0] == pytest.approx(0.1)
    assert sigmas[-1] == pytest.approx(0.02)
    ratios = np.array(sigmas[1:]) / np.array(sigmas[:-1])
    assert (ratios < 1).all() and np.ptp(ratios) < 1e-12  # siempre el mismo porcentaje
    assert mutation_sigma(0, GAConfig(generations=1)) == pytest.approx(0.1)


def test_elite_are_the_best_scores() -> None:
    score = np.array([-0.3, 0.2, -0.1, 0.5, 0.0])
    assert elite_indices(score, 3).tolist() == [3, 1, 4]


def test_tournament_pressure_matches_theory() -> None:
    # Notas distintas; la red en el puesto r gana con ((r+1)³ − r³) / 150³.
    score = rng(1).permutation(150).astype(float)
    winners = tournament(score, 145 * 4000, 3, rng(2))
    children = np.bincount(score[winners].astype(int), minlength=150) / 4000
    rank = np.arange(150)
    expected = 145 * ((rank + 1) ** 3 - rank**3) / 150**3
    assert children[149] == pytest.approx(2.9, abs=0.1)
    assert children[75] == pytest.approx(0.73, abs=0.05)
    assert children == pytest.approx(expected, abs=0.12)


def test_next_generation_keeps_elite_and_mutates_the_rest() -> None:
    genomes, score = random_population(150, rng()), rng(1).normal(size=150)
    new = next_generation(genomes, score, 0, CONFIG, rng(2))
    assert new.shape == genomes.shape
    assert (new[:5] == genomes[np.argsort(-score)[:5]]).all()
    # Cada hijo está a una distancia de su padre de ~0.1·√243 = 1.56.
    distance = np.linalg.norm(new[5:, None] - genomes[None], axis=2).min(axis=1)
    assert distance.mean() == pytest.approx(0.1 * np.sqrt(N_PARAMS), rel=0.02)
    assert (distance > 0).all()


def test_original_population_is_not_modified() -> None:
    genomes, score = random_population(150, rng()), rng(1).normal(size=150)
    copy = genomes.copy()
    new = next_generation(genomes, score, 0, CONFIG, rng(2))
    new[:] = 0
    assert (genomes == copy).all()


def test_same_seed_gives_the_same_generation() -> None:
    genomes, score = random_population(150, rng()), rng(1).normal(size=150)
    first, again, other = (
        next_generation(genomes, score, 3, CONFIG, rng(seed)) for seed in (7, 7, 8))
    assert (first == again).all()
    assert (first != other).any()


def test_crossover_mixes_two_parents() -> None:
    ones, twos = np.ones((400, N_PARAMS)), np.full((400, N_PARAMS), 2.0)
    assert (crossover(ones, twos, 0.0, rng()) == 1).all()
    mixed = crossover(ones, twos, 1.0, rng())
    assert (mixed == 2).mean() == pytest.approx(0.5, abs=0.01)
    half = crossover(ones, twos, 0.5, rng())
    assert (half == 2).any(axis=1).mean() == pytest.approx(0.5, abs=0.08)


@pytest.mark.parametrize(
    "bad",
    [{"elites": 150}, {"tournament_size": 0}, {"sigma_end": 0.2}, {"sigma_end": 0.0},
     {"crossover_rate": 1.5}, {"generations": 0}],
)
def test_bad_config_is_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        GAConfig(**bad)


def test_missing_scores_are_rejected() -> None:
    genomes = random_population(150, rng())
    with pytest.raises(ValueError, match="sin valor"):
        next_generation(genomes, np.full(150, np.nan), 0, CONFIG, rng())
    with pytest.raises(ValueError, match="nota por red"):
        next_generation(genomes, np.zeros(149), 0, CONFIG, rng())


# --- El algoritmo completo en un problema con solución conocida ---

def decisions(genomes: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """Salida elegida por cada red en cada fila de `inputs`, (redes, filas)."""
    layers = split_genomes(genomes)
    hidden = np.tanh(inputs @ layers.hidden_weights.transpose(0, 2, 1)
                     + layers.hidden_bias[:, None])
    scores = hidden @ layers.output_weights.transpose(0, 2, 1) + layers.output_bias[:, None]
    return scores.argmax(axis=2)


@pytest.mark.parametrize("crossover_rate", [0.0, 0.5])
@pytest.mark.parametrize("teacher_seed", [1, 2, 99])
def test_evolution_beats_random_search(teacher_seed: int, crossover_rate: float) -> None:
    # Imitar a una red maestra. La dificultad cambia con cada maestra, así que no se
    # pide un acierto fijo, sino superar a la búsqueda al azar con el mismo esfuerzo.
    config = GAConfig(population=100, generations=80, crossover_rate=crossover_rate)
    generator = rng(5)
    train, unseen = generator.normal(size=(1500, 16)), generator.normal(size=(2000, 16))
    teacher = random_population(1, rng(teacher_seed))

    def accuracy(population: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        return (decisions(population, inputs) == decisions(teacher, inputs)).mean(axis=1)

    genomes = random_population(config.population, generator)
    lucky, lucky_score = genomes[0], -1.0  # la mejor de 8000 redes sin evolución
    for generation in range(config.generations):
        # Como en el mercado: cada generación se califica con ejemplos distintos.
        sample = train[generator.choice(len(train), 200, replace=False)]
        genomes = next_generation(
            genomes, accuracy(genomes, sample), generation, config, generator)
        others = random_population(config.population, generator)
        score = accuracy(others, sample)
        if score.max() > lucky_score:
            lucky, lucky_score = others[score.argmax()], score.max()

    # Se comparan con datos que ninguna de las dos búsquedas vio.
    evolved = accuracy(genomes[:config.elites], unseen).mean()
    random_search = accuracy(lucky[None], unseen)[0]
    print(f"maestra {teacher_seed}, cruce {crossover_rate}: "
          f"evolución {evolved:.3f}, azar {random_search:.3f}")
    assert evolved > random_search + 0.05


# --- El ciclo ---

def run_evolution(seed: int, generations: int = 6):
    config = GAConfig(population=20, generations=generations, elites=3)
    seen = []
    final = evolve(
        random_population(20, rng(seed)),
        lambda genomes, generation: -np.abs(genomes - 1).mean(axis=1),
        config, rng(seed + 100),
        observe=lambda generation, genomes, score: seen.append((generation, genomes, score)))
    return final, seen


def test_evolve_scores_every_generation_and_returns_the_last() -> None:
    final, seen = run_evolution(0)
    assert [generation for generation, _, _ in seen] == list(range(6))
    assert all(genomes.shape == (20, N_PARAMS) for _, genomes, _ in seen)
    assert (final == seen[-1][1]).all()
    # Con una nota sin ruido, la élite garantiza que la mejor nunca empeora.
    best = [score.max() for _, _, score in seen]
    assert best == sorted(best) and best[-1] > best[0]


def test_evolve_is_reproducible() -> None:
    assert (run_evolution(3)[0] == run_evolution(3)[0]).all()
    assert (run_evolution(3)[0] != run_evolution(4)[0]).any()
