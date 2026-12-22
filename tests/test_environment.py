"""Tests de la Fase 0: el paquete se importa y el azar es reproducible."""

import numpy as np

import neuroevo


def test_package_is_importable() -> None:
    """El paquete está instalado y expone su versión."""
    assert neuroevo.__version__ == "0.1.0"


def test_same_seed_gives_same_numbers() -> None:
    """Misma semilla, mismos números; otra semilla, números distintos."""
    first = np.random.default_rng(42).normal(size=5)
    second = np.random.default_rng(42).normal(size=5)
    other = np.random.default_rng(43).normal(size=5)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
