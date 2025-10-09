"""Minimal utilities for generating synthetic regression data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimulationResult:
    features: np.ndarray
    target: np.ndarray


def simulate_regression(n_samples: int = 200, n_features: int = 5, noise: float = 0.5) -> SimulationResult:
    """Return a quick synthetic regression dataset."""

    rng = np.random.default_rng(seed=42)
    x = rng.normal(size=(n_samples, n_features))
    coefs = np.linspace(1.0, -0.5, num=n_features)
    y = x @ coefs + rng.normal(scale=noise, size=n_samples)
    return SimulationResult(features=x, target=y)
