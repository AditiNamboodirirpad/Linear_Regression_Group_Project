"""Modeling helpers for Lasso and grouped-Lasso visualizations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class GroupedSimulationResult:
    features: np.ndarray
    target: np.ndarray
    feature_names: list[str]
    groups: np.ndarray
    true_coefs: np.ndarray


def simulate_grouped_regression(
    n_samples: int = 200,
    *,
    random_state: int = 42,
    n_continuous: int = 3,
    categorical_group_sizes: Sequence[int] = (2, 3),
) -> GroupedSimulationResult:
    """Generate a simple dataset with continuous and grouped categorical features."""

    rng = np.random.default_rng(random_state)

    # Continuous features
    X_continuous = rng.normal(size=(n_samples, n_continuous))
    continuous_names = ["Age", "Income", "Score"][:n_continuous]

    # Categorical groups – create dummy variables for each group size
    cat_features = []
    cat_names: list[str] = []
    for idx, group_size in enumerate(categorical_group_sizes, start=1):
        levels = group_size + 1  # include dropped baseline
        encoded = rng.integers(low=0, high=levels, size=n_samples)
        dummies = np.eye(levels)[encoded][:, 1:]  # drop first level
        cat_features.append(dummies)
        base_name = f"Group{idx}"
        cat_names.extend([f"{base_name}_{i}" for i in range(1, levels)])

    if categorical_group_sizes == (2, 3):
        cat_names = [
            "Region_North",
            "Region_South",
            "Job_Manager",
            "Job_Engineer",
            "Job_Sales",
        ][:
            sum(categorical_group_sizes)
        ]

    X_categorical = np.hstack(cat_features) if cat_features else np.empty((n_samples, 0))
    features = np.hstack([X_continuous, X_categorical])

    true_coef_values = [3.0, -2.5, 0.5, 4.5, 4.2, 3.8, 3.5, 3.2]
    true_coefs = np.array(true_coef_values[: features.shape[1]])

    noise = rng.normal(scale=0.5, size=n_samples)
    target = features @ true_coefs + noise

    feature_names = continuous_names + cat_names

    # Group mapping for grouped penalty (continuous features treated individually)
    groups = np.empty(features.shape[1], dtype=int)
    for i in range(n_continuous):
        groups[i] = i
    offset = n_continuous
    group_id = n_continuous
    for size in categorical_group_sizes:
        groups[offset : offset + size] = group_id
        offset += size
        group_id += 1

    return GroupedSimulationResult(
        features=features,
        target=target,
        feature_names=feature_names,
        groups=groups,
        true_coefs=true_coefs,
    )


def compute_lasso_path(
    features: np.ndarray,
    target: np.ndarray,
    lambda_values: Iterable[float] | None = None,
    *,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Lasso across a grid of alphas and return coefficients."""

    if lambda_values is None:
        lambda_values = np.logspace(-3, 1, 50)
    lambda_array = np.asarray(list(lambda_values))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    coefs = []
    for lam in lambda_array:
        model = Lasso(alpha=lam, max_iter=max_iter)
        model.fit(X_scaled, target)
        coefs.append(model.coef_)

    return lambda_array, np.asarray(coefs)


def compute_ridge_path(
    features: np.ndarray,
    target: np.ndarray,
    lambda_values: Iterable[float] | None = None,
    *,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Ridge regression across a grid of alphas and return coefficients."""

    if lambda_values is None:
        lambda_values = np.logspace(-3, 1, 50)
    lambda_array = np.asarray(list(lambda_values))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    coefs = []
    for lam in lambda_array:
        model = Ridge(alpha=lam, max_iter=max_iter)
        model.fit(X_scaled, target)
        coefs.append(model.coef_)

    return lambda_array, np.asarray(coefs)


def apply_grouped_shrinkage(
    lasso_coefs: np.ndarray,
    groups: np.ndarray,
    lambda_values: Sequence[float],
) -> np.ndarray:
    """Mimic grouped Lasso shrinkage over precomputed Lasso coefficients."""

    grouped_coefs = []
    lambda_array = np.asarray(lambda_values)

    for idx, lam in enumerate(lambda_array):
        coef = lasso_coefs[idx].copy()
        for group_id in np.unique(groups):
            group_mask = groups == group_id
            group_vals = coef[group_mask]
            group_norm = np.linalg.norm(group_vals)
            threshold = lam * np.sqrt(group_mask.sum())

            if group_norm <= threshold or group_norm == 0:
                coef[group_mask] = 0.0
            else:
                shrinkage = 1 - threshold / group_norm
                coef[group_mask] = group_vals * shrinkage

        grouped_coefs.append(coef)

    return np.asarray(grouped_coefs)
