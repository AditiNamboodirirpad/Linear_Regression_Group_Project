"""Public exports for the src package."""

from .simulate import simulate_regression
from .modeling import (
    GroupedSimulationResult,
    apply_grouped_shrinkage,
    compute_lasso_path,
    compute_ridge_path,
    simulate_grouped_regression,
)

__all__ = [
    "simulate_regression",
    "simulate_grouped_regression",
    "GroupedSimulationResult",
    "compute_ridge_path",
    "compute_lasso_path",
    "apply_grouped_shrinkage",
]
