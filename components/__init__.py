"""Public component exports for the Dash app."""

# Add new component builders here so app.py can import them.
from .coef_paths_grouped_vs_standard import build_coef_path_figure
from .coef_paths_elastic_vs_lasso import build_elastic_vs_lasso_figure
from .coef_paths_fused_vs_lasso import build_fused_vs_lasso_figure
from .coef_paths_ridge_vs_lasso import build_ridge_vs_lasso_figure
from .plot_outline import build_outline_figure
from .theme import PRIMARY_COLOR

__all__ = [
    "build_coef_path_figure",
    "build_elastic_vs_lasso_figure",
    "build_fused_vs_lasso_figure",
    "build_ridge_vs_lasso_figure",
    "build_outline_figure",
    "PRIMARY_COLOR",
]
