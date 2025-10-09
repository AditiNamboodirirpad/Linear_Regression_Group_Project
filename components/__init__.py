"""Public component exports for the Dash app."""

# Add new component builders here so app.py can import them.
from .coef_path_lasso import build_coef_path_figure
from .plot_outline import build_outline_figure
from .theme import PRIMARY_COLOR

__all__ = ["build_coef_path_figure", "build_outline_figure", "PRIMARY_COLOR"]
