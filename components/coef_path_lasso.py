"""Minimal placeholder coefficient-path component."""

import plotly.express as px


def build_coef_path_figure():
    """Return a basic placeholder figure to verify wiring."""

    return px.line(
        x=[0.1, 1, 10],
        y=[0.8, 0.3, 0.1],
        labels={"x": "λ", "y": "Coefficient"},
        title="Coefficient Paths (Placeholder)",
    )
