"""Simple visualization helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from .theme import PRIMARY_COLOR
except ImportError:
    from components.theme import PRIMARY_COLOR


def build_coef_path_figure(features: np.ndarray, target: np.ndarray) -> go.Figure:
    """Return a concise scatter preview between the first feature and target."""

    if features.ndim != 2:
        raise ValueError("features must be 2D")

    # === DATA TRACES: replace with real data (NumPy arrays, pandas Series, etc.) ===
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=features[:, 0],
            y=target,
            mode="markers",
            name="Feature 1 vs Target",
            marker=dict(color=PRIMARY_COLOR, size=9, opacity=0.85),
        )
    )

    # === LAYOUT: adjust titles, colors, annotations, etc. ===
    fig.update_layout(
        title="Synthetic Data Preview",
        xaxis_title="Feature 1",
        yaxis_title="Target",
        template="plotly_dark",
        colorway=[PRIMARY_COLOR],
        plot_bgcolor="#1f242d",
        paper_bgcolor="#1f242d",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


if __name__ == "__main__":
    # Reminder: export your new builder in components/__init__.py if needed
    try:
        from src.simulate import simulate_regression
    except ImportError:
        from simulate import simulate_regression  # Local fallback when running as script

    default = simulate_regression()
    build_coef_path_figure(default.features, default.target).show()
