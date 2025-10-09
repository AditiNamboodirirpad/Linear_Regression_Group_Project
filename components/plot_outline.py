"""Skeleton Plotly component: copy and fill the marked sections."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from .theme import PRIMARY_COLOR
except ImportError:  # Running as script
    from components.theme import PRIMARY_COLOR



# Rename this builder to match your chart.
def build_outline_figure(
    title: str = "Plot Title",
    x_label: str = "X Axis",
    y_label: str = "Y Axis",
) -> go.Figure:
    """Return a minimal figure ready for teammates to extend."""

    # === DATA TRACES: replace with real data (NumPy arrays, pandas Series, etc.) ===
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines+markers",
            name="Placeholder",
            marker=dict(color=PRIMARY_COLOR),
        )
    )

    # === LAYOUT: adjust titles, colors, annotations, etc. ===
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_dark",
        colorway=[PRIMARY_COLOR],
        plot_bgcolor="#1f242d",
        paper_bgcolor="#1f242d",
    )
    return fig


if __name__ == "__main__":
    # Reminder: export your new builder in components/__init__.py
    build_outline_figure().show()
