"""Ridge vs. LASSO coefficient paths."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parent))
    from theme import PRIMARY_COLOR  # type: ignore
else:
    from .theme import PRIMARY_COLOR


def build_ridge_vs_lasso_figure(
    lambda_values: Sequence[float],
    lasso_coefs: Sequence[Sequence[float]],
    ridge_coefs: Sequence[Sequence[float]],
    feature_names: Sequence[str],
) -> go.Figure:
    """Return a LASSO vs Ridge coefficient comparison."""

    lambdas = np.asarray(list(lambda_values), dtype=float)
    features = list(feature_names)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=("LASSO", "Ridge"),
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#1f242d",
        paper_bgcolor="#1f242d",
        height=600,
        showlegend=False,
        margin=dict(l=60, r=60, t=60, b=140),
    )
    fig.update_xaxes(title_text="Features", tickangle=-45, row=1, col=1)
    fig.update_xaxes(title_text="Features", tickangle=-45, row=1, col=2)
    fig.update_yaxes(title_text="Coefficient Value", row=1, col=1)
    fig.update_yaxes(title_text="Coefficient Value", row=1, col=2)

    mid_idx = len(lambdas) // 2
    lasso_color = PRIMARY_COLOR
    ridge_color = "#ff7f50"

    for idx in range(len(lambdas)):
        visible = idx == mid_idx
        fig.add_trace(
            go.Bar(
                x=features,
                y=lasso_coefs[idx],
                marker_color=lasso_color,
                visible=visible,
                name="LASSO",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=features,
                y=ridge_coefs[idx],
                marker_color=ridge_color,
                visible=visible,
                name="Ridge",
            ),
            row=1,
            col=2,
        )

    _apply_slider(fig, lambdas)
    return fig


def _apply_slider(fig: go.Figure, lambda_values: np.ndarray) -> None:
    """Attach working lambda slider to Ridge vs LASSO figure (Dash-safe)."""
    steps = []
    n_traces = len(fig.data)
    n_lambdas = len(lambda_values)

    # Each lambda controls two bars (LASSO + Ridge)
    for i, lam in enumerate(lambda_values):
        visible = [False] * n_traces
        if i * 2 < n_traces:
            visible[i * 2] = True
        if i * 2 + 1 < n_traces:
            visible[i * 2 + 1] = True

        steps.append({
            "method": "update",
            "args": [{"visible": visible},
                     {"title": {"text": f"λ = {lam:.4f}"}}],
            "label": f"step {i}"
        })

    fig.update_layout(
        sliders=[{
            "active": n_lambdas // 2,
            "steps": steps,
            "currentvalue": {
                "prefix": "Lambda (λ): ",
                "font": {"color": "#d8dee9", "size": 14},
            },
            "pad": {"b": 10, "t": 80},
            "len": 0.9,
            "x": 0.05,
            "y": -0.25,
        }],
        transition={"duration": 0},        # keeps slider interactive in Dash
        uirevision=True                    # prevents Dash from freezing figure state
    )
