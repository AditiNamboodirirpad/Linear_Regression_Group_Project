"""Elastic Net vs. LASSO coefficient path visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

if __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from theme import PRIMARY_COLOR  # type: ignore
else:
    from .theme import PRIMARY_COLOR


def build_elastic_vs_lasso_figure(
    lambda_values: Sequence[float],
    lasso_coefs: Sequence[Sequence[float]],
    elastic_coefs: Sequence[Sequence[float]],
    feature_names: Sequence[str],
) -> go.Figure:
    """Return a side-by-side coefficient path comparison for LASSO and Elastic Net."""

    lambdas = np.asarray(list(lambda_values), dtype=float)
    features = list(feature_names)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=("LASSO", "Elastic Net"),
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#1f242d",
        paper_bgcolor="#1f242d",
        height=600,
        showlegend=False,
        margin=dict(l=60, r=60, t=60, b=120),
    )
    fig.update_xaxes(title_text="Features", tickangle=-45, row=1, col=1)
    fig.update_xaxes(title_text="Features", tickangle=-45, row=1, col=2)
    fig.update_yaxes(title_text="Coefficient Value", row=1, col=1)
    fig.update_yaxes(title_text="Coefficient Value", row=1, col=2)

    mid_idx = len(lambdas) // 2

    for idx in range(len(lambdas)):
        visible = idx == mid_idx
        fig.add_trace(
            go.Bar(
                x=features,
                y=lasso_coefs[idx],
                marker_color=PRIMARY_COLOR,
                visible=visible,
                name="LASSO",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=features,
                y=elastic_coefs[idx],
                marker_color="#ff7f50",
                visible=visible,
                name="Elastic Net",
            ),
            row=1,
            col=2,
        )

    _apply_slider(fig, lambdas)
    return fig


def _apply_slider(fig: go.Figure, lambda_values: np.ndarray) -> None:
    steps = []
    for idx, lam in enumerate(lambda_values):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)}, {"title": f"λ = {lam:.4f}"}],
            label=f"step {idx}",
            value=idx,
        )
        step["args"][0]["visible"][idx * 2] = True
        step["args"][0]["visible"][idx * 2 + 1] = True
        steps.append(step)

    fig.update_layout(
        sliders=[
            dict(
                active=len(lambda_values) // 2,
                yanchor="top",
                y=-0.28,
                xanchor="left",
                currentvalue=dict(prefix="Lambda (λ): ", visible=True, xanchor="center"),
                pad=dict(b=10, t=80),
                len=0.9,
                x=0.05,
                steps=steps,
                activebgcolor=PRIMARY_COLOR,
                font=dict(color="#d8dee9"),
            )
        ]
    )


if __name__ == "__main__":
    import numpy as np

    mock_lambdas = np.logspace(-3, 0, 5)
    mock_lasso = np.random.randn(5, 3)
    mock_elastic = np.random.randn(5, 3) * 0.8
    build_elastic_vs_lasso_figure(
        mock_lambdas,
        mock_lasso,
        mock_elastic,
        ["Feature A", "Feature B", "Feature C"],
    ).show()
