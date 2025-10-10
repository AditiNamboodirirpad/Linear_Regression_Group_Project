"""Grouped vs. standard LASSO coefficient paths."""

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


def build_coef_path_figure(
    lambda_values: Sequence[float],
    lasso_coefs: Sequence[Sequence[float]],
    grouped_coefs: Sequence[Sequence[float]],
    feature_names: Sequence[str],
    groups: Sequence[int] | None = None,
) -> go.Figure:
    """Return a grouped-vs-standard LASSO coefficient comparison."""

    lambdas = np.asarray(list(lambda_values), dtype=float)
    features = list(feature_names)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.12,
        subplot_titles=("LASSO", "Grouped LASSO"),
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
    grouped_color = "#ff7f50"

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
                y=grouped_coefs[idx],
                marker_color=grouped_color,
                visible=visible,
                name="Grouped LASSO",
            ),
            row=1,
            col=2,
        )

    _apply_slider(fig, lambdas, lasso_coefs, grouped_coefs)

    if groups is not None:
        _annotate_groups(fig, features, groups)

    return fig


def _apply_slider(
    fig: go.Figure,
    lambda_values: np.ndarray,
    lasso_coefs: Sequence[Sequence[float]],
    grouped_coefs: Sequence[Sequence[float]],
) -> None:
    steps = []
    for idx, lam in enumerate(lambda_values):
        lasso_vals = np.asarray(lasso_coefs[idx])
        grouped_vals = np.asarray(grouped_coefs[idx])
        lasso_nonzero = int((np.abs(lasso_vals) > 1e-4).sum())
        grouped_nonzero = int((np.abs(grouped_vals) > 1e-4).sum())

        step = dict(
            method="update",
            args=[
                {"visible": [False] * len(fig.data)},
                {
                    "title": f"λ = {lam:.4f} | LASSO: {lasso_nonzero} active | Grouped: {grouped_nonzero} active",
                },
            ],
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


def _annotate_groups(fig: go.Figure, feature_labels: Sequence[str], groups: Sequence[int]) -> None:
    groups = np.asarray(groups)
    lines = []
    for group_id in np.unique(groups):
        members = [feature_labels[i] for i in np.where(groups == group_id)[0]]
        lines.append(f"Group {group_id}: " + ", ".join(members))

    fig.add_annotation(
        text="<b>Groups:</b> " + " | ".join(lines),
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.4,
        showarrow=False,
        font=dict(size=10),
        align="center",
        xanchor="center",
    )


if __name__ == "__main__":
    mock_lambdas = np.logspace(-3, 0, 5)
    mock_lasso = np.random.randn(5, 4)
    mock_grouped = np.random.randn(5, 4) * 0.8
    build_coef_path_figure(
        mock_lambdas,
        mock_lasso,
        mock_grouped,
        ["Age", "Income", "Region", "Job"],
        groups=[0, 1, 2, 2],
    ).show()
