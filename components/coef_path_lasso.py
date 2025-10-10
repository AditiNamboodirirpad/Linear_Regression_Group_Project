"""Coefficient path visualization."""

from __future__ import annotations

from plotly.subplots import make_subplots
import numpy as np
import sys
from pathlib import Path
from typing import Sequence
from sklearn.linear_model import Lasso, ElasticNet


import plotly.graph_objects as go

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from .theme import PRIMARY_COLOR
except ImportError:  # pragma: no cover
    from components.theme import PRIMARY_COLOR


def build_coef_path_figure(
    lambda_values: Sequence[float],
    lasso_coefs: Sequence[Sequence[float]],
    grouped_coefs: Sequence[Sequence[float]],
    feature_names: Sequence[str],
    groups: Sequence[int] | None = None,
) -> go.Figure:
    """Create side-by-side bar charts comparing Lasso vs grouped-Lasso coefficients."""

    lambda_array = np.asarray(list(lambda_values), dtype=float)
    feature_labels = list(feature_names)

    fig = make_layout(lambda_array, feature_labels, groups)

    for idx, lam in enumerate(lambda_array):
        visible = idx == len(lambda_values) // 2
        LASSO_COLOR = "#4c8bf5"
        GROUPED_COLOR = "#ff7f50" 
        fig.add_trace(
            go.Bar(
                x=feature_labels,
                y=lasso_coefs[idx],
                marker_color=LASSO_COLOR,
                name="Lasso",
                visible=visible,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=feature_labels,
                y=grouped_coefs[idx],
                marker_color=GROUPED_COLOR,
                name="Grouped Lasso",
                visible=visible,
            ),
            row=1,
            col=2,
        )

    apply_slider(fig, lambda_array, lasso_coefs, grouped_coefs)
    return fig


def make_layout(lambda_values: np.ndarray, feature_labels: Sequence[str], groups: Sequence[int] | None) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,subplot_titles=("LASSO", "Grouped LASSO"))
    fig = fig.update_layout(template="plotly_dark")
    fig = fig.update_layout(
        title=f"λ = {lambda_values[len(lambda_values)//2]:.4f}",
        colorway=[PRIMARY_COLOR],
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
    if groups is not None:
        group_array = np.asarray(groups)
        items = []
        for group_id in np.unique(group_array):
            indices = np.where(group_array == group_id)[0]
            members = [feature_labels[i] for i in indices]
            label = f"Group {group_id}: " + ", ".join(members)
            items.append(label)

        legend_html = " | ".join(items)
        fig.add_annotation(
            text=f"<b>Groups:</b> {legend_html}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.5,
            showarrow=False,
            font=dict(size=10),
            align="center",
            xanchor="center",
        )
    return fig


def apply_slider(fig: go.Figure, lambda_values: np.ndarray, lasso_coefs, grouped_coefs) -> None:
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
                    "title": f"λ = {lam:.4f} | Lasso: {lasso_nonzero} active | Grouped: {grouped_nonzero} active",
                },
            ],
            label=f"step {idx}",
            value=idx,
        )
        step["args"][0]["visible"][idx * 2] = True
        step["args"][0]["visible"][idx * 2 + 1] = True
        steps.append(step)

    slider_color = PRIMARY_COLOR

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
                activebgcolor=slider_color,
                font=dict(color="#d8dee9"),
            )
        ]
    )



def build_elasticnet_vs_lasso(X, y, feature_names, lambda_values):
    """Interactive comparison: LASSO vs Elastic Net."""
    lasso_coefs, elastic_coefs = [], []
    for lam in lambda_values:
        l = Lasso(alpha=lam, max_iter=10000).fit(X, y)
        e = ElasticNet(alpha=lam, l1_ratio=0.5, max_iter=10000).fit(X, y)
        lasso_coefs.append(l.coef_)
        elastic_coefs.append(e.coef_)
    lasso_coefs, elastic_coefs = np.array(lasso_coefs), np.array(elastic_coefs)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["LASSO", "Elastic Net"])
    lambda_array = np.asarray(lambda_values)
    visible = [False] * (2 * len(lambda_array))

    # Initial visible step = middle λ
    mid_idx = len(lambda_array) // 2
    visible[mid_idx * 2] = True
    visible[mid_idx * 2 + 1] = True

    # Add traces
    for i, lam in enumerate(lambda_array):
        fig.add_trace(go.Bar(x=feature_names, y=lasso_coefs[i], visible=i == mid_idx,
                             marker_color=PRIMARY_COLOR, name="LASSO"), 1, 1)
        fig.add_trace(go.Bar(x=feature_names, y=elastic_coefs[i], visible=i == mid_idx,
                             marker_color="#ff7f50", name="Elastic Net"), 1, 2)

    # Slider steps
    steps = []
    for i, lam in enumerate(lambda_array):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)},
                  {"title": f"λ = {lam:.4f}"}],
            label=f"step {i}"
        )
        step["args"][0]["visible"][i * 2] = True
        step["args"][0]["visible"][i * 2 + 1] = True
        steps.append(step)

    fig.update_layout(
        sliders=[dict(
            active=mid_idx,
            steps=steps,
            x=0.05,
            len=0.9,
            pad=dict(b=10, t=80),
            currentvalue=dict(prefix="Lambda (λ): ", visible=True, xanchor="center"),
            font=dict(color="#d8dee9"),
            activebgcolor=PRIMARY_COLOR,
        )],
        template="plotly_dark",
        paper_bgcolor="#1f242d",
        plot_bgcolor="#1f242d",
        showlegend=False,
        height=600,
        title=f"λ = {lambda_array[mid_idx]:.4f}",
    )
    fig.update_xaxes(title_text="Features", tickangle=-45)
    fig.update_yaxes(title_text="Coefficient Value")
    return fig


def build_fused_lasso(X, y, feature_names, lambda_values):
    """Interactive comparison: LASSO vs Fused LASSO."""
    lasso_coefs, fused_coefs = [], []
    for lam in lambda_values:
        l = Lasso(alpha=lam, max_iter=10000).fit(X, y)
        c = l.coef_.copy()
        for j in range(1, len(c)):
            c[j] -= lam * 0.2 * (c[j] - c[j - 1])
        lasso_coefs.append(l.coef_)
        fused_coefs.append(c)
    lasso_coefs, fused_coefs = np.array(lasso_coefs), np.array(fused_coefs)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["LASSO", "Fused LASSO"])
    lambda_array = np.asarray(lambda_values)
    visible = [False] * (2 * len(lambda_array))
    mid_idx = len(lambda_array) // 2
    visible[mid_idx * 2] = True
    visible[mid_idx * 2 + 1] = True

    # Add traces
    for i, lam in enumerate(lambda_array):
        fig.add_trace(go.Bar(x=feature_names, y=lasso_coefs[i], visible=i == mid_idx,
                             marker_color=PRIMARY_COLOR, name="LASSO"), 1, 1)
        fig.add_trace(go.Bar(x=feature_names, y=fused_coefs[i], visible=i == mid_idx,
                             marker_color="#ff7f50", name="Fused LASSO"), 1, 2)

    # Slider
    steps = []
    for i, lam in enumerate(lambda_array):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)},
                  {"title": f"λ = {lam:.4f}"}],
            label=f"step {i}"
        )
        step["args"][0]["visible"][i * 2] = True
        step["args"][0]["visible"][i * 2 + 1] = True
        steps.append(step)

    fig.update_layout(
        sliders=[dict(
            active=mid_idx,
            steps=steps,
            x=0.05,
            len=0.9,
            pad=dict(b=10, t=80),
            currentvalue=dict(prefix="Lambda (λ): ", visible=True, xanchor="center"),
            font=dict(color="#d8dee9"),
            activebgcolor=PRIMARY_COLOR,
        )],
        template="plotly_dark",
        paper_bgcolor="#1f242d",
        plot_bgcolor="#1f242d",
        showlegend=False,
        height=600,
        title=f"λ = {lambda_array[mid_idx]:.4f}",
    )
    fig.update_xaxes(title_text="Features", tickangle=-45)
    fig.update_yaxes(title_text="Coefficient Value")
    return fig



if __name__ == "__main__":
    from src.modeling import simulate_grouped_regression, compute_lasso_path, apply_grouped_shrinkage
    sim = simulate_grouped_regression()
    lambdas, lasso = compute_lasso_path(sim.features, sim.target)
    grouped = apply_grouped_shrinkage(lasso, sim.groups, lambdas)
    build_coef_path_figure(lambdas, lasso, grouped, sim.feature_names, sim.groups).show()
