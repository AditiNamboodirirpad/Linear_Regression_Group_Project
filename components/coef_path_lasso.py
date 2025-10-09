"""Simple visualization helpers."""

from __future__ import annotations

import numpy as np
import plotly.express as px


def build_coef_path_figure(features: np.ndarray, target: np.ndarray):
    """Return a concise scatter preview between the first feature and target."""

    if features.ndim != 2:
        raise ValueError("features must be 2D")

    x = features[:, 0]
    return px.scatter(
        x=x,
        y=target,
        labels={"x": "Feature 1", "y": "Target"},
        title="Synthetic Data Preview",
    )
