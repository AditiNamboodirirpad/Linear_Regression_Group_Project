"""Dash application entry point."""

from __future__ import annotations

import dash
from dash import Dash, dcc, html
from dash.dependencies import Input, Output

import components
from src.simulate import simulate_regression


app: Dash = dash.Dash(__name__)
server = app.server

# Default dataset for initial render
default_simulation = simulate_regression()

app.layout = html.Div(
    children=[
        dcc.Markdown(
            """
            # Lorem Ipsum

            Lorem ipsum dolor sit amet, consectetur adipiscing elit. Morbi interdum nec
            nulla sed fermentum. Pellentesque habitant morbi tristique senectus et netus et
            malesuada fames ac turpis egestas. Praesent non turpis vitae eros viverra
            vulputate in quis metus.
            """
        ),
        html.Div(
            [
                html.Label("Number of samples"),
                dcc.Slider(
                    id="slider-samples",
                    min=50,
                    max=500,
                    step=50,
                    value=default_simulation.features.shape[0],
                    marks={i: str(i) for i in (50, 150, 250, 350, 450, 500)},
                ),
                html.Label("Number of features"),
                dcc.Slider(
                    id="slider-features",
                    min=2,
                    max=10,
                    step=1,
                    value=default_simulation.features.shape[1],
                    marks={i: str(i) for i in range(2, 11, 2)},
                ),
                html.Label("Noise level"),
                dcc.Slider(
                    id="slider-noise",
                    min=0,
                    max=2,
                    step=0.1,
                    value=0.5,
                    marks={0: "0", 1: "1", 2: "2"},
                ),
            ],
            style={"marginBottom": "24px"},
        ),
        dcc.Graph(
            id="simulation-graph",
            figure=components.build_coef_path_figure(
                default_simulation.features, default_simulation.target
            ),
        ),
    ],
    style={
        "maxWidth": "900px",
        "margin": "0 auto",
        "padding": "24px",
    },
)


@app.callback(
    Output("simulation-graph", "figure"),
    Input("slider-samples", "value"),
    Input("slider-features", "value"),
    Input("slider-noise", "value"),
)
def update_simulation_graph(n_samples: int, n_features: int, noise: float):
    result = simulate_regression(n_samples=n_samples, n_features=n_features, noise=noise)
    return components.build_coef_path_figure(result.features, result.target)


if __name__ == "__main__":
    app.run(debug=True)
