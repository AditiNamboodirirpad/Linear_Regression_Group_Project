"""Dash application entry point."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html

import components
import src

DARK_THEME = dbc.themes.SLATE
PRIMARY_COLOR = "#4c8bf5"


app: Dash = Dash(__name__, external_stylesheets=[DARK_THEME])
server = app.server

# Default dataset for initial render
default_simulation = src.simulate_regression()

app.layout = dbc.Container(
    children=[
        html.Div(
            dcc.Markdown(
                """
                # Lorem Ipsum

                Lorem ipsum dolor sit amet, consectetur adipiscing elit. Morbi interdum nec
                nulla sed fermentum. Pellentesque habitant morbi tristique senectus et netus et
                malesuada fames ac turpis egestas. Praesent non turpis vitae eros viverra
                vulputate in quis metus.
                """
            ),
            style={"marginBottom": "24px"},
        ),
        dbc.Card(
            dbc.CardBody(
                [
                    html.Label("Number of samples", className="text-muted"),
                    dcc.Slider(
                        id="slider-samples",
                        min=50,
                        max=500,
                        step=50,
                        value=default_simulation.features.shape[0],
                        marks={i: str(i) for i in (50, 150, 250, 350, 450, 500)},
                        className="mb-3",
                    ),
                    html.Label("Number of features", className="text-muted"),
                    dcc.Slider(
                        id="slider-features",
                        min=2,
                        max=10,
                        step=1,
                        value=default_simulation.features.shape[1],
                        marks={i: str(i) for i in range(2, 11, 2)},
                        className="mb-3",
                    ),
                    html.Label("Noise level", className="text-muted"),
                    dcc.Slider(
                        id="slider-noise",
                        min=0,
                        max=2,
                        step=0.1,
                        value=0.5,
                        marks={0: "0", 1: "1", 2: "2"},
                        className="mb-1",
                    ),
                ]
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
        dbc.Card(
            dbc.CardBody(
                dcc.Graph(
                    id="simulation-graph",
                    figure=components.build_coef_path_figure(
                        default_simulation.features, default_simulation.target
                    ),
                )
            ),
            className="shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
    ],
    style={
        "maxWidth": "960px",
        "marginTop": "32px",
        "marginBottom": "32px",
        "fontFamily": "'Inter', 'Segoe UI', sans-serif",
        "color": "#f5f5f5",
        "backgroundColor": "#1f242d",
        "padding": "32px",
        "borderRadius": "12px",
        "boxShadow": "0 8px 24px rgba(0, 0, 0, 0.35)",
    },
    fluid=True,
)


@app.callback(
    Output("simulation-graph", "figure"),
    Input("slider-samples", "value"),
    Input("slider-features", "value"),
    Input("slider-noise", "value"),
)
def update_simulation_graph(n_samples: int, n_features: int, noise: float):
    result = src.simulate_regression(n_samples=n_samples, n_features=n_features, noise=noise)
    return components.build_coef_path_figure(result.features, result.target)


if __name__ == "__main__":
    app.run(debug=True)
