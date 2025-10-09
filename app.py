"""Dash application entry point."""

from __future__ import annotations

import dash
from dash import Dash, dcc, html

from components import build_coef_path_figure


app: Dash = dash.Dash(__name__)
server = app.server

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
        dcc.Graph(figure=build_coef_path_figure()),
    ]
)


if __name__ == "__main__":
    app.run(debug=True)

