"""Dash application entry point."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, dcc

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.preprocessing import StandardScaler

import components
import src


# ===== Theme =====
DARK_THEME = dbc.themes.SLATE
PRIMARY_COLOR = "#4c8bf5"   # fixed color — don't import from components


# ===== App setup =====
app: Dash = Dash(__name__, external_stylesheets=[DARK_THEME])
server = app.server


# ===== Data simulation and coefficient paths =====
default_simulation = src.simulate_grouped_regression()
lambda_values, lasso_coefs = src.compute_lasso_path(
    default_simulation.features, default_simulation.target
)
grouped_coefs = src.apply_grouped_shrinkage(
    lasso_coefs, default_simulation.groups, lambda_values
)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(default_simulation.features)

elastic_coefs = np.array([
    ElasticNet(alpha=lam, l1_ratio=0.5, max_iter=10_000)
    .fit(scaled_features, default_simulation.target)
    .coef_
    for lam in lambda_values
])

fused_coefs = []
for lam in lambda_values:
    base = Lasso(alpha=lam, max_iter=10_000).fit(
        scaled_features, default_simulation.target
    )
    coef = base.coef_.copy()
    for idx in range(1, len(coef)):
        coef[idx] -= lam * 0.2 * (coef[idx] - coef[idx - 1])
    fused_coefs.append(coef)
fused_coefs = np.asarray(fused_coefs)


# ===== Build figures =====
coef_path_figure = components.build_coef_path_figure(
    lambda_values,
    lasso_coefs,
    grouped_coefs,
    default_simulation.feature_names,
    default_simulation.groups,
)

elastic_fig = components.build_elastic_vs_lasso_figure(
    lambda_values,
    lasso_coefs,
    elastic_coefs,
    default_simulation.feature_names,
)

fused_fig = components.build_fused_vs_lasso_figure(
    lambda_values,
    lasso_coefs,
    fused_coefs,
    default_simulation.feature_names,
)


# ===== Markdown sections =====
INTRO_MARKDOWN_1 = r"""
# Why Regularization Matters

When we build models with lots of features, not all of them truly help.  
Some add noise or overlap with existing information.  
If we include everything, the model can memorize training data instead of learning real patterns.

**Regularization** adds a penalty for relying too much on any one feature.  
It simplifies the model, reduces overfitting, and makes predictions more reliable.

---

## Understanding Grouped LASSO

Suppose we predict customer behaviour using features like `Age`, `Income`, `Score`, and categorical variables such as `Region` and `Job Type`.

**Classic LASSO** might keep `Region_North` but drop `Region_South`, or pick random dummy variables from `Job_Manager`, `Job_Engineer`, and `Job_Sales`.  
This creates inconsistent models that don’t make conceptual sense.

**Grouped LASSO** fixes this:  
it keeps or removes *entire groups* of related dummy variables together.

### The Idea

$$
\min_{\beta}
\Bigg[
\text{prediction error}
\;+\;
\lambda \sum_{g=1}^{G} w_g \, \|\beta_g\|_2
\Bigg]
$$

Each group $g$ (like all dummy variables for "Job Type") either stays or is removed as a whole.

---

### Benefits

- Keeps business logic intact — e.g., “Does Job Type matter?” instead of “Does Job_Manager matter?”
- Reduces noise by focusing on entire feature groups.
- Improves interpretability and generalization.

---

### The Math

**Standard Regression:**

$$
y = X\beta + \epsilon
$$

**LASSO:**

$$
\min_{\beta}
\Bigg[
\frac{1}{2n}\|y - X\beta\|_2^2
+\lambda \sum_{j=1}^p |\beta_j|
\Bigg]
$$

**Grouped LASSO:**

$$
\min_{\beta}
\Bigg[
\frac{1}{2n}\|y - X\beta\|_2^2
+\lambda \sum_{g=1}^{G} w_g \|\beta_g\|_2
\Bigg]
$$
"""

INTRO_MARKDOWN_2 = rf"""
## Extending the Idea: Elastic Net and Fused LASSO

We saw how **LASSO** shrinks coefficients to zero, and how **Grouped LASSO** forces whole predictor groups to stay or drop together.  
But there are still two more important variants of regularization that fix different weaknesses — **Elastic Net** and **Fused LASSO**.

---

### Ridge Regression (L2 Regularization)

Ridge penalizes **squared** coefficients:

$$
\min_{{\beta}}
\Bigg[
\text{{prediction error}}
+\lambda \sum_{{j=1}}^{{p}} \beta_j^2
\Bigg]
$$

- Keeps correlated predictors (like Age & Income) together  
- Shrinks their effects but never sets them exactly to zero  
- Produces stable models but doesn’t simplify feature selection  

So Ridge provides **stability** but not **sparsity** — all coefficients stay in the model, just smaller.

---

### The Solution: Elastic Net — Balancing L1 and L2 Penalties

Elastic Net combines the strengths of **LASSO (L1)** and **Ridge (L2)**:

$$
\min_{{\beta}}
\Bigg[
\text{{prediction error}}
+\lambda_1 \sum_{{j=1}}^{{p}} |\beta_j|
+\lambda_2 \sum_{{j=1}}^{{p}} \beta_j^2
\Bigg]
$$

- **LASSO** drops unimportant predictors (feature selection)  
- **Ridge** stabilizes correlated predictors (grouped shrinkage)  
- Together, Elastic Net keeps correlated features with smaller, more consistent coefficients  

#### Example:
For correlated predictors like *Age*, *Income*, and *Score*, Elastic Net avoids randomly dropping one (as LASSO might) and instead keeps them together — ensuring more stable results across datasets.

---

### The Solution: Fused LASSO

When predictors are ordered (e.g., age groups, time periods, spatial locations), we expect their coefficients to vary *smoothly*.

**Fused LASSO** adds a **difference penalty** between neighbouring coefficients:

$$
\min_{{\beta}}
\Bigg[
\text{{prediction error}}
+\lambda_1 \sum_{{j=1}}^{{p}} |\beta_j|
+\lambda_2 \sum_{{j=2}}^{{p}} |\beta_j - \beta_{{j-1}}|
\Bigg]
$$

This enforces smooth transitions while still performing variable selection.

- $\lambda_1$ removes unimportant features.  
- $\lambda_2$ keeps neighbouring coefficients close together when their effects are similar.  
- The result is **piecewise-smooth** behavior — stable regions with sharp changes only where truly necessary.

---

### Summary of All Four Methods

Each regularization method builds on the previous one:

<table style="width:100%; border-collapse: collapse; border: 1px solid #777;">
  <tr style="background-color:#2f3640; color:#00aaff;">
    <th style="border: 1px solid #777; padding: 8px;">Method</th>
    <th style="border: 1px solid #777; padding: 8px;">Penalty Type</th>
    <th style="border: 1px solid #777; padding: 8px;">What It Does Best</th>
  </tr>
  <tr>
    <td style="border: 1px solid #777; padding: 8px;">Linear Regression</td>
    <td style="border: 1px solid #777; padding: 8px;">None</td>
    <td style="border: 1px solid #777; padding: 8px;">Fits all coefficients freely — prone to overfitting.</td>
  </tr>
  <tr>
    <td style="border: 1px solid #777; padding: 8px;">LASSO</td>
    <td style="border: 1px solid #777; padding: 8px;">L1</td>
    <td style="border: 1px solid #777; padding: 8px;">Selects the most important features by shrinking some coefficients to zero.</td>
  </tr>
  <tr>
    <td style="border: 1px solid #777; padding: 8px;">Grouped LASSO</td>
    <td style="border: 1px solid #777; padding: 8px;">L1 + L2 (by group)</td>
    <td style="border: 1px solid #777; padding: 8px;">Keeps or removes whole groups of related variables together.</td>
  </tr>
  <tr>
    <td style="border: 1px solid #777; padding: 8px;">Elastic Net</td>
    <td style="border: 1px solid #777; padding: 8px;">L1 + L2 (combined)</td>
    <td style="border: 1px solid #777; padding: 8px;">Handles correlated predictors by blending LASSO and Ridge.</td>
  </tr>
  <tr>
    <td style="border: 1px solid #777; padding: 8px;">Fused LASSO</td>
    <td style="border: 1px solid #777; padding: 8px;">L1 + Difference penalty</td>
    <td style="border: 1px solid #777; padding: 8px;">Encourages neighboring coefficients to stay similar, creating smoother transitions.</td>
  </tr>
</table>

Together, these techniques show that <b>regularization isn’t just about shrinking coefficients</b> —  
it’s about adding <i>structure</i>, <i>stability</i>, and <i>interpretability</i> to our models.
"""



DATASET_SUMMARY = r"""
### Dataset Snapshot

- **Samples:** 200  
- **Features:** 8 (`Age`, `Income`, `Score`, plus Region and Job Type dummies)  
- **Groups:** continuous features stand alone; Region (`Region_North`, `Region_South`) form one group; Job Type (`Job_Manager`, `Job_Engineer`, `Job_Sales`) form another  
- **True signal:** categorical groups share large coefficients  
- Use the slider in the first figure to see how standard and grouped penalties differ as λ increases
"""


# ===== Layout =====
app.layout = dbc.Container(
    children=[
        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    INTRO_MARKDOWN_1,
                    mathjax=True,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        dbc.Card(
            dbc.CardBody(dcc.Graph(id="simulation-graph", figure=coef_path_figure)),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    DATASET_SUMMARY,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    INTRO_MARKDOWN_2,
                    mathjax=True,
                    dangerously_allow_html=True,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        dbc.Card(
            dbc.CardBody(dcc.Graph(id="elastic-graph", figure=elastic_fig)),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        dbc.Card(
            dbc.CardBody(dcc.Graph(id="fused-graph", figure=fused_fig)),
            className="shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
    ],
    style={
        "maxWidth": "960px",
        "marginTop": "32px",
        "marginBottom": "32px",
        "fontFamily": "'Inter', 'Segoe UI', sans-serif",
        "color": "#ffffff",
        "backgroundColor": "#1f242d",
        "padding": "32px",
        "borderRadius": "12px",
        "boxShadow": "0 8px 24px rgba(0, 0, 0, 0.35)",
    },
    fluid=True,
)


# ===== Run App =====
if __name__ == "__main__":
    app.run(debug=True)
