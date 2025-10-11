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

ridge_lambda_values, ridge_coefs = src.compute_ridge_path(
    default_simulation.features,
    default_simulation.target,
    lambda_values,
)


# ===== Build figures =====
coef_path_figure = components.build_coef_path_figure(
    lambda_values,
    lasso_coefs,
    grouped_coefs,
    default_simulation.feature_names,
    default_simulation.groups,
)
ridge_fig = components.build_ridge_vs_lasso_figure(
    ridge_lambda_values,
    lasso_coefs,
    ridge_coefs,
    default_simulation.feature_names,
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
INTRO_MARKDOWN = r"""
# Why Regularization Matters

When we build models with lots of features not all of them truly help, some add noise, others overlap with information we already have. If we include everything the model can start memorizing the training data instead of learning real patterns, which makes it perform poorly on new data.

**Regularization** helps prevent that. It adds a small penalty to the model for relying too heavily on any one feature. This keeps things simple, balanced, and more reliable when predicting unseen data.

---

## Understanding Grouped LASSO: A Practical Guide

Let us imagine building a model to predict customer behavior. And there are several features like Age, Income, Score, plus categorical variables like Region (North and South) and Job Type (Manager, Engineer, Sales). 

Classic **LASSO** applies a penalty that forces some regression coefficients to become exactly zero. And sometimes it picks individual features. For example, when dealing with dummy variables, it might keep Region_North but drop Region_South, or include Job_Manager while excluding Job_Engineer and Job_Sales. That's often messy because these dummy variables belong together as a group representing a single categorical feature.

**Grouped LASSO** fixes this. It's a type of regularized regression that either keeps or removes entire groups of related variables at once and improves interpretability.

Let's see how this works from the beginning.
"""

STARTING_POINT = r"""
## Starting Point: Basic Linear Regression

For the above example let us create the regression equation:

$$
y = \beta_0 + \beta_1(\text{Age}) + \beta_2(\text{Income}) + \beta_3(\text{Score}) + \dots + \epsilon
$$

Each β (beta) tells us how much the outcome changes when that feature increases by one unit, holding everything else constant. 

Simple Linear Regression just tries to fit the data as closely as possible. Every single feature stays in the model, it does not automatically drop unhelpful predictors even if they don't contribute to the model. When we use categorical variables like Region and Job Type, which creates multiple dummy variables, the model can become:

- Overfitted: It performs better on training data and does poorly on test data.
- Messy: The model becomes hard to interpret with too many noisy coefficients.

We need a way to automatically select only the most important features.

## The Solution: Grouped LASSO

Grouped LASSO changes the penalty to work on entire categorical predictor variable:

$$
\min_{\beta} \Bigg[\, \text{prediction error} \;+\; 
\lambda \sum_{g=1}^{G} w_{g}\,\|\beta_{g}\|_{2} \,\Bigg]
$$

Here either all variables in a group stay, or the entire group's coefficients shrink to zero.

For the customer behavior model:
- If Region matters, Grouped LASSO keeps both Region_North and Region_South
- If Job Type matters, it keeps all three: Job_Manager, Job_Engineer, and Job_Sales
- If a feature group isn't helpful, the whole block drops at once

Breaking down the formula:
- λ controls regularization strength (higher λ = more aggressive dropping)
- w_g is a weight (√(group size)), to account for different group sizes
- The penalty uses L2 norm within each group and L1 norm across groups

This means that if one variable in a group tries to have a large effect, the whole group shares the penalty i.e. groups “compete” with each other to be in the model, but the variables within each group “work together” instead of fighting against one another.

---

## How it helps

- Can clearly say Region matters or Region doesn't matter instead of Region_North matters but Region_South doesn't.
- It helps improve generalization because the model focuses on entire groups of information instead of random noise.



## The Full Mathematical Picture



**Standard Regression:**
$$
y = X\beta + \epsilon
$$

**LASSO:**
$$
\min_{\beta} \Bigg[
\frac{1}{2n} \, \|y - X\beta\|_{2}^{2}
\;+\;
\lambda \sum_{j=1}^{p} |\beta_{j}|
\Bigg]
$$

**Grouped LASSO** (with features divided into G groups):
$$
\min_{\beta} \Bigg[
\frac{1}{2n} \, \|y - X\beta\|_{2}^{2}
\;+\;
\lambda \sum_{g=1}^{G} w_{g} \, \|\beta_{g}\|_{2}
\Bigg]
$$

"""

RIDGE_DETOUR = r"""
## A Quick Detour: Understanding Ridge Regression

Ridge Regression (L2 Regularization) also punishes large coefficients but instead of using absolute values like LASSO did, it squares them:

$$
\min_{\beta} \Bigg[\, \text{prediction error} \;+\; \lambda \sum_{j=1}^{p} \beta_{j}^{2} \,\Bigg]
$$

- Again, λ term dislikes large coefficients.  
- But unlike LASSO, Ridge never sets coefficients to zero.  
- Instead, what it does is shrink them toward smaller values and spread influence across all predictors.

So, for our customer behavior model, if both Age and Income are important but somewhat correlated, Ridge will keep both but make their effects smaller.
"""

ELASTIC_START = r"""
This makes Ridge useful when:
- There are many correlated features.  
- Stable predictions are preferred over feature selection.

However, Ridge keeps all predictors and will **never** set any coefficient to zero.  
That means it doesn’t simplify the model — it only stabilizes it.

Where **LASSO** falls short is that it zeroes out coefficients — great for feature selection,  
but when predictors are highly correlated (like Age and Income), it randomly drops one even if it’s informative.  
This makes the model unstable.

So what if we want both stability *and* selection?

#### The Solution: Elastic Net, Balancing L1 and L2 Penalties

Elastic Net combines the strengths of both LASSO (l1) and Ridge Regression (L2), balancing feature selection and stability. Here you can see it has an absolute term and a squared term.

$$
\min_{\beta} \Bigg[
\, \text{prediction error}
\;+\;
\lambda_1 \sum_{j=1}^{p} |\beta_{j}|
\;+\;
\lambda_2 \sum_{j=1}^{p} \beta_{j}^{2}
\,\Bigg]
$$


For our customer behavior model with Age, Income, Score, Region, and Job Type:

- LASSO (L1) might sometimes keep Age but drop Income if they are correlated.
- Ridge (L2) would keep both but make their effects smaller.
- Elastic Net does both, it keeps correlated variables together but still shrinks or removes unhelpful ones.

Breaking down the formula:

- λ₁ controls the LASSO part (feature selection).
- λ₂ controls the Ridge part (stabilizing correlated predictors).
 
What this means is that when two predictors like Age and Income share the same information, Elastic Net doesn’t randomly drop one of them ,instead it lets both stay but with smaller and more stable coefficients.

It is widely used in genomics, finance, and text analysis where predictors often overlap.
---
"""

FUSED_START = r"""
## The Need for Fused LASSO

We saw how LASSO and Elastic Net can handle redundant or correlated predictors by shrinking or dropping them.
But what if our predictors are ordered, like Age, time periods, or spatial locations. We expect their effects to change smoothly rather than jump around!

For example again in our customer behavior model, suppose we split Age into groups:

- 20–30
- 30–40
- 40–50
- 50–60

As customers age their spending usually shifts little by little not with sudden jumps from one age group to the next.

LASSO and Elastic Net treat each variable independently so their coefficients can jump randomly from one age group to another even when the groups are next to each other.

That’s where Fused LASSO comes in!

It not only performs feature selection like how LASSO does but also penalizes large jumps between neighboring coefficients. This makes sure there is a smooth transition across ordered predictors.

### The Solution: Fused LASSO

As we said before, Fused LASSO combines two ideas:

- Feature selection like LASSO —> by shrinking some coefficients to zero.
- Smoothness —> by penalizing large jumps between neighboring coefficients.

$$
\min_{\beta} \Bigg[
\text{prediction error}
\;+\;
\lambda_1 \sum_{j=1}^{p} |\beta_{j}|
\;+\;
\lambda_2 \sum_{j=2}^{p} |\beta_{j} - \beta_{j-1}|
\Bigg]
$$

For our Age example:
- If neighboring age groups behave similarly (30–40 and 40–50), Fused LASSO will give them almost the same coefficient.
- Only when a group actually behaves differently,for example customers over 60, it will allow a clear change.

Breaking down the formula:
- λ₁ -> removes features that don’t add much value to the model.
- λ₂ -> keeps neighboring coefficients close together when their effects are similar. This makes the changes between them smoother.
"""

SUMMARY = r"""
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

REFERENCES = r"""
### References
1. Yuan & Lin (2006), “Model selection and estimation in regression with grouped variables” — [paper PDF](https://www.columbia.edu/~my2550/papers/glasso.final.pdf)

2. Tibshirani (1996), “Regression shrinkage and selection via the LASSO” — [paper PDF](https://webdoc.agsci.colostate.edu/koontz/arec-econ535/papers/Tibshirani%20%28JRSS-B%201996%29.pdf)
"""

# ===== Layout =====
app.layout = dbc.Container(
    children=[
        # Intro
        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    INTRO_MARKDOWN,
                    mathjax=True,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        # Lasso
        dbc.Card(
            dbc.CardBody(
                [
                    dcc.Markdown(
                        STARTING_POINT,
                        mathjax=True,
                        style={"color": "#ffffff"},
                    ),
                    dcc.Graph(id="simulation-graph", figure=coef_path_figure),
                    dcc.Markdown(
                        DATASET_SUMMARY,
                        style={"color": "#ffffff"},
                    )
                ],
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "16px",
                },
            ),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        # Ridge
        dbc.Card(
            dbc.CardBody(
                [
                    dcc.Markdown(
                        RIDGE_DETOUR,
                        mathjax=True,
                        dangerously_allow_html=True,
                        style={"color": "#ffffff"},
                    ),
                    dcc.Graph(id="ridge-graph", figure=ridge_fig)
                ],
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "16px",
                },
            ),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        # Elastic
        dbc.Card(
            dbc.CardBody(
                [
                    dcc.Markdown(
                        ELASTIC_START,
                        mathjax=True,
                        dangerously_allow_html=True,
                        style={"color": "#ffffff"},
                    ),
                    dcc.Graph(id="elastic-graph", figure=elastic_fig)
                ],
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "16px",
                },
            ),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        # Fused
        dbc.Card(
            dbc.CardBody(
                [
                    dcc.Markdown(
                        FUSED_START,
                        mathjax=True,
                        dangerously_allow_html=True,
                        style={"color": "#ffffff"},
                    ),
                    dcc.Graph(id="fused-graph", figure=fused_fig)
                ],
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "16px",
                },
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        # Summary
        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    SUMMARY,
                    mathjax=True,
                    dangerously_allow_html=True,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),

        # References
        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    REFERENCES,
                    mathjax=True,
                    dangerously_allow_html=True,
                    style={"color": "#ffffff"},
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
