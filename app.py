"""Dash application entry point."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, dcc, html

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.preprocessing import StandardScaler

import components
import src


DARK_THEME = dbc.themes.SLATE



app: Dash = Dash(__name__, external_stylesheets=[DARK_THEME])
server = app.server

# Default dataset and coefficient paths
default_simulation = src.simulate_grouped_regression()
lambda_values, lasso_coefs = src.compute_lasso_path(
    default_simulation.features, default_simulation.target
)
grouped_coefs = src.apply_grouped_shrinkage(
    lasso_coefs, default_simulation.groups, lambda_values
)
scaler = StandardScaler()
scaled_features = scaler.fit_transform(default_simulation.features)

elastic_coefs = np.array(
    [
        ElasticNet(alpha=lam, l1_ratio=0.5, max_iter=10_000)
        .fit(scaled_features, default_simulation.target)
        .coef_
        for lam in lambda_values
    ]
)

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


INTRO_MARKDOWN_1 = r"""# Understanding Grouped Lasso: A Practical Guide

Let us imagine building a model to predict customer behavior. And there are several features like Age, Income, Score, plus categorical variables like Region (North and South) and Job Type (Manager, Engineer, Sales).

Classic Lasso applies a penalty that forces some regression coefficients to become exactly zero. And sometimes it picks individual features. For example, when dealing with dummy variables, it might keep Region_North but drop Region_South, or include Job_Manager while excluding Job_Engineer and Job_Sales. That's often messy because these dummy variables belong together as a group representing a single categorical feature.

**Grouped Lasso** fixes this. It's a type of regularized regression that either keeps or removes entire groups of related variables at once and improves interpretability.

Let's see how this works from the beginning.

### Starting Point: Basic Linear Regression

For the above example let us create the regression equation:

$$
y = \\beta_0 + \\beta_1(\\text{Age}) + \\beta_2(\\text{Income}) + \\beta_3(\\text{Score}) + \\dots + \\epsilon
$$

Each β (beta) tells us how much the outcome changes when that feature increases by one unit, holding everything else constant.

Simple Linear Regression just tries to fit the data as closely as possible. Every single feature stays in the model, it does not automatically drop unhelpful predictors even if they don't contribute to the model. When we use categorical variables like Region and Job Type, which creates multiple dummy variables, the model can become:

- Overfitted: It performs better on training data and does poorly on test data.
- Messy: The model becomes hard to interpret with too many noisy coefficients.

We need a way to automatically select only the most important features.

### Enter Lasso: Automatic Feature Selection

**Lasso (Least Absolute Shrinkage and Selection Operator)** adds a penalty on coefficient size:

$$
\\min_{\\beta} \\Bigg[\, \\text{prediction error} \;+\; \\lambda \\sum_{j=1}^{p} |\\beta_{j}| \\,\\Bigg]
$$

- The penalty term λ dislikes large coefficients.
- As λ increases, some coefficients shrink all the way to zero.
- A coefficient at zero means that predictor gets removed from the model.

Lasso doesn't just fit the data like in SLR. It automatically drops unhelpful predictors.

But there's a problem. After encoding the Job Type into dummy variables: Job_Manager, Job_Engineer, Job_Sales. All three tells us the same thing: What the job type is.

Regular Lasso might keep couple of the dummy variables and drop couple of them. Eg: Keep Job_Manager, drop Job_Engineer, and keep Job_Sales. This becomes confusing. We are sort of using job information but not in a logical way. Either all job types matter as a whole or it doesn't. Cherry-picking individual dummy variables doesn't make conceptual sense.

### The Solution: Grouped Lasso

Grouped Lasso changes the penalty to work on entire categorical predictor variable:

$$
\\min_{\\beta} \\Bigg[\, \\text{prediction error} \;+\;
\\lambda \\sum_{g=1}^{G} w_{g}\\,\\|\\beta_{g}\\|_{2} \\,\\Bigg]
$$

Here either all variables in a group stay, or the entire group's coefficients shrink to zero.

For the customer behavior model:
- If Region matters, Grouped Lasso keeps both Region_North and Region_South
- If Job Type matters, it keeps all three: Job_Manager, Job_Engineer, and Job_Sales
- If a feature group isn't helpful, the whole block drops at once

Breaking down the formula:
- λ controls regularization strength (higher λ = more aggressive dropping)
- w_g is a weight (√(group size)), to account for different group sizes
- The penalty uses L2 norm within each group and L1 norm across groups

This means that if one variable in a group tries to have a large effect, the whole group shares the penalty i.e. groups “compete” with each other to be in the model, but the variables within each group “work together” instead of fighting against one another.

### How it helps

- Can clearly say Region matters or Region doesn't matter instead of Region_North matters but Region_South doesn't.
- It helps improve generalization because the model focuses on entire groups of information instead of random noise.

## The Full Mathematical Picture



**Standard Regression:**
$$
y = X\\beta + \\epsilon
$$

**Lasso:**
$$
\\min_{\\beta} \\Bigg[
\\frac{1}{2n} \\, \\|y - X\\beta\\|_{2}^{2}
\\;+\\;
\\lambda \\sum_{j=1}^{p} |\\beta_{j}|
\\Bigg]
$$

**Grouped Lasso** (with features divided into G groups):
$$
\\min_{\\beta} \\Bigg[
\\frac{1}{2n} \\, \\|y - X\\beta\\|_{2}^{2}
\\;+\\;
\\lambda \\sum_{g=1}^{G} w_{g} \\, \\|\\beta_{g}\\|_{2}
\\Bigg]
$$
"""


INTRO_MARKDOWN_2 = r"""## Elastic Net and Fused LASSO: Filling the Gaps

Grouped LASSO keeps dummy-variable blocks intact, but two other regularizers cover situations that show up just as often. Let us walk through them the same way we did for LASSO and grouped LASSO.

### Elastic Net: When Predictors Move Together

Imagine a retention model built on customer engagement signals. We track:

- email_opens – how many marketing emails each customer opened last month  
- push_opens – how many push notifications they tapped  
- site_visits – how many times they returned to the site

All three columns measure “engagement,” so their coefficients tend to move together. Classic LASSO insists on picking winners and losers. In one run it keeps `email_opens` and drops the rest; in another run it keeps `site_visits`. The model becomes hard to explain, and tiny data changes swing the selected features.

Elastic Net mixes in an L2 (ridge-style) penalty so correlated predictors can stay in the model together:

$$
\\min_{\\beta} \\Bigg[
\\frac{1}{2n} \\|y - X\\beta\\|_{2}^{2}
\\;+\\;
\\lambda_1 \\sum_{j=1}^{p} |\\beta_{j}|
\\;+\\;
\\lambda_2 \\sum_{j=1}^{p} \\beta_{j}^{2}
\\Bigg]
$$

Here:

- λ₁ controls the familiar L1 penalty that can zero out coefficients.  
- λ₂ controls the L2 term that shrinks groups of correlated predictors together.  
- When λ₂ > 0, the optimization is less sensitive to which engagement feature survives; they all share the shrinkage.

How it helps:

- More stable selections when predictors are collinear (finance factors, marketing channels, gene expression panels).  
- Coefficients on related variables shrink proportionally, so the story to stakeholders is clearer: “Engagement matters, and these channels each carry part of the effect” rather than “email suddenly stops mattering.”

In the Elastic Net slider above, increasing λ dampens the engagement trio together. You will still see bars for all three signals—just smaller—while plain LASSO might leave one lonely bar.

### Fused LASSO: When Features Belong on a Line

Now picture a pipeline monitored at ten equally spaced checkpoints. Each checkpoint records the temperature every hour. If insulation is healthy, neighbouring readings stay close; if a section fails, the temperature jumps abruptly. Regular LASSO treats those checkpoints as unrelated columns, so the estimated coefficients bounce up and down even when the physical system should be smooth.

Fused LASSO keeps the sparsity-inducing L1 term and adds a penalty for differences between consecutive coefficients:

$$
\\min_{\\beta} \\Bigg[
\\frac{1}{2n}\\|y - X\\beta\\|_{2}^{2}
\\;+\\;
\\lambda_1 \\sum_{j=1}^{p} |\\beta_j|
\\;+\\;
\\lambda_2 \\sum_{j=2}^{p} |\\beta_{j} - \\beta_{j-1}|
\\Bigg]
$$

Breaking down the pieces:

- λ₁ plays the same role as in LASSO: it can zero out entire stretches of coefficients.  
- The second penalty forces neighbouring coefficients to stay close unless there is overwhelming evidence they differ.  
- The solution ends up **piecewise constant**—flat sections that represent stable behaviour, with a few sharp steps that mark real changes.

Where it shines:

- Time-series features (hourly load, daily sensor readings, gene activation along a chromosome).  
- Spatial grids where coefficients should vary smoothly.  
- Any modelling problem where “what happens next to this feature?” matters as much as the feature itself.

Watch the Fused LASSO slider: as λ increases, neighbouring bars fall into clean plateaus. Only a handful of jumps remain, making it easy to spot segments that deserve a closer look.
"""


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
            dbc.CardBody(
                dcc.Graph(
                    id="simulation-graph",
                    figure=coef_path_figure,
                )
            ),
            className="shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
        dbc.Card(
            dbc.CardBody(
                dcc.Markdown(
                    INTRO_MARKDOWN_2,
                    mathjax=True,
                    style={"color": "#ffffff"},
                )
            ),
            className="mb-4 shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
        dbc.Card(
            dbc.CardBody(
                dcc.Graph(id="elastic-graph", figure=elastic_fig),
            ),
            className="shadow-sm border-0",
            style={"backgroundColor": "#2a303a"},
        ),
        dbc.Card(
            dbc.CardBody(
                dcc.Graph(id="fused-graph", figure=fused_fig),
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




if __name__ == "__main__":
    app.run(debug=True)
