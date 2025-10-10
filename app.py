"""Dash application entry point."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, dcc, html

import components
import src


DARK_THEME = dbc.themes.SLATE
PRIMARY_COLOR = "#4c8bf5"


# importing the other two lassos
from components.coef_path_lasso import (
    build_coef_path_figure,
    build_elasticnet_vs_lasso,
    build_fused_lasso,
)



app: Dash = Dash(__name__, external_stylesheets=[DARK_THEME])
server = app.server

# Default dataset and coefficient paths
default_simulation = src.simulate_grouped_regression()
lambda_values, lasso_coefs = src.compute_lasso_path(default_simulation.features, default_simulation.target)
grouped_coefs = src.apply_grouped_shrinkage(lasso_coefs, default_simulation.groups, lambda_values)
coef_path_figure = components.build_coef_path_figure(
    lambda_values,
    lasso_coefs,
    grouped_coefs,
    default_simulation.feature_names,
    default_simulation.groups,
)
# --- Extra interactive visualizations (Elastic Net, Fused LASSO) ---
elastic_fig = build_elasticnet_vs_lasso(
    default_simulation.features,
    default_simulation.target,
    default_simulation.feature_names,
    lambda_values,
)

fused_fig = build_fused_lasso(
    default_simulation.features,
    default_simulation.target,
    default_simulation.feature_names,
    lambda_values,
)


INTRO_MARKDOWN_1 = """# Understanding Grouped Lasso: A Practical Guide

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


INTRO_MARKDOWN_2 = """ ## Extending the Idea: Elastic Net and Fused LASSO

We have seen how **LASSO** can shrink coefficients to zero, and how **Grouped LASSO** forces 
whole feature groups to stay or drop together.  
But there are still two important variants that fix different weaknesses — **Elastic Net** and **Fused LASSO**.

---

### Elastic Net: Balancing L1 and L2 Penalties

While LASSO (L1) tends to select a small subset of features, it can behave *unstably* when predictors are highly correlated.  
In contrast, **Ridge Regression** (L2) keeps all coefficients but shrinks them smoothly.

Elastic Net combines both ideas:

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
- The L1 term (λ_1) encourages sparsity (like LASSO).
- The L2 term (λ_2) stabilizes correlated predictors.

**Interpretation:**  
Elastic Net can include correlated features together (where LASSO might pick only one).  
It is widely used in genomics, finance, and text analysis where predictors often overlap.

---

### Fused LASSO: Encouraging Smoothness Between Neighbors

Imagine your predictors are *ordered* (like time, position, or signal index).  
We might want coefficients to change *gradually* rather than jump around.  
That is where **Fused LASSO** helps.

$$
\\min_{\\beta} \\Bigg[
\\frac{1}{2n}\\|y - X\\beta\\|_{2}^{2}
\\;+\\;
\\lambda_1 \\sum_{j=1}^{p} |\\beta_j|
\\;+\\;
\\lambda_2 \\sum_{j=2}^{p} |\\beta_{j} - \\beta_{j-1}|
\\Bigg]
$$

The first penalty term (\\(\\lambda_1\\)) acts like LASSO (sparsity).  
The second (\\(\\lambda_2\\)) fuses adjacent coefficients, making them equal when possible.

**Interpretation:**  
- Ideal for **signal denoising**, **trend detection**, or **genomic sequence data**.  
- Produces *piecewise-constant* coefficient paths — neighboring features often share the same estimated value.

---

### Summary of All Four Methods

| Method | Penalty Type | What It Does Best |
|--------|---------------|------------------|
| Linear Regression | None | Fits all coefficients freely; can overfit |
| LASSO | L1 | Feature selection — sets some coefficients to 0 |
| Grouped LASSO | L1 + L2 by group | Keeps or removes whole groups of variables |
| Elastic Net | L1 + L2 combined | Handles correlated predictors better |
| Fused LASSO | L1 + Difference penalty | Encourages neighboring coefficients to be similar |

Together, these techniques show how **regularization is more than “shrinking”** —  
it is about adding *structure* and *interpretability* to models.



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
        # ----- Elastic Net vs LASSO -----
        dbc.Card(
            dbc.CardBody(
                dcc.Graph(id="elastic-graph", figure=elastic_fig)
            ),
            className="shadow-sm border-0 mb-4",
            style={"backgroundColor": "#2a303a"},
        ),

        # ----- Fused LASSO -----
        dbc.Card(
            dbc.CardBody(
                dcc.Graph(id="fused-graph", figure=fused_fig)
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
