# Grouped Lasso Dash App

Interactive Dash app demonstrating Lasso vs. grouped-Lasso behaviour with synthetic data.

**Live app:** https://understanding-grouped-lasso-a-practical.onrender.com/

## Project Layout
- `app.py` – Dash entry point with Dash Bootstrap theme; exposes `server` for Gunicorn.
- `components/` – Plotly figure builders. `coef_path_lasso.py` renders the Lasso vs grouped-Lasso path comparison; `plot_outline.py` is a copy-friendly template for new visuals.
- `src/` – Data generation and modelling helpers (e.g., grouped-regression simulation, Lasso paths).
- `requirements.txt` – Python dependencies for local dev and Render.
- `Procfile` / `runtime.txt` – Render deployment configuration.

## Local Development
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Browse to http://127.0.0.1:8050 to explore the grouped-Lasso dashboard locally.

## Developing New Components
- Use `components/plot_outline.py` as the starting point for new visuals.
- Rename the builder function, add your traces/layout, and export it in `components/__init__.py`.
- Run `python components/<your_component>.py` to preview figures in isolation while prototyping.

## Modelling Utilities
- `src/simulate.py` provides a quick baseline simulator for simple regression experiments.
- `src/modeling.py` contains the grouped regression generator plus helpers:
  * `simulate_grouped_regression()` – returns features/target, feature names, and group ids.
  * `compute_lasso_path()` – fits scikit-learn Lasso over a grid of λ values.
  * `apply_grouped_shrinkage()` – mimics grouped-Lasso soft-thresholding across the saved paths.
- `components/coef_path_lasso.py` consumes those helpers to build the two-panel coefficient path figure used on the Dash page.

## Deploying on Render
1. Push this repository to GitHub.
2. Render Dashboard → New → Web Service → Connect Repo.
3. Select this repo; the defaults work with the included `Procfile` and `runtime.txt`.
4. Deploy (start command automatically uses `gunicorn app:server`).
5. Visit the Render URL (add a custom domain in the Render settings if desired).
