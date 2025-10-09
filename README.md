# LASSO Dash App (Scaffold)

Minimal scaffold for a Dash application that will visualize LASSO modelling outputs.

**Live preview:** https://understanding-grouped-lasso-a-practical.onrender.com/

## Project Layout
- `app.py` – Dash entry point with Dash Bootstrap theme; exposes `server` for Gunicorn.
- `components/` – Plotly figure builders, plus `plot_outline.py` as a template for new visuals.
- `src/` – Reserved for data simulation and modelling utilities.
- `requirements.txt` – Python dependencies for local dev and Render.
- `Procfile` / `runtime.txt` – Render deployment configuration.

## Local Development
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Browse to http://127.0.0.1:8050 to view the placeholder layout.

## Developing New Components
- Copy the structure in `components/plot_outline.py` when creating new charts.
- Rename the builder function, add your traces/layout, and export it in `components/__init__.py`.
- Run `python components/<your_component>.py` to preview figures in isolation while prototyping.

## Deploying on Render
1. Push this repository to GitHub.
2. Render Dashboard → New → Web Service → Connect Repo.
3. Select this repo; the defaults work with the included `Procfile` and `runtime.txt`.
4. Deploy (start command automatically uses `gunicorn app:server`).
5. Visit the Render URL (add a custom domain in the Render settings if desired).
