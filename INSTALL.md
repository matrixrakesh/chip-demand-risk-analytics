# Installation, Deployment & Operations Guide

Follow these steps to install, run, test, or containerize the **Chip Demand & Supply Chain Risk Analytics** platform.

---

## 1. Prerequisites
- **Python:** 3.10+ (tested on Python `3.12.3`)
- **Tools:** `git`, `python3-venv`, `pip` (optional: `make`, `docker`)

---

## 2. Virtual Environment & Dependencies
```bash
git clone <your-repository-url>
cd chip-demand-risk-analytics

python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-dev.txt   # Includes pytest; use requirements.txt for runtime-only
```
Pinned exact package versions are recorded in `requirements.lock`.

---

## 3. Generate Simulated Raw Datasets (Optional)
Raw datasets live in `data/raw/` (`gpu_market_weekly.csv`, `gpu_customers.csv`, `gpu_orders.csv`). Regenerate deterministically (`SEED = 42`):
```bash
python scripts/generate_supply_chain_data.py
```

---

## 4. Run the Consolidated OOP Pipeline (Phases 1–8)
Execute all 8 phases and regenerate `artifacts/metrics.json`, `reports/figures/*.png`, and serialized `.joblib` models:
```bash
python -m src.pipeline --phase all
```
Or run any individual phase (`1` through `8`):
```bash
python -m src.pipeline --phase 1   # Business Framing & Config Setup
python -m src.pipeline --phase 2   # Data Ingestion & Schema Validation
python -m src.pipeline --phase 3   # EDA & VIF Diagnostics
python -m src.pipeline --phase 4   # Chronological Split & Train-Fit Cleaning
python -m src.pipeline --phase 5   # Feature Engineering & Leakage Guards
python -m src.pipeline --phase 6   # Model Training, Cost Optimization & CV
python -m src.pipeline --phase 7   # Evaluation, Explainability & Drift Monitoring
python -m src.pipeline --phase 8   # Model Packaging & What-If Scenarios
```
Sync `README.md` metrics directly from `artifacts/metrics.json`:
```bash
python scripts/sync_docs.py
```

### CLI What-If Scenario Prediction
```bash
python -m src.inference.scenario_predictor --gpu-family Helix --region Americas
```

---

## 5. Launch the Django Web GUI
```bash
python manage.py migrate
python manage.py runserver 127.0.0.1:8001
```
Open **`http://127.0.0.1:8001/`**:
- **Overview & Charts (`/`):** Headline outcome banner, interactive Business Cost Matrix & Threshold Optimizer, model benchmark tables, interactive GPU Family × Region forecast slice chart, and evaluation plots.
- **What-If Simulator (`/scenario/`):** Ex-ante scenario simulator persisted in SQLite (`ScenarioRun`).
- **Segments & Anomalies (`/segments-anomalies/`):** Customer segmentation profiles and order anomaly triage queue (`AnomalyReview`).

*(Optional admin access: `python manage.py createsuperuser`, then visit `/admin/`.)*

---

## 6. Run Automated Tests
```bash
pytest -v
python manage.py test -v 2
# Or via Makefile:
make test
```

---

## 7. Production Docker Deployment (Render / Fly.io / HF Spaces)
The included `Dockerfile` pre-builds pipeline artifacts, runs migrations, sets `DJANGO_DEBUG=false`, and serves via `gunicorn`:
```bash
docker build -t gpu-supply-chain-ml .
docker run -p 8000:8000 -e DJANGO_SECRET_KEY="replace-with-strong-secret" gpu-supply-chain-ml
```

---

## 8. Troubleshooting
- **Port `8000` already occupied:** Run locally on `8001` (`python manage.py runserver 127.0.0.1:8001` or `make runserver PORT=8001`).
- **Matplotlib cache directory warning:** Set `export MPLCONFIGDIR=/tmp/matplotlib-cache`.
- **Security in production:** Always override `DJANGO_SECRET_KEY` and set `DJANGO_DEBUG=false` via environment variables.
