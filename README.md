# Chip Demand & Supply Chain Risk Analytics

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Django](https://img.shields.io/badge/GUI-Django%205.2-092E20?logo=django&logoColor=white)](dashboard/views.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An object-oriented, end-to-end Machine Learning system for weekly GPU demand & supply forecasting, cost-aware shortage early warning, customer segmentation, and order anomaly triage—paired with a pure-Python Django dashboard.

> **Synthetic Data Disclaimer:** All datasets (`gpu_market_weekly.csv`, `gpu_customers.csv`, `gpu_orders.csv`) are synthetically simulated for two fictional GPU families (`Helix` and `Vector`). Metrics demonstrate pipeline behavior on the simulated supply chain rather than any real vendor's internal operations.

---

## Verified Benchmark Results (Auto-Synced from `artifacts/metrics.json`)

Run `python scripts/sync_docs.py` after any pipeline run to regenerate this section directly from `artifacts/metrics.json`.

<!-- METRICS_START -->
> **Headline Result (2025-07-14 hold-out, 144 rows):** `Logistic Regression` flags **35 of 40** shortages one week ahead (Recall **0.875**, 95% CI `[0.7389, 0.9454]`; false alarms: **7**). Demand `Ridge (Scaled)` reduces MAE by **9.8%** over the naive `demand_lag1` baseline (**1415.65** vs **1568.78**).

### Demand Forecasting (`units_demanded`)
| Model | MAE | RMSE | $R^2$ | Expanding CV MAE |
|---|---|---|---|---|
| Naive (last week) | 1568.78 | 2103.33 | 0.9657 | — |
| Linear Regression | 1423.61 | 1852.19 | 0.9734 | 1893.73 |
| Ridge (Scaled) *(lowest test MAE)* | 1415.65 | 1840.94 | 0.9737 | 1893.84 |
| ElasticNet (Scaled) | 2321.43 | 2850.01 | 0.937 | 2720.86 |
| Random Forest | 1617.09 | 2234.41 | 0.9613 | 2081.16 |
| Trend + Residual RF | 1582.06 | 2201.83 | 0.9624 | 1875.53 |

### Supply Forecasting (`units_available`, lagged operational inputs)
| Model | MAE | RMSE | $R^2$ | Expanding CV MAE |
|---|---|---|---|---|
| Training mean | 16136.39 | 19414.67 | -0.1293 | — |
| Linear Regression | 2583.43 | 3367.14 | 0.966 | 2362.77 |
| Ridge (Scaled) | 2581.65 | 3362.24 | 0.9661 | 2361.43 |
| ElasticNet (Scaled) | 8264.13 | 10187.95 | 0.689 | 6843.69 |
| Random Forest | 2691.74 | 3456.31 | 0.9642 | 2545.83 |
| Trend + Residual RF *(lowest test MAE)* | 2568.8 | 3300.41 | 0.9674 | 2437.92 |

### Shortage Early-Warning (`shortage_flag`, 40 positive test weeks)
| Approach | Accuracy | Precision | Recall (95% Wilson CI) | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression *(best F1)* | 0.9167 | 0.8333 | 0.875 `[0.7389, 0.9454]` | 0.8537 | 0.9238 |
| Decision Tree | 0.8958 | 0.8571 | 0.75 `[0.5981, 0.8581]` | 0.8 | 0.7806 |
| Random Forest | 0.8889 | 0.8333 | 0.75 `[0.5981, 0.8581]` | 0.7895 | 0.8192 |
| KNN (k=5) | 0.7708 | 0.6061 | 0.5 `[0.352, 0.648]` | 0.5479 | 0.6089 |
| Forecast-Gap Rule | 0.9097 | 0.8293 | 0.85 `[0.7093, 0.9294]` | 0.8395 | — |
| Forecast-Gap Rule (5% Safety Buffer) | 0.9028 | 0.7826 | 0.9 `[0.7695, 0.9604]` | 0.8372 | — |

### Business Cost Optimization ($250k missed shortage vs. $35k false alarm)
- **No-Alert Baseline Cost:** `$10,000,000` (40 missed shortages)
- **Default Threshold (`0.50`):** `$1,495,000` (TP=35, FN=5, FP=7; **$8,505,000** saved)
- **Cost-Optimal Threshold (`0.1`):** `$840,000` (TP=40, FN=0, FP=24, Recall=1.0; **$9,160,000** saved)

### Unsupervised Segmentation & Ground-Truth Anomaly Evaluation
- **Customer Segmentation (`gpu_customers.csv`):** 4 tiers (`[120, 85, 75, 40]`), K-Means vs. Ward `ARI = 1.0`, 2D PCA variance `[0.7125, 0.2239]`.
- **Order Anomaly Detection (`gpu_orders.csv`, Isolation Forest at `contamination=0.02`):** Evaluated against `20` injected ground-truth anomalies → Precision **0.55**, Recall **0.55**, F1 **0.55**, PR-AUC **0.6524** (sensitivity sweep reaches Recall `0.90` at `contamination=0.05` with Precision `0.36`).
- **Drift & Retraining Monitor:** `retrain_recommended = True` — Actionable covariate shift detected in: yield_rate_pct, supplier_delay_index, fab_capacity_units, price_index.
<!-- METRICS_END -->

---

## Visual Showcase (Django Web GUI & ML Diagnostics)

### 1. Executive Overview, Cost Optimizer & Interactive Slice Forecast
![Django Overview Dashboard](docs/screenshots/01_gui_overview.png)

### 2. Interactive What-If Scenario Simulator
![What-If Scenario Simulator](docs/screenshots/02_gui_what_if_simulator.png)

### 3. Customer Segmentation & Order Anomaly Triage Queue
![Customer Segments and Anomalies](docs/screenshots/03_gui_segments_anomalies.png)

### 4. Key Evaluation Plots
| Hold-Out Demand Forecast | Shortage Confusion Matrix |
|---|---|
| ![Demand Forecast](reports/figures/06_demand_forecast_vs_actual.png) | ![Confusion Matrix](reports/figures/07_shortage_confusion_matrix.png) |

| Customer Segments (2D PCA) | Order Anomalies (Isolation Forest) |
|---|---|
| ![Customer PCA](reports/figures/08_customer_pca_clusters.png) | ![Order Anomalies](reports/figures/09_order_anomalies.png) |

---

## Results & Honest Limitations

1. **Modest Gain Over Persistence Baseline:** On demand forecasting, `Ridge (Scaled)` (`MAE 1,415.65`) and unregularized `Linear Regression` (`MAE 1,423.61`) are effectively tied within sampling noise, improving MAE by **~9.8%** over the naive `demand_lag1` baseline (`1,568.78`). High $R^2$ (`0.9737`) is largely driven by strong week-to-week autocorrelation.
2. **Small Positive Sample on Shortage Testing:** The 24-week chronological hold-out contains **40 positive shortage weeks** (`144` total rows), so `Recall = 0.875` (`35/40`) carries a **95% Wilson CI of `[0.7389, 0.9454]`**. Probability threshold tuning (`CostOptimizer`) shows how lowering the threshold trades false alarms (`$35k`) against much costlier missed shortages (`$250k`).
3. **Ex-Ante vs. Realized Feature Timing:** `fab_capacity_units` and `inventory_start_units` are treated as week-start planned inputs; realized operational variables (`yield_rate_pct`, `supplier_delay_index`, `avg_lead_time_days`) are strictly lagged by one week (`yield_lag1`, `delay_lag1`, `lead_time_lag1`) inside `FeatureEngineer` and enforced by `LeakageGuard`.
4. **Drift Investigation & Retrain Trigger:** Raw-level PSI on `ai_demand_index` (`7.47`) and `price_index` (`7.44`) comes from monotonic long-term trends across a chronological split. `PipelineMonitor` therefore evaluates **week-over-week differences (`diff1`)** on trending macro series (`ai_demand_index` `diff1_psi = 0.237`, stationary) alongside **operational level shifts** (`yield_rate_pct`, `supplier_delay_index`, `fab_capacity_units`), setting `retrain_recommended = True` when actionable operational shift occurs.
5. **Unsupervised Ground-Truth Caveats:** Customer clustering (`K-Means` vs. `Ward` `ARI = 1.0`, `k = 4`) recovers four synthetically generated buyer archetypes rather than an empirical discovery. Order anomaly detection is benchmarked directly against `20` injected ground-truth anomalies (`is_injected_anomaly`, strictly excluded from features).
6. **Local Django Defaults:** `webapp/settings.py` defaults `DEBUG=true` and uses a fallback `SECRET_KEY` for local demos; production deployments (e.g., via `Dockerfile`) must set `DJANGO_DEBUG=false` and a strong `DJANGO_SECRET_KEY`.

---

## Repository Structure

```text
chip-demand-risk-analytics/
├── .github/workflows/ci.yml        # GitHub Actions CI running pytest + Django tests
├── Dockerfile                      # Production container (Gunicorn + prebuilt artifacts)
├── INSTALL.md                      # Step-by-step installation, CLI, Docker & troubleshooting
├── LICENSE                         # MIT License
├── Makefile                        # install, data, pipeline, runserver, test, clean targets
├── README.md                       # Project overview, auto-synced metrics & screenshots
├── pyproject.toml                  # Project metadata & pytest configuration
├── requirements.txt                # Runtime & Django GUI dependencies
├── requirements-dev.txt            # Runtime + pytest development dependencies
├── requirements.lock               # Frozen dependency lockfile
├── configs/
│   └── pipeline_config.yaml        # Seed, split horizon, business costs & feature contracts
├── data/raw/
│   ├── gpu_market_weekly.csv       # 941 weekly supply-chain rows (2 families x 3 regions)
│   ├── gpu_customers.csv           # 324 buyer behavior profiles
│   └── gpu_orders.csv              # 1,006 order records with ground-truth anomaly column
├── src/
│   ├── pipeline.py                 # Consolidated OOP orchestrator (Phases 1–8)
│   ├── config.py                   # YAML config & relative-path utilities
│   ├── data/                       # DataValidator, ChronologicalSplitter, BaseCleaner
│   ├── eda/                        # ExploratoryAnalyzer & VIF collinearity checks
│   ├── features/                   # FeatureEngineer (lags/cyclical) & LeakageGuard
│   ├── models/                     # Forecast, Shortage (+ CostOptimizer), Segmentation & Anomaly trainers
│   ├── evaluation/                 # ModelEvaluator, sliced errors & interactive slice JSON
│   ├── inference/                  # ScenarioPredictor CLI & GUI bridge
│   └── monitoring/                 # PipelineMonitor (level + diff1 PSI/KS drift checks)
├── webapp/                         # Django settings & URL routing
├── dashboard/                      # Django Class-Based Views, SQLite ORM models, forms & UI
├── docs/
│   ├── EXECUTION_PLAN.md           # Phase 1–8 implementation roadmap
│   ├── METHODOLOGY.md              # Technical ML design & leakage prevention spec
│   ├── STAKEHOLDER_BRIEF.md        # Business impact & decision-support summary
│   └── screenshots/                # Rendered Django GUI PNG screenshots
├── reports/figures/                # Generated EDA & evaluation charts (PNG)
├── scripts/
│   ├── generate_supply_chain_data.py  # Deterministic synthetic dataset generator
│   └── sync_docs.py                # Syncs README.md benchmarks from artifacts/metrics.json
└── tests/
    └── test_pipeline.py            # Automated pytest suite
```

---

## Quickstart

See [INSTALL.md](INSTALL.md) for full instructions, Docker usage, and troubleshooting.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m src.pipeline --phase all
python manage.py migrate
python manage.py runserver 127.0.0.1:8001
```
Open **`http://127.0.0.1:8001/`** in your browser.

---

## Further Documentation

- [Installation & Deployment Guide](INSTALL.md)
- [Execution Plan (Phases 1–8)](docs/EXECUTION_PLAN.md)
- [Technical ML Methodology](docs/METHODOLOGY.md)
- [Stakeholder & Business Brief](docs/STAKEHOLDER_BRIEF.md)
