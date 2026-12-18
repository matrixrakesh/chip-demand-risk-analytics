# Phase 1–8 AI/ML Execution Plan

All 8 phases are implemented in the consolidated OOP orchestrator `src/pipeline.py` (`SupplyChainPipeline`), runnable individually (`--phase 1..8`) or end-to-end (`--phase all`).

---

## Phase 1: Business Framing & Configuration Management
- **Objective:** Centralize targets, feature contracts, and planner cost parameters (`$250k` missed shortage vs `$35k` false alarm) in `configs/pipeline_config.yaml`.
- **Exit Gate:** `Phase1ConfigSetup` validates YAML config and initializes output directories.

## Phase 2: Data Ingestion & Schema Validation
- **Objective:** Load `gpu_market_weekly.csv`, `gpu_customers.csv`, and `gpu_orders.csv` from `data/raw/`.
- **Exit Gate:** `DataValidator` enforces required columns, date parsing, value bounds, and records duplicates/missingness baselines.

## Phase 3: Exploratory Data Analysis (EDA) & VIF Diagnostics
- **Objective:** Quantify trends, Jan–Apr seasonality, correlation structure, and Variance Inflation Factors (VIF).
- **Exit Gate:** `ExploratoryAnalyzer` saves `01`–`05` diagnostic plots in `reports/figures/`.

## Phase 4: Chronological Splitting & Leakage-Free Data Cleaning
- **Objective:** Split weekly data chronologically (final 24 weeks as hold-out) **before** fitting stateful cleaners.
- **Exit Gate:** `MarketDataCleaner`, `CustomerDataCleaner`, and `OrderDataCleaner` fit medians/outlier thresholds strictly on training data and write cleaned CSVs to `data/processed/`.

## Phase 5: Feature Engineering & Leakage Verification
- **Objective:** Engineer lag/rolling demand (`demand_lag1`, `demand_lag2`, `demand_roll4`), cyclical week encodings (`week_sin`, `week_cos`), and strictly lagged operational inputs (`yield_lag1`, `delay_lag1`, `lead_time_lag1`).
- **Exit Gate:** `LeakageGuard` rejects outcome/realized/ground-truth columns (`units_available`, `shortage_flag`, `coverage_ratio`, `yield_rate_pct`, `is_injected_anomaly`).

## Phase 6: Model Training, Cost Optimization & Cross-Validation
- **Objective:** Train baselines and candidate models across all 5 ML tasks with expanding-window CV (`TimeSeriesSplit`-style folds).
- **Tasks:**
  - Demand & Supply regression (`Naive` / `Training mean`, `LinearRegression`, `Ridge`, `ElasticNet`, `RandomForestRegressor`, `TrendResidualRegressor`)
  - Shortage classification (`LogisticRegression`, `DecisionTree`, `RandomForest`, `KNN`, `Forecast-Gap Rule`, `5% Safety Buffer`) + `CostOptimizer` threshold sweep & 95% Wilson CIs
  - Customer segmentation (`KMeans` $k=2..7$, Ward hierarchical, 2D `PCA`)
  - Order anomaly detection (`IsolationForest` evaluated against `is_injected_anomaly` ground truth)

## Phase 7: Evaluation, Explainability & Drift Monitoring
- **Objective:** Generate evaluation plots (`06`–`09`), sliced family/region MAE, feature importances, and stationary + level PSI/KS drift checks (`PipelineMonitor`).
- **Exit Gate:** Consolidated relative-path metrics written cleanly without machine-local paths.

## Phase 8: Model Packaging & What-If Scenario Engine
- **Objective:** Serialize `.joblib` bundles and verify `ScenarioPredictor` predictions for tight and easy planning scenarios.
- **Exit Gate:** Models load cleanly from `artifacts/models/` for CLI and Django GUI inference.
