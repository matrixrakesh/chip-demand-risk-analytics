# Technical Methodology & Modeling Specification

This document describes the production ML architecture implemented in `src/`.

---

## 1. Data Cleaning & Temporal Splitting
- **Chronological Split First:** `ChronologicalSplitter` sorts `gpu_market_weekly.csv` by `["gpu_family", "region", "week_start"]` and reserves the final **24 weeks** as an unseen hold-out test set.
- **Train-Only Stateful Cleaning:** Exact deduplication and `region` normalization (`strip().title()`) run prior to splitting; the `5×` group-median demand outlier filter and stratified `(gpu_family, region)` median imputations (`inventory_start_units`, `avg_lead_time_days`) are fit **only on the training window**.
- **Customers & Orders:** Deduplicated cleanly; missing `price_sensitivity_score` imputed by median; `delay_days = actual_days - promised_days` and `order_value_usd = quantity * unit_price_usd` computed for orders.

---

## 2. Ex-Ante Feature Timing & Leakage Controls
- **Planned Week-Start Inputs:** `fab_capacity_units`, `inventory_start_units`, `ai_demand_index`, `price_index`, `week_of_year`, `week_sin`, `week_cos`.
- **Strictly Lagged Realized Inputs:** `demand_lag1`, `demand_lag2`, `demand_roll4` (`.shift(1).rolling(4).mean()`), plus `yield_lag1`, `delay_lag1`, and `lead_time_lag1` (`.shift(1)`).
- **Hard Bans (`LeakageGuard`):** `units_demanded`, `units_available`, `shortage_flag`, `coverage_ratio`, same-week `yield_rate_pct` / `supplier_delay_index` / `avg_lead_time_days`, and `is_injected_anomaly` are blocked from feature matrices and verified by unit tests and a `coverage_ratio` negative-control run (`F1 = 1.0` when leaked).

---

## 3. Modeling, Cost Optimization & Monitoring
- **Regression (`ForecastTrainer`):** Compares `Naive (demand_lag1)` / `Training mean` baselines against OLS, `Ridge`, `ElasticNet`, `RandomForestRegressor`, and `TrendResidualRegressor` (linear trend + Random Forest on residuals to preserve trend extrapolation).
- **Shortage Early-Warning (`ShortageTrainer` & `CostOptimizer`):** Compares 4 classifiers (`LogisticRegression`, `DecisionTree`, `RandomForest`, `KNN`) against the `Forecast-Gap Rule` and a `5% Safety Buffer` rule. Reports **95% Wilson confidence intervals** on Recall/Precision and sweeps decision thresholds (`0.10–0.90`) against planner cost asymmetry (`$250k` missed shortage vs `$35k` false alarm).
- **Unsupervised Tasks:**
  - `CustomerSegmentationTrainer`: `StandardScaler` + `KMeans` (`k=4`) cross-checked with Ward clustering (`ARI`) and 2D `PCA`.
  - `OrderAnomalyTrainer`: `IsolationForest` (`contamination=0.02`, sensitivity `0.01–0.05`) evaluated against the `20` injected ground-truth anomalies (`Precision`, `Recall`, `F1`, `PR-AUC`).
- **Covariate Drift (`PipelineMonitor`):** Distinguishes monotonic macro trends (`diff1` PSI/KS on deduplicated weekly `ai_demand_index` and `price_index`) from operational distribution shifts (`yield_rate_pct`, `supplier_delay_index`, `fab_capacity_units`) and couples actionable drift + baseline checks directly to `retrain_recommended`.
