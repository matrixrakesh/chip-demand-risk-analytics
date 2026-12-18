# Stakeholder & Executive Brief: GPU Supply Chain Analytics

This brief summarizes verified pipeline findings, business cost trade-offs, and practical caveats for supply-chain planners and technical reviewers.

---

## 1. Executive Outcome
Across a 24-week chronological hold-out (`144` weekly family × region observations, `40` actual shortage weeks), the early-warning `Logistic Regression` classifier flags **35 of 40** shortages one week ahead (**87.5% Recall**, 95% CI `[0.7389, 0.9454]`; **83.3% Precision**; **F1 = 0.8537**; **PR-AUC = 0.9238**), beating both tree baselines and the raw `Forecast-Gap Rule` (`F1 = 0.8395`).

---

## 2. Turning Recall into Dollars (`CostOptimizer`)
Because a missed GPU shortage carries steep revenue/SLA penalties relative to expediting buffer stock:
- **No-Alert Baseline (`$250,000` × 40 missed shortages):** `$10,000,000` expected cost.
- **Default `0.50` Threshold:** `TP = 35`, `FN = 5`, `FP = 7` → `$1,495,000` expected cost (**`$8,505,000` net savings**).
- **Cost-Optimal `0.10` Threshold:** `TP = 40`, `FN = 0`, `FP = 24` (`100% Recall`, `62.5% Precision`) → `$840,000` expected cost (**`$9,160,000` net savings**).
Planners can adjust these exact dollar assumptions interactively in the Django dashboard.

---

## 3. Demand, Supply & Operational Takeaways
- **Demand Forecasting (`Ridge`, `MAE = 1,415.65` vs `Naive = 1,568.78`):** Delivers a modest but consistent **~9.8% error reduction** over last-week persistence (`Linear Regression` is nearly identical at `1,423.61`). `Helix | Americas` exhibits the highest slice error (`MAE = 2,055.3`) due to launch volatility.
- **Supply Forecasting (`Trend + Residual RF`, `MAE = 2,568.80`, `R² = 0.9674`):** Forecasts capacity-driven supply using strictly lagged prior-week yield, supplier delay, and lead time alongside planned capacity and starting inventory.
- **Customer Tiers (`k = 4`):** Separates buyers into Very Large & Frequent (`40`), Mid-Size Contract (`75`), Small Frequent Retail (`120`), and Small Occasional Lab (`85`) tiers to tailor capacity reservations vs pooled retail stock.
- **Order Anomaly Triage:** At `contamination = 0.02`, `IsolationForest` achieves `Precision = 0.55`, `Recall = 0.55`, `F1 = 0.55` (`PR-AUC = 0.6524`) against `20` injected errors; planners can raise sensitivity (`0.05` catches `90%` of injected anomalies at `0.36` precision) via the Django triage queue.

---

## 4. Honest Caveats
1. **Simulated Data:** Results validate engineering rigor and business framing on synthetic data (`Helix`, `Vector`), not any real vendor's production numbers.
2. **Retraining Needed on Real Shift:** `PipelineMonitor` flags `retrain_recommended = True` on the final 24-week slice due to genuine operational shifts in `yield_rate_pct`, `supplier_delay_index`, `fab_capacity_units`, and `price_index` differences.
3. **Non-Causal Feature Weights:** Linear coefficients and RF importances guide planner monitoring, not causal fab investment claims.
