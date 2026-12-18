#!/usr/bin/env python3
"""Synchronize benchmark tables in README.md directly from artifacts/metrics.json.

Prevents documentation numbers from drifting out of sync with actual pipeline outputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def build_metrics_markdown(m: dict) -> str:
    d_champ = m["demand_forecast"]["champion"]
    s_champ = m["supply_forecast"]["champion"]
    c_champ = m["shortage_prediction"]["champion"]

    d_models = m["demand_forecast"]["models"]
    naive_mae = d_models["Naive (last week)"]["MAE"]
    champ_mae = d_models[d_champ]["MAE"]
    gain_pct = round((1.0 - champ_mae / naive_mae) * 100.0, 1)

    c_scores = m["shortage_prediction"]["models"][c_champ]
    cost_opt = m["shortage_prediction"]["cost_analysis"]["optimal"]
    cost_def = m["shortage_prediction"]["cost_analysis"]["default_threshold_05"]
    no_alert = m["shortage_prediction"]["cost_analysis"]["no_alert_cost"]
    gt = m["order_anomalies"]["ground_truth_metrics"]
    health = m["monitoring"]["health"]

    lines = [
        f"> **Headline Result ({m['cleaning']['split_cutoff_date']} hold-out, {m['cleaning']['test_rows']} rows):** "
        f"`{c_champ}` flags **{c_scores['TP']} of {c_scores['TP'] + c_scores['FN']}** shortages one week ahead "
        f"(Recall **{c_scores['Recall']}**, 95% CI `{c_scores['Recall_CI95']}`; false alarms: **{c_scores['FP']}**). "
        f"Demand `{d_champ}` reduces MAE by **{gain_pct}%** over the naive `demand_lag1` baseline (**{champ_mae}** vs **{naive_mae}**).",
        "",
        "### Demand Forecasting (`units_demanded`)",
        "| Model | MAE | RMSE | $R^2$ | Expanding CV MAE |",
        "|---|---|---|---|---|",
    ]
    for name, sc in d_models.items():
        tag = " *(lowest test MAE)*" if name == d_champ else ""
        cv = sc.get("CV_MAE_mean", "—")
        lines.append(f"| {name}{tag} | {sc['MAE']} | {sc['RMSE']} | {sc['R2']} | {cv} |")

    lines.extend([
        "",
        "### Supply Forecasting (`units_available`, lagged operational inputs)",
        "| Model | MAE | RMSE | $R^2$ | Expanding CV MAE |",
        "|---|---|---|---|---|",
    ])
    for name, sc in m["supply_forecast"]["models"].items():
        tag = " *(lowest test MAE)*" if name == s_champ else ""
        cv = sc.get("CV_MAE_mean", "—")
        lines.append(f"| {name}{tag} | {sc['MAE']} | {sc['RMSE']} | {sc['R2']} | {cv} |")

    lines.extend([
        "",
        "### Shortage Early-Warning (`shortage_flag`, 40 positive test weeks)",
        "| Approach | Accuracy | Precision | Recall (95% Wilson CI) | F1 | PR-AUC |",
        "|---|---|---|---|---|---|",
    ])
    for name, sc in m["shortage_prediction"]["models"].items():
        tag = " *(best F1)*" if name == c_champ else ""
        pr_auc = sc.get("PR_AUC", "—")
        lines.append(
            f"| {name}{tag} | {sc['Accuracy']} | {sc['Precision']} | "
            f"{sc['Recall']} `{sc['Recall_CI95']}` | {sc['F1']} | {pr_auc} |"
        )

    lines.extend([
        "",
        "### Business Cost Optimization ($250k missed shortage vs. $35k false alarm)",
        f"- **No-Alert Baseline Cost:** `${no_alert:,.0f}` ({c_scores['TP'] + c_scores['FN']} missed shortages)",
        f"- **Default Threshold (`0.50`):** `${cost_def['expected_cost']:,.0f}` "
        f"(TP={cost_def['tp']}, FN={cost_def['fn']}, FP={cost_def['fp']}; **${cost_def['savings_vs_no_alert']:,.0f}** saved)",
        f"- **Cost-Optimal Threshold (`{cost_opt['threshold']}`):** `${cost_opt['expected_cost']:,.0f}` "
        f"(TP={cost_opt['tp']}, FN={cost_opt['fn']}, FP={cost_opt['fp']}, Recall={cost_opt['recall']}; **${cost_opt['savings_vs_no_alert']:,.0f}** saved)",
        "",
        "### Unsupervised Segmentation & Ground-Truth Anomaly Evaluation",
        f"- **Customer Segmentation (`gpu_customers.csv`):** 4 tiers (`{m['customer_segmentation']['kmeans_sizes']}`), "
        f"K-Means vs. Ward `ARI = {m['customer_segmentation']['kmeans_ward_ari']}`, "
        f"2D PCA variance `{m['customer_segmentation']['pca_explained_variance']}`.",
        f"- **Order Anomaly Detection (`gpu_orders.csv`, Isolation Forest at `contamination=0.02`):** "
        f"Evaluated against `{gt['injected_total']}` injected ground-truth anomalies → "
        f"Precision **{gt['precision']}**, Recall **{gt['recall']}**, F1 **{gt['f1']}**, PR-AUC **{gt['pr_auc']}** "
        f"(sensitivity sweep reaches Recall `0.90` at `contamination=0.05` with Precision `0.36`).",
        f"- **Drift & Retraining Monitor:** `retrain_recommended = {health['retrain_recommended']}` — {health['retrain_reason']}",
    ])
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    metrics = json.loads((root / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    readme_path = root / "README.md"
    content = readme_path.read_text(encoding="utf-8")

    block = f"<!-- METRICS_START -->\n{build_metrics_markdown(metrics)}\n<!-- METRICS_END -->"
    updated, count = re.subn(
        r"<!-- METRICS_START -->.*?<!-- METRICS_END -->",
        block,
        content,
        flags=re.DOTALL,
    )
    if count != 1:
        raise RuntimeError("Could not locate single <!-- METRICS_START -->...<!-- METRICS_END --> block in README.md")
    readme_path.write_text(updated, encoding="utf-8")
    print("Synchronized README.md metrics block from artifacts/metrics.json.")


if __name__ == "__main__":
    main()
