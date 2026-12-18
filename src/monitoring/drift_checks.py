"""Data drift (PSI & KS-test on both levels and stationary differences) and pipeline health monitoring."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class PipelineMonitor:
    """Monitors covariate drift and connects operational drift + model metrics to retrain decisions.

    Macro indices (`ai_demand_index`, `price_index`) exhibit monotonic long-term trends, so
    raw-level PSI between earlier and later weeks is expected to be high. This monitor therefore
    separates **stationary operational features** (e.g. `yield_rate_pct`, `supplier_delay_index`)
    and **week-over-week differences** (`_diff1`) from raw trend levels when deciding whether
    retraining is warranted.
    """

    OPERATIONAL_FEATURES = ("yield_rate_pct", "supplier_delay_index", "fab_capacity_units")
    TRENDING_MACRO_FEATURES = ("ai_demand_index", "price_index")

    def __init__(self, psi_alert_threshold: float = 0.25, ks_alpha: float = 0.01) -> None:
        self.psi_alert_threshold = psi_alert_threshold
        self.ks_alpha = ks_alpha

    @staticmethod
    def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
        """Compute Population Stability Index (PSI) using quantile bin edges from reference."""
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(reference, quantiles))
        if len(edges) < 3:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts = np.histogram(reference, bins=edges)[0] / max(len(reference), 1)
        cur_counts = np.histogram(current, bins=edges)[0] / max(len(current), 1)
        ref_pct = np.clip(ref_counts, 1e-4, None)
        cur_pct = np.clip(cur_counts, 1e-4, None)
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return round(psi, 4)

    def _pair_metrics(self, ref_vals: np.ndarray, cur_vals: np.ndarray) -> dict[str, Any]:
        psi = self.compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        return {
            "psi": psi,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "drift_alert": bool(psi >= self.psi_alert_threshold or ks_p < self.ks_alpha),
        }

    def check_feature_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Run PSI and KS checks on levels and week-over-week differences for trending features."""
        cols = list(features or (self.OPERATIONAL_FEATURES + self.TRENDING_MACRO_FEATURES))
        report: dict[str, dict[str, Any]] = {}

        for col in cols:
            ref_series = reference_df[col].dropna().astype(float)
            cur_series = current_df[col].dropna().astype(float)
            level_res = self._pair_metrics(ref_series.to_numpy(), cur_series.to_numpy())

            is_trending = col in self.TRENDING_MACRO_FEATURES
            entry: dict[str, Any] = {
                **level_res,
                "feature_type": "trending_macro" if is_trending else "operational",
            }
            if is_trending and len(ref_series) > 5 and len(cur_series) > 5:
                if "week_start" in reference_df.columns and "week_start" in current_df.columns:
                    ref_unique = reference_df.sort_values("week_start").drop_duplicates("week_start")[col].dropna().astype(float)
                    cur_unique = current_df.sort_values("week_start").drop_duplicates("week_start")[col].dropna().astype(float)
                else:
                    ref_unique, cur_unique = ref_series, cur_series

                diff_res = self._pair_metrics(
                    ref_unique.diff().dropna().to_numpy(),
                    cur_unique.diff().dropna().to_numpy(),
                )
                entry["diff1_psi"] = diff_res["psi"]
                entry["diff1_ks_pvalue"] = diff_res["ks_pvalue"]
                entry["diff1_drift_alert"] = diff_res["drift_alert"]
                # Only trigger actionable drift alert on trending macro features if diff1 shifts
                entry["actionable_drift"] = bool(diff_res["drift_alert"])
            else:
                entry["actionable_drift"] = bool(level_res["drift_alert"])
            report[col] = entry

        return report

    @staticmethod
    def check_performance_health(
        demand_mae: float,
        naive_mae: float,
        shortage_recall: float,
        drift_report: dict[str, dict[str, Any]] | None = None,
        min_recall: float = 0.70,
    ) -> dict[str, Any]:
        """Determine retraining status from model performance AND actionable operational drift."""
        actionable_drifted = [
            feat for feat, stats in (drift_report or {}).items() if stats.get("actionable_drift")
        ]
        demand_ok = bool(demand_mae < naive_mae)
        recall_ok = bool(shortage_recall >= min_recall)
        retrain_needed = bool((not demand_ok) or (not recall_ok) or len(actionable_drifted) > 0)

        if not demand_ok or not recall_ok:
            reason = "Model performance fell below baseline/SLA threshold."
        elif actionable_drifted:
            reason = f"Actionable covariate shift detected in: {', '.join(actionable_drifted)}."
        else:
            reason = "Performance beats baselines and operational distributions remain stationary."

        return {
            "demand_beats_naive": demand_ok,
            "shortage_recall_ok": recall_ok,
            "actionable_drifted_features": actionable_drifted,
            "retrain_recommended": retrain_needed,
            "retrain_reason": reason,
        }
