"""Phase 7: Comprehensive evaluation, error analysis, explainability, and chart generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.models.base import ModelResult
from src.models.train_anomaly import AnomalyResult
from src.models.train_segmentation import SegmentationResult


class ModelEvaluator:
    """Generates evaluation figures, sliced forecast diagnostics, and feature importance summaries."""

    def __init__(self, figures_dir: Path) -> None:
        self.figures_dir = figures_dir
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

    @staticmethod
    def extract_feature_importance(estimator: Any, feature_names: list[str], top_n: int = 8) -> dict[str, float]:
        """Extract normalized feature importance or absolute linear coefficients."""
        target_est = estimator
        if hasattr(estimator, "named_steps"):
            target_est = list(estimator.named_steps.values())[-1]

        if hasattr(target_est, "feature_importances_"):
            raw = np.asarray(target_est.feature_importances_, dtype=float)
        elif hasattr(target_est, "coef_"):
            raw = np.abs(np.ravel(target_est.coef_)).astype(float)
            total = raw.sum()
            if total > 0:
                raw = raw / total
        elif hasattr(target_est, "trend_model_") and hasattr(target_est.trend_model_, "coef_"):
            raw = np.abs(np.ravel(target_est.trend_model_.coef_)).astype(float)
            total = raw.sum()
            if total > 0:
                raw = raw / total
        else:
            return {}

        series = pd.Series(raw, index=feature_names).sort_values(ascending=False).head(top_n)
        return {k: round(float(v), 4) for k, v in series.items()}

    @staticmethod
    def slice_regression_mae(
        test_df: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Compute hold-out MAE broken down by (gpu_family, region)."""
        temp = test_df[["gpu_family", "region"]].copy()
        temp["abs_err"] = np.abs(np.asarray(y_true) - np.asarray(y_pred))
        grouped = temp.groupby(["gpu_family", "region"])["abs_err"].mean()
        return {f"{fam} | {reg}": round(float(val), 1) for (fam, reg), val in grouped.items()}

    @staticmethod
    def build_slice_series(
        test_df: pd.DataFrame,
        y_true: pd.Series,
        demand_results: dict[str, ModelResult],
        champion_name: str,
    ) -> dict[str, dict[str, list[Any]]]:
        """Export per-(gpu_family | region) hold-out series for interactive GUI slice charts."""
        out: dict[str, dict[str, list[Any]]] = {}
        champ_preds = demand_results[champion_name].predictions
        naive_preds = demand_results["Naive (last week)"].predictions
        rf_preds = demand_results["Random Forest"].predictions

        for (fam, reg), grp in test_df.groupby(["gpu_family", "region"]):
            idx = grp.index.to_numpy()
            key = f"{fam} | {reg}"
            out[key] = {
                "dates": [str(pd.Timestamp(d).date()) for d in grp["week_start"]],
                "actual": [round(float(v)) for v in y_true.iloc[idx]],
                "champion": [round(float(v)) for v in champ_preds[idx]],
                "naive": [round(float(v)) for v in naive_preds[idx]],
                "random_forest": [round(float(v)) for v in rf_preds[idx]],
            }
        return out

    def plot_demand_forecast(
        self,
        test_df: pd.DataFrame,
        y_test: pd.Series,
        demand_results: dict[str, ModelResult],
        family: str = "Helix",
        region: str = "Americas",
    ) -> Path:
        """Plot actual vs predicted demand on hold-out weeks for a representative slice."""
        mask = (test_df["gpu_family"] == family) & (test_df["region"] == region)
        dates = test_df.loc[mask, "week_start"]
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        ax.plot(dates, y_test.loc[mask], label="Actual", linewidth=2.2, color="black")

        for model_name in ("Linear Regression", "Ridge (Scaled)", "Random Forest", "Trend + Residual RF"):
            if model_name in demand_results and demand_results[model_name].predictions is not None:
                ax.plot(dates, demand_results[model_name].predictions[mask.to_numpy()], label=model_name, alpha=0.85)

        ax.set_title(f"Hold-Out Demand Forecast vs. Actual ({family} — {region})")
        ax.set_ylabel("Units Demanded")
        ax.set_xlabel("Week Start")
        ax.legend()
        fig.tight_layout()
        out_path = self.figures_dir / "06_demand_forecast_vs_actual.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_shortage_confusion_matrix(self, champion: ModelResult) -> Path:
        """Save confusion matrix heatmap for the champion shortage model."""
        cm = np.array(champion.extra["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Shortage", "Shortage"],
            yticklabels=["No Shortage", "Shortage"],
            ax=ax,
        )
        ax.set_title(f"Shortage Confusion Matrix: {champion.name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        out_path = self.figures_dir / "07_shortage_confusion_matrix.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_customer_pca(self, seg_result: SegmentationResult) -> Path:
        """Save 2D PCA scatterplot colored by named customer segments."""
        df_plot = pd.DataFrame({
            "PC1": seg_result.pca_points[:, 0],
            "PC2": seg_result.pca_points[:, 1],
            "Segment": seg_result.segmented_customers["segment_name"],
        })
        fig, ax = plt.subplots(figsize=(7.5, 5))
        sns.scatterplot(data=df_plot, x="PC1", y="PC2", hue="Segment", palette="tab10", s=35, ax=ax)
        var_pct = round(sum(seg_result.pca_explained_variance) * 100, 1)
        ax.set_title(f"Customer Segments in 2D PCA Space ({var_pct}% Variance Explained)")
        fig.tight_layout()
        out_path = self.figures_dir / "08_customer_pca_clusters.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_order_anomalies(self, anomaly_result: AnomalyResult) -> Path:
        """Save quantity vs delay_days scatter highlighting Isolation Forest anomalies."""
        scored = anomaly_result.scored_orders
        fig, ax = plt.subplots(figsize=(8, 4.8))
        normal = scored[~scored["is_anomaly"]]
        flagged = scored[scored["is_anomaly"]]
        ax.scatter(normal["delay_days"], normal["quantity"], alpha=0.45, s=20, label="Normal Orders")
        ax.scatter(flagged["delay_days"], flagged["quantity"], color="crimson", s=45, label="Flagged Anomalies")
        ax.set_title("Order Anomalies: Quantity vs. Fulfillment Delay")
        ax.set_xlabel("Delay Days (actual - promised)")
        ax.set_ylabel("Order Quantity")
        ax.legend()
        fig.tight_layout()
        out_path = self.figures_dir / "09_order_anomalies.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path
