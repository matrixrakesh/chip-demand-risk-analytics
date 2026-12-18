"""OOP service bridge connecting Django views to the src/ ML pipeline and artifacts."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd

from dashboard.models import AnomalyReview, ScenarioRun
from src.config import PipelineConfig
from src.inference.scenario_predictor import ScenarioPredictor
from src.models.train_shortage import CostOptimizer, ShortageTrainer
from src.pipeline import SupplyChainPipeline


class SupplyChainService:
    """Encapsulates artifact reading, cost-threshold evaluation, scenario inference, and triage."""

    FIGURE_CATALOG: tuple[tuple[str, str, str], ...] = (
        ("01_weekly_demand_by_family.png", "Weekly Demand by GPU Family", "EDA"),
        ("02_shortage_rates_and_capacity.png", "Shortage Rates & Capacity", "EDA"),
        ("03_correlation_heatmap.png", "Feature Correlation Heatmap", "EDA"),
        ("04_customer_distributions.png", "Customer Feature Distributions", "EDA"),
        ("05_order_delay_distribution.png", "Order Fulfillment Delays", "EDA"),
        ("06_demand_forecast_vs_actual.png", "Hold-Out Demand Forecast vs Actual", "Evaluation"),
        ("07_shortage_confusion_matrix.png", "Shortage Confusion Matrix", "Evaluation"),
        ("08_customer_pca_clusters.png", "Customer Segments in 2D PCA", "Evaluation"),
        ("09_order_anomalies.png", "Flagged Order Anomalies", "Evaluation"),
    )

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_yaml()

    def ensure_artifacts_ready(self) -> None:
        """Run the consolidated pipeline if serialized models or metrics are missing."""
        metrics_file = self.config.paths.artifacts_dir / "metrics.json"
        bundle_file = self.config.paths.models_dir / "scenario_bundle.joblib"
        probs_file = self.config.paths.models_dir / "shortage_test_probs.joblib"
        if not metrics_file.exists() or not bundle_file.exists() or not probs_file.exists():
            SupplyChainPipeline(self.config).run_all()

    def get_metrics(self) -> dict[str, Any]:
        """Return consolidated metrics.json payload."""
        self.ensure_artifacts_ready()
        metrics_file = self.config.paths.artifacts_dir / "metrics.json"
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    def get_figures(self) -> list[dict[str, str]]:
        """List available chart URLs and titles from reports/figures/."""
        self.ensure_artifacts_ready()
        figures = []
        for filename, title, category in self.FIGURE_CATALOG:
            if (self.config.paths.figures_dir / filename).exists():
                figures.append({
                    "url": f"/figures/{filename}",
                    "filename": filename,
                    "title": title,
                    "category": category,
                })
        return figures

    def evaluate_cost_threshold(
        self,
        missed_shortage_cost: float,
        false_alarm_cost: float,
        threshold: float,
    ) -> dict[str, Any]:
        """Compute live confusion matrix, Wilson CI, and business cost at a chosen threshold."""
        self.ensure_artifacts_ready()
        probs_bundle = joblib.load(self.config.paths.models_dir / "shortage_test_probs.joblib")
        y_true = probs_bundle["y_true"]
        y_prob = probs_bundle["y_prob"]

        optimizer = CostOptimizer(
            missed_shortage_cost=missed_shortage_cost,
            false_alarm_cost=false_alarm_cost,
        )
        sweep = optimizer.sweep(y_true, y_prob)
        current = optimizer.evaluate_threshold(y_true, y_prob, threshold)
        current["recall_ci95"] = ShortageTrainer.wilson_interval(current["tp"], current["tp"] + current["fn"])
        current["precision_ci95"] = ShortageTrainer.wilson_interval(current["tp"], current["tp"] + current["fp"])
        return {"current": current, "sweep": sweep}

    def get_overview_context(
        self,
        missed_shortage_cost: float | None = None,
        false_alarm_cost: float | None = None,
        threshold: float = 0.50,
        selected_slice: str = "",
    ) -> dict[str, Any]:
        """Build shared overview metrics, cost evaluation, slice series, and figure metadata."""
        metrics = self.get_metrics()
        figures = self.get_figures()

        cost_cfg = metrics["shortage_prediction"]["cost_analysis"]
        missed_cost = (
            float(missed_shortage_cost)
            if missed_shortage_cost is not None
            else float(cost_cfg["missed_shortage_cost"])
        )
        false_cost = (
            float(false_alarm_cost)
            if false_alarm_cost is not None
            else float(cost_cfg["false_alarm_cost"])
        )
        cost_eval = self.evaluate_cost_threshold(missed_cost, false_cost, threshold)

        demand_champ = metrics["demand_forecast"]["champion"]
        supply_champ = metrics["supply_forecast"]["champion"]
        shortage_champ = metrics["shortage_prediction"]["champion"]
        demand_scores = metrics["demand_forecast"]["models"][demand_champ]
        naive_mae = metrics["demand_forecast"]["models"]["Naive (last week)"]["MAE"]
        mae_gain_pct = round((1.0 - (demand_scores["MAE"] / naive_mae)) * 100.0, 1)

        slice_series = metrics["demand_forecast"].get("slice_series", {})
        slice_keys = sorted(slice_series.keys())
        resolved_slice = selected_slice if selected_slice in slice_series else (slice_keys[0] if slice_keys else "")

        return {
            "metrics": metrics,
            "missed_shortage_cost": missed_cost,
            "false_alarm_cost": false_cost,
            "threshold": threshold,
            "demand_champion_name": demand_champ,
            "demand_champion_scores": demand_scores,
            "naive_mae": naive_mae,
            "mae_gain_pct": mae_gain_pct,
            "supply_champion_name": supply_champ,
            "supply_champion_scores": metrics["supply_forecast"]["models"][supply_champ],
            "shortage_champion_name": shortage_champ,
            "shortage_champion_scores": metrics["shortage_prediction"]["models"][shortage_champ],
            "cost_current": cost_eval["current"],
            "cost_sweep": cost_eval["sweep"],
            "slice_keys": slice_keys,
            "selected_slice": resolved_slice,
            "slice_series_json": json.dumps(slice_series),
            "eval_figures": [
                f
                for f in figures
                if f["category"] == "Evaluation" and f["filename"] != "06_demand_forecast_vs_actual.png"
            ],
            "eda_figures": [f for f in figures if f["category"] == "EDA"],
        }

    def run_and_save_scenario(self, cleaned_data: dict[str, Any]) -> ScenarioRun:
        """Execute ScenarioPredictor using serialized models and persist the result in SQLite."""
        self.ensure_artifacts_ready()
        predictor = ScenarioPredictor.from_artifacts(self.config.paths.models_dir)
        out = predictor.predict_scenario(
            gpu_family=cleaned_data["gpu_family"],
            region=cleaned_data["region"],
            ai_demand_index=cleaned_data["ai_demand_index"],
            price_index=cleaned_data["price_index"],
            week_of_year=cleaned_data["week_of_year"],
            demand_lag1=cleaned_data["demand_lag1"],
            demand_lag2=cleaned_data["demand_lag2"],
            demand_roll4=cleaned_data["demand_roll4"],
            fab_capacity_units=cleaned_data["fab_capacity_units"],
            inventory_start_units=cleaned_data["inventory_start_units"],
            yield_lag1=cleaned_data["yield_lag1"],
            delay_lag1=cleaned_data["delay_lag1"],
            lead_time_lag1=cleaned_data["lead_time_lag1"],
            safety_buffer=cleaned_data.get("safety_buffer", 1.0),
        )
        return ScenarioRun.objects.create(
            gpu_family=cleaned_data["gpu_family"],
            region=cleaned_data["region"],
            ai_demand_index=cleaned_data["ai_demand_index"],
            price_index=cleaned_data["price_index"],
            week_of_year=cleaned_data["week_of_year"],
            demand_lag1=cleaned_data["demand_lag1"],
            demand_lag2=cleaned_data["demand_lag2"],
            demand_roll4=cleaned_data["demand_roll4"],
            fab_capacity_units=cleaned_data["fab_capacity_units"],
            inventory_start_units=cleaned_data["inventory_start_units"],
            yield_lag1=cleaned_data["yield_lag1"],
            delay_lag1=cleaned_data["delay_lag1"],
            lead_time_lag1=cleaned_data["lead_time_lag1"],
            safety_buffer=cleaned_data.get("safety_buffer", 1.0),
            forecast_demand=out.forecast_demand,
            forecast_supply=out.forecast_supply,
            gap=out.gap,
            coverage=out.coverage,
            shortage=out.shortage,
        )

    def get_flagged_orders_with_reviews(self) -> list[dict[str, Any]]:
        """Merge flagged anomalous orders CSV with SQLite AnomalyReview triage statuses."""
        self.ensure_artifacts_ready()
        csv_path = self.config.paths.processed_dir / "orders_flagged_anomalies.csv"
        df = pd.read_csv(csv_path)
        reviews = {r.order_id: r for r in AnomalyReview.objects.all()}

        records: list[dict[str, Any]] = []
        for row in df.to_dict(orient="records"):
            oid = str(row["order_id"])
            review = reviews.get(oid)
            records.append({
                "order_id": oid,
                "customer_id": row["customer_id"],
                "gpu_family": row["gpu_family"],
                "region": row["region"],
                "order_date": row["order_date"],
                "quantity": int(row["quantity"]),
                "unit_price_usd": round(float(row["unit_price_usd"]), 2),
                "delay_days": int(row["delay_days"]),
                "order_value_usd": round(float(row["order_value_usd"]), 2),
                "anomaly_score": round(float(row["anomaly_score"]), 4),
                "review_status": review.status if review else AnomalyReview.STATUS_PENDING,
                "review_status_label": review.get_status_display() if review else "Pending Review",
                "reviewer_note": review.reviewer_note if review else "",
            })
        return records

    def get_phase_statuses(self) -> list[dict[str, Any]]:
        """Inspect phase_1..phase_8 JSON reports on disk."""
        pipeline = SupplyChainPipeline(self.config)
        items = []
        for pid, phase in sorted(pipeline.phases.items()):
            exists = phase.report_path.exists()
            payload = json.loads(phase.report_path.read_text(encoding="utf-8")) if exists else None
            items.append({
                "phase_id": pid,
                "title": phase.title,
                "slug": phase.slug,
                "completed": exists,
                "report_name": phase.report_path.name,
                "summary": payload,
            })
        return items

    def execute_phase(self, phase_target: str) -> str:
        """Run either a single phase (1..8) or 'all', refreshing metrics.json on full run."""
        pipeline = SupplyChainPipeline(self.config)
        if phase_target == "all":
            pipeline.run_all()
            return "Executed all Phases 1–8 and refreshed pipeline artifacts and metrics."

        phase_id = int(phase_target)
        pipeline.run_phase(phase_id)
        return f"Executed Phase {phase_id} successfully."
