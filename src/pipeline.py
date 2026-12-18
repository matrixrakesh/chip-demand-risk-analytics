"""Single consolidated OOP pipeline orchestrator for Phases 1–8.

Usage:
  python -m src.pipeline --phase all
  python -m src.pipeline --phase 1
"""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.data.clean_split import (
    ChronologicalSplitter,
    CustomerDataCleaner,
    MarketDataCleaner,
    OrderDataCleaner,
)
from src.data.ingest_validate import DataValidator
from src.eda.run_eda import ExploratoryAnalyzer
from src.evaluation.evaluate_all import ModelEvaluator
from src.features.build_features import FeatureEngineer, LeakageGuard
from src.inference.scenario_predictor import ScenarioPredictor
from src.models.train_anomaly import OrderAnomalyTrainer
from src.models.train_forecast import ForecastTrainer
from src.models.train_segmentation import CustomerSegmentationTrainer
from src.models.train_shortage import ShortageTrainer
from src.monitoring.drift_checks import PipelineMonitor


class BasePhase(ABC):
    """Abstract base class for an executable pipeline phase with relative-path reports."""

    phase_id: int
    slug: str
    title: str

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.config.paths.ensure_directories()

    @property
    def report_path(self) -> Path:
        return self.config.paths.phases_dir / f"phase_{self.phase_id}_{self.slug}.json"

    def save_report(self, payload: dict[str, Any]) -> Path:
        self.report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.report_path

    def load_phase_report(self, phase_id: int, slug: str) -> dict[str, Any]:
        target = self.config.paths.phases_dir / f"phase_{phase_id}_{slug}.json"
        if not target.exists():
            raise FileNotFoundError(
                f"Required output from Phase {phase_id} not found at {target}. Run Phase {phase_id} first."
            )
        return json.loads(target.read_text(encoding="utf-8"))

    @abstractmethod
    def execute(self) -> dict[str, Any]:
        """Run phase logic, persist artifacts, and return structured phase summary."""


class Phase1ConfigSetup(BasePhase):
    phase_id = 1
    slug = "config_setup"
    title = "Business Framing & Configuration Setup"

    def execute(self) -> dict[str, Any]:
        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "seed": self.config.seed,
            "test_weeks": self.config.test_weeks,
            "cv_splits": self.config.cv_splits,
            "outlier_median_multiplier": self.config.outlier_median_multiplier,
            "n_clusters": self.config.n_clusters,
            "anomaly_contamination": self.config.anomaly_contamination,
            "missed_shortage_cost": self.config.missed_shortage_cost,
            "false_alarm_cost": self.config.false_alarm_cost,
            "config_source": self.config.paths.to_relative(self.config.paths.config_path),
            "feature_counts": {
                "demand": len(self.config.features.demand_features),
                "supply": len(self.config.features.supply_features),
                "shortage": len(self.config.features.shortage_features),
                "customers": len(self.config.features.customer_features),
                "orders": len(self.config.features.order_features),
            },
        }
        self.save_report(summary)
        return summary


class Phase2DataIngestion(BasePhase):
    phase_id = 2
    slug = "data_ingestion"
    title = "Data Ingestion & Schema Validation"

    def execute(self) -> dict[str, Any]:
        bundle = DataValidator(self.config.paths).load_and_validate()
        summary = {"phase": self.phase_id, "title": self.title, "audit": bundle.audit_report}
        self.save_report(summary)
        return summary


class Phase3ExploratoryAnalysis(BasePhase):
    phase_id = 3
    slug = "eda"
    title = "Exploratory Data Analysis & VIF Diagnostics"

    def execute(self) -> dict[str, Any]:
        bundle = DataValidator(self.config.paths).load_and_validate()
        market_stateless, _ = MarketDataCleaner.preprocess_stateless(bundle.market)
        market_eda = MarketDataCleaner(self.config.outlier_median_multiplier).fit_transform(market_stateless)
        customers_eda = CustomerDataCleaner().fit_transform(bundle.customers)
        orders_eda = OrderDataCleaner().fit_transform(bundle.orders)

        eda_metrics = ExploratoryAnalyzer(
            self.config.paths.figures_dir, self.config.features
        ).run(market_eda, customers_eda, orders_eda)
        eda_metrics["figures"] = [
            self.config.paths.to_relative(Path(p)) for p in eda_metrics["figures"]
        ]
        summary = {"phase": self.phase_id, "title": self.title, **eda_metrics}
        self.save_report(summary)
        return summary


class Phase4CleanAndSplit(BasePhase):
    phase_id = 4
    slug = "clean_split"
    title = "Chronological Split & Leakage-Free Cleaning"

    def execute(self) -> dict[str, Any]:
        bundle = DataValidator(self.config.paths).load_and_validate()
        market_stateless, n_mkt_dups = MarketDataCleaner.preprocess_stateless(bundle.market)

        splitter = ChronologicalSplitter(test_weeks=self.config.test_weeks)
        raw_train, raw_test = splitter.split(market_stateless)
        LeakageGuard.validate_temporal_split(raw_train, raw_test)

        train_cleaner = MarketDataCleaner(outlier_multiplier=self.config.outlier_median_multiplier)
        market_train = train_cleaner.fit_transform(raw_train)
        train_stats = dict(train_cleaner.cleaning_stats_)
        train_stats["duplicates_removed"] += n_mkt_dups

        test_cleaner = MarketDataCleaner(
            outlier_multiplier=self.config.outlier_median_multiplier,
            filter_outliers_on_transform=False,
        )
        test_cleaner.demand_medians_ = train_cleaner.demand_medians_
        test_cleaner.impute_medians_ = train_cleaner.impute_medians_
        market_test = test_cleaner.transform(raw_test)

        cust_cleaner = CustomerDataCleaner()
        customers_clean = cust_cleaner.fit_transform(bundle.customers)
        ord_cleaner = OrderDataCleaner()
        orders_clean = ord_cleaner.fit_transform(bundle.orders)

        proc = self.config.paths.processed_dir
        market_train.to_csv(proc / "market_train_clean.csv", index=False)
        market_test.to_csv(proc / "market_test_clean.csv", index=False)
        customers_clean.to_csv(proc / "customers_clean.csv", index=False)
        orders_clean.to_csv(proc / "orders_clean.csv", index=False)

        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "cutoff_date": str(splitter.cutoff_date_.date()),
            "market_train": train_stats,
            "market_test_rows": int(len(market_test)),
            "customers": cust_cleaner.cleaning_stats_,
            "orders": ord_cleaner.cleaning_stats_,
        }
        self.save_report(summary)
        return summary


class Phase5FeatureEngineering(BasePhase):
    phase_id = 5
    slug = "feature_engineering"
    title = "Feature Engineering & Leakage Verification"

    def execute(self) -> dict[str, Any]:
        clean_report = self.load_phase_report(4, "clean_split")
        cutoff = pd.Timestamp(clean_report["cutoff_date"])
        proc = self.config.paths.processed_dir

        market_train = pd.read_csv(proc / "market_train_clean.csv", parse_dates=["week_start"])
        market_test = pd.read_csv(proc / "market_test_clean.csv", parse_dates=["week_start"])
        market_all = pd.concat([market_train, market_test], ignore_index=True)

        engineer = FeatureEngineer(self.config.features)
        featured = engineer.add_temporal_features(market_all)
        train_feat = featured[featured["week_start"] < cutoff].reset_index(drop=True)
        test_feat = featured[featured["week_start"] >= cutoff].reset_index(drop=True)
        LeakageGuard.validate_temporal_split(train_feat, test_feat)

        Xd_tr = engineer.build_design_matrix(train_feat, self.config.features.demand_features, "demand", fit=True)
        Xd_te = engineer.build_design_matrix(test_feat, self.config.features.demand_features, "demand", fit=False)
        Xs_tr = engineer.build_design_matrix(train_feat, self.config.features.supply_features, "supply", fit=True)
        Xs_te = engineer.build_design_matrix(test_feat, self.config.features.supply_features, "supply", fit=False)
        Xc_tr = engineer.build_design_matrix(train_feat, self.config.features.shortage_features, "shortage", fit=True)
        Xc_te = engineer.build_design_matrix(test_feat, self.config.features.shortage_features, "shortage", fit=False)

        train_feat.to_csv(proc / "market_train_features.csv", index=False)
        test_feat.to_csv(proc / "market_test_features.csv", index=False)
        joblib.dump(
            {
                "encoders": engineer.encoders_,
                "Xd_tr": Xd_tr,
                "Xd_te": Xd_te,
                "Xs_tr": Xs_tr,
                "Xs_te": Xs_te,
                "Xc_tr": Xc_tr,
                "Xc_te": Xc_te,
            },
            self.config.paths.models_dir / "feature_matrices.joblib",
        )

        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "train_rows": int(len(train_feat)),
            "test_rows": int(len(test_feat)),
            "demand_feature_cols": list(Xd_tr.columns),
            "supply_feature_cols": list(Xs_tr.columns),
            "shortage_feature_cols": list(Xc_tr.columns),
            "leakage_checks_passed": True,
        }
        self.save_report(summary)
        return summary


class Phase6ModelTraining(BasePhase):
    phase_id = 6
    slug = "model_training"
    title = "Model Training, Tuning & Cross-Validation"

    def execute(self) -> dict[str, Any]:
        proc = self.config.paths.processed_dir
        models_dir = self.config.paths.models_dir

        train_feat = pd.read_csv(proc / "market_train_features.csv", parse_dates=["week_start"])
        test_feat = pd.read_csv(proc / "market_test_features.csv", parse_dates=["week_start"])
        customers_clean = pd.read_csv(proc / "customers_clean.csv")
        orders_clean = pd.read_csv(proc / "orders_clean.csv")
        feat_bundle = joblib.load(models_dir / "feature_matrices.joblib")

        Xd_tr, Xd_te = feat_bundle["Xd_tr"], feat_bundle["Xd_te"]
        Xs_tr, Xs_te = feat_bundle["Xs_tr"], feat_bundle["Xs_te"]
        Xc_tr, Xc_te = feat_bundle["Xc_tr"], feat_bundle["Xc_te"]
        yd_tr, yd_te = train_feat["units_demanded"], test_feat["units_demanded"]
        ys_tr, ys_te = train_feat["units_available"], test_feat["units_available"]
        yc_tr, yc_te = train_feat["shortage_flag"], test_feat["shortage_flag"]

        splitter = ChronologicalSplitter(test_weeks=self.config.test_weeks)
        cv_folds = list(splitter.expanding_cv_splits(train_feat, n_splits=self.config.cv_splits))

        demand_trainer = ForecastTrainer("demand", seed=self.config.seed)
        demand_results = demand_trainer.train_and_evaluate(
            Xd_tr, yd_tr, Xd_te, yd_te,
            baseline_preds=test_feat["demand_lag1"].to_numpy(),
            baseline_name="Naive (last week)",
            cv_splits=iter(cv_folds),
        )

        supply_trainer = ForecastTrainer("supply", seed=self.config.seed)
        supply_results = supply_trainer.train_and_evaluate(
            Xs_tr, ys_tr, Xs_te, ys_te,
            baseline_preds=np.full(len(ys_te), float(ys_tr.mean())),
            baseline_name="Training mean",
            cv_splits=iter(cv_folds),
        )

        shortage_trainer = ShortageTrainer(seed=self.config.seed)
        shortage_results = shortage_trainer.train_and_evaluate(
            Xc_tr, yc_tr, Xc_te, yc_te,
            demand_test_pred=demand_trainer.champion.predictions,
            supply_test_pred=supply_trainer.champion.predictions,
            missed_shortage_cost=self.config.missed_shortage_cost,
            false_alarm_cost=self.config.false_alarm_cost,
        )
        leaky_control_f1 = shortage_trainer.run_leakage_negative_control(
            train_feat, test_feat, Xc_tr, yc_tr, Xc_te, yc_te
        )

        seg_trainer = CustomerSegmentationTrainer(
            feature_cols=self.config.features.customer_features,
            n_clusters=self.config.n_clusters,
            k_range=self.config.cluster_k_range,
            seed=self.config.seed,
        )
        seg_result = seg_trainer.fit_transform(customers_clean)
        seg_result.segmented_customers.to_csv(proc / "customers_segmented.csv", index=False)

        anomaly_trainer = OrderAnomalyTrainer(
            feature_cols=self.config.features.order_features,
            contamination=self.config.anomaly_contamination,
            seed=self.config.seed,
        )
        anomaly_result = anomaly_trainer.fit_transform(orders_clean)
        anomaly_result.flagged_orders.to_csv(proc / "orders_flagged_anomalies.csv", index=False)

        joblib.dump(
            {
                "demand_trainer": demand_trainer,
                "supply_trainer": supply_trainer,
                "shortage_trainer": shortage_trainer,
                "leaky_control_f1": leaky_control_f1,
                "seg_result": seg_result,
                "anomaly_result": anomaly_result,
            },
            models_dir / "trained_models_bundle.joblib",
        )

        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "demand_champion": demand_trainer.champion_name_,
            "demand_models": {k: {**v.metrics, **v.cv_metrics} for k, v in demand_results.items()},
            "supply_champion": supply_trainer.champion_name_,
            "supply_models": {k: {**v.metrics, **v.cv_metrics} for k, v in supply_results.items()},
            "shortage_champion": shortage_trainer.champion_name_,
            "shortage_models": {k: v.metrics for k, v in shortage_results.items()},
            "shortage_cost_analysis": shortage_trainer.cost_analysis_,
            "leakage_negative_control_f1": leaky_control_f1,
            "customer_pca_variance": seg_result.pca_explained_variance,
            "order_anomaly_ground_truth": anomaly_result.ground_truth_metrics,
            "flagged_orders_count": int(len(anomaly_result.flagged_orders)),
        }
        self.save_report(summary)
        return summary


class Phase7ModelEvaluation(BasePhase):
    phase_id = 7
    slug = "evaluation"
    title = "Model Evaluation, Explainability & Error Analysis"

    def execute(self) -> dict[str, Any]:
        proc = self.config.paths.processed_dir
        models_dir = self.config.paths.models_dir

        train_feat = pd.read_csv(proc / "market_train_features.csv", parse_dates=["week_start"])
        test_feat = pd.read_csv(proc / "market_test_features.csv", parse_dates=["week_start"])
        feat_bundle = joblib.load(models_dir / "feature_matrices.joblib")
        trained = joblib.load(models_dir / "trained_models_bundle.joblib")

        demand_trainer: ForecastTrainer = trained["demand_trainer"]
        shortage_trainer: ShortageTrainer = trained["shortage_trainer"]
        seg_result = trained["seg_result"]
        anomaly_result = trained["anomaly_result"]

        evaluator = ModelEvaluator(self.config.paths.figures_dir)
        p6 = evaluator.plot_demand_forecast(test_feat, test_feat["units_demanded"], demand_trainer.results_)
        p7 = evaluator.plot_shortage_confusion_matrix(shortage_trainer.champion)
        p8 = evaluator.plot_customer_pca(seg_result)
        p9 = evaluator.plot_order_anomalies(anomaly_result)

        demand_imp = evaluator.extract_feature_importance(
            demand_trainer.champion.estimator, list(feat_bundle["Xd_tr"].columns)
        )
        shortage_imp = evaluator.extract_feature_importance(
            shortage_trainer.results_["Random Forest"].estimator, list(feat_bundle["Xc_tr"].columns)
        )
        sliced_mae = evaluator.slice_regression_mae(
            test_feat, test_feat["units_demanded"], demand_trainer.champion.predictions
        )
        slice_series = evaluator.build_slice_series(
            test_feat,
            test_feat["units_demanded"],
            demand_trainer.results_,
            demand_trainer.champion_name_,
        )

        monitor = PipelineMonitor()
        drift_report = monitor.check_feature_drift(train_feat, test_feat)
        health_report = monitor.check_performance_health(
            demand_mae=demand_trainer.champion.metrics["MAE"],
            naive_mae=demand_trainer.results_["Naive (last week)"].metrics["MAE"],
            shortage_recall=shortage_trainer.champion.metrics["Recall"],
            drift_report=drift_report,
        )

        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "figures": [self.config.paths.to_relative(p) for p in (p6, p7, p8, p9)],
            "demand_sliced_mae": sliced_mae,
            "demand_slice_series": slice_series,
            "demand_top_features": demand_imp,
            "shortage_rf_top_features": shortage_imp,
            "shortage_confusion_matrix": shortage_trainer.champion.extra["confusion_matrix"],
            "kmeans_ward_ari": seg_result.kmeans_ward_ari,
            "elbow": seg_result.elbow_table.to_dict(orient="records"),
            "kmeans_sizes": seg_result.kmeans_sizes,
            "ward_sizes": seg_result.ward_sizes,
            "segment_profiles": seg_result.cluster_profiles.reset_index().to_dict(orient="records"),
            "anomaly_sensitivity": anomaly_result.sensitivity_summary,
            "anomaly_ground_truth": anomaly_result.ground_truth_metrics,
            "monitoring": {"feature_drift": drift_report, "health": health_report},
        }
        self.save_report(summary)
        return summary


class Phase8PackagingAndScenario(BasePhase):
    phase_id = 8
    slug = "packaging_scenario"
    title = "Model Packaging & What-If Scenario Engine"

    def execute(self) -> dict[str, Any]:
        proc = self.config.paths.processed_dir
        models_dir = self.config.paths.models_dir

        test_feat = pd.read_csv(proc / "market_test_features.csv", parse_dates=["week_start"])
        feat_bundle = joblib.load(models_dir / "feature_matrices.joblib")
        trained = joblib.load(models_dir / "trained_models_bundle.joblib")

        demand_trainer: ForecastTrainer = trained["demand_trainer"]
        supply_trainer: ForecastTrainer = trained["supply_trainer"]
        shortage_trainer: ShortageTrainer = trained["shortage_trainer"]

        predictor = ScenarioPredictor(
            demand_model=demand_trainer.champion.estimator,
            supply_model=supply_trainer.champion.estimator,
            demand_encoder=feat_bundle["encoders"]["demand"],
            supply_encoder=feat_bundle["encoders"]["supply"],
            demand_numeric_cols=list(self.config.features.demand_features),
            supply_numeric_cols=list(self.config.features.supply_features),
        )
        bundle_path = predictor.save_bundle(models_dir)
        joblib.dump(shortage_trainer.results_["Random Forest"].estimator, models_dir / "shortage_rf.joblib")
        joblib.dump(shortage_trainer.results_["Logistic Regression"].estimator, models_dir / "shortage_logreg.joblib")
        joblib.dump(
            {
                "y_true": shortage_trainer.test_targets_.tolist(),
                "y_prob": shortage_trainer.test_probabilities_.tolist(),
            },
            models_dir / "shortage_test_probs.joblib",
        )
        joblib.dump(trained["seg_result"].kmeans, models_dir / "customer_kmeans.joblib")
        joblib.dump(trained["anomaly_result"].detector, models_dir / "order_isolation_forest.joblib")

        last_row = test_feat[(test_feat["gpu_family"] == "Helix") & (test_feat["region"] == "Americas")].iloc[-1]
        tight = predictor.predict_scenario(
            gpu_family="Helix",
            region="Americas",
            ai_demand_index=float(last_row["ai_demand_index"]) + 15.0,
            price_index=float(last_row["price_index"]),
            week_of_year=47,
            demand_lag1=float(last_row["units_demanded"]) * 1.15,
            demand_lag2=float(last_row["demand_lag1"]) * 1.15,
            demand_roll4=float(last_row["demand_roll4"]) * 1.15,
            fab_capacity_units=float(last_row["fab_capacity_units"]),
            inventory_start_units=float(last_row["inventory_start_units"]) * 0.3,
            yield_lag1=80.0,
            delay_lag1=0.8,
            lead_time_lag1=45.0,
        ).to_dict()
        easy = predictor.predict_scenario(
            gpu_family="Helix",
            region="Americas",
            ai_demand_index=float(last_row["ai_demand_index"]),
            price_index=float(last_row["price_index"]),
            week_of_year=20,
            demand_lag1=float(last_row["units_demanded"]),
            demand_lag2=float(last_row["demand_lag1"]),
            demand_roll4=float(last_row["demand_roll4"]),
            fab_capacity_units=float(last_row["fab_capacity_units"]) * 1.2,
            inventory_start_units=float(last_row["inventory_start_units"]) * 2.0,
            yield_lag1=90.0,
            delay_lag1=0.2,
            lead_time_lag1=26.0,
        ).to_dict()

        summary = {
            "phase": self.phase_id,
            "title": self.title,
            "serialized_bundle": self.config.paths.to_relative(bundle_path),
            "what_if_scenarios": {"tight": tight, "easy": easy},
        }
        self.save_report(summary)
        return summary


class SupplyChainPipeline:
    """Single consolidated OOP orchestrator for Phases 1–8 and unified metrics.json export."""

    PHASE_CLASSES: tuple[type[BasePhase], ...] = (
        Phase1ConfigSetup,
        Phase2DataIngestion,
        Phase3ExploratoryAnalysis,
        Phase4CleanAndSplit,
        Phase5FeatureEngineering,
        Phase6ModelTraining,
        Phase7ModelEvaluation,
        Phase8PackagingAndScenario,
    )

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_yaml()
        self.phases: dict[int, BasePhase] = {
            cls.phase_id: cls(self.config) for cls in self.PHASE_CLASSES
        }

    def run_phase(self, phase_id: int) -> dict[str, Any]:
        if phase_id not in self.phases:
            raise ValueError(f"Unknown phase_id={phase_id}. Valid phases: 1..8")
        phase = self.phases[phase_id]
        result = phase.execute()
        print(f"[Phase {phase.phase_id}] {phase.title} -> {self.config.paths.to_relative(phase.report_path)}")
        return result

    def consolidate_metrics(self, phase_results: dict[int, dict[str, Any]]) -> dict[str, Any]:
        """Build consolidated artifacts/metrics.json strictly using relative paths."""
        p2, p3, p4, p5, p6, p7, p8 = (phase_results[i] for i in range(2, 9))
        summary = {
            "ingestion_audit": p2["audit"],
            "cleaning": {
                "market_train": p4["market_train"],
                "customers": p4["customers"],
                "orders": p4["orders"],
                "split_cutoff_date": p4["cutoff_date"],
                "train_rows": p5["train_rows"],
                "test_rows": p5["test_rows"],
            },
            "eda": {k: v for k, v in p3.items() if k not in {"phase", "title"}},
            "demand_forecast": {
                "champion": p6["demand_champion"],
                "models": p6["demand_models"],
                "sliced_mae_by_family_region": p7["demand_sliced_mae"],
                "slice_series": p7["demand_slice_series"],
                "top_features": p7["demand_top_features"],
            },
            "supply_forecast": {
                "champion": p6["supply_champion"],
                "models": p6["supply_models"],
            },
            "shortage_prediction": {
                "champion": p6["shortage_champion"],
                "models": p6["shortage_models"],
                "cost_analysis": p6["shortage_cost_analysis"],
                "champion_confusion_matrix": p7["shortage_confusion_matrix"],
                "leakage_negative_control_f1": p6["leakage_negative_control_f1"],
                "rf_top_features": p7["shortage_rf_top_features"],
            },
            "customer_segmentation": {
                "elbow": p7["elbow"],
                "kmeans_sizes": p7["kmeans_sizes"],
                "ward_sizes": p7["ward_sizes"],
                "kmeans_ward_ari": p7["kmeans_ward_ari"],
                "pca_explained_variance": p6["customer_pca_variance"],
                "segment_profiles": p7["segment_profiles"],
            },
            "order_anomalies": {
                "total_orders": int(p4["orders"]["rows_remaining"]),
                "flagged_orders": p6["flagged_orders_count"],
                "ground_truth_metrics": p7["anomaly_ground_truth"],
                "sensitivity": p7["anomaly_sensitivity"],
            },
            "what_if_scenarios": p8["what_if_scenarios"],
            "monitoring": p7["monitoring"],
        }
        metrics_path = self.config.paths.artifacts_dir / "metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run_all(self) -> dict[str, Any]:
        """Run Phases 1–8 sequentially and write consolidated artifacts/metrics.json."""
        results = {pid: self.run_phase(pid) for pid in sorted(self.phases)}
        return self.consolidate_metrics(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chip Demand & Supply Chain ML Pipeline (Phases 1–8)")
    parser.add_argument("--phase", default="all", help="Phase number (1..8) or 'all'")
    args = parser.parse_args()

    pipeline = SupplyChainPipeline()
    if args.phase.lower() == "all":
        metrics = pipeline.run_all()
        sc = metrics["shortage_prediction"]["champion"]
        sc_scores = metrics["shortage_prediction"]["models"][sc]
        print("=== Pipeline Complete ===")
        print("Demand Champion :", metrics["demand_forecast"]["champion"], metrics["demand_forecast"]["models"][metrics["demand_forecast"]["champion"]])
        print("Supply Champion :", metrics["supply_forecast"]["champion"], metrics["supply_forecast"]["models"][metrics["supply_forecast"]["champion"]])
        print("Shortage Champion:", sc, sc_scores)
        print("Anomaly GT      :", metrics["order_anomalies"]["ground_truth_metrics"])
        print("Drift Health    :", metrics["monitoring"]["health"])
    else:
        res = pipeline.run_phase(int(args.phase))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
