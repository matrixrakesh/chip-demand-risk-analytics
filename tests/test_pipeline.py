"""Automated pytest suite covering data contracts, leakage guards, drift, cost optimization, and pipeline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import PipelineConfig
from src.data.clean_split import ChronologicalSplitter, MarketDataCleaner
from src.data.ingest_validate import DataValidator
from src.features.build_features import FeatureEngineer, LeakageError, LeakageGuard
from src.inference.scenario_predictor import ScenarioPredictor
from src.models.train_shortage import CostOptimizer, ShortageTrainer
from src.monitoring.drift_checks import PipelineMonitor
from src.pipeline import SupplyChainPipeline


def test_data_validator_loads_and_checks_schema() -> None:
    cfg = PipelineConfig.from_yaml()
    bundle = DataValidator(cfg.paths).load_and_validate()
    assert len(bundle.market) > 500
    assert len(bundle.customers) > 200
    assert len(bundle.orders) > 500
    assert bundle.audit_report["market"]["duplicates"] > 0
    assert bundle.audit_report["orders"]["injected_anomalies_raw"] == 20


def test_chronological_split_and_train_only_cleaning() -> None:
    cfg = PipelineConfig.from_yaml()
    bundle = DataValidator(cfg.paths).load_and_validate()
    stateless, _ = MarketDataCleaner.preprocess_stateless(bundle.market)
    splitter = ChronologicalSplitter(test_weeks=cfg.test_weeks)
    train_df, test_df = splitter.split(stateless)

    LeakageGuard.validate_temporal_split(train_df, test_df)
    assert test_df["week_start"].nunique() == cfg.test_weeks

    cleaner = MarketDataCleaner(outlier_multiplier=cfg.outlier_median_multiplier)
    train_clean = cleaner.fit_transform(train_df)
    assert train_clean["inventory_start_units"].isna().sum() == 0
    assert train_clean["avg_lead_time_days"].isna().sum() == 0
    assert set(train_clean["region"].unique()) == {"Americas", "Asia Pacific", "Europe"}


def test_lag_features_exclude_current_row_and_lag_realized_ops() -> None:
    df = pd.DataFrame({
        "week_start": pd.date_range("2024-01-01", periods=6, freq="W-MON"),
        "gpu_family": ["Helix"] * 6,
        "region": ["Americas"] * 6,
        "units_demanded": [100, 200, 300, 400, 500, 9999],
        "yield_rate_pct": [80.0, 81.0, 82.0, 83.0, 84.0, 99.0],
        "supplier_delay_index": [0.2, 0.3, 0.4, 0.5, 0.6, 0.99],
        "avg_lead_time_days": [20.0, 21.0, 22.0, 23.0, 24.0, 60.0],
    })
    feat = FeatureEngineer.add_temporal_features(df)
    assert len(feat) == 2
    assert feat.loc[0, "demand_lag1"] == 400
    assert feat.loc[0, "demand_roll4"] == pytest.approx((100 + 200 + 300 + 400) / 4.0)
    assert feat.loc[1, "demand_roll4"] == pytest.approx((200 + 300 + 400 + 500) / 4.0)
    # Current-week spike in yield_rate_pct (99.0) must NOT appear in row 1's yield_lag1
    assert feat.loc[1, "yield_lag1"] == pytest.approx(84.0)
    assert feat.loc[1, "delay_lag1"] == pytest.approx(0.6)


def test_leakage_guard_rejects_outcome_and_same_week_realized_columns() -> None:
    cfg = PipelineConfig.from_yaml()
    guard = LeakageGuard(cfg.features.banned_leaky_columns)
    for bad_col in ("coverage_ratio", "units_available", "yield_rate_pct", "is_injected_anomaly"):
        with pytest.raises(LeakageError):
            guard.validate_feature_columns(["demand_lag1", bad_col], "test_task")


def test_cost_optimizer_and_wilson_interval() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.7, 0.3, 0.6, 0.2, 0.1])
    opt = CostOptimizer(missed_shortage_cost=100000.0, false_alarm_cost=10000.0)
    res_low = opt.evaluate_threshold(y_true, y_prob, 0.25)
    res_high = opt.evaluate_threshold(y_true, y_prob, 0.80)
    assert res_low["tp"] == 3 and res_low["fn"] == 0
    assert res_low["expected_cost"] < res_high["expected_cost"]

    ci = ShortageTrainer.wilson_interval(37, 40)
    assert 0.75 < ci[0] < 0.925 < ci[1] < 1.0


def test_pipeline_monitor_drift_and_retrain_consistency() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({
        "yield_rate_pct": rng.normal(87, 3, 200),
        "supplier_delay_index": rng.normal(0.35, 0.1, 200),
        "fab_capacity_units": rng.normal(30000, 3000, 200),
        "ai_demand_index": np.linspace(90, 120, 200) + rng.normal(0, 1.5, 200),
        "price_index": np.linspace(105, 98, 200) + rng.normal(0, 1.0, 200),
    })
    cur_stationary = pd.DataFrame({
        "yield_rate_pct": rng.normal(87, 3, 100),
        "supplier_delay_index": rng.normal(0.35, 0.1, 100),
        "fab_capacity_units": rng.normal(30000, 3000, 100),
        "ai_demand_index": np.linspace(121, 136, 100) + rng.normal(0, 1.5, 100),
        "price_index": np.linspace(98, 95, 100) + rng.normal(0, 1.0, 100),
    })
    monitor = PipelineMonitor()
    drift_ok = monitor.check_feature_drift(ref, cur_stationary)
    # Macro indices differ in level, but diff1 is stationary -> actionable_drift should be False
    assert drift_ok["ai_demand_index"]["actionable_drift"] is False
    health_ok = monitor.check_performance_health(1400, 1600, 0.90, drift_report=drift_ok)
    assert health_ok["retrain_recommended"] is False

    cur_shifted = cur_stationary.copy()
    cur_shifted["yield_rate_pct"] = rng.normal(72, 2, 100)
    drift_bad = monitor.check_feature_drift(ref, cur_shifted)
    assert drift_bad["yield_rate_pct"]["actionable_drift"] is True
    health_bad = monitor.check_performance_health(1400, 1600, 0.90, drift_report=drift_bad)
    assert health_bad["retrain_recommended"] is True


def test_consolidated_pipeline_relative_paths_and_scenario_inference() -> None:
    cfg = PipelineConfig.from_yaml()
    pipeline = SupplyChainPipeline(cfg)
    results = pipeline.run_all()

    metrics_text = (cfg.paths.artifacts_dir / "metrics.json").read_text(encoding="utf-8")
    assert str(cfg.paths.root) not in metrics_text
    parsed = json.loads(metrics_text)
    assert parsed["order_anomalies"]["ground_truth_metrics"]["injected_total"] == 20
    assert "optimal" in parsed["shortage_prediction"]["cost_analysis"]

    predictor = ScenarioPredictor.from_artifacts(cfg.paths.models_dir)
    out = predictor.predict_scenario(
        gpu_family="Helix",
        region="Americas",
        ai_demand_index=135.0,
        price_index=98.0,
        week_of_year=47,
        demand_lag1=42000.0,
        demand_lag2=40000.0,
        demand_roll4=39500.0,
        fab_capacity_units=48000.0,
        inventory_start_units=5000.0,
        yield_lag1=80.0,
        delay_lag1=0.8,
        lead_time_lag1=45.0,
    )
    assert out.forecast_demand >= 0
    assert out.forecast_supply >= 0
    assert out.shortage in {"YES", "no"}
    assert results["demand_forecast"]["champion"] in results["demand_forecast"]["models"]
