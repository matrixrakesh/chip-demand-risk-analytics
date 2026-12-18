"""Central configuration objects for the Chip Demand & Supply Chain ML pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations for raw data, processed outputs, artifacts, and reports."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def phases_dir(self) -> Path:
        return self.artifacts_dir / "phases"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def config_path(self) -> Path:
        return self.root / "configs" / "pipeline_config.yaml"

    @property
    def market_raw_path(self) -> Path:
        return self.raw_dir / "gpu_market_weekly.csv"

    @property
    def customers_raw_path(self) -> Path:
        return self.raw_dir / "gpu_customers.csv"

    @property
    def orders_raw_path(self) -> Path:
        return self.raw_dir / "gpu_orders.csv"

    def to_relative(self, path: Path) -> str:
        """Convert an absolute path inside the repository to a portable POSIX relative path."""
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def ensure_directories(self) -> None:
        """Create output directories if they do not exist."""
        for directory in (
            self.processed_dir,
            self.artifacts_dir,
            self.models_dir,
            self.phases_dir,
            self.reports_dir,
            self.figures_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FeatureRegistry:
    """Canonical feature definitions and strict leakage exclusions per ML task.

    Ex-ante planned weekly inputs (`fab_capacity_units`, `inventory_start_units`,
    market indices) are paired strictly with lagged realized operational inputs
    (`yield_lag1`, `delay_lag1`, `lead_time_lag1`) so no same-week realized outcomes leak.
    """

    categorical_cols: tuple[str, ...] = ("gpu_family", "region")

    demand_features: tuple[str, ...] = (
        "demand_lag1",
        "demand_lag2",
        "demand_roll4",
        "ai_demand_index",
        "price_index",
        "week_of_year",
        "week_sin",
        "week_cos",
        "fab_capacity_units",
        "inventory_start_units",
    )

    supply_features: tuple[str, ...] = (
        "fab_capacity_units",
        "inventory_start_units",
        "yield_lag1",
        "delay_lag1",
        "lead_time_lag1",
    )

    shortage_features: tuple[str, ...] = (
        "fab_capacity_units",
        "inventory_start_units",
        "yield_lag1",
        "delay_lag1",
        "lead_time_lag1",
        "demand_lag1",
        "demand_roll4",
        "ai_demand_index",
    )

    customer_features: tuple[str, ...] = (
        "annual_units",
        "avg_order_units",
        "orders_per_year",
        "contract_months",
        "price_sensitivity_score",
    )

    order_features: tuple[str, ...] = (
        "quantity",
        "unit_price_usd",
        "delay_days",
    )

    banned_leaky_columns: tuple[str, ...] = (
        "units_demanded",
        "units_available",
        "shortage_flag",
        "coverage_ratio",
        "yield_rate_pct",
        "supplier_delay_index",
        "avg_lead_time_days",
        "is_injected_anomaly",
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration aggregating paths, feature specs, and business costs."""

    seed: int = 42
    test_weeks: int = 24
    cv_splits: int = 4
    outlier_median_multiplier: float = 5.0
    n_clusters: int = 4
    cluster_k_range: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
    anomaly_contamination: float = 0.02
    missed_shortage_cost: float = 250000.0
    false_alarm_cost: float = 35000.0
    paths: PathConfig = field(default_factory=PathConfig)
    features: FeatureRegistry = field(default_factory=FeatureRegistry)

    @classmethod
    def from_yaml(cls, yaml_path: Path | None = None) -> PipelineConfig:
        """Load pipeline configuration from YAML, falling back to defaults if absent."""
        paths = PathConfig()
        target = yaml_path or paths.config_path
        if not target.exists():
            return cls(paths=paths)

        raw: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        feat_raw = raw.get("features", {})
        defaults = FeatureRegistry()
        features = FeatureRegistry(
            categorical_cols=tuple(feat_raw.get("categorical_cols", defaults.categorical_cols)),
            demand_features=tuple(feat_raw.get("demand_features", defaults.demand_features)),
            supply_features=tuple(feat_raw.get("supply_features", defaults.supply_features)),
            shortage_features=tuple(feat_raw.get("shortage_features", defaults.shortage_features)),
            customer_features=tuple(feat_raw.get("customer_features", defaults.customer_features)),
            order_features=tuple(feat_raw.get("order_features", defaults.order_features)),
            banned_leaky_columns=tuple(feat_raw.get("banned_leaky_columns", defaults.banned_leaky_columns)),
        )
        return cls(
            seed=int(raw.get("seed", 42)),
            test_weeks=int(raw.get("test_weeks", 24)),
            cv_splits=int(raw.get("cv_splits", 4)),
            outlier_median_multiplier=float(raw.get("outlier_median_multiplier", 5.0)),
            n_clusters=int(raw.get("n_clusters", 4)),
            cluster_k_range=tuple(raw.get("cluster_k_range", (2, 3, 4, 5, 6, 7))),
            anomaly_contamination=float(raw.get("anomaly_contamination", 0.02)),
            missed_shortage_cost=float(raw.get("missed_shortage_cost", 250000.0)),
            false_alarm_cost=float(raw.get("false_alarm_cost", 35000.0)),
            paths=paths,
            features=features,
        )
