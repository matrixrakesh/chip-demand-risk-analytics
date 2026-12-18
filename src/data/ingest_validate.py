"""Phase 2: Data ingestion and schema/data-contract validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import PathConfig


@dataclass
class DatasetBundle:
    """Container holding raw DataFrames and their ingestion validation report."""

    market: pd.DataFrame
    customers: pd.DataFrame
    orders: pd.DataFrame
    audit_report: dict[str, Any] = field(default_factory=dict)


class DataValidator:
    """Loads raw CSV datasets and enforces schema and domain value contracts."""

    MARKET_REQUIRED_COLS = {
        "week_start",
        "gpu_family",
        "region",
        "units_demanded",
        "fab_capacity_units",
        "inventory_start_units",
        "avg_lead_time_days",
        "supplier_delay_index",
        "ai_demand_index",
        "price_index",
        "yield_rate_pct",
        "units_available",
        "shortage_flag",
    }
    CUSTOMER_REQUIRED_COLS = {
        "customer_id",
        "annual_units",
        "avg_order_units",
        "orders_per_year",
        "contract_months",
        "price_sensitivity_score",
    }
    ORDER_REQUIRED_COLS = {
        "order_id",
        "customer_id",
        "gpu_family",
        "region",
        "order_date",
        "quantity",
        "unit_price_usd",
        "promised_days",
        "actual_days",
        "is_injected_anomaly",
    }

    def __init__(self, paths: PathConfig) -> None:
        self.paths = paths

    @staticmethod
    def _check_required_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{name} dataset missing required columns: {missing}")

    @staticmethod
    def _validate_bounds(market: pd.DataFrame, orders: pd.DataFrame) -> None:
        if not set(market["shortage_flag"].dropna().unique()).issubset({0, 1}):
            raise ValueError("market['shortage_flag'] must contain only binary values {0, 1}.")
        if (market["yield_rate_pct"].dropna() < 0).any() or (market["yield_rate_pct"].dropna() > 100).any():
            raise ValueError("market['yield_rate_pct'] out of bounds [0, 100].")
        if (market["supplier_delay_index"].dropna() < 0).any() or (market["supplier_delay_index"].dropna() > 1).any():
            raise ValueError("market['supplier_delay_index'] out of bounds [0, 1].")
        if (orders["quantity"].dropna() <= 0).any() or (orders["unit_price_usd"].dropna() <= 0).any():
            raise ValueError("orders must have strictly positive quantity and unit_price_usd.")
        if not set(orders["is_injected_anomaly"].dropna().unique()).issubset({0, 1}):
            raise ValueError("orders['is_injected_anomaly'] must contain only binary values {0, 1}.")

    @staticmethod
    def _summarize_df(df: pd.DataFrame) -> dict[str, Any]:
        missing_counts = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
        return {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "duplicates": int(df.duplicated().sum()),
            "missing_by_column": missing_counts,
        }

    def load_and_validate(self) -> DatasetBundle:
        """Read raw CSVs, validate schemas & constraints, and return a DatasetBundle."""
        market = pd.read_csv(self.paths.market_raw_path, parse_dates=["week_start"])
        customers = pd.read_csv(self.paths.customers_raw_path)
        orders = pd.read_csv(self.paths.orders_raw_path, parse_dates=["order_date"])

        self._check_required_columns(market, self.MARKET_REQUIRED_COLS, "market")
        self._check_required_columns(customers, self.CUSTOMER_REQUIRED_COLS, "customers")
        self._check_required_columns(orders, self.ORDER_REQUIRED_COLS, "orders")
        self._validate_bounds(market, orders)

        audit = {
            "market": {
                **self._summarize_df(market),
                "raw_region_labels": sorted(market["region"].astype(str).unique().tolist()),
                "gpu_families": sorted(market["gpu_family"].astype(str).unique().tolist()),
                "date_min": str(market["week_start"].min().date()),
                "date_max": str(market["week_start"].max().date()),
            },
            "customers": self._summarize_df(customers),
            "orders": {
                **self._summarize_df(orders),
                "injected_anomalies_raw": int(orders["is_injected_anomaly"].sum()),
            },
        }
        return DatasetBundle(market=market, customers=customers, orders=orders, audit_report=audit)
