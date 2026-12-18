"""Phase 5: Feature engineering, categorical encoding, and leakage prevention guards."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.config import FeatureRegistry


class LeakageError(ValueError):
    """Raised when target, outcome, or future columns appear in predictor sets."""


class LeakageGuard:
    """Enforces forecast-time availability and target-exclusion rules."""

    def __init__(self, banned_columns: Sequence[str]) -> None:
        self.banned_columns = set(banned_columns)

    def validate_feature_columns(self, columns: Sequence[str], task_name: str) -> None:
        """Fail fast if any banned outcome, realized same-week, or ground-truth column is included."""
        violations = sorted(self.banned_columns.intersection(columns))
        if violations:
            raise LeakageError(
                f"Data leakage detected in '{task_name}' feature set: {violations} must be excluded."
            )

    @staticmethod
    def validate_temporal_split(train_df: pd.DataFrame, test_df: pd.DataFrame, date_col: str = "week_start") -> None:
        """Verify strict chronological separation between training and hold-out test periods."""
        if train_df.empty or test_df.empty:
            raise LeakageError("Both train and test splits must be non-empty.")
        if train_df[date_col].max() >= test_df[date_col].min():
            raise LeakageError(
                f"Temporal leakage: train max date ({train_df[date_col].max()}) >= test min date ({test_df[date_col].min()})."
            )


class FeatureEngineer:
    """Creates lag/rolling demand features, lagged operational metrics, and design matrices."""

    def __init__(self, registry: FeatureRegistry) -> None:
        self.registry = registry
        self.guard = LeakageGuard(registry.banned_leaky_columns)
        self.encoders_: dict[str, ColumnTransformer] = {}

    @staticmethod
    def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
        """Sort within (gpu_family, region) and compute strictly historical lag/rolling features.

        - Demand lags (`demand_lag1`, `demand_lag2`, `demand_roll4`) use `.shift(1)`.
        - Realized operational metrics (`yield_lag1`, `delay_lag1`, `lead_time_lag1`) also
          use `.shift(1)` when present so no same-week realized values leak into forecasts.
        """
        out = df.sort_values(["gpu_family", "region", "week_start"]).reset_index(drop=True).copy()
        grouped = out.groupby(["gpu_family", "region"])

        out["demand_lag1"] = grouped["units_demanded"].shift(1)
        out["demand_lag2"] = grouped["units_demanded"].shift(2)
        out["demand_roll4"] = grouped["units_demanded"].transform(lambda s: s.shift(1).rolling(4).mean())

        if {"yield_rate_pct", "supplier_delay_index", "avg_lead_time_days"}.issubset(out.columns):
            out["yield_lag1"] = grouped["yield_rate_pct"].shift(1)
            out["delay_lag1"] = grouped["supplier_delay_index"].shift(1)
            out["lead_time_lag1"] = grouped["avg_lead_time_days"].shift(1)

        iso_week = out["week_start"].dt.isocalendar().week.astype(int)
        out["week_of_year"] = iso_week
        out["week_sin"] = np.sin(2.0 * np.pi * iso_week / 52.0)
        out["week_cos"] = np.cos(2.0 * np.pi * iso_week / 52.0)

        required_lags = [c for c in ("demand_lag1", "demand_lag2", "demand_roll4", "yield_lag1", "delay_lag1", "lead_time_lag1") if c in out.columns]
        out = out.dropna(subset=required_lags).reset_index(drop=True)
        return out

    def build_design_matrix(
        self,
        df: pd.DataFrame,
        numeric_cols: Sequence[str],
        task_key: str,
        fit: bool = False,
    ) -> pd.DataFrame:
        """Encode categoricals via OneHotEncoder and return a clean float DataFrame."""
        self.guard.validate_feature_columns(numeric_cols, task_key)
        cat_cols = list(self.registry.categorical_cols)
        num_cols = list(numeric_cols)

        if fit or task_key not in self.encoders_:
            transformer = ColumnTransformer(
                transformers=[
                    ("num", "passthrough", num_cols),
                    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
                ],
                verbose_feature_names_out=False,
            )
            transformed = transformer.fit_transform(df[num_cols + cat_cols])
            self.encoders_[task_key] = transformer
        else:
            transformer = self.encoders_[task_key]
            transformed = transformer.transform(df[num_cols + cat_cols])

        feature_names = list(transformer.get_feature_names_out())
        return pd.DataFrame(transformed, columns=feature_names, index=df.index).astype(float)
