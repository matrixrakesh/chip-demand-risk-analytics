"""Step 4: Chronological splitting and leakage-free data cleaning classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

import numpy as np
import pandas as pd


class BaseCleaner(ABC):
    """Abstract base cleaner implementing a fit/transform contract to avoid data leakage."""

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> BaseCleaner:
        """Learn cleaning parameters strictly from training data."""

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned cleaning rules to any dataset split."""

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on df and return the cleaned copy."""
        return self.fit(df).transform(df)


class ChronologicalSplitter:
    """Splits weekly time-series data chronologically without future-to-past leakage."""

    def __init__(self, test_weeks: int = 24, date_col: str = "week_start") -> None:
        self.test_weeks = test_weeks
        self.date_col = date_col
        self.cutoff_date_: pd.Timestamp | None = None

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (train_df, test_df) keeping the final `test_weeks` distinct weeks as hold-out."""
        ordered = df.sort_values(["gpu_family", "region", self.date_col]).reset_index(drop=True)
        unique_weeks = sorted(ordered[self.date_col].unique())
        if len(unique_weeks) <= self.test_weeks:
            raise ValueError(f"Insufficient weeks ({len(unique_weeks)}) for test_weeks={self.test_weeks}.")

        self.cutoff_date_ = pd.Timestamp(unique_weeks[-self.test_weeks])
        is_train = ordered[self.date_col] < self.cutoff_date_
        train_df = ordered.loc[is_train].reset_index(drop=True)
        test_df = ordered.loc[~is_train].reset_index(drop=True)
        return train_df, test_df

    def expanding_cv_splits(
        self, train_df: pd.DataFrame, n_splits: int = 4, val_weeks: int = 12
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield expanding-window (train_idx, val_idx) folds ordered by `week_start`."""
        weeks = sorted(train_df[self.date_col].unique())
        min_train_weeks = len(weeks) - n_splits * val_weeks
        if min_train_weeks < 16:
            raise ValueError("Not enough training weeks for expanding-window CV.")

        for fold in range(n_splits):
            split_idx = min_train_weeks + fold * val_weeks
            val_start = weeks[split_idx]
            val_end = weeks[split_idx + val_weeks - 1]
            tr_mask = (train_df[self.date_col] < val_start).to_numpy()
            va_mask = ((train_df[self.date_col] >= val_start) & (train_df[self.date_col] <= val_end)).to_numpy()
            yield np.where(tr_mask)[0], np.where(va_mask)[0]


class MarketDataCleaner(BaseCleaner):
    """Deduplicates, normalizes regions, filters >5x demand slips, and imputes missing fields."""

    IMPUTE_COLS = ("inventory_start_units", "avg_lead_time_days")

    def __init__(self, outlier_multiplier: float = 5.0, filter_outliers_on_transform: bool = True) -> None:
        self.outlier_multiplier = outlier_multiplier
        self.filter_outliers_on_transform = filter_outliers_on_transform
        self.demand_medians_: pd.Series | None = None
        self.impute_medians_: dict[str, pd.Series] = {}
        self.cleaning_stats_: dict[str, int] = {}

    @staticmethod
    def preprocess_stateless(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Remove exact duplicates and standardize `region` labels before splitting."""
        out = df.copy()
        n_dups = int(out.duplicated().sum())
        out = out.drop_duplicates().reset_index(drop=True)
        out["region"] = out["region"].astype(str).str.strip().str.title()
        return out, n_dups

    def fit(self, df: pd.DataFrame) -> MarketDataCleaner:
        """Learn per-(gpu_family, region) medians strictly from training rows."""
        clean_df, _ = self.preprocess_stateless(df)
        self.demand_medians_ = clean_df.groupby(["gpu_family", "region"])["units_demanded"].median()
        self.impute_medians_ = {
            col: clean_df.groupby(["gpu_family", "region"])[col].median()
            for col in self.IMPUTE_COLS
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply train-learned outlier bounds and group-median imputations."""
        if self.demand_medians_ is None:
            raise RuntimeError("MarketDataCleaner must be fitted before transform().")

        out, n_dups = self.preprocess_stateless(df)
        group_keys = list(zip(out["gpu_family"], out["region"]))
        demand_med_series = pd.Series(
            [self.demand_medians_.get(k, self.demand_medians_.median()) for k in group_keys],
            index=out.index,
        )

        outlier_mask = out["units_demanded"] > (self.outlier_multiplier * demand_med_series)
        n_outliers = int(outlier_mask.sum())
        if self.filter_outliers_on_transform:
            out = out.loc[~outlier_mask].reset_index(drop=True)
            group_keys = list(zip(out["gpu_family"], out["region"]))

        missing_counts: dict[str, int] = {}
        for col in self.IMPUTE_COLS:
            missing_counts[col] = int(out[col].isna().sum())
            fill_vals = pd.Series(
                [self.impute_medians_[col].get(k, self.impute_medians_[col].median()) for k in group_keys],
                index=out.index,
            )
            out[col] = out[col].fillna(fill_vals)

        self.cleaning_stats_ = {
            "duplicates_removed": n_dups,
            "outliers_removed": n_outliers if self.filter_outliers_on_transform else 0,
            "missing_inventory_filled": missing_counts["inventory_start_units"],
            "missing_lead_time_filled": missing_counts["avg_lead_time_days"],
            "rows_remaining": int(len(out)),
        }
        return out


class CustomerDataCleaner(BaseCleaner):
    """Deduplicates customer rows and imputes missing `price_sensitivity_score`."""

    def __init__(self) -> None:
        self.price_sensitivity_median_: float | None = None
        self.cleaning_stats_: dict[str, int] = {}

    def fit(self, df: pd.DataFrame) -> CustomerDataCleaner:
        deduped = df.drop_duplicates()
        self.price_sensitivity_median_ = float(deduped["price_sensitivity_score"].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.price_sensitivity_median_ is None:
            raise RuntimeError("CustomerDataCleaner must be fitted before transform().")
        out = df.copy()
        n_dups = int(out.duplicated().sum())
        out = out.drop_duplicates().reset_index(drop=True)
        n_miss = int(out["price_sensitivity_score"].isna().sum())
        out["price_sensitivity_score"] = out["price_sensitivity_score"].fillna(self.price_sensitivity_median_)
        self.cleaning_stats_ = {
            "duplicates_removed": n_dups,
            "missing_price_sensitivity_filled": n_miss,
            "rows_remaining": int(len(out)),
        }
        return out


class OrderDataCleaner(BaseCleaner):
    """Deduplicates order records and computes fulfillment delay & order value."""

    def __init__(self) -> None:
        self.cleaning_stats_: dict[str, int] = {}

    def fit(self, df: pd.DataFrame) -> OrderDataCleaner:
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n_dups = int(out.duplicated().sum())
        out = out.drop_duplicates().reset_index(drop=True)
        out["region"] = out["region"].astype(str).str.strip().str.title()
        out["delay_days"] = out["actual_days"] - out["promised_days"]
        out["order_value_usd"] = out["quantity"] * out["unit_price_usd"]
        self.cleaning_stats_ = {
            "duplicates_removed": n_dups,
            "rows_remaining": int(len(out)),
        }
        return out
