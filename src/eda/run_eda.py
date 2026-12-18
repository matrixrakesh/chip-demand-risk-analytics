"""Step 3: Object-oriented Exploratory Data Analysis (EDA) and VIF diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FeatureRegistry


class ExploratoryAnalyzer:
    """Generates diagnostic statistics, VIF collinearity checks, and EDA visualizations."""

    MARKET_NUMERIC_COLS = (
        "units_demanded",
        "fab_capacity_units",
        "inventory_start_units",
        "avg_lead_time_days",
        "supplier_delay_index",
        "ai_demand_index",
        "price_index",
        "yield_rate_pct",
        "units_available",
    )

    def __init__(self, figures_dir: Path, features: FeatureRegistry) -> None:
        self.figures_dir = figures_dir
        self.features = features
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

    @staticmethod
    def compute_vif(df: pd.DataFrame, cols: tuple[str, ...]) -> dict[str, float]:
        """Compute Variance Inflation Factor for numeric predictors via OLS R^2."""
        clean = df[list(cols)].dropna().astype(float)
        X_all = clean.to_numpy()
        vif_scores: dict[str, float] = {}
        for idx, col in enumerate(cols):
            y = X_all[:, idx]
            X_others = np.delete(X_all, idx, axis=1)
            X_design = np.column_stack([np.ones(len(X_others)), X_others])
            beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
            y_hat = X_design @ beta
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            vif = 1.0 / max(1.0 - r2, 1e-6)
            vif_scores[col] = round(float(vif), 2)
        return vif_scores

    def plot_weekly_demand(self, market_clean: pd.DataFrame) -> Path:
        """Plot weekly demand aggregated across regions for each GPU family."""
        weekly = market_clean.groupby(["week_start", "gpu_family"])["units_demanded"].sum().unstack()
        fig, ax = plt.subplots(figsize=(11, 4.5))
        weekly.plot(ax=ax, title="Weekly Demand by GPU Family (All Regions)")
        ax.set_ylabel("Units Demanded")
        ax.set_xlabel("Week Start")
        fig.tight_layout()
        out_path = self.figures_dir / "01_weekly_demand_by_family.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_shortage_and_capacity(self, market_clean: pd.DataFrame) -> Path:
        """Plot shortage rates by family/region alongside Demand vs Fab Capacity scatter."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        market_clean.groupby("gpu_family")["shortage_flag"].mean().plot(
            kind="bar", ax=axes[0], title="Shortage Rate by GPU Family", ylim=(0, 1)
        )
        market_clean.groupby("region")["shortage_flag"].mean().plot(
            kind="bar", ax=axes[1], title="Shortage Rate by Region", ylim=(0, 1)
        )
        cap_cutoff = market_clean["units_demanded"].quantile(0.995)
        scatter_df = market_clean[market_clean["units_demanded"] <= cap_cutoff]
        for flag, label in ((0, "No Shortage"), (1, "Shortage")):
            subset = scatter_df[scatter_df["shortage_flag"] == flag]
            axes[2].scatter(subset["fab_capacity_units"], subset["units_demanded"], alpha=0.5, label=label)
        axes[2].set_title("Demand vs. Factory Capacity")
        axes[2].set_xlabel("Fab Capacity Units")
        axes[2].set_ylabel("Units Demanded")
        axes[2].legend()
        fig.tight_layout()
        out_path = self.figures_dir / "02_shortage_rates_and_capacity.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_correlation_heatmap(self, market_clean: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
        """Generate Pearson correlation heatmap across numeric market variables."""
        corr = market_clean[list(self.MARKET_NUMERIC_COLS)].corr().round(2)
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
        ax.set_title("Correlation Matrix of Numeric Market Variables")
        fig.tight_layout()
        out_path = self.figures_dir / "03_correlation_heatmap.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path, corr

    def plot_customer_and_order_distributions(
        self, customers_clean: pd.DataFrame, orders_clean: pd.DataFrame
    ) -> list[Path]:
        """Plot key customer feature distributions and order delivery delay histogram."""
        fig1, axes = plt.subplots(1, 3, figsize=(14, 4))
        sns.histplot(customers_clean["annual_units"], bins=30, ax=axes[0], kde=True)
        axes[0].set_title("Customer Annual Units")
        sns.histplot(customers_clean["orders_per_year"], bins=25, ax=axes[1], kde=True)
        axes[1].set_title("Orders per Year")
        sns.histplot(customers_clean["price_sensitivity_score"], bins=25, ax=axes[2], kde=True)
        axes[2].set_title("Price Sensitivity Score")
        fig1.tight_layout()
        cust_path = self.figures_dir / "04_customer_distributions.png"
        fig1.savefig(cust_path, dpi=150)
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.histplot(orders_clean["delay_days"], bins=40, ax=ax2, kde=True)
        ax2.set_title("Order Delivery Delay Distribution (actual_days - promised_days)")
        ax2.set_xlabel("Delay Days")
        fig2.tight_layout()
        ord_path = self.figures_dir / "05_order_delay_distribution.png"
        fig2.savefig(ord_path, dpi=150)
        plt.close(fig2)
        return [cust_path, ord_path]

    def run(
        self,
        market_clean: pd.DataFrame,
        customers_clean: pd.DataFrame,
        orders_clean: pd.DataFrame,
    ) -> dict[str, Any]:
        """Execute full EDA suite and return structured diagnostic metrics."""
        p1 = self.plot_weekly_demand(market_clean)
        p2 = self.plot_shortage_and_capacity(market_clean)
        p3, corr = self.plot_correlation_heatmap(market_clean)
        p4_p5 = self.plot_customer_and_order_distributions(customers_clean, orders_clean)

        vif_cols = (
            "fab_capacity_units",
            "inventory_start_units",
            "avg_lead_time_days",
            "supplier_delay_index",
            "ai_demand_index",
            "price_index",
            "yield_rate_pct",
        )
        vif_scores = self.compute_vif(market_clean, vif_cols)

        return {
            "figures": [str(p1), str(p2), str(p3), *[str(p) for p in p4_p5]],
            "shortage_rate_overall": round(float(market_clean["shortage_flag"].mean()), 4),
            "shortage_by_family": {
                k: round(float(v), 4)
                for k, v in market_clean.groupby("gpu_family")["shortage_flag"].mean().items()
            },
            "shortage_by_region": {
                k: round(float(v), 4)
                for k, v in market_clean.groupby("region")["shortage_flag"].mean().items()
            },
            "key_correlations": {
                "lead_time_vs_delay_index": float(corr.loc["avg_lead_time_days", "supplier_delay_index"]),
                "fab_capacity_vs_units_available": float(corr.loc["fab_capacity_units", "units_available"]),
                "fab_capacity_vs_units_demanded": float(corr.loc["fab_capacity_units", "units_demanded"]),
            },
            "vif_scores": vif_scores,
        }
