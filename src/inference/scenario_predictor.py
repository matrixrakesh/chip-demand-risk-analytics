"""Phase 8: What-If Scenario Simulator and serialized model inference engine."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import PathConfig


@dataclass
class ScenarioOutput:
    """Structured prediction returned by ScenarioPredictor."""

    forecast_demand: int
    forecast_supply: int
    gap: int
    coverage: float | None
    shortage: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "forecast_demand": self.forecast_demand,
            "forecast_supply": self.forecast_supply,
            "gap": self.gap,
            "coverage": self.coverage,
            "shortage": self.shortage,
        }


class ScenarioPredictor:
    """Predicts next-week GPU demand, supply, and shortage status using strictly ex-ante inputs."""

    def __init__(
        self,
        demand_model: Any,
        supply_model: Any,
        demand_encoder: Any,
        supply_encoder: Any,
        demand_numeric_cols: list[str],
        supply_numeric_cols: list[str],
    ) -> None:
        self.demand_model = demand_model
        self.supply_model = supply_model
        self.demand_encoder = demand_encoder
        self.supply_encoder = supply_encoder
        self.demand_numeric_cols = demand_numeric_cols
        self.supply_numeric_cols = supply_numeric_cols

    @classmethod
    def from_artifacts(cls, models_dir: Path | None = None) -> ScenarioPredictor:
        """Load serialized models and feature encoders from disk."""
        target_dir = models_dir or PathConfig().models_dir
        bundle = joblib.load(target_dir / "scenario_bundle.joblib")
        return cls(
            demand_model=bundle["demand_model"],
            supply_model=bundle["supply_model"],
            demand_encoder=bundle["demand_encoder"],
            supply_encoder=bundle["supply_encoder"],
            demand_numeric_cols=bundle["demand_numeric_cols"],
            supply_numeric_cols=bundle["supply_numeric_cols"],
        )

    def save_bundle(self, models_dir: Path) -> Path:
        """Serialize scenario inference dependencies as a single joblib bundle."""
        models_dir.mkdir(parents=True, exist_ok=True)
        out_path = models_dir / "scenario_bundle.joblib"
        joblib.dump(
            {
                "demand_model": self.demand_model,
                "supply_model": self.supply_model,
                "demand_encoder": self.demand_encoder,
                "supply_encoder": self.supply_encoder,
                "demand_numeric_cols": self.demand_numeric_cols,
                "supply_numeric_cols": self.supply_numeric_cols,
            },
            out_path,
        )
        return out_path

    def predict_scenario(
        self,
        gpu_family: str,
        region: str,
        ai_demand_index: float,
        price_index: float,
        week_of_year: int,
        demand_lag1: float,
        demand_lag2: float,
        demand_roll4: float,
        fab_capacity_units: float,
        inventory_start_units: float,
        yield_lag1: float,
        delay_lag1: float,
        lead_time_lag1: float,
        safety_buffer: float = 1.0,
    ) -> ScenarioOutput:
        """Evaluate a single hypothetical weekly planning scenario."""
        clean_region = region.strip().title()
        row_payload = {
            "gpu_family": gpu_family,
            "region": clean_region,
            "demand_lag1": float(demand_lag1),
            "demand_lag2": float(demand_lag2),
            "demand_roll4": float(demand_roll4),
            "ai_demand_index": float(ai_demand_index),
            "price_index": float(price_index),
            "week_of_year": int(week_of_year),
            "week_sin": math.sin(2.0 * math.pi * int(week_of_year) / 52.0),
            "week_cos": math.cos(2.0 * math.pi * int(week_of_year) / 52.0),
            "fab_capacity_units": float(fab_capacity_units),
            "inventory_start_units": float(inventory_start_units),
            "yield_lag1": float(yield_lag1),
            "delay_lag1": float(delay_lag1),
            "lead_time_lag1": float(lead_time_lag1),
        }

        raw_df = pd.DataFrame([row_payload])
        Xd = pd.DataFrame(
            self.demand_encoder.transform(raw_df[self.demand_numeric_cols + ["gpu_family", "region"]]),
            columns=list(self.demand_encoder.get_feature_names_out()),
        ).astype(float)
        Xs = pd.DataFrame(
            self.supply_encoder.transform(raw_df[self.supply_numeric_cols + ["gpu_family", "region"]]),
            columns=list(self.supply_encoder.get_feature_names_out()),
        ).astype(float)

        pred_demand = max(float(self.demand_model.predict(Xd)[0]), 0.0)
        pred_supply = max(float(self.supply_model.predict(Xs)[0]), 0.0)
        coverage = round(pred_supply / pred_demand, 2) if pred_demand > 0 else None
        is_shortage = pred_demand > (safety_buffer * pred_supply)

        return ScenarioOutput(
            forecast_demand=round(pred_demand),
            forecast_supply=round(pred_supply),
            gap=round(pred_demand - pred_supply),
            coverage=coverage,
            shortage="YES" if is_shortage else "no",
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run What-If GPU Demand/Supply Scenario")
    parser.add_argument("--gpu-family", default="Helix")
    parser.add_argument("--region", default="Americas")
    parser.add_argument("--ai-demand-index", type=float, default=135.0)
    parser.add_argument("--price-index", type=float, default=98.0)
    parser.add_argument("--week-of-year", type=int, default=47)
    parser.add_argument("--demand-lag1", type=float, default=42000.0)
    parser.add_argument("--demand-lag2", type=float, default=40000.0)
    parser.add_argument("--demand-roll4", type=float, default=39500.0)
    parser.add_argument("--fab-capacity-units", type=float, default=48000.0)
    parser.add_argument("--inventory-start-units", type=float, default=5000.0)
    parser.add_argument("--yield-lag1", type=float, default=80.0)
    parser.add_argument("--delay-lag1", type=float, default=0.8)
    parser.add_argument("--lead-time-lag1", type=float, default=45.0)
    args = parser.parse_args()

    predictor = ScenarioPredictor.from_artifacts()
    result = predictor.predict_scenario(
        gpu_family=args.gpu_family,
        region=args.region,
        ai_demand_index=args.ai_demand_index,
        price_index=args.price_index,
        week_of_year=args.week_of_year,
        demand_lag1=args.demand_lag1,
        demand_lag2=args.demand_lag2,
        demand_roll4=args.demand_roll4,
        fab_capacity_units=args.fab_capacity_units,
        inventory_start_units=args.inventory_start_units,
        yield_lag1=args.yield_lag1,
        delay_lag1=args.delay_lag1,
        lead_time_lag1=args.lead_time_lag1,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    _cli()
