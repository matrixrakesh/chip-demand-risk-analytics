#!/usr/bin/env python3
"""Generate synthetic GPU supply-chain datasets for forecasting, segmentation, and anomaly triage.

Outputs under data/raw/:
  - gpu_market_weekly.csv : Weekly GPU demand, planned capacity, and realized supply across 2 families x 3 regions
  - gpu_customers.csv     : Customer purchasing profiles across 4 buyer tiers
  - gpu_orders.csv        : Order-level fulfillment records with injected ground-truth anomaly labels (`is_injected_anomaly`)
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def generate_market_weekly(rng: random.Random) -> list[dict[str, object]]:
    """Generate 156 weeks (~3 years) of weekly GPU supply-chain data across 2 families x 3 regions."""
    start_date = date(2023, 1, 2)
    num_weeks = 156
    families = ["Helix", "Vector"]
    regions = ["Americas", "Asia Pacific", "Europe"]

    region_scale = {"Americas": 1.15, "Asia Pacific": 1.00, "Europe": 0.78}
    messy_region_variants = {
        "Americas": [" americas ", "AMERICAS", "americas"],
        "Asia Pacific": ["asia pacific ", " Asia Pacific", "ASIA PACIFIC"],
        "Europe": [" europe", "EUROPE", "europe "],
    }

    rows: list[dict[str, object]] = []
    for w in range(num_weeks):
        week_dt = start_date + timedelta(days=7 * w)
        iso_week = week_dt.isocalendar().week

        jan_apr_peak = 0.22 * math.exp(-((iso_week - 9) ** 2) / (2 * 4.5 ** 2))
        yearly_wave = 0.08 * math.sin(2 * math.pi * (iso_week - 1) / 52.0)

        ai_demand_index = round(92.0 + 0.26 * w + rng.gauss(0, 3.2), 2)
        price_index = round(104.0 - 0.04 * w + 2.5 * math.sin(w / 14.0) + rng.gauss(0, 1.5), 2)

        for family in families:
            launch_bump = 0.0
            if family == "Helix" and 28 <= w <= 33:
                launch_bump = 0.45 * math.exp(-((w - 30) ** 2) / 3.0)
            elif family == "Helix" and 94 <= w <= 100:
                launch_bump = 0.55 * math.exp(-((w - 97) ** 2) / 3.5)
            elif family == "Vector" and 52 <= w <= 56:
                launch_bump = 0.28 * math.exp(-((w - 54) ** 2) / 2.5)

            for region in regions:
                r_mult = region_scale[region]
                if family == "Helix":
                    base_trend = (18500 + 135 * w) * r_mult
                    volatility = 1950 * r_mult
                else:
                    base_trend = (13800 + 12 * w) * r_mult
                    volatility = 1050 * r_mult

                seasonal_factor = 1.0 + jan_apr_peak + yearly_wave + launch_bump
                market_pull = 18.0 * (ai_demand_index - 100.0) - 22.0 * (price_index - 100.0)
                units_demanded = int(round(max(2500.0, base_trend * seasonal_factor + market_pull + rng.gauss(0, volatility))))

                # Planned ex-ante fab capacity & starting inventory known at start of week
                fab_capacity_units = int(round(max(11000.0 * r_mult, base_trend * 1.32 + rng.gauss(0, 14000.0 * r_mult))))
                inventory_start_units = int(round(max(800.0, base_trend * 0.28 + rng.gauss(0, volatility * 0.95))))

                # Realized operational metrics (autocorrelated so lag-1 predictors carry real signal)
                yield_rate_pct = round(clamp(87.5 + 2.5 * math.sin(w / 8.0) + rng.gauss(0, 3.6), 72.0, 96.5), 2)
                delay_latent = clamp(0.36 + 0.16 * math.sin(w / 10.0) + rng.gauss(0, 0.13), 0.05, 0.95)
                supplier_delay_index = round(delay_latent, 3)
                avg_lead_time_days = round(clamp(18.0 + 34.0 * delay_latent + rng.gauss(0, 2.0), 12.0, 62.0), 1)

                raw_supply = (
                    fab_capacity_units * (yield_rate_pct / 100.0)
                    + 0.45 * inventory_start_units
                    - 1800.0 * supplier_delay_index
                    + rng.gauss(0, 2800.0 * r_mult)
                )
                units_available = int(round(max(1500.0, raw_supply)))
                shortage_flag = 1 if units_demanded > units_available else 0

                rows.append({
                    "week_start": week_dt.isoformat(),
                    "gpu_family": family,
                    "region": region,
                    "units_demanded": units_demanded,
                    "fab_capacity_units": fab_capacity_units,
                    "inventory_start_units": inventory_start_units,
                    "avg_lead_time_days": avg_lead_time_days,
                    "supplier_delay_index": supplier_delay_index,
                    "ai_demand_index": ai_demand_index,
                    "price_index": price_index,
                    "yield_rate_pct": yield_rate_pct,
                    "units_available": units_available,
                    "shortage_flag": shortage_flag,
                })

    # Inject realistic data quality defects handled by the cleaning pipeline
    for idx in rng.sample(range(len(rows)), k=14):
        rows[idx]["inventory_start_units"] = ""
    for idx in rng.sample(range(len(rows)), k=11):
        rows[idx]["avg_lead_time_days"] = ""
    for idx in rng.sample(range(len(rows)), k=24):
        orig_region = str(rows[idx]["region"])
        rows[idx]["region"] = rng.choice(messy_region_variants[orig_region])
    for idx in rng.sample(range(20, len(rows) - 180), k=4):
        rows[idx]["units_demanded"] = int(rows[idx]["units_demanded"]) * 10
        rows[idx]["shortage_flag"] = 1
    for idx in rng.sample(range(len(rows)), k=5):
        rows.append(dict(rows[idx]))

    return rows


def generate_customers(rng: random.Random) -> list[dict[str, object]]:
    """Generate 324 customer rows (320 unique + 4 duplicates) across 4 buyer tiers."""
    segments = [
        ("Very Large Frequent", 40, 185000, 32000, 6200, 1100, 30, 5, 34, 4, 20, 6),
        ("Mid-Size Contract", 75, 58000, 12000, 3600, 700, 16, 3, 24, 5, 42, 8),
        ("Small Frequent Retail", 120, 14500, 3500, 550, 150, 27, 5, 3, 2, 76, 8),
        ("Small Occasional Lab", 85, 3200, 1100, 750, 220, 4, 1.5, 8, 4, 58, 9),
    ]

    rows: list[dict[str, object]] = []
    cid = 1
    for _, count, ann_m, ann_s, ord_m, ord_s, freq_m, freq_s, con_m, con_s, ps_m, ps_s in segments:
        for _ in range(count):
            orders_per_year = int(round(clamp(rng.gauss(freq_m, freq_s), 1, 52)))
            avg_order_units = int(round(clamp(rng.gauss(ord_m, ord_s), 50, 15000)))
            annual_units = int(round(clamp(
                0.5 * (orders_per_year * avg_order_units) + 0.5 * rng.gauss(ann_m, ann_s),
                300,
                320000,
            )))
            contract_months = int(round(clamp(rng.gauss(con_m, con_s), 0, 48)))
            price_sensitivity_score = round(clamp(rng.gauss(ps_m, ps_s), 5.0, 98.0), 1)

            rows.append({
                "customer_id": f"CUST-{cid:04d}",
                "annual_units": annual_units,
                "avg_order_units": avg_order_units,
                "orders_per_year": orders_per_year,
                "contract_months": contract_months,
                "price_sensitivity_score": price_sensitivity_score,
            })
            cid += 1

    rng.shuffle(rows)
    for idx in rng.sample(range(len(rows)), k=12):
        rows[idx]["price_sensitivity_score"] = ""
    for idx in rng.sample(range(len(rows)), k=4):
        rows.append(dict(rows[idx]))
    return rows


def generate_orders(rng: random.Random, customer_ids: list[str]) -> list[dict[str, object]]:
    """Generate 1,006 order records with 20 injected ground-truth anomalies."""
    start_date = date(2024, 1, 1)
    families = ["Helix", "Vector"]
    regions = ["Americas", "Asia Pacific", "Europe"]
    base_price = {"Helix": 28500.0, "Vector": 14200.0}

    rows: list[dict[str, object]] = []
    for i in range(1, 1001):
        family = rng.choice(families)
        region = rng.choice(regions)
        order_dt = start_date + timedelta(days=rng.randint(0, 700))

        qty = int(round(clamp(math.exp(rng.gauss(5.6, 0.95)), 10, 4500)))
        unit_price = round(base_price[family] * (1.0 - min(0.12, qty / 40000.0) + rng.gauss(0, 0.03)), 2)
        promised_days = rng.randint(18, 42)
        delay_days = int(round(rng.gauss(1.5, 4.0)))
        actual_days = max(5, promised_days + delay_days)

        rows.append({
            "order_id": f"ORD-{i:05d}",
            "customer_id": rng.choice(customer_ids),
            "gpu_family": family,
            "region": region,
            "order_date": order_dt.isoformat(),
            "quantity": qty,
            "unit_price_usd": unit_price,
            "promised_days": promised_days,
            "actual_days": actual_days,
            "is_injected_anomaly": 0,
        })

    anomaly_indices = rng.sample(range(len(rows)), k=20)
    for k, idx in enumerate(anomaly_indices):
        mode = k % 3
        rows[idx]["is_injected_anomaly"] = 1
        if mode == 0:
            rows[idx]["quantity"] = int(rows[idx]["quantity"]) * rng.randint(12, 25)
        elif mode == 1:
            factor = 0.12 if rng.random() < 0.5 else 3.8
            rows[idx]["unit_price_usd"] = round(float(rows[idx]["unit_price_usd"]) * factor, 2)
        else:
            rows[idx]["actual_days"] = int(rows[idx]["promised_days"]) + rng.randint(45, 95)

    for idx in rng.sample(range(len(rows)), k=6):
        rows.append(dict(rows[idx]))
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = random.Random(SEED)
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"

    market_rows = generate_market_weekly(rng)
    customer_rows = generate_customers(rng)
    customer_ids = sorted({str(r["customer_id"]) for r in customer_rows})
    order_rows = generate_orders(rng, customer_ids)

    datasets = [
        (
            "gpu_market_weekly.csv",
            [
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
            ],
            market_rows,
        ),
        (
            "gpu_customers.csv",
            [
                "customer_id",
                "annual_units",
                "avg_order_units",
                "orders_per_year",
                "contract_months",
                "price_sensitivity_score",
            ],
            customer_rows,
        ),
        (
            "gpu_orders.csv",
            [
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
            ],
            order_rows,
        ),
    ]

    for filename, fields, data in datasets:
        out_path = raw_dir / filename
        write_csv(out_path, fields, data)
        print(f"Wrote {len(data):4d} rows -> {out_path.relative_to(root)}")


if __name__ == "__main__":
    main()
