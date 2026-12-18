"""Django forms for What-If simulation, cost threshold tuning, and anomaly triage."""

from __future__ import annotations

from django import forms

from dashboard.models import AnomalyReview


class ScenarioForm(forms.Form):
    """Validates strictly ex-ante planner inputs for ScenarioPredictor."""

    GPU_FAMILY_CHOICES = [("Helix", "Helix"), ("Vector", "Vector")]
    REGION_CHOICES = [
        ("Americas", "Americas"),
        ("Asia Pacific", "Asia Pacific"),
        ("Europe", "Europe"),
    ]

    gpu_family = forms.ChoiceField(choices=GPU_FAMILY_CHOICES, initial="Helix")
    region = forms.ChoiceField(choices=REGION_CHOICES, initial="Americas")
    week_of_year = forms.IntegerField(min_value=1, max_value=53, initial=47)
    ai_demand_index = forms.FloatField(min_value=10.0, max_value=300.0, initial=145.0)
    price_index = forms.FloatField(min_value=10.0, max_value=300.0, initial=98.0)
    demand_lag1 = forms.FloatField(min_value=0.0, initial=43000.0, label="Prior-Week Demand (lag-1)")
    demand_lag2 = forms.FloatField(min_value=0.0, initial=41000.0, label="Two-Weeks-Ago Demand (lag-2)")
    demand_roll4 = forms.FloatField(min_value=0.0, initial=40500.0, label="4-Week Trailing Avg Demand")
    fab_capacity_units = forms.FloatField(min_value=0.0, initial=46000.0, label="Planned Fab Capacity Units")
    inventory_start_units = forms.FloatField(min_value=0.0, initial=4500.0, label="Starting Inventory Units")
    yield_lag1 = forms.FloatField(min_value=1.0, max_value=100.0, initial=80.0, label="Prior-Week Yield Rate % (lag-1)")
    delay_lag1 = forms.FloatField(min_value=0.0, max_value=1.0, initial=0.78, label="Prior-Week Delay Index (lag-1)")
    lead_time_lag1 = forms.FloatField(min_value=1.0, max_value=180.0, initial=44.0, label="Prior-Week Lead Time Days (lag-1)")
    safety_buffer = forms.FloatField(
        min_value=0.5,
        max_value=1.5,
        initial=1.0,
        label="Safety Buffer Multiplier",
    )


class CostThresholdForm(forms.Form):
    """Interactive cost-matrix & probability threshold form on the Overview dashboard."""

    missed_shortage_cost = forms.FloatField(min_value=1000.0, initial=250000.0, label="Missed Shortage Cost ($)")
    false_alarm_cost = forms.FloatField(min_value=500.0, initial=35000.0, label="False Alarm Cost ($)")
    threshold = forms.FloatField(min_value=0.05, max_value=0.95, initial=0.50, label="Alert Threshold (0.05–0.95)")


class AnomalyReviewForm(forms.Form):
    """Validates planner triage updates for an anomalous order."""

    order_id = forms.CharField(max_length=32, widget=forms.HiddenInput())
    status = forms.ChoiceField(choices=AnomalyReview.STATUS_CHOICES)
    reviewer_note = forms.CharField(max_length=255, required=False)
