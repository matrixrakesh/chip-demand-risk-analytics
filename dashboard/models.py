"""Django ORM models for persisting What-If simulations and anomaly triage reviews."""

from __future__ import annotations

from django.db import models


class ScenarioRun(models.Model):
    """Stores planner What-If forecast scenario inputs and model outputs."""

    gpu_family = models.CharField(max_length=32)
    region = models.CharField(max_length=32)
    ai_demand_index = models.FloatField()
    price_index = models.FloatField()
    week_of_year = models.PositiveIntegerField()
    demand_lag1 = models.FloatField()
    demand_lag2 = models.FloatField()
    demand_roll4 = models.FloatField()
    fab_capacity_units = models.FloatField()
    inventory_start_units = models.FloatField()
    yield_lag1 = models.FloatField()
    delay_lag1 = models.FloatField()
    lead_time_lag1 = models.FloatField()
    safety_buffer = models.FloatField(default=1.0)

    forecast_demand = models.IntegerField()
    forecast_supply = models.IntegerField()
    gap = models.IntegerField()
    coverage = models.FloatField(null=True, blank=True)
    shortage = models.CharField(max_length=8)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.gpu_family} ({self.region}) W{self.week_of_year}: {self.shortage} (gap={self.gap})"


class AnomalyReview(models.Model):
    """Tracks human planner triage status for orders flagged by Isolation Forest."""

    STATUS_PENDING = "PENDING"
    STATUS_APPROVED = "LEGITIMATE"
    STATUS_ERROR = "CONFIRMED_ERROR"
    STATUS_CHOICES = [
        (STATUS_PENDING, "Pending Review"),
        (STATUS_APPROVED, "Legitimate Enterprise Order"),
        (STATUS_ERROR, "Confirmed Data/Pricing Error"),
    ]

    order_id = models.CharField(max_length=32, unique=True)
    status = models.CharField(max_length=24, choices=STATUS_CHOICES, default=STATUS_PENDING)
    reviewer_note = models.CharField(max_length=255, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return f"{self.order_id} [{self.status}]"
