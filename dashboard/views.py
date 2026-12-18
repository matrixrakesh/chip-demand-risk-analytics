"""Class-Based Views (OOP) for the Chip Demand & Risk Analytics Django GUI."""

from __future__ import annotations

from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.views import View
from django.views.generic import FormView, TemplateView

from dashboard.forms import AnomalyReviewForm, CostThresholdForm, ScenarioForm
from dashboard.models import AnomalyReview, ScenarioRun
from dashboard.services import SupplyChainService


class BaseDashboardMixin:
    """Shared service injection and active navigation context for all CBVs."""

    nav_active: str = "overview"

    def get_service(self) -> SupplyChainService:
        return SupplyChainService()

    def get_common_context(self) -> dict[str, Any]:
        return {"nav_active": self.nav_active}


class DashboardOverviewView(BaseDashboardMixin, TemplateView):
    """Executive overview: insight headline, interactive cost/threshold model, slice chart & benchmarks."""

    template_name = "dashboard/overview.html"
    nav_active = "overview"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        ctx = super().get_context_data(**kwargs)
        service = self.get_service()

        cost_form = CostThresholdForm(self.request.GET or None)
        if cost_form.is_valid():
            missed_cost = cost_form.cleaned_data["missed_shortage_cost"]
            false_alarm_cost = cost_form.cleaned_data["false_alarm_cost"]
            threshold = cost_form.cleaned_data["threshold"]
        else:
            missed_cost = None
            false_alarm_cost = None
            threshold = 0.50

        overview_ctx = service.get_overview_context(
            missed_shortage_cost=missed_cost,
            false_alarm_cost=false_alarm_cost,
            threshold=threshold,
            selected_slice=self.request.GET.get("slice", ""),
        )
        if not cost_form.is_valid():
            cost_form = CostThresholdForm(
                initial={
                    "missed_shortage_cost": overview_ctx["missed_shortage_cost"],
                    "false_alarm_cost": overview_ctx["false_alarm_cost"],
                    "threshold": threshold,
                }
            )

        ctx.update(self.get_common_context())
        ctx.update(overview_ctx)
        ctx["cost_form"] = cost_form
        return ctx


class ScenarioSimulatorView(BaseDashboardMixin, FormView):
    """Interactive What-If Scenario Simulator backed by ScenarioPredictor and SQLite history."""

    template_name = "dashboard/scenario.html"
    form_class = ScenarioForm
    success_url = reverse_lazy("dashboard:scenario")
    nav_active = "scenario"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        ctx = super().get_context_data(**kwargs)
        recent_runs = ScenarioRun.objects.all()[:15]
        ctx.update(self.get_common_context())
        ctx.update({
            "latest_run": recent_runs[0] if recent_runs else None,
            "recent_runs": recent_runs,
        })
        return ctx

    def form_valid(self, form: ScenarioForm) -> HttpResponse:
        run = self.get_service().run_and_save_scenario(form.cleaned_data)
        messages.success(
            self.request,
            f"Scenario evaluated: {run.gpu_family} ({run.region}) → Demand {run.forecast_demand:,} vs Supply {run.forecast_supply:,} (Shortage: {run.shortage}).",
        )
        return super().form_valid(form)


class SegmentsAndAnomaliesView(BaseDashboardMixin, TemplateView):
    """Customer segmentation profiles and interactive order anomaly triage queue."""

    template_name = "dashboard/segments_anomalies.html"
    nav_active = "segments"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        ctx = super().get_context_data(**kwargs)
        service = self.get_service()
        metrics = service.get_metrics()
        flagged_orders = service.get_flagged_orders_with_reviews()
        ctx.update(self.get_common_context())
        ctx.update({
            "segmentation": metrics["customer_segmentation"],
            "anomaly_summary": metrics["order_anomalies"],
            "flagged_orders": flagged_orders,
            "status_choices": AnomalyReview.STATUS_CHOICES,
        })
        return ctx


class AnomalyReviewUpdateView(BaseDashboardMixin, View):
    """Handles POST updates to planner triage status for a flagged anomalous order."""

    def post(self, request: HttpRequest) -> HttpResponse:
        form = AnomalyReviewForm(request.POST)
        if form.is_valid():
            order_id = form.cleaned_data["order_id"]
            AnomalyReview.objects.update_or_create(
                order_id=order_id,
                defaults={
                    "status": form.cleaned_data["status"],
                    "reviewer_note": form.cleaned_data["reviewer_note"],
                },
            )
            messages.success(request, f"Updated triage status for {order_id}.")
        else:
            messages.error(request, "Invalid review form submission.")
        return redirect("dashboard:segments")


class PipelineControlView(BaseDashboardMixin, TemplateView):
    """Internal Phase 1–8 execution console and drift monitoring view."""

    template_name = "dashboard/pipeline.html"
    nav_active = "pipeline"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        ctx = super().get_context_data(**kwargs)
        service = self.get_service()
        metrics = service.get_metrics()
        ctx.update(self.get_common_context())
        ctx.update({
            "phases": service.get_phase_statuses(),
            "monitoring": metrics["monitoring"],
            "cleaning": metrics["cleaning"],
            "leakage_f1": metrics["shortage_prediction"]["leakage_negative_control_f1"],
        })
        return ctx

    def post(self, request: HttpRequest) -> HttpResponse:
        target = request.POST.get("phase_target", "all")
        try:
            msg = self.get_service().execute_phase(target)
            messages.success(request, msg)
        except Exception as exc:  # noqa: BLE001
            messages.error(request, f"Phase execution failed: {exc}")
        return redirect("dashboard:pipeline")
