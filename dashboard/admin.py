"""Django admin registrations and analytics dashboard integration."""

from __future__ import annotations

from functools import wraps
from typing import Any

from django.contrib import admin
from django.http import HttpRequest, HttpResponse

from dashboard.models import AnomalyReview, ScenarioRun
from dashboard.services import SupplyChainService


@admin.register(ScenarioRun)
class ScenarioRunAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "gpu_family",
        "region",
        "week_of_year",
        "forecast_demand",
        "forecast_supply",
        "gap",
        "shortage",
        "created_at",
    )
    list_filter = ("gpu_family", "region", "shortage")


@admin.register(AnomalyReview)
class AnomalyReviewAdmin(admin.ModelAdmin):
    list_display = ("order_id", "status", "reviewer_note", "updated_at")
    list_filter = ("status",)
    search_fields = ("order_id", "reviewer_note")


admin.site.site_header = "GPU Supply Chain AI/ML Administration"
admin.site.site_title = "GPU Supply Chain Admin"
admin.site.index_title = "Administration & Supply Chain Analytics"
admin.site.index_template = "dashboard/admin_index.html"


def _install_analytics_admin_index() -> None:
    """Wrap admin.site.index idempotently so /admin/ includes charts and ML summaries."""
    if getattr(admin.site.index, "_is_analytics_wrapped", False):
        return

    original_index = admin.site.index

    @wraps(original_index)
    def analytics_index(
        request: HttpRequest,
        extra_context: dict[str, Any] | None = None,
    ) -> HttpResponse:
        context: dict[str, Any] = dict(extra_context or {})
        try:
            service = SupplyChainService()
            overview_ctx = service.get_overview_context(
                selected_slice=request.GET.get("slice", ""),
            )
            metrics = overview_ctx["metrics"]
            context.update(overview_ctx)
            context.update({
                "segmentation": metrics["customer_segmentation"],
                "anomaly_summary": metrics["order_anomalies"],
                "flagged_orders": service.get_flagged_orders_with_reviews(),
                "recent_scenarios": ScenarioRun.objects.all()[:10],
                "analytics_error": None,
            })
        except Exception as exc:  # noqa: BLE001
            context["analytics_error"] = str(exc)

        return original_index(request, extra_context=context)

    analytics_index._is_analytics_wrapped = True  # type: ignore[attr-defined]
    admin.site.index = analytics_index  # type: ignore[method-assign]


_install_analytics_admin_index()
