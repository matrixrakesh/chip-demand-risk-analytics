"""URL routing for the dashboard app."""

from django.urls import path

from dashboard.views import (
    AnomalyReviewUpdateView,
    DashboardOverviewView,
    PipelineControlView,
    ScenarioSimulatorView,
    SegmentsAndAnomaliesView,
)

app_name = "dashboard"

urlpatterns = [
    path("", DashboardOverviewView.as_view(), name="overview"),
    path("scenario/", ScenarioSimulatorView.as_view(), name="scenario"),
    path("segments-anomalies/", SegmentsAndAnomaliesView.as_view(), name="segments"),
    path("segments-anomalies/review/", AnomalyReviewUpdateView.as_view(), name="review_anomaly"),
    path("pipeline/", PipelineControlView.as_view(), name="pipeline"),
]
