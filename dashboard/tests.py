"""Django TestCase suite verifying CBVs, cost threshold controls, slice selector, and triage."""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from dashboard.models import AnomalyReview, ScenarioRun


class DashboardViewTests(TestCase):
    def test_overview_page_renders_insight_banner_cost_matrix_and_slices(self) -> None:
        resp = self.client.get(reverse("dashboard:overview"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Key Outcome:")
        self.assertContains(resp, "Business Cost Matrix")
        self.assertContains(resp, "Helix | Americas")
        self.assertNotContains(resp, "Phases 1–8 &amp; Drift")

    def test_overview_cost_threshold_query_updates_evaluation(self) -> None:
        resp = self.client.get(
            reverse("dashboard:overview"),
            data={"missed_shortage_cost": "300000", "false_alarm_cost": "20000", "threshold": "0.35", "slice": "Vector | Europe"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Operating Threshold (0.35)")

    def test_figure_static_route_serves_png(self) -> None:
        resp = self.client.get("/figures/07_shortage_confusion_matrix.png")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Content-Type"], "image/png")

    def test_scenario_simulator_get_and_post_persists_run(self) -> None:
        get_resp = self.client.get(reverse("dashboard:scenario"))
        self.assertEqual(get_resp.status_code, 200)

        payload = {
            "gpu_family": "Helix",
            "region": "Americas",
            "week_of_year": 47,
            "ai_demand_index": 145.0,
            "price_index": 98.0,
            "demand_lag1": 43000.0,
            "demand_lag2": 41000.0,
            "demand_roll4": 40500.0,
            "fab_capacity_units": 46000.0,
            "inventory_start_units": 4500.0,
            "yield_lag1": 80.0,
            "delay_lag1": 0.78,
            "lead_time_lag1": 44.0,
            "safety_buffer": 1.0,
        }
        post_resp = self.client.post(reverse("dashboard:scenario"), data=payload, follow=True)
        self.assertEqual(post_resp.status_code, 200)
        self.assertEqual(ScenarioRun.objects.count(), 1)
        run = ScenarioRun.objects.first()
        assert run is not None
        self.assertGreaterEqual(run.forecast_demand, 0)
        self.assertIn(run.shortage, {"YES", "no"})

    def test_segments_and_anomaly_review_update(self) -> None:
        resp = self.client.get(reverse("dashboard:segments"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Very Large &amp; Frequent Buyers")
        self.assertContains(resp, "injected ground-truth anomalies")

        review_resp = self.client.post(
            reverse("dashboard:review_anomaly"),
            data={
                "order_id": "ORD-00001",
                "status": AnomalyReview.STATUS_APPROVED,
                "reviewer_note": "Verified enterprise launch order",
            },
            follow=True,
        )
        self.assertEqual(review_resp.status_code, 200)
        saved = AnomalyReview.objects.get(order_id="ORD-00001")
        self.assertEqual(saved.status, AnomalyReview.STATUS_APPROVED)

    def test_pipeline_control_page_and_phase_1_run(self) -> None:
        resp = self.client.get(reverse("dashboard:pipeline"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Phase 1")

        post_resp = self.client.post(
            reverse("dashboard:pipeline"),
            data={"phase_target": "1"},
            follow=True,
        )
        self.assertEqual(post_resp.status_code, 200)
        self.assertContains(post_resp, "Executed Phase 1 successfully.")

    def test_admin_index_requires_login_and_shows_charts_and_details(self) -> None:
        anon_resp = self.client.get(reverse("admin:index"))
        self.assertEqual(anon_resp.status_code, 302)

        User = get_user_model()
        admin_user = User.objects.create_superuser(
            username="admin_tester",
            email="admin@example.com",
            password="StrongAdminPassword123!",
        )
        self.client.force_login(admin_user)

        resp = self.client.get(reverse("admin:index"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Scenario runs")
        self.assertContains(resp, "Anomaly reviews")
        self.assertContains(resp, "Key Outcome:")
        self.assertContains(resp, "Hold-Out Demand Forecast vs Actual")
        self.assertContains(resp, "/figures/07_shortage_confusion_matrix.png")
        self.assertContains(resp, "Customer Buyer Segments")
        self.assertContains(resp, "Flagged Anomalous Orders")
        self.assertContains(resp, "slice_chart.js")
