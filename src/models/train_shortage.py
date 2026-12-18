"""Phase 6C: Shortage classification, Forecast-Gap Rule, Wilson CIs, and Business Cost Optimization."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.models.base import BaseModelTrainer, ModelResult


class CostOptimizer:
    """Evaluates business cost across probability thresholds to turn Recall/Precision into dollars."""

    def __init__(self, missed_shortage_cost: float = 250000.0, false_alarm_cost: float = 35000.0) -> None:
        self.missed_shortage_cost = missed_shortage_cost
        self.false_alarm_cost = false_alarm_cost

    def evaluate_threshold(
        self,
        y_true: np.ndarray | pd.Series,
        y_prob: np.ndarray,
        threshold: float,
    ) -> dict[str, Any]:
        """Compute confusion matrix and total business cost at a chosen probability threshold."""
        yt = np.asarray(y_true, dtype=int)
        yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
        tn, fp, fn, tp = [int(x) for x in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
        total_cost = fn * self.missed_shortage_cost + fp * self.false_alarm_cost
        no_alert_cost = int(yt.sum()) * self.missed_shortage_cost
        return {
            "threshold": round(float(threshold), 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "expected_cost": round(float(total_cost), 2),
            "savings_vs_no_alert": round(float(no_alert_cost - total_cost), 2),
        }

    def sweep(self, y_true: np.ndarray | pd.Series, y_prob: np.ndarray) -> dict[str, Any]:
        """Sweep thresholds 0.10..0.90 to find the cost-minimizing operating point."""
        yt = np.asarray(y_true, dtype=int)
        curve = [self.evaluate_threshold(yt, y_prob, t / 100.0) for t in range(10, 95, 5)]
        optimal = min(curve, key=lambda r: r["expected_cost"])
        default_05 = self.evaluate_threshold(yt, y_prob, 0.50)
        no_alert_cost = float(int(yt.sum()) * self.missed_shortage_cost)
        always_alert_cost = float(int((1 - yt).sum()) * self.false_alarm_cost)
        return {
            "missed_shortage_cost": self.missed_shortage_cost,
            "false_alarm_cost": self.false_alarm_cost,
            "no_alert_cost": no_alert_cost,
            "always_alert_cost": always_alert_cost,
            "default_threshold_05": default_05,
            "optimal": optimal,
            "threshold_curve": curve,
        }


class ShortageTrainer(BaseModelTrainer):
    """Trains binary shortage classifiers, computes Wilson CIs, and optimizes decision costs."""

    @staticmethod
    def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
        """Return 95% Wilson score confidence interval [low, high] for a proportion."""
        if total <= 0:
            return [0.0, 0.0]
        p = successes / total
        denom = 1.0 + (z**2) / total
        center = (p + (z**2) / (2.0 * total)) / denom
        margin = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)) / denom
        return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]

    @classmethod
    def classification_metrics(
        cls,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        y_prob: np.ndarray | None = None,
    ) -> dict[str, Any]:
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        tn, fp, fn, tp = [int(x) for x in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
        metrics: dict[str, Any] = {
            "Accuracy": round(float(accuracy_score(yt, yp)), 4),
            "Precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "Recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "Recall_CI95": cls.wilson_interval(tp, tp + fn),
            "Precision_CI95": cls.wilson_interval(tp, tp + fp),
            "F1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        }
        if y_prob is not None:
            metrics["PR_AUC"] = round(float(average_precision_score(yt, y_prob)), 4)
        return metrics

    def _candidate_classifiers(self) -> dict[str, object]:
        return {
            "Logistic Regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=self.seed)
            ),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=self.seed),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=self.seed, n_jobs=1
            ),
            "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        }

    def train_and_evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        demand_test_pred: np.ndarray,
        supply_test_pred: np.ndarray,
        missed_shortage_cost: float = 250000.0,
        false_alarm_cost: float = 35000.0,
    ) -> dict[str, ModelResult]:
        """Train classifiers, evaluate Forecast-Gap rules, and run CostOptimizer."""
        results: dict[str, ModelResult] = {}

        for name, clf in self._candidate_classifiers().items():
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None
            cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()
            results[name] = ModelResult(
                name=name,
                estimator=clf,
                metrics=self.classification_metrics(y_test, preds, probs),
                predictions=preds,
                extra={"confusion_matrix": cm, "probabilities": probs},
            )

        gap_preds = (np.asarray(demand_test_pred) > np.asarray(supply_test_pred)).astype(int)
        results["Forecast-Gap Rule"] = ModelResult(
            name="Forecast-Gap Rule",
            estimator=None,
            metrics=self.classification_metrics(y_test, gap_preds),
            predictions=gap_preds,
            extra={"confusion_matrix": confusion_matrix(y_test, gap_preds, labels=[0, 1]).tolist()},
        )

        buffer_preds = (np.asarray(demand_test_pred) > (0.95 * np.asarray(supply_test_pred))).astype(int)
        results["Forecast-Gap Rule (5% Safety Buffer)"] = ModelResult(
            name="Forecast-Gap Rule (5% Safety Buffer)",
            estimator=None,
            metrics=self.classification_metrics(y_test, buffer_preds),
            predictions=buffer_preds,
            extra={"confusion_matrix": confusion_matrix(y_test, buffer_preds, labels=[0, 1]).tolist()},
        )

        self.results_ = results
        self.champion_name_ = max(results, key=lambda n: results[n].metrics["F1"])

        # Run business cost threshold sweep on champion (or best probabilistic classifier)
        prob_source = self.champion.extra.get("probabilities")
        if prob_source is None:
            prob_source = results["Logistic Regression"].extra.get("probabilities")
        if prob_source is not None:
            optimizer = CostOptimizer(missed_shortage_cost=missed_shortage_cost, false_alarm_cost=false_alarm_cost)
            self.cost_analysis_ = optimizer.sweep(y_test, prob_source)
            self.test_probabilities_ = np.asarray(prob_source, dtype=float)
            self.test_targets_ = np.asarray(y_test, dtype=int)
        else:
            self.cost_analysis_ = {}
            self.test_probabilities_ = np.array([])
            self.test_targets_ = np.array([])

        return results

    def run_leakage_negative_control(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> float:
        """Demonstrate how injecting current-week coverage_ratio artificially inflates F1."""
        X_tr_leak = X_train.copy()
        X_te_leak = X_test.copy()
        X_tr_leak["coverage_ratio"] = train_df["units_available"] / train_df["units_demanded"]
        X_te_leak["coverage_ratio"] = test_df["units_available"] / test_df["units_demanded"]

        leaky_rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=self.seed, n_jobs=1)
        leaky_rf.fit(X_tr_leak, y_train)
        leaky_preds = leaky_rf.predict(X_te_leak)
        return round(float(f1_score(y_test, leaky_preds, zero_division=0)), 4)
