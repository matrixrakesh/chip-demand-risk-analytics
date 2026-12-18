"""Phase 6E: Unsupervised order anomaly detection with ground-truth benchmark evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class AnomalyResult:
    """Artifacts, ground-truth metrics, and prioritized review queue from Isolation Forest."""

    detector: IsolationForest
    scored_orders: pd.DataFrame
    flagged_orders: pd.DataFrame
    ground_truth_metrics: dict[str, Any]
    sensitivity_summary: list[dict[str, float | int]]


class OrderAnomalyTrainer:
    """Identifies unusual GPU orders and evaluates precision/recall against injected ground truth."""

    def __init__(
        self,
        feature_cols: Sequence[str],
        contamination: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        if "is_injected_anomaly" in self.feature_cols:
            raise ValueError("Ground-truth label `is_injected_anomaly` must not be used as an input feature.")
        self.contamination = contamination
        self.seed = seed

    def fit_transform(self, orders_clean: pd.DataFrame) -> AnomalyResult:
        """Fit unsupervised IsolationForest and evaluate against `is_injected_anomaly`."""
        df = orders_clean.copy()
        detector = IsolationForest(contamination=self.contamination, random_state=self.seed)
        preds = detector.fit_predict(df[self.feature_cols])
        scores = detector.decision_function(df[self.feature_cols])

        df["is_anomaly"] = preds == -1
        df["anomaly_score"] = scores
        flagged = df[df["is_anomaly"]].sort_values("anomaly_score", ascending=True).reset_index(drop=True)

        gt_metrics: dict[str, Any] = {}
        if "is_injected_anomaly" in df.columns:
            y_true = df["is_injected_anomaly"].astype(int)
            y_pred = df["is_anomaly"].astype(int)
            # Lower decision_function means more anomalous, so negate for PR-AUC scoring
            gt_metrics = {
                "injected_total": int(y_true.sum()),
                "flagged_total": int(y_pred.sum()),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "pr_auc": round(float(average_precision_score(y_true, -scores)), 4),
                "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
            }

        sensitivity = []
        for rate in (0.01, 0.02, 0.03, 0.05):
            iso_r = IsolationForest(contamination=rate, random_state=self.seed)
            pred_r = (iso_r.fit_predict(df[self.feature_cols]) == -1).astype(int)
            entry: dict[str, float | int] = {"contamination": rate, "flagged_count": int(pred_r.sum())}
            if "is_injected_anomaly" in df.columns:
                y_true = df["is_injected_anomaly"].astype(int)
                entry["precision"] = round(float(precision_score(y_true, pred_r, zero_division=0)), 4)
                entry["recall"] = round(float(recall_score(y_true, pred_r, zero_division=0)), 4)
            sensitivity.append(entry)

        return AnomalyResult(
            detector=detector,
            scored_orders=df,
            flagged_orders=flagged,
            ground_truth_metrics=gt_metrics,
            sensitivity_summary=sensitivity,
        )
