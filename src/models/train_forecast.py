"""Step 6A & 6B: Demand and Supply regression trainers with trend-residual hybridization."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseModelTrainer, ModelResult


class TrendResidualRegressor(BaseEstimator, RegressorMixin):
    """Combines a linear trend model with a Random Forest fit on its residuals.

    Allows tree ensembles to extrapolate upward demand/supply trends smoothly.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> TrendResidualRegressor:
        self.trend_model_ = LinearRegression().fit(X, y)
        residuals = np.asarray(y) - self.trend_model_.predict(X)
        self.residual_model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(X, residuals)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.trend_model_.predict(X) + self.residual_model_.predict(X)


class ForecastTrainer(BaseModelTrainer):
    """Trains, cross-validates, and benchmarks regression models for Demand or Supply."""

    def __init__(self, task_name: str, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self.task_name = task_name

    @staticmethod
    def regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
        return {
            "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
            "R2": round(float(r2_score(y_true, y_pred)), 4),
        }

    def _candidate_estimators(self) -> dict[str, BaseEstimator]:
        return {
            "Linear Regression": LinearRegression(),
            "Ridge (Scaled)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
            "ElasticNet (Scaled)": make_pipeline(
                StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=3, random_state=self.seed, max_iter=3000)
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=200, max_depth=8, random_state=self.seed, n_jobs=1
            ),
            "Trend + Residual RF": TrendResidualRegressor(
                n_estimators=200, max_depth=6, random_state=self.seed
            ),
        }

    def _cross_validate(
        self,
        estimator_factory_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv_splits: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, float]:
        if not cv_splits:
            return {}
        maes, rmses = [], []
        for tr_idx, va_idx in cv_splits:
            model = self._candidate_estimators()[estimator_factory_name]
            model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds = model.predict(X_train.iloc[va_idx])
            maes.append(mean_absolute_error(y_train.iloc[va_idx], preds))
            rmses.append(np.sqrt(mean_squared_error(y_train.iloc[va_idx], preds)))
        return {
            "CV_MAE_mean": round(float(np.mean(maes)), 2),
            "CV_RMSE_mean": round(float(np.mean(rmses)), 2),
        }

    def train_and_evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        baseline_preds: np.ndarray,
        baseline_name: str,
        cv_splits: Iterator[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> dict[str, ModelResult]:
        """Fit baseline and candidate regressors, run expanding CV, and pick lowest test MAE."""
        folds = list(cv_splits) if cv_splits is not None else []
        results: dict[str, ModelResult] = {
            baseline_name: ModelResult(
                name=baseline_name,
                estimator=None,
                metrics=self.regression_metrics(y_test, baseline_preds),
                predictions=np.asarray(baseline_preds, dtype=float),
            )
        }

        candidates = self._candidate_estimators()
        for name, est in candidates.items():
            cv_scores = self._cross_validate(name, X_train, y_train, folds)
            est.fit(X_train, y_train)
            preds = np.maximum(est.predict(X_test), 0.0)
            results[name] = ModelResult(
                name=name,
                estimator=est,
                metrics=self.regression_metrics(y_test, preds),
                predictions=preds,
                cv_metrics=cv_scores,
            )

        self.results_ = results
        # Select champion among fitted ML estimators (excluding baseline) by lowest MAE
        ml_names = [n for n in results if n != baseline_name]
        self.champion_name_ = min(ml_names, key=lambda n: results[n].metrics["MAE"])
        return results
