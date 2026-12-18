"""Abstract base classes and structured result containers for all ML trainers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ModelResult:
    """Standardized output container for a trained model or baseline."""

    name: str
    estimator: Any
    metrics: dict[str, float]
    predictions: np.ndarray | None = None
    cv_metrics: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseModelTrainer(ABC):
    """Abstract base class defining a uniform train_and_evaluate interface."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.results_: dict[str, ModelResult] = {}
        self.champion_name_: str | None = None

    @abstractmethod
    def train_and_evaluate(self, *args: Any, **kwargs: Any) -> dict[str, ModelResult]:
        """Train candidate models, score against hold-out data, and select a champion."""

    @property
    def champion(self) -> ModelResult:
        """Return the selected champion ModelResult."""
        if not self.champion_name_ or self.champion_name_ not in self.results_:
            raise RuntimeError("No champion model available; run train_and_evaluate() first.")
        return self.results_[self.champion_name_]
