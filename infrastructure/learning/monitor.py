"""Outcome tracking and degradation alerts; never retrains or promotes automatically."""

from __future__ import annotations

from collections import deque


class PerformanceMonitor:
    def __init__(self, window: int = 100, min_samples: int = 30, min_accuracy: float = 0.52):
        if window < 1 or min_samples < 1 or not 0 <= min_accuracy <= 1:
            raise ValueError("Invalid monitor settings")
        self.outcomes = deque(maxlen=window)
        self.min_samples = min_samples
        self.min_accuracy = min_accuracy

    def record(self, *, prediction: int, actual: int):
        if prediction not in (-1, 0, 1) or actual not in (-1, 0, 1):
            raise ValueError("prediction and actual must be -1, 0, or 1")
        self.outcomes.append(prediction == actual)

    def summary(self):
        count = len(self.outcomes)
        accuracy = sum(self.outcomes) / count if count else None
        return {"sample_count": count, "accuracy": accuracy,
                "degraded": count >= self.min_samples and accuracy < self.min_accuracy}
