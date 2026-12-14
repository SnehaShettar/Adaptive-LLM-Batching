"""Online output-length predictor.

The scheduler cannot know how many tokens a request will generate, but it can learn
what is *typical* for each kind of request. We keep an exponential moving average
of observed output lengths per task type (and a global one as fallback) and update
it every time a request finishes – no offline training needed.

Extension idea for the report: replace this with a small classifier on the prompt
(e.g. a DistilBERT bucket predictor, as in S3 / "Learning to rank" schedulers).
"""
from __future__ import annotations

from typing import Dict


class OutputLengthPredictor:
    def __init__(self, prior: float = 200.0, alpha: float = 0.05):
        self.prior = prior
        self.alpha = alpha
        self.ema: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
        self.global_ema = prior

    def predict(self, task: str) -> float:
        if self.counts.get(task, 0) >= 3:
            return self.ema[task]
        return self.global_ema

    def update(self, task: str, actual: int) -> None:
        n = self.counts.get(task, 0)
        if n == 0:
            self.ema[task] = float(actual)
        else:
            # faster learning while few samples are seen
            a = max(self.alpha, 1.0 / (n + 1))
            self.ema[task] += a * (actual - self.ema[task])
        self.counts[task] = n + 1
        self.global_ema += self.alpha * (actual - self.global_ema)
