"""Reward composition utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class RewardComposer:
    epsilon: float = 1e-6

    def combine(self, rewards: Dict[str, float], weights: Dict[str, float] | None = None, temperature: float = 1.0) -> float:
        if weights is None:
            weights = {}
        log_total = 0.0
        for key, value in rewards.items():
            weight = weights.get(key, 1.0)
            clipped = max(self.epsilon, value)
            log_total += weight * math.log(clipped)
        return math.exp(log_total / max(temperature, self.epsilon))
