"""Dirichlet-smoothed reference distributions for environment-conditioned priors."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, MutableMapping, Sequence

import numpy as np

from npx_gfn.priors.graphs import ATOM_TYPES


def _normalize_key(env_key: str | Mapping[str, object]) -> str:
    if isinstance(env_key, str):
        return env_key
    return json.dumps(env_key, sort_keys=True)


@dataclass
class ReferenceDistribution:
    """Environment-conditional categorical prior with Dirichlet smoothing."""

    categories: Sequence[str] = tuple(ATOM_TYPES)
    alpha: float = 0.5
    backoff_weight: float = 0.25

    def __post_init__(self) -> None:
        self._counts: Dict[str, np.ndarray] = {}
        self._global_counts = np.zeros(len(self.categories), dtype=np.float64)

    def _ensure_counts(self, key: str) -> np.ndarray:
        if key not in self._counts:
            self._counts[key] = np.zeros(len(self.categories), dtype=np.float64)
        return self._counts[key]

    def _category_index(self, atom: str) -> int:
        try:
            return self.categories.index(atom)
        except ValueError:
            return len(self.categories) - 1

    def update(self, env_key: str | Mapping[str, object], atom: str, weight: float = 1.0) -> None:
        """Accumulate counts for a single observation."""
        key = _normalize_key(env_key)
        arr = self._ensure_counts(key)
        idx = self._category_index(atom)
        arr[idx] += float(weight)
        self._global_counts[idx] += float(weight)

    def bulk_update(self, observations: Iterable[tuple[str | Mapping[str, object], str, float]]) -> None:
        for env_key, atom, weight in observations:
            self.update(env_key, atom, weight)

    def probability(self, env_key: str | Mapping[str, object], atom: str) -> float:
        """Return Dirichlet-smoothed probability."""
        key = _normalize_key(env_key)
        counts = self._counts.get(key)
        if counts is None or counts.sum() == 0:
            counts = self._global_counts.copy()
            if counts.sum() == 0:
                return 1.0 / len(self.categories)
        idx = self._category_index(atom)
        total = counts.sum()
        prob = (counts[idx] + self.alpha) / (total + self.alpha * len(self.categories))
        if self.backoff_weight and key in self._counts and self._global_counts.sum() > 0:
            global_prob = (self._global_counts[idx] + self.alpha) / (
                self._global_counts.sum() + self.alpha * len(self.categories)
            )
            prob = (1 - self.backoff_weight) * prob + self.backoff_weight * global_prob
        return float(prob)

    def log_probability(self, env_key: str | Mapping[str, object], atom: str) -> float:
        prob = self.probability(env_key, atom)
        return float(np.log(prob))

    def distribution(self, env_key: str | Mapping[str, object]) -> dict[str, float]:
        key = _normalize_key(env_key)
        counts = self._counts.get(key)
        if counts is None or counts.sum() == 0:
            counts = self._global_counts.copy()
        total = counts.sum()
        denom = total + self.alpha * len(self.categories)
        if denom == 0:
            return {cat: 1.0 / len(self.categories) for cat in self.categories}
        probs = (counts + self.alpha) / denom
        return {cat: float(p) for cat, p in zip(self.categories, probs)}

    def global_distribution(self) -> dict[str, float]:
        counts = self._global_counts
        total = counts.sum()
        if total == 0:
            return {cat: 1.0 / len(self.categories) for cat in self.categories}
        probs = (counts + self.alpha) / (total + self.alpha * len(self.categories))
        return {cat: float(p) for cat, p in zip(self.categories, probs)}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        payload = {
            "categories": list(self.categories),
            "alpha": self.alpha,
            "backoff_weight": self.backoff_weight,
            "counts": {key: arr.tolist() for key, arr in self._counts.items()},
            "global_counts": self._global_counts.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceDistribution":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        dist = cls(categories=payload["categories"], alpha=payload["alpha"], backoff_weight=payload["backoff_weight"])
        dist._counts = {key: np.asarray(value, dtype=np.float64) for key, value in payload["counts"].items()}
        dist._global_counts = np.asarray(payload["global_counts"], dtype=np.float64)
        return dist
