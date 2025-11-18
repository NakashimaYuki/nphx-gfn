"""Mockable docking runner with caching support."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


def _hash_score(smiles: str) -> float:
    digest = hashlib.sha256(smiles.encode("utf-8")).hexdigest()
    return (int(digest[:6], 16) % 1000) / 1000.0


@dataclass
class DockingResult:
    smiles: str
    cnnscore: float
    cnnaffinity: float
    affinity: float


class DockingRunner:
    """Lightweight deterministic docking placeholder."""

    def __init__(self, cache_dir: str | Path = "outputs/docking_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, smiles: str) -> Path:
        return self.cache_dir / (hashlib.md5(smiles.encode("utf-8")).hexdigest() + ".json")

    def run(self, ligands: Sequence[str]) -> List[DockingResult]:
        results: List[DockingResult] = []
        for smiles in ligands:
            cache_path = self._cache_path(smiles)
            if cache_path.exists():
                data = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                base = _hash_score(smiles)
                data = {
                    "smiles": smiles,
                    "cnnscore": float(base),
                    "cnnaffinity": float(base * 10 - 5),
                    "affinity": float(-7 + base),
                }
                cache_path.write_text(json.dumps(data), encoding="utf-8")
            results.append(DockingResult(**data))
        return results
