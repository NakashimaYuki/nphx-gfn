"""Tests for metrics logger."""

from __future__ import annotations

import json
from pathlib import Path

from npx_gfn.priors.refdist import ReferenceDistribution
from npx_gfn.training.metrics import MetricsLogger


def test_metrics_logger_writes_json(tmp_path: Path) -> None:
    ref = ReferenceDistribution(alpha=0.1)
    env_key = {"is_ring": True, "degree": 2, "is_aromatic": True}
    for _ in range(5):
        ref.update(env_key, "N")
    logger = MetricsLogger(log_path=tmp_path / "metrics.jsonl", sample_size=4, reference=ref)
    smiles = ["c1ccncc1", "c1ccccc1O", "CCO", "c1ccncc1", "invalid"]
    rewards = [1.0, 1.2, 0.8, 1.1]
    steps = [3, 4, 2, 3]
    path = logger.log(
        step=10,
        smiles_list=smiles,
        rewards=rewards,
        steps=steps,
        filtered_rate=0.25,
        rejected_rate=0.1,
        reward_std=0.15,
        reward_p25=0.8,
        reward_p50=1.0,
        reward_p75=1.1,
    )
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert data
    entry = data[-1]
    assert entry["step"] == 10
    assert entry["kl_global"] is not None
    assert entry["valid_fraction"] == 1.0  # 4 valid out of sample_size=4
    assert entry["unique_fraction"] < 1  # duplicates reduce unique
    assert entry["filtered_rate"] == 0.25
    assert entry["reward_p50"] == 1.0
