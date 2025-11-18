"""Tests for reference distribution priors."""

from __future__ import annotations

from pathlib import Path

from npx_gfn.priors.refdist import ReferenceDistribution


def test_refdist_dirichlet_smoothing(tmp_path: Path) -> None:
    dist = ReferenceDistribution(alpha=1.0)
    dist.update("envA", "N", weight=2.0)
    dist.update("envA", "O", weight=1.0)
    dist.update("envB", "N", weight=1.0)

    prob_n = dist.probability("envA", "N")
    prob_i = dist.probability("envA", "I")
    assert prob_n > prob_i > 0.0
    probs = dist.distribution("envA")
    assert abs(sum(probs.values()) - 1.0) < 1e-6

    save_path = dist.save(tmp_path / "ref.json")
    loaded = ReferenceDistribution.load(save_path)
    assert abs(loaded.probability("envA", "N") - prob_n) < 1e-9


def test_refdist_backoff_prevents_zero() -> None:
    dist = ReferenceDistribution(alpha=0.1)
    dist.update("envA", "N", weight=1.0)
    # Query unseen environment should rely on global counts.
    prob = dist.probability("unknown", "N")
    assert prob > 0
    probs = dist.distribution("unknown")
    assert abs(sum(probs.values()) - 1.0) < 1e-6
