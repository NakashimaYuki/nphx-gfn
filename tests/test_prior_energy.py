"""Tests for masked-node prior training and energy computation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from npx_gfn.priors.energy import PriorEnergyScorer
from npx_gfn.priors.train import train_prior_model


def _toy_config(tmp_path: Path) -> dict:
    return {
        "seed": 13,
        "device": "cpu",
        "output_dir": str(tmp_path / "prior_out"),
        "dataset": {
            "smiles": ["c1ccccc1", "c1ccncc1", "CCO", "CC(=O)O"],
            "max_nodes": 40,
        },
        "model": {
            "in_dim": 10,
            "hidden_dim": 32,
            "num_layers": 2,
            "num_classes": 10,
        },
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "mask_ratio": 0.2,
            "patience": 1,
            "num_workers": 0,
        },
        "optimizer": {
            "lr": 1e-3,
            "weight_decay": 0.0,
        },
    }


def test_train_prior_model_and_energy(tmp_path: Path) -> None:
    """Train prior on toy data and verify energy outputs."""
    cfg = _toy_config(tmp_path)
    summary = train_prior_model(cfg)
    assert summary.checkpoint_path.exists()

    scorer = PriorEnergyScorer.from_checkpoint(summary.checkpoint_path)
    value = scorer.energy("c1ccccc1")
    assert np.isfinite(value)
    arr = scorer.batched_energy(["c1ccccc1", "CCO"])
    assert arr.shape == (2,)
    assert np.all(np.isfinite(arr))
    # Deterministic seed ensures identical energies on repeated calls.
    value2 = scorer.energy("c1ccccc1")
    np.testing.assert_allclose(value, value2, rtol=1e-5)
