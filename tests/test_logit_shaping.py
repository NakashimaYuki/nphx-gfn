"""Tests for prior-based logit shaping."""

from __future__ import annotations

from pathlib import Path

import torch

from npx_gfn.envs.factorized_env import FactorizedEnv
from npx_gfn.models.policy import PolicyConfig, PolicyNet
from npx_gfn.priors.refdist import ReferenceDistribution
from npx_gfn.training.subtb import SubTBConfig, SubTBTrainer


def _reward(state) -> float:
    return 1.0


def test_prior_bias_prefers_high_probability(tmp_path: Path) -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=2)
    ref = ReferenceDistribution(alpha=0.1)
    key = {"is_ring": True, "degree": 2, "is_aromatic": True}
    for _ in range(20):
        ref.update(key, "N")
    for _ in range(2):
        ref.update(key, "O")
    ref_path = tmp_path / "ref.json"
    ref.save(ref_path)

    config = SubTBConfig(
        max_nodes=env.max_nodes,
        substitution_atoms=tuple(env.substitution_atoms),
        num_fragments=len(env.fragment_library),
        prior_bias_scale=1.0,
        prior_bias_refdist_path=str(ref_path),
    )
    policy_cfg = PolicyConfig(
        in_dim=10,
        hidden_dim=16,
        num_layers=1,
        num_modes=3,
        num_sites=env.max_nodes,
        num_content=len(env.substitution_atoms) + len(env.fragment_library),
    )
    policy = PolicyNet(policy_cfg)
    trainer = SubTBTrainer(env, config, _reward, policy)
    state = env.reset()
    bias = trainer._prior_bias_for_site(state, 0)
    assert bias is not None
    idx_n = env.substitution_atoms.index("N")
    idx_o = env.substitution_atoms.index("O")
    assert bias[idx_n] > bias[idx_o]
