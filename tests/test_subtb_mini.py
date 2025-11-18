"""Smoke tests for SubTB trainer."""

from __future__ import annotations

import torch

from npx_gfn.envs.factorized_env import FactorizedEnv
from npx_gfn.models.policy import PolicyConfig, PolicyNet
from npx_gfn.training.subtb import SubTBConfig, SubTBTrainer


def toy_reward(state) -> float:
    mol = state.mol
    hetero = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in (7, 8))
    return 1.0 + 0.1 * hetero


def test_subtb_trainer_smoke() -> None:
    torch.manual_seed(0)
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=2)
    fragments = env.fragment_library
    config = SubTBConfig(
        max_nodes=env.max_nodes,
        substitution_atoms=tuple(env.substitution_atoms),
        num_fragments=len(fragments),
        lr=5e-4,
        device="cpu",
    )
    policy_config = PolicyConfig(
        in_dim=10,
        hidden_dim=32,
        num_layers=2,
        num_modes=3,
        num_sites=env.max_nodes,
        num_content=len(env.substitution_atoms) + len(fragments),
    )
    policy = PolicyNet(policy_config)
    trainer = SubTBTrainer(env, config, toy_reward, policy)
    loss1 = trainer.train_step(trajectories=2)
    loss2 = trainer.train_step(trajectories=2)
    assert loss1 >= 0
    assert loss2 >= 0
