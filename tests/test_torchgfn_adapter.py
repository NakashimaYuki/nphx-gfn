"""Tests for TorchGFN adapter mappings."""

from __future__ import annotations

import torch

from rdkit import Chem

from npx_gfn.adapters.torchgfn_adapter import PolicyFlattener, TorchgfnEnvAdapter
from npx_gfn.envs.factorized_env import FactorizedEnv
from npx_gfn.models.policy import PolicyConfig, PolicyNet
from npx_gfn.training.utils import graph_from_smiles, tensorize_graph


def test_adapter_mask_matches_environment() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=2)
    adapter = TorchgfnEnvAdapter(env)
    mask = adapter.legal_action_mask()
    assert mask.any()


def test_policy_flattener_shapes() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=2)
    adapter = TorchgfnEnvAdapter(env)
    policy_cfg = PolicyConfig(
        in_dim=10,
        hidden_dim=32,
        num_layers=2,
        num_modes=3,
        num_sites=env.max_nodes,
        num_content=len(env.substitution_atoms) + len(env.fragment_library),
    )
    policy = PolicyNet(policy_cfg)
    adapter.reset()
    base_smiles = Chem.MolToSmiles(env.base_mol, canonical=True)
    graph = graph_from_smiles(base_smiles, env.max_nodes)
    node_features, adjacency, node_mask = tensorize_graph(graph, torch.device("cpu"))
    outputs = policy(node_features, adjacency, node_mask)
    flattener = PolicyFlattener(env, adapter)
    flat_logits = flattener.flatten(outputs, adapter.legal_action_mask())
    assert flat_logits.shape[0] == adapter.num_actions
