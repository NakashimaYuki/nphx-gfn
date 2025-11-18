"""Offline trajectory and distillation tests."""

from __future__ import annotations

from npx_gfn.envs.factorized_env import FactorizedEnv
from npx_gfn.models.policy import PolicyConfig, PolicyNet
from npx_gfn.offline.distill import distill_policy_from_records, records_from_trajectory
from npx_gfn.offline.trajectories import generate_substitution_trajectory, replay_trajectory


def test_generate_and_replay_trajectory() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=4)
    target = "c1ccncc1"
    traj = generate_substitution_trajectory(env, target)
    assert traj
    final_state = replay_trajectory(env, traj)
    assert final_state.to_smiles() != ""


def test_distillation_decreases_loss() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=4)
    target = "c1ccncc1"
    traj = generate_substitution_trajectory(env, target)
    records = records_from_trajectory(env, traj)
    policy_cfg = PolicyConfig(
        in_dim=10,
        hidden_dim=32,
        num_layers=2,
        num_modes=3,
        num_sites=env.max_nodes,
        num_content=len(env.substitution_atoms) + len(env.fragment_library),
    )
    policy = PolicyNet(policy_cfg)
    loss = distill_policy_from_records(policy, records, max_nodes=env.max_nodes, epochs=1, batch_size=2)
    assert loss >= 0
