"""Sampling utilities for generating candidate SMILES."""

from __future__ import annotations

from pathlib import Path
from typing import List

from npx_gfn.envs.factorized_env import FactorizedEnv
from npx_gfn.utils.io import write_smiles_file


def rollout_env(env: FactorizedEnv, seed: int | None = None) -> str:
    state = env.reset(seed=seed)
    done = False
    while not done:
        action = env.sample_action(state)
        state, done, _ = env.step(state, action)
    return state.to_smiles()


def sample_smiles(
    num_samples: int,
    output_path: str | Path,
    base_smiles: str = "c1ccccc1",
    max_steps: int = 4,
) -> Path:
    env = FactorizedEnv(base_smiles=base_smiles, max_steps=max_steps)
    smiles: List[str] = []
    for idx in range(num_samples):
        smiles.append(rollout_env(env, seed=idx))
    return write_smiles_file(smiles, output_path)
