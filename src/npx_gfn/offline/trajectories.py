"""Offline trajectory generation and replay helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from rdkit import Chem

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv, FactorizedState


Trajectory = List[Tuple[int, int, int]]


def generate_substitution_trajectory(env: FactorizedEnv, target_smiles: str) -> Trajectory:
    """Generate a naive substitution-only trajectory to match a target molecule."""
    target = Chem.MolFromSmiles(target_smiles, sanitize=True)
    if target is None:
        raise ValueError("Invalid target SMILES.")
    base_state = env.reset()
    if target.GetNumAtoms() != base_state.mol.GetNumAtoms():
        raise ValueError("Target must have same atom count as scaffold.")
    actions: Trajectory = []
    target_symbols = [atom.GetSymbol() for atom in target.GetAtoms()]
    for idx, atom in enumerate(base_state.mol.GetAtoms()):
        symbol = atom.GetSymbol()
        target_symbol = target_symbols[idx]
        if symbol == target_symbol:
            continue
        if target_symbol not in env.substitution_atoms:
            continue
        content_idx = env.substitution_atoms.index(target_symbol)
        actions.append((ActionMode.SUBSTITUTE, idx, content_idx))
    actions.append((ActionMode.TERMINATE, -1, -1))
    return actions


def replay_trajectory(env: FactorizedEnv, trajectory: Trajectory) -> FactorizedState:
    state = env.reset()
    for action in trajectory:
        state, done, _ = env.step(state, action)
        if done:
            break
    return state
