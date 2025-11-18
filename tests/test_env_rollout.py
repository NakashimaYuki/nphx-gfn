"""Factorized environment tests."""

from __future__ import annotations

from rdkit import Chem

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv
from npx_gfn.envs.proposer import ActionProposer


def test_random_rollouts_are_sanitized() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=4)
    for idx in range(20):
        state = env.reset(seed=idx)
        done = False
        steps = 0
        while not done and steps < 10:
            action = env.sample_action(state)
            state, done, _ = env.step(state, action)
            Chem.SanitizeMol(Chem.Mol(state.mol))
            steps += 1


def test_proposer_returns_valid_actions() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=3)
    proposer = ActionProposer(env)
    state = env.reset(seed=1)
    masks = env.legal_actions(state)
    assert masks.mode_mask[ActionMode.TERMINATE]
    proposals = proposer.topk(state, k=3)
    assert proposals
    for proposal in proposals:
        assert masks.site_mask[proposal.site]
