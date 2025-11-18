"""Tests for medchem filters and fragment filtering."""

from __future__ import annotations

from rdkit import Chem

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv
from npx_gfn.envs.medchem_filters import passes_medchem_filters


def test_passes_medchem_filters_blocks_cf3() -> None:
    mol = Chem.MolFromSmiles("C(F)(F)(F)F")
    assert mol is not None
    assert not passes_medchem_filters(mol)


def test_fragment_filtered_action_sets_flag() -> None:
    env = FactorizedEnv(base_smiles="c1ccccc1", max_steps=2)
    cf3_idx = env.fragment_library.index("trifluoromethyl")
    state = env.reset(seed=0)
    new_state, done, info = env.step(state, (ActionMode.FRAGMENT, 0, cf3_idx))
    assert done
    assert info.get("filtered")
    assert new_state.terminated
