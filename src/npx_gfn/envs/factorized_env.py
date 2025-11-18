"""Factorized scaffold environment with substitution, fragment attachment, and termination actions."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from npx_gfn.envs.brics_lib import BRICSLibrary, load_default_library
from npx_gfn.envs.medchem_filters import passes_medchem_filters


class ActionMode(IntEnum):
    SUBSTITUTE = 0
    FRAGMENT = 1
    TERMINATE = 2


@dataclass
class ActionMasks:
    mode_mask: np.ndarray
    site_mask: np.ndarray
    substitution_mask: np.ndarray
    fragment_mask: np.ndarray


@dataclass
class FactorizedState:
    mol: Chem.Mol
    step_count: int = 0
    terminated: bool = False
    history: List[Tuple[int, int, int]] = field(default_factory=list)

    def to_smiles(self) -> str:
        return Chem.MolToSmiles(self.mol, canonical=True)


class FactorizedEnv:
    """Environment where actions are decomposed into mode/site/content decisions."""

    def __init__(
        self,
        base_smiles: str,
        max_steps: int = 6,
        substitution_atoms: Sequence[str] | None = None,
        fragment_library: BRICSLibrary | None = None,
        max_nodes: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.base_mol = self._sanitize(Chem.MolFromSmiles(base_smiles, sanitize=True))
        self.base_atom_count = self.base_mol.GetNumAtoms()
        self.max_steps = max_steps
        self.substitution_atoms = list(substitution_atoms or ["N", "O", "S", "F", "Cl", "Br", "I"])
        self.fragment_library = fragment_library or load_default_library()
        self.max_nodes = max_nodes or (self.base_atom_count + 8)
        self.rng = random.Random(seed)
        self.seed = seed

    def reset(self, seed: Optional[int] = None) -> FactorizedState:
        if seed is not None:
            self.rng = random.Random(seed)
        state = FactorizedState(mol=Chem.Mol(self.base_mol), step_count=0, terminated=False)
        return state

    def _sanitize(self, mol: Chem.Mol) -> Chem.Mol:
        Chem.SanitizeMol(mol)
        return mol

    def legal_actions(self, state: FactorizedState) -> ActionMasks:
        mode_mask = np.zeros(len(ActionMode), dtype=bool)
        site_mask = np.zeros(self.max_nodes, dtype=bool)
        substitution_mask = np.zeros(len(self.substitution_atoms), dtype=bool)
        fragment_mask = np.zeros(len(self.fragment_library), dtype=bool)

        if state.terminated or state.step_count >= self.max_steps:
            mode_mask[ActionMode.TERMINATE] = True
            return ActionMasks(mode_mask, site_mask, substitution_mask, fragment_mask)

        valid_sites = self._mutable_sites(state.mol)
        if valid_sites:
            mode_mask[ActionMode.SUBSTITUTE] = True
            site_mask[valid_sites] = True
            substitution_mask[:] = True

        if valid_sites and state.mol.GetNumAtoms() < self.max_nodes:
            mode_mask[ActionMode.FRAGMENT] = True
            site_mask[valid_sites] = True
            for idx, fragment in enumerate(self.fragment_library.fragments):
                projected_atoms = state.mol.GetNumAtoms() + fragment.mol.GetNumAtoms() - 1
                fragment_mask[idx] = projected_atoms <= self.max_nodes

        mode_mask[ActionMode.TERMINATE] = True
        return ActionMasks(mode_mask, site_mask, substitution_mask, fragment_mask)

    def _mutable_sites(self, mol: Chem.Mol) -> List[int]:
        mutable: List[int] = []
        temp_state = FactorizedState(mol=mol)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                continue
            if atom.GetAtomicNum() == 6 or atom.GetSymbol() in self.substitution_atoms:
                if atom.GetDegree() <= 3:
                    mask = self.valid_substitution_mask(temp_state, atom.GetIdx())
                    if mask.any():
                        mutable.append(atom.GetIdx())
        return mutable

    def valid_substitution_mask(self, state: FactorizedState, site_idx: int) -> np.ndarray:
        mask = np.zeros(len(self.substitution_atoms), dtype=bool)
        atom = state.mol.GetAtomWithIdx(site_idx)
        for idx, symbol in enumerate(self.substitution_atoms):
            if self._is_valid_substitution(atom, symbol):
                mask[idx] = True
        return mask

    def sample_action(self, state: FactorizedState) -> Tuple[int, int, int]:
        masks = self.legal_actions(state)
        valid_modes = np.where(masks.mode_mask)[0]
        mode = int(self.rng.choice(valid_modes))
        if mode == ActionMode.TERMINATE:
            return (mode, -1, -1)
        valid_sites = np.where(masks.site_mask)[0]
        if len(valid_sites) == 0:
            return (ActionMode.TERMINATE, -1, -1)
        site = int(self.rng.choice(valid_sites))
        if mode == ActionMode.SUBSTITUTE:
            per_site_mask = self.valid_substitution_mask(state, site)
            valid_contents = np.where(per_site_mask)[0]
            if len(valid_contents) == 0:
                return (ActionMode.TERMINATE, -1, -1)
            content = int(self.rng.choice(valid_contents))
        else:
            valid_contents = np.where(masks.fragment_mask)[0]
            if len(valid_contents) == 0:
                return (ActionMode.TERMINATE, -1, -1)
            content = int(self.rng.choice(valid_contents))
        return (mode, site, content)

    def step(self, state: FactorizedState, action: Tuple[int, int, int]) -> tuple[FactorizedState, bool, dict]:
        mode, site_idx, content_idx = action
        if state.terminated:
            raise ValueError("Cannot step from a terminated state.")
        new_state = FactorizedState(
            mol=Chem.Mol(state.mol),
            step_count=state.step_count,
            terminated=state.terminated,
            history=list(state.history),
        )
        done = False
        info: dict = {}
        prev_mol = Chem.Mol(new_state.mol)
        if mode == ActionMode.TERMINATE:
            new_state.terminated = True
            done = True
        elif mode == ActionMode.SUBSTITUTE:
            if not self._apply_substitution(new_state, site_idx, content_idx):
                new_state.terminated = True
                done = True
        elif mode == ActionMode.FRAGMENT:
            if not self._attach_fragment(new_state, site_idx, content_idx):
                new_state.terminated = True
                done = True
        else:
            raise ValueError(f"Unsupported mode {mode}")

        if not done and not passes_medchem_filters(new_state.mol):
            info["filtered"] = True
            new_state.mol = prev_mol
            new_state.terminated = True
            done = True
        new_state.history.append(action)
        new_state.step_count += 1 if not new_state.terminated else 0
        if new_state.step_count >= self.max_steps:
            new_state.terminated = True
            done = True
        return new_state, done or new_state.terminated, info

    def _apply_substitution(self, state: FactorizedState, site_idx: int, content_idx: int) -> bool:
        atom_symbol = self.substitution_atoms[content_idx]
        rw_mol = Chem.RWMol(state.mol)
        atom = rw_mol.GetAtomWithIdx(site_idx)
        if not self._is_valid_substitution(atom, atom_symbol):
            return False
        atomic_num = Chem.GetPeriodicTable().GetAtomicNumber(atom_symbol)
        atom.SetAtomicNum(atomic_num)
        sanitized = rw_mol.GetMol()
        try:
            Chem.SanitizeMol(sanitized)
            state.mol = sanitized
            return True
        except Exception:
            return False

    def _is_valid_substitution(self, atom: Chem.Atom, symbol: str) -> bool:
        pt = Chem.GetPeriodicTable()
        target_valence = pt.GetDefaultValence(symbol)
        if target_valence < atom.GetTotalDegree():
            return False
        return True

    def _attach_fragment(self, state: FactorizedState, site_idx: int, frag_idx: int) -> bool:
        fragment = self.fragment_library[frag_idx]
        combined = Chem.CombineMols(state.mol, fragment.mol)
        rw = Chem.RWMol(combined)
        base_atoms = state.mol.GetNumAtoms()
        attach_idx = base_atoms + fragment.attachment_index
        dummy_idx = base_atoms + fragment.dummy_index
        try:
            rw.AddBond(site_idx, attach_idx, order=Chem.BondType.SINGLE)
            rw.RemoveAtom(dummy_idx)
            sanitized = rw.GetMol()
            Chem.SanitizeMol(sanitized)
            state.mol = sanitized
            return True
        except Exception:
            return False
