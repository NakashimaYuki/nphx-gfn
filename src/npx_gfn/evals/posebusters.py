"""Pose validity heuristics inspired by PoseBusters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass
class PoseReport:
    embedded: bool
    collision_free: bool

    @property
    def is_valid(self) -> bool:
        return self.embedded and self.collision_free


def check_pose_validity(smiles: str) -> Dict[str, bool]:
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        return {"embedded": False, "collision_free": False, "is_valid": False}
    mol = Chem.AddHs(mol)
    embedded = True
    collision_free = True
    try:
        result = AllChem.EmbedMolecule(mol, maxAttempts=5)
        if result != 0:
            embedded = False
        else:
            conf = mol.GetConformer()
            num_atoms = mol.GetNumAtoms()
            for i in range(num_atoms):
                pos_i = conf.GetAtomPosition(i)
                for j in range(i + 1, num_atoms):
                    pos_j = conf.GetAtomPosition(j)
                    dist = pos_i.Distance(pos_j)
                    if dist < 0.7:
                        collision_free = False
                        break
                if not collision_free:
                    break
    except Exception:
        embedded = False
        collision_free = False
    return {"embedded": embedded, "collision_free": collision_free, "is_valid": embedded and collision_free}
