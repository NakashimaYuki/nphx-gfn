"""3D proxy rewards such as halogen bond evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem


_HALOGENS = {"F", "Cl", "Br", "I"}
_ACCEPTORS = {"O", "N", "S"}


def generate_conformer_mol(mol: Chem.Mol) -> Chem.Mol:
    return Chem.AddHs(Chem.Mol(mol))


def generate_conformers(mol: Chem.Mol, num_confs: int = 10, seed: int = 0) -> Tuple[Chem.Mol, List[Tuple[int, float]]]:
    mol = generate_conformer_mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)
    if not conf_ids:
        return mol, []
    energies = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=200)
    return mol, list(zip(conf_ids, [energy for _, energy in energies]))


def _angle(v1, v2) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(a * a for a in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cosang = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cosang))


@dataclass
class HalogenBondReward:
    num_confs: int = 10
    ideal_distance: float = 3.1
    distance_sigma: float = 0.4
    ideal_angle: float = 170.0
    angle_sigma: float = 12.0

    def __call__(self, smiles: str) -> float:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        if mol is None:
            return 0.0
        mol3d, conformers = generate_conformers(mol, self.num_confs)
        if not conformers:
            return 0.0
        best = 0.0
        for conf_id, _ in conformers:
            best = max(best, self._score_conformer(mol3d, conf_id))
        return best

    def _score_conformer(self, mol: Chem.Mol, conf_id: int) -> float:
        conf = mol.GetConformer(conf_id)
        score = 0.0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() not in _HALOGENS:
                continue
            neighbors = atom.GetNeighbors()
            if not neighbors:
                continue
            base = neighbors[0]
            hal_pos = conf.GetAtomPosition(atom.GetIdx())
            base_pos = conf.GetAtomPosition(base.GetIdx())
            donor_vec = (hal_pos.x - base_pos.x, hal_pos.y - base_pos.y, hal_pos.z - base_pos.z)
            for acceptor in mol.GetAtoms():
                if acceptor.GetSymbol() not in _ACCEPTORS:
                    continue
                acc_pos = conf.GetAtomPosition(acceptor.GetIdx())
                acc_vec = (acc_pos.x - hal_pos.x, acc_pos.y - hal_pos.y, acc_pos.z - hal_pos.z)
                distance = math.sqrt(sum(a * a for a in acc_vec))
                angle = _angle(donor_vec, acc_vec)
                if distance == 0:
                    continue
                dist_term = math.exp(-((distance - self.ideal_distance) ** 2) / (2 * self.distance_sigma**2))
                angle_term = math.exp(-((angle - self.ideal_angle) ** 2) / (2 * self.angle_sigma**2))
                score = max(score, dist_term * angle_term)
        return score
