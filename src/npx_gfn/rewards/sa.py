"""Synthetic accessibility proxies."""

from __future__ import annotations

import math

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def sa_score(smiles: str, epsilon: float = 1e-3) -> float:
    """Return an SA proxy between (0,1]."""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        return epsilon
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    bridged = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    heavy = mol.GetNumHeavyAtoms()
    complexity = 0.3 * rot + 0.5 * bridged + 0.4 * spiro + 0.2 * rings + 0.05 * heavy
    score = math.exp(-complexity / 10.0)
    return max(epsilon, min(1.0, score))
