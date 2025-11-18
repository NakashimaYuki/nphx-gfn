"""NP-likeness heuristics."""

from __future__ import annotations

import math

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def np_likeness_score(smiles: str) -> float:
    """Compute a lightweight NP-likeness proxy in [0,1]."""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        return 0.0
    fr_csp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    chiral = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    hetero = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))
    mw = Descriptors.MolWt(mol)
    score = (
        1.5 * fr_csp3
        + 0.2 * rings
        + 0.3 * chiral
        + 0.2 * hetero
        - 0.1 * spiro
        - 0.05 * (mw / 500.0)
        - 0.1 * max(0, hba - 10)
        - 0.1 * max(0, hbd - 5)
    )
    return max(0.0, min(1.0, _sigmoid(score)))
