"""Simple medchem filters to block undesirable structures."""

from __future__ import annotations

from typing import Iterable

from rdkit import Chem


_FORBIDDEN_SMARTS = [
    "[CX4](F)(F)(F)",
    "[#6](N(=O)=O)",
    "N#N",
    "[O-][N+](=O)",
]
_FORBIDDEN_PATTERNS = [Chem.MolFromSmarts(s) for s in _FORBIDDEN_SMARTS if Chem.MolFromSmarts(s)]
_MAX_HEAVY = 80
_MAX_HALOGENS = 4
_HALOGEN_SET = {"F", "Cl", "Br", "I"}


def passes_medchem_filters(mol: Chem.Mol) -> bool:
    """Return whether the given molecule satisfies basic medchem constraints."""
    if mol.GetNumHeavyAtoms() > _MAX_HEAVY:
        return False
    halogen_count = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() in _HALOGEN_SET)
    if halogen_count > _MAX_HALOGENS:
        return False
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern and mol.HasSubstructMatch(pattern):
            return False
    return True
