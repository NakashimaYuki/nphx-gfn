"""Atom-level context featurization utilities."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdmolops


def _scaffold_atom_indices(mol: Chem.Mol) -> set[int]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return set(range(mol.GetNumAtoms()))
    match = mol.GetSubstructMatch(scaffold)
    if not match:
        return set()
    return set(int(idx) for idx in match)


def _ring_size_lookup(mol: Chem.Mol) -> Dict[int, int]:
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    sizes: Dict[int, int] = {}
    for ring in atom_rings:
        ring_len = len(ring)
        for atom_idx in ring:
            atom_idx = int(atom_idx)
            sizes[atom_idx] = min(ring_len, sizes.get(atom_idx, ring_len))
    return sizes


def _ecfp2_hash(mol: Chem.Mol, atom_idx: int) -> str:
    bit_info: Dict[int, List[tuple[int, int]]] = {}
    rdMolDescriptors.GetMorganFingerprint(
        mol, radius=1, useCounts=False, useFeatures=False, fromAtoms=[atom_idx], bitInfo=bit_info
    )
    if not bit_info:
        return "0"
    bits = sorted(bit_info.keys())
    return "|".join(str(bit) for bit in bits)


def build_context(mol: Chem.Mol) -> list[dict[str, object]]:
    """Build per-atom context dictionaries.

    Args:
        mol: Sanitized RDKit molecule.

    Returns:
        list[dict[str, object]]: Context entries per atom.
    """
    Chem.SanitizeMol(mol)
    scaffold_atoms = _scaffold_atom_indices(mol)
    ring_sizes = _ring_size_lookup(mol)
    distance_matrix = rdmolops.GetDistanceMatrix(mol)

    context: list[dict[str, object]] = []
    num_atoms = mol.GetNumAtoms()
    for idx in range(num_atoms):
        atom = mol.GetAtomWithIdx(idx)
        neighbors = Counter(neigh.GetSymbol() for neigh in atom.GetNeighbors())
        scaffold_depth = None
        if scaffold_atoms:
            distances = [distance_matrix[idx][j] for j in scaffold_atoms]
            scaffold_depth = int(min(distances)) if distances else None
        entry = {
            "atom_index": idx,
            "symbol": atom.GetSymbol(),
            "is_ring": atom.IsInRing(),
            "is_aromatic": atom.GetIsAromatic(),
            "ring_size": ring_sizes.get(idx),
            "degree": int(atom.GetDegree()),
            "hybridization": str(atom.GetHybridization()),
            "neighbor_counts": dict(neighbors),
            "ecfp2_id": _ecfp2_hash(mol, idx),
            "scaffold_depth": scaffold_depth,
        }
        context.append(entry)
    return context
