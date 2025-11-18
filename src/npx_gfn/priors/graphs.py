"""Graph construction utilities for prior training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from rdkit import Chem

ATOM_TYPES: Sequence[str] = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
NUM_ATOM_TYPES = len(ATOM_TYPES) + 1  # +1 for unknown


@dataclass
class GraphData:
    """Dense graph representation with padding."""

    node_features: torch.Tensor  # (N, F)
    adjacency: torch.Tensor  # (N, N)
    node_mask: torch.Tensor  # (N,)
    atom_types: torch.Tensor  # (N,)


def _atom_type_index(symbol: str) -> int:
    if symbol in ATOM_TYPES:
        return ATOM_TYPES.index(symbol)
    return len(ATOM_TYPES)


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Return sanitized RDKit molecule."""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        msg = f"Failed to parse SMILES: {smiles}"
        raise ValueError(msg)
    Chem.SanitizeMol(mol)
    return mol


def smiles_to_graph(smiles: str, max_nodes: int) -> GraphData:
    """Convert SMILES into a padded dense graph."""
    mol = mol_from_smiles(smiles)
    num_atoms = mol.GetNumAtoms()
    if num_atoms > max_nodes:
        msg = f"Molecule with {num_atoms} atoms exceeds max_nodes={max_nodes}"
        raise ValueError(msg)
    node_features = torch.zeros(max_nodes, NUM_ATOM_TYPES, dtype=torch.float32)
    adjacency = torch.zeros(max_nodes, max_nodes, dtype=torch.float32)
    node_mask = torch.zeros(max_nodes, dtype=torch.float32)
    atom_types = torch.full((max_nodes,), -1, dtype=torch.long)

    for idx, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()
        atom_idx = _atom_type_index(symbol)
        node_features[idx, atom_idx] = 1.0
        adjacency[idx, idx] = 1.0
        node_mask[idx] = 1.0
        atom_types[idx] = atom_idx

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0

    return GraphData(
        node_features=node_features,
        adjacency=adjacency,
        node_mask=node_mask,
        atom_types=atom_types,
    )
