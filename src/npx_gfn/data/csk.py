"""Core scaffold utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


@dataclass
class CskMap:
    """Encapsulates scaffold and CSK mappings."""

    core_smiles: str
    csk_smiles: str
    atom_to_core: Dict[int, int]
    core_to_csk: Dict[int, int]

    def as_dict(self) -> dict[str, object]:
        """Convert into a serializable dictionary."""
        return {
            "core_smiles": self.core_smiles,
            "csk_smiles": self.csk_smiles,
            "atom_to_core": {str(key): value for key, value in self.atom_to_core.items()},
            "core_to_csk": {str(key): value for key, value in self.core_to_csk.items()},
        }


def murcko(mol: Chem.Mol) -> Chem.Mol:
    """Return the Bemis–Murcko core for a molecule.

    Args:
        mol: Sanitized RDKit molecule.

    Returns:
        Chem.Mol: Core scaffold molecule.
    """
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if core is None or core.GetNumAtoms() == 0:
        return Chem.Mol(mol)
    return core


def to_csk(core: Chem.Mol) -> Chem.Mol:
    """Convert a core scaffold into its CSK simplified form.

    Args:
        core: Core scaffold molecule.

    Returns:
        Chem.Mol: CSK generic scaffold.
    """
    if core.GetNumAtoms() == 0:
        return Chem.Mol(core)
    return MurckoScaffold.MakeScaffoldGeneric(core)


def build_csk_map(mol: Chem.Mol) -> CskMap:
    """Construct a CSK mapping payload for downstream use.

    Args:
        mol: Sanitized RDKit molecule.

    Returns:
        CskMap: Mapping dataclass.
    """
    core = murcko(mol)
    core_smiles = Chem.MolToSmiles(core, canonical=True)
    csk = to_csk(core)
    csk_smiles = Chem.MolToSmiles(csk, canonical=True) if csk.GetNumAtoms() else core_smiles

    atom_to_core = {idx: -1 for idx in range(mol.GetNumAtoms())}
    match = mol.GetSubstructMatch(core)
    if match:
        for core_idx, atom_idx in enumerate(match):
            atom_to_core[int(atom_idx)] = core_idx

    core_to_csk = {idx: idx for idx in range(core.GetNumAtoms())}
    return CskMap(
        core_smiles=core_smiles,
        csk_smiles=csk_smiles,
        atom_to_core=atom_to_core,
        core_to_csk=core_to_csk,
    )
