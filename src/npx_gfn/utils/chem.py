"""Chemical helpers built on RDKit."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem
try:  # pragma: no cover - dependency availability shim
    from rdkit.Chem import rdMolStandardize
except ImportError:  # pragma: no cover
    from rdkit.Chem.MolStandardize import rdMolStandardize  # type: ignore[attr-defined]
from rdkit.Chem.Scaffolds import MurckoScaffold


_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()


class StandardizationError(ValueError):
    """Raised when SMILES standardization fails."""


def _mol_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        raise StandardizationError(f"Failed to parse SMILES: {smiles}")
    return mol


def standardize_smiles(smiles: str) -> str:
    """Standardize SMILES by desalting, neutralizing, and canonicalizing.

    Args:
        smiles: Input SMILES string.

    Returns:
        str: Canonical standardized SMILES.
    """
    mol = _mol_from_smiles(smiles)
    mol = _LARGEST_FRAGMENT.choose(mol)
    mol = _UNCHARGER.uncharge(mol)
    mol = _TAUTOMER_ENUM.Canonicalize(mol)
    Chem.SanitizeMol(mol)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold_smiles(smiles: str) -> str:
    """Return the Bemis–Murcko scaffold SMILES.

    Args:
        smiles: Input SMILES string.

    Returns:
        str: Canonical scaffold SMILES.
    """
    mol = _mol_from_smiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None:
        return Chem.MolToSmiles(mol, canonical=True)
    return Chem.MolToSmiles(scaffold, canonical=True)


def csk_smiles(smiles: str) -> str:
    """Return a simplified Core Scaffold Key (CSK) SMILES.

    Args:
        smiles: Input SMILES string.

    Returns:
        str: Core scaffold key SMILES.
    """
    mol = _mol_from_smiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None:
        return Chem.MolToSmiles(mol, canonical=True)
    generic = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(generic, canonical=True)


@dataclass
class NpxMol:
    """Thin RDKit wrapper enforcing sanitization."""

    mol: Chem.Mol

    @classmethod
    def from_smiles(cls, smiles: str) -> "NpxMol":
        """Build an `NpxMol` from SMILES.

        Args:
            smiles: Input SMILES string.

        Returns:
            NpxMol: Sanitized molecule wrapper.
        """
        mol = _mol_from_smiles(smiles)
        return cls(mol)

    def to_smiles(self) -> str:
        """Return canonical SMILES.

        Returns:
            str: Canonical SMILES string.
        """
        return Chem.MolToSmiles(self.mol, canonical=True)

    def copy(self) -> "NpxMol":
        """Return a deep copy.

        Returns:
            NpxMol: Copied wrapper.
        """
        return NpxMol(Chem.Mol(self.mol))

    def to_rdkit(self) -> Chem.Mol:
        """Expose the underlying RDKit molecule.

        Returns:
            rdkit.Chem.Mol: RDKit molecule instance.
        """
        return self.mol
