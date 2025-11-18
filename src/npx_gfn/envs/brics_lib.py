"""Small BRICS-inspired fragment library for side-chain attachment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

from rdkit import Chem


@dataclass
class FragmentSpec:
    name: str
    smiles: str
    mol: Chem.Mol
    dummy_index: int
    attachment_index: int


class BRICSLibrary:
    """Container for reusable fragments."""

    def __init__(self, fragments: Sequence[FragmentSpec]):
        if not fragments:
            raise ValueError("Fragment library cannot be empty.")
        self.fragments: List[FragmentSpec] = list(fragments)

    def __len__(self) -> int:
        return len(self.fragments)

    def __getitem__(self, idx: int) -> FragmentSpec:
        return self.fragments[idx]

    def smiles(self) -> List[str]:
        return [frag.smiles for frag in self.fragments]

    def index(self, name: str) -> int:
        for idx, fragment in enumerate(self.fragments):
            if fragment.name == name:
                return idx
        msg = f"Fragment '{name}' not found."
        raise KeyError(msg)


def _build_fragment(name: str, smiles: str) -> FragmentSpec:
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        raise ValueError(f"Failed to parse fragment {name}.")
    dummy_idx = None
    attach_idx = None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "*":
            dummy_idx = atom.GetIdx()
            neighbors = atom.GetNeighbors()
            if not neighbors:
                raise ValueError("Dummy atom must have one neighbor.")
            attach_idx = neighbors[0].GetIdx()
            break
    if dummy_idx is None or attach_idx is None:
        raise ValueError(f"Fragment {name} missing dummy atom.")
    return FragmentSpec(name=name, smiles=smiles, mol=mol, dummy_index=dummy_idx, attachment_index=attach_idx)


def load_default_library() -> BRICSLibrary:
    fragments = [
        _build_fragment("hydroxyl", "[*:1]O"),
        _build_fragment("amine", "[*:1]N"),
        _build_fragment("ether", "[*:1]CO"),
        _build_fragment("phenyl", "[*:1]c1ccccc1"),
        _build_fragment("trifluoromethyl", "[*:1]C(F)(F)F"),
        _build_fragment("amide", "[*:1]C(=O)N"),
        _build_fragment("sulfone", "[*:1]S(=O)(=O)N"),
        _build_fragment("morpholine", "[*:1]N1CCOCC1"),
        _build_fragment("piperazine", "[*:1]N1CCNCC1"),
        _build_fragment("pyridine", "[*:1]c1ccccn1"),
    ]
    return BRICSLibrary(fragments)
