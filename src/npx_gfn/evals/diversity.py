"""Diversity metrics (fingerprint overlaps, uniqueness)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors


@dataclass
class DiversityStats:
    mean_similarity: float
    min_similarity: float
    unique_fraction: float


def pairwise_tanimoto(smiles_list: Sequence[str]) -> DiversityStats:
    fps = []
    unique_smiles = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            continue
        fps.append(rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2))
        unique_smiles.add(Chem.MolToSmiles(mol, canonical=True))
    if len(fps) < 2:
        return DiversityStats(mean_similarity=1.0, min_similarity=1.0, unique_fraction=1.0)
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    arr = np.asarray(sims)
    return DiversityStats(
        mean_similarity=float(arr.mean()),
        min_similarity=float(arr.min()),
        unique_fraction=len(unique_smiles) / max(1, len(smiles_list)),
    )
