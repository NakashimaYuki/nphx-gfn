"""Distributional statistics for generated molecules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors


@dataclass
class PropertyStats:
    count: int
    molwt_mean: float
    molwt_std: float
    logp_mean: float
    logp_std: float


def compute_property_stats(smiles_list: Sequence[str]) -> PropertyStats:
    weights = []
    logps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            continue
        weights.append(Descriptors.MolWt(mol))
        logps.append(Descriptors.MolLogP(mol))
    if not weights:
        return PropertyStats(0, 0.0, 0.0, 0.0, 0.0)
    return PropertyStats(
        count=len(weights),
        molwt_mean=float(np.mean(weights)),
        molwt_std=float(np.std(weights)),
        logp_mean=float(np.mean(logps)),
        logp_std=float(np.std(logps)),
    )
