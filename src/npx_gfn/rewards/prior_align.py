"""Prior alignment rewards built on learned energy models and reference distributions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from rdkit import Chem

from npx_gfn.data.features import build_context
from npx_gfn.priors.energy import PriorEnergyScorer
from npx_gfn.priors.refdist import ReferenceDistribution


def _safe_exp(value: float) -> float:
    return math.exp(max(-50.0, min(50.0, value)))


@dataclass
class EnergyPriorReward:
    scorer: PriorEnergyScorer
    temperature: float = 1.0

    def __call__(self, smiles: str) -> float:
        energy = self.scorer.energy(smiles)
        return float(_safe_exp(-energy / max(self.temperature, 1e-6)))


@dataclass
class RefDistributionReward:
    refdist: ReferenceDistribution
    temperature: float = 1.0

    def __call__(self, smiles: str) -> float:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        if mol is None:
            return 0.0
        contexts = build_context(mol)
        if not contexts:
            return 0.0
        total_log = 0.0
        for ctx in contexts:
            env_key = {
                "is_ring": ctx["is_ring"],
                "degree": ctx["degree"],
                "is_aromatic": ctx["is_aromatic"],
            }
            total_log += self.refdist.log_probability(env_key, ctx["symbol"])
        avg_log = total_log / len(contexts)
        return float(_safe_exp(avg_log / max(self.temperature, 1e-6)))


def make_prior_reward(
    scorer: PriorEnergyScorer | None = None,
    refdist: ReferenceDistribution | None = None,
    temperature: float = 1.0,
) -> Callable[[str], float]:
    if scorer is not None:
        return EnergyPriorReward(scorer=scorer, temperature=temperature)
    if refdist is not None:
        return RefDistributionReward(refdist=refdist, temperature=temperature)
    raise ValueError("Either scorer or refdist must be provided.")
