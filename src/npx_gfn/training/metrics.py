"""Metrics logging utilities for prior alignment and rollout stats."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
from rdkit import Chem

from npx_gfn.data.features import build_context
from npx_gfn.priors.refdist import ReferenceDistribution


def kl_divergence(p: Dict[str, float], q: Dict[str, float], epsilon: float = 1e-8) -> float:
    keys = set(p) | set(q)
    total = 0.0
    for key in keys:
        p_val = max(epsilon, p.get(key, 0.0))
        q_val = max(epsilon, q.get(key, 0.0))
        total += p_val * np.log(p_val / q_val)
    return float(max(0.0, total))


def empirical_symbol_distribution(smiles_list: Sequence[str]) -> Dict[str, float]:
    counts = Counter()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            counts[atom.GetSymbol()] += 1
    total = sum(counts.values())
    if total == 0:
        return {}
    return {sym: val / total for sym, val in counts.items()}


def empirical_context_distributions(smiles_list: Sequence[str]) -> Dict[str, Dict[str, float]]:
    context_counts: Dict[str, Counter] = defaultdict(Counter)
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            continue
        contexts = build_context(mol)
        for ctx in contexts:
            key = json.dumps(
                {"is_ring": ctx["is_ring"], "degree": ctx["degree"], "is_aromatic": ctx["is_aromatic"]},
                sort_keys=True,
            )
            context_counts[key][ctx["symbol"]] += 1
    distributions: Dict[str, Dict[str, float]] = {}
    for key, counter in context_counts.items():
        total = sum(counter.values())
        if total == 0:
            continue
        distributions[key] = {symbol: count / total for symbol, count in counter.items()}
    return distributions


def _valid_and_unique(smiles_list: Sequence[str]) -> tuple[int, int]:
    valid = 0
    canon = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None:
            continue
        valid += 1
        canon.add(Chem.MolToSmiles(mol, canonical=True))
    return valid, len(canon)


class MetricsLogger:
    """Logs KL/validity/diversity statistics to JSONL."""

    def __init__(
        self,
        log_path: str | Path,
        sample_size: int = 128,
        reference: ReferenceDistribution | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_size = sample_size
        self.reference = reference

    def log(
        self,
        step: int,
        smiles_list: Sequence[str],
        rewards: Sequence[float],
        steps: Sequence[int],
        *,
        filtered_rate: float = 0.0,
        rejected_rate: float = 0.0,
        reward_std: float = 0.0,
        reward_p25: float = 0.0,
        reward_p50: float = 0.0,
        reward_p75: float = 0.0,
    ) -> Path:
        valid, unique = _valid_and_unique(smiles_list)
        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        avg_steps = float(np.mean(steps)) if steps else 0.0
        kl_global = None
        kl_context = None
        if self.reference and smiles_list:
            emp = empirical_symbol_distribution(smiles_list)
            ref = self.reference.global_distribution()
            if emp:
                kl_global = kl_divergence(emp, ref)
            emp_context = empirical_context_distributions(smiles_list)
            if emp_context:
                ref_kls = []
                for key, dist in emp_context.items():
                    ref_dist = self.reference.distribution(key)
                    ref_kls.append(kl_divergence(dist, ref_dist))
                if ref_kls:
                    kl_context = float(np.mean(ref_kls))
        payload = {
            "step": step,
            "valid_fraction": valid / max(1, self.sample_size),
            "unique_fraction": unique / max(1, valid),
            "avg_reward": avg_reward,
            "avg_steps": avg_steps,
            "kl_global": kl_global,
            "kl_context": kl_context,
            "filtered_rate": filtered_rate,
            "rejected_rate": rejected_rate,
            "reward_std": reward_std,
            "reward_p25": reward_p25,
            "reward_p50": reward_p50,
            "reward_p75": reward_p75,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
        return self.log_path
