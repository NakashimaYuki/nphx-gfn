"""Action proposer selecting high-value site/content pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from rdkit import Chem

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv, FactorizedState


@dataclass
class ProposedAction:
    mode: int
    site: int
    content: int
    score: float


class ActionProposer:
    """Heuristic scorer combining atomic degree and electronegativity priors."""

    def __init__(self, env: FactorizedEnv) -> None:
        self.env = env
        self._electronegativity = {
            symbol: idx + 1.0 for idx, symbol in enumerate(env.substitution_atoms)
        }

    def _score_substitution(self, atom: Chem.Atom, content_idx: int) -> float:
        degree_term = 1.0 / (atom.GetDegree() + 1.0)
        symbol = self.env.substitution_atoms[content_idx]
        prior = self._electronegativity.get(symbol, 1.0)
        return degree_term + 0.1 * prior

    def _score_fragment(self, atom: Chem.Atom, fragment_idx: int) -> float:
        aromatic_bonus = 0.5 if atom.GetIsAromatic() else 0.0
        size_penalty = self.env.fragment_library[fragment_idx].mol.GetNumAtoms() * 0.01
        return aromatic_bonus + 0.2 - size_penalty

    def topk(self, state: FactorizedState, k: int = 5) -> List[ProposedAction]:
        masks = self.env.legal_actions(state)
        proposals: List[ProposedAction] = []
        valid_sites = np.where(masks.site_mask)[0]
        mol = state.mol
        for site in valid_sites:
            atom = mol.GetAtomWithIdx(int(site))
            if masks.mode_mask[ActionMode.SUBSTITUTE]:
                per_site_mask = self.env.valid_substitution_mask(state, int(site))
                for content in np.where(per_site_mask)[0]:
                    score = self._score_substitution(atom, int(content))
                    proposals.append(ProposedAction(ActionMode.SUBSTITUTE, int(site), int(content), score))
            if masks.mode_mask[ActionMode.FRAGMENT]:
                for content in np.where(masks.fragment_mask)[0]:
                    score = self._score_fragment(atom, int(content))
                    proposals.append(ProposedAction(ActionMode.FRAGMENT, int(site), int(content), score))
        proposals.sort(key=lambda item: item.score, reverse=True)
        return proposals[:k]
