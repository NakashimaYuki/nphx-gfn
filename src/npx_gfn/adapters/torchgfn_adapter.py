"""Torchgfn-compatible adapters for the factorized environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv


@dataclass
class AdapterState:
    smiles: str
    terminated: bool
    info: dict


class TorchgfnEnvAdapter:
    """Flattened action-space adapter mirroring TorchGFN EnvBase semantics."""

    def __init__(self, env: FactorizedEnv):
        self.env = env
        self.state = env.reset()
        self.action_map: List[Tuple[int, int, int]] = []
        self._build_action_map()

    def _build_action_map(self) -> None:
        substitution_space = len(self.env.substitution_atoms)
        fragment_space = len(self.env.fragment_library)
        total_content = substitution_space + fragment_space
        for mode in ActionMode:
            if mode == ActionMode.TERMINATE:
                self.action_map.append((mode, -1, -1))
            elif mode == ActionMode.SUBSTITUTE:
                for site in range(self.env.max_nodes):
                    for content in range(substitution_space):
                        self.action_map.append((mode, site, content))
            elif mode == ActionMode.FRAGMENT:
                for site in range(self.env.max_nodes):
                    for content in range(fragment_space):
                        self.action_map.append((mode, site, content))
        self.num_actions = len(self.action_map)

    def reset(self, seed: int | None = None) -> AdapterState:
        self.state = self.env.reset(seed=seed)
        return AdapterState(smiles=self.state.to_smiles(), terminated=self.state.terminated, info={})

    def legal_action_mask(self) -> np.ndarray:
        masks = self.env.legal_actions(self.state)
        substitution_space = len(self.env.substitution_atoms)
        mask = np.zeros(self.num_actions, dtype=bool)
        for idx, (mode, site, content) in enumerate(self.action_map):
            if mode == ActionMode.TERMINATE:
                mask[idx] = bool(masks.mode_mask[ActionMode.TERMINATE])
            elif mode == ActionMode.SUBSTITUTE:
                if not masks.mode_mask[ActionMode.SUBSTITUTE]:
                    continue
                if site >= len(masks.site_mask) or not masks.site_mask[site]:
                    continue
                per_site = self.env.valid_substitution_mask(self.state, site)
                if content >= len(per_site) or not per_site[content]:
                    continue
                mask[idx] = True
            elif mode == ActionMode.FRAGMENT:
                if not masks.mode_mask[ActionMode.FRAGMENT]:
                    continue
                if site >= len(masks.site_mask) or not masks.site_mask[site]:
                    continue
                if content >= len(masks.fragment_mask) or not masks.fragment_mask[content]:
                    continue
                mask[idx] = True
        return mask

    def step(self, action_idx: int) -> Tuple[AdapterState, bool, dict]:
        action = self.action_map[action_idx]
        mode, site, content = action
        env_content = content
        if mode == ActionMode.FRAGMENT:
            env_content = content
        new_state, done, info = self.env.step(self.state, (mode, site, env_content))
        self.state = new_state
        return AdapterState(smiles=new_state.to_smiles(), terminated=new_state.terminated, info=info), done, info


class PolicyFlattener:
    """Utility to flatten factorized logits into single-action logits."""

    def __init__(self, env: FactorizedEnv, adapter: TorchgfnEnvAdapter):
        self.env = env
        self.adapter = adapter
        self.substitution_space = len(env.substitution_atoms)
        self.fragment_space = len(env.fragment_library)

    def flatten(self, outputs: dict, masks) -> torch.Tensor:
        mode_logits = outputs["mode_logits"].squeeze(0)
        site_logits = outputs["site_logits"].squeeze(0)
        content_logits = outputs["content_logits"].squeeze(0)
        flat = torch.full((self.adapter.num_actions,), float("-inf"), device=mode_logits.device)
        legal = self.adapter.legal_action_mask()
        for idx, (mode, site, content) in enumerate(self.adapter.action_map):
            if not legal[idx]:
                continue
            if mode == ActionMode.TERMINATE:
                flat[idx] = mode_logits[mode]
            elif mode == ActionMode.SUBSTITUTE:
                flat[idx] = mode_logits[mode] + site_logits[site] + content_logits[content]
            elif mode == ActionMode.FRAGMENT:
                content_offset = self.substitution_space + content
                flat[idx] = mode_logits[mode] + site_logits[site] + content_logits[content_offset]
        return flat
