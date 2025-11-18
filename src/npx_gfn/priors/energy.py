"""Energy computation utilities for prior alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from npx_gfn.priors.graphs import GraphData, NUM_ATOM_TYPES, smiles_to_graph
from npx_gfn.priors.masked_node_model import MaskedNodeModel, ModelConfig


@dataclass
class PriorEnergyConfig:
    checkpoint_path: Path
    device: str = "cpu"
    temperature: float = 1.0


class PriorEnergyScorer:
    """Utility wrapper around a trained masked-node model."""

    def __init__(self, model: MaskedNodeModel, max_nodes: int, device: torch.device, temperature: float) -> None:
        self.model = model.to(device)
        self.device = device
        self.max_nodes = max_nodes
        self.temperature = temperature
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, device: str = "cpu", temperature: float = 1.0
    ) -> "PriorEnergyScorer":
        ckpt_path = Path(checkpoint_path)
        payload = torch.load(ckpt_path, map_location=device)
        model_cfg = ModelConfig(**payload["model_config"])
        model = MaskedNodeModel(model_cfg)
        model.load_state_dict(payload["model_state"])
        return cls(model=model, max_nodes=payload["max_nodes"], device=torch.device(device), temperature=temperature)

    def _graph_to_tensors(self, smiles: str) -> GraphData:
        return smiles_to_graph(smiles, self.max_nodes)

    def _node_energy(self, graph: GraphData) -> float:
        node_mask = graph.node_mask.to(self.device)
        atom_types = graph.atom_types.to(self.device)
        adjacency = graph.adjacency.to(self.device)
        node_indices = torch.nonzero(node_mask > 0.5, as_tuple=False).flatten()
        total = torch.tensor(0.0, device=self.device)
        if node_indices.numel() == 0:
            return 0.0
        for idx in node_indices.tolist():
            feats = graph.node_features.clone()
            feats[idx] = 0.0
            logits = self.model(
                feats.unsqueeze(0).to(self.device),
                adjacency.unsqueeze(0),
                node_mask.unsqueeze(0),
            )[0, idx]
            log_probs = F.log_softmax(logits, dim=-1)
            atom_idx = atom_types[idx]
            if atom_idx < 0:
                continue
            total -= log_probs[atom_idx]
        return float((total / self.temperature).item())

    def energy(self, smiles: str) -> float:
        """Return scalar energy for a single molecule."""
        graph = self._graph_to_tensors(smiles)
        return self._node_energy(graph)

    def batched_energy(self, smiles_list: Sequence[str]) -> np.ndarray:
        """Compute energies for a batch of molecules."""
        values = [self.energy(smiles) for smiles in smiles_list]
        return np.asarray(values, dtype=np.float32)


def energy(
    smiles: str, checkpoint_path: str | Path, device: str = "cpu", temperature: float = 1.0
) -> float:
    scorer = PriorEnergyScorer.from_checkpoint(checkpoint_path, device=device, temperature=temperature)
    return scorer.energy(smiles)


def batched_energy(
    smiles_list: Sequence[str],
    checkpoint_path: str | Path,
    device: str = "cpu",
    temperature: float = 1.0,
) -> np.ndarray:
    scorer = PriorEnergyScorer.from_checkpoint(checkpoint_path, device=device, temperature=temperature)
    return scorer.batched_energy(smiles_list)
