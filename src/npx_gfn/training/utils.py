"""Training utilities for SubTB GFlowNet optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

from npx_gfn.priors.graphs import GraphData, smiles_to_graph


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool)
    if mask.dim() < logits.dim():
        mask = mask.unsqueeze(0)
    masked = logits.masked_fill(~mask, float("-inf"))
    return masked


def graph_from_smiles(smiles: str, max_nodes: int) -> GraphData:
    return smiles_to_graph(smiles, max_nodes=max_nodes)


def tensorize_graph(graph: GraphData, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    node_features = graph.node_features.unsqueeze(0).to(device)
    adjacency = graph.adjacency.unsqueeze(0).to(device)
    node_mask = graph.node_mask.unsqueeze(0).to(device)
    return node_features, adjacency, node_mask
