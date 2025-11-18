"""Dataset helpers for masked-node training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
from torch.utils.data import Dataset

from npx_gfn.priors.graphs import GraphData, smiles_to_graph, NUM_ATOM_TYPES


class GraphDataset(Dataset[GraphData]):
    """In-memory dataset of SMILES graphs."""

    def __init__(self, smiles: Sequence[str], max_nodes: int) -> None:
        self.max_nodes = max_nodes
        self.graphs: List[GraphData] = []
        for smi in smiles:
            try:
                graph = smiles_to_graph(smi, max_nodes)
                self.graphs.append(graph)
            except ValueError:
                continue
        if not self.graphs:
            raise ValueError("No valid molecules available for dataset.")

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> GraphData:
        return self.graphs[idx]


@dataclass
class GraphBatch:
    node_features: torch.Tensor  # (B,N,F)
    adjacency: torch.Tensor  # (B,N,N)
    node_mask: torch.Tensor  # (B,N)
    atom_types: torch.Tensor  # (B,N)


def collate_graphs(batch: Sequence[GraphData]) -> GraphBatch:
    node_features = torch.stack([g.node_features for g in batch], dim=0)
    adjacency = torch.stack([g.adjacency for g in batch], dim=0)
    node_mask = torch.stack([g.node_mask for g in batch], dim=0)
    atom_types = torch.stack([g.atom_types for g in batch], dim=0)
    return GraphBatch(node_features, adjacency, node_mask, atom_types)


@dataclass
class MaskedBatch:
    batch: GraphBatch
    masked_features: torch.Tensor
    target_mask: torch.Tensor
    target_labels: torch.Tensor


def mask_random_nodes(
    batch: GraphBatch, mask_ratio: float, mask_token_value: float = 0.0
) -> MaskedBatch:
    """Apply random node masking for MLM training."""
    device = batch.node_features.device
    masked = batch.node_features.clone()
    target_mask = torch.zeros_like(batch.node_mask, dtype=torch.bool)
    target_labels = torch.full_like(batch.atom_types, -1)

    batch_size, num_nodes, _ = batch.node_features.shape
    for b in range(batch_size):
        valid = torch.nonzero(batch.node_mask[b] > 0.5, as_tuple=False).flatten()
        if valid.numel() == 0:
            continue
        num_to_mask = max(1, math.ceil(valid.numel() * mask_ratio))
        perm = torch.randperm(valid.numel(), device=device)
        chosen = valid[perm[:num_to_mask]]
        masked[b, chosen] = mask_token_value
        target_mask[b, chosen] = True
        target_labels[b, chosen] = batch.atom_types[b, chosen]

    return MaskedBatch(batch=batch, masked_features=masked, target_mask=target_mask, target_labels=target_labels)
