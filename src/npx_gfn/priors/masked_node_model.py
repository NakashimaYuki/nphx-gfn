"""Graph masked-node prediction model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class GraphLayer(nn.Module):
    """Simple message-passing layer with adjacency averaging."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.linear_self = nn.Linear(hidden_dim, hidden_dim)
        self.linear_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        deg = adjacency.sum(dim=-1, keepdim=True).clamp(min=1.0)
        neighbor = torch.matmul(adjacency, h) / deg
        out = self.linear_self(h) + self.linear_neigh(neighbor)
        out = F.silu(out)
        out = out * node_mask.unsqueeze(-1)
        return self.norm(out)


@dataclass
class ModelConfig:
    in_dim: int
    hidden_dim: int = 128
    num_layers: int = 3
    num_classes: int = 10


class MaskedNodeModel(nn.Module):
    """Graph encoder + MLM head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(config.in_dim, config.hidden_dim)
        self.layers = nn.ModuleList(GraphLayer(config.hidden_dim) for _ in range(config.num_layers))
        self.head = nn.Linear(config.hidden_dim, config.num_classes)

    def encode(self, node_features: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Return contextualized node embeddings."""
        h = self.input_proj(node_features)
        for layer in self.layers:
            h = layer(h, adjacency, node_mask)
        return h

    def forward(
        self, node_features: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor
    ) -> torch.Tensor:
        h = self.encode(node_features, adjacency, node_mask)
        return self.head(h)
