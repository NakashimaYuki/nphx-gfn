"""Graph policy network with mode/site/content heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class GraphEncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.neigh_linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=-1, keepdim=True).clamp(min=1.0)
        neigh = torch.matmul(adjacency, h) / degree
        out = self.self_linear(h) + self.neigh_linear(neigh)
        out = F.gelu(out)
        out = out * node_mask.unsqueeze(-1)
        return self.norm(out)


@dataclass
class PolicyConfig:
    in_dim: int
    hidden_dim: int = 128
    num_layers: int = 3
    num_modes: int = 3
    num_sites: int = 64
    num_content: int = 16
    condition_dim: int = 0


class PolicyNet(nn.Module):
    """Shared encoder with separate heads for mode/site/content and flow prediction."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(config.in_dim, config.hidden_dim)
        self.layers = nn.ModuleList(GraphEncoderLayer(config.hidden_dim) for _ in range(config.num_layers))
        self.mode_head = nn.Linear(config.hidden_dim, config.num_modes)
        self.content_head = nn.Linear(config.hidden_dim, config.num_content)
        self.site_head = nn.Linear(config.hidden_dim, 1)
        self.flow_head = nn.Linear(config.hidden_dim, 1)
        if config.condition_dim > 0:
            self.condition_proj = nn.Linear(config.condition_dim, config.hidden_dim)
        else:
            self.condition_proj = None

    def encode(self, node_features: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(node_features)
        for layer in self.layers:
            h = layer(h, adjacency, node_mask)
        return h

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        node_mask: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encode(node_features, adjacency, node_mask)
        pooled = (h * node_mask.unsqueeze(-1)).sum(dim=1) / (node_mask.sum(dim=1, keepdim=True) + 1e-8)
        if condition is not None and self.condition_proj is not None:
            pooled = pooled + self.condition_proj(condition)
        mode_logits = self.mode_head(pooled)
        content_logits = self.content_head(pooled)
        site_logits = self.site_head(h).squeeze(-1)
        log_flow = self.flow_head(pooled).squeeze(-1)
        return {
            "mode_logits": mode_logits,
            "content_logits": content_logits,
            "site_logits": site_logits,
            "log_flow": log_flow,
        }
