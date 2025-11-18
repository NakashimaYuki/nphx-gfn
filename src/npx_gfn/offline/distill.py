"""Supervised distillation utilities from offline trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv
from npx_gfn.models.policy import PolicyNet
from npx_gfn.offline.trajectories import Trajectory
from npx_gfn.priors.graphs import GraphData
from npx_gfn.training.utils import graph_from_smiles, tensorize_graph


@dataclass
class ActionRecord:
    smiles: str
    mode: int
    site: int
    content: int


def records_from_trajectory(env: FactorizedEnv, trajectory: Trajectory) -> List[ActionRecord]:
    state = env.reset()
    records: List[ActionRecord] = []
    for mode, site, content in trajectory:
        if mode == ActionMode.TERMINATE:
            break
        records.append(ActionRecord(smiles=state.to_smiles(), mode=mode, site=site, content=content))
        state, done, _ = env.step(state, (mode, site, content))
        if done:
            break
    return records


class TrajectoryDataset(Dataset[Tuple[GraphData, int, int, int]]):
    def __init__(self, records: Sequence[ActionRecord], max_nodes: int) -> None:
        self.records = list(records)
        self.max_nodes = max_nodes

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[GraphData, int, int, int]:
        record = self.records[idx]
        graph = graph_from_smiles(record.smiles, self.max_nodes)
        return graph, record.mode, record.site, record.content


def _collate(batch: Sequence[Tuple[GraphData, int, int, int]], device: torch.device) -> dict[str, torch.Tensor]:
    node_features = []
    adjacencies = []
    node_masks = []
    modes = []
    sites = []
    contents = []
    for graph, mode, site, content in batch:
        nf, adj, nm = tensorize_graph(graph, device)
        node_features.append(nf)
        adjacencies.append(adj)
        node_masks.append(nm)
        modes.append(torch.tensor([mode], device=device, dtype=torch.long))
        sites.append(torch.tensor([site if site >= 0 else 0], device=device, dtype=torch.long))
        contents.append(torch.tensor([content if content >= 0 else 0], device=device, dtype=torch.long))
    return {
        "node_features": torch.cat(node_features, dim=0),
        "adjacency": torch.cat(adjacencies, dim=0),
        "node_mask": torch.cat(node_masks, dim=0),
        "mode": torch.cat(modes, dim=0),
        "site": torch.cat(sites, dim=0),
        "content": torch.cat(contents, dim=0),
    }


def distill_policy_from_records(
    policy: PolicyNet,
    records: Sequence[ActionRecord],
    max_nodes: int,
    batch_size: int = 8,
    epochs: int = 1,
    lr: float = 1e-3,
    device: str = "cpu",
) -> float:
    dataset = TrajectoryDataset(records, max_nodes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda b: _collate(b, torch.device(device)))
    policy = policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    final_loss = 0.0
    for _ in range(epochs):
        for batch in loader:
            outputs = policy(batch["node_features"], batch["adjacency"], batch["node_mask"])
            loss_mode = criterion(outputs["mode_logits"], batch["mode"])
            loss_site = criterion(outputs["site_logits"], batch["site"])
            loss_content = criterion(outputs["content_logits"], batch["content"])
            loss = loss_mode + loss_site + loss_content
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
    return final_loss
