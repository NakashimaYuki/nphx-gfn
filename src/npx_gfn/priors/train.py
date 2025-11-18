"""Training script for masked-node priors."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from npx_gfn.priors.dataset import GraphDataset, GraphBatch, MaskedBatch, collate_graphs, mask_random_nodes
from npx_gfn.priors.graphs import ATOM_TYPES, NUM_ATOM_TYPES
from npx_gfn.priors.masked_node_model import MaskedNodeModel, ModelConfig
from npx_gfn.utils.io import read_csv_with_schema


@dataclass
class DatasetConfig:
    smiles: List[str] = field(default_factory=list)
    csv_path: str | None = None
    smiles_column: str = "smiles"
    max_nodes: int = 64


@dataclass
class OptimConfig:
    lr: float = 1e-3
    weight_decay: float = 0.0


@dataclass
class TrainLoopConfig:
    epochs: int = 5
    batch_size: int = 32
    mask_ratio: float = 0.15
    patience: int = 3
    num_workers: int = 0


@dataclass
class PriorTrainingConfig:
    seed: int = 42
    device: str = "cpu"
    output_dir: str = "outputs/prior"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    optimizer: OptimConfig = field(default_factory=OptimConfig)
    training: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(in_dim=NUM_ATOM_TYPES, num_classes=NUM_ATOM_TYPES)
    )


@dataclass
class TrainingSummary:
    checkpoint_path: Path
    best_loss: float
    epochs: int


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)


def _load_smiles(cfg: DatasetConfig) -> List[str]:
    if cfg.csv_path:
        df = read_csv_with_schema(cfg.csv_path, [cfg.smiles_column])
        smiles_list = df[cfg.smiles_column].dropna().astype(str).tolist()
    else:
        smiles_list = [s for s in cfg.smiles if isinstance(s, str)]
    if not smiles_list:
        raise ValueError("Dataset config produced zero SMILES entries.")
    return smiles_list


def _ece(probs: torch.Tensor, labels: torch.Tensor, num_bins: int = 10) -> float:
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels)
    ece = torch.zeros(1, device=probs.device)
    for bin_idx in range(num_bins):
        lower = bin_idx / num_bins
        upper = (bin_idx + 1) / num_bins
        mask = (confidences >= lower) & (confidences < upper)
        if mask.any():
            acc = accuracies[mask].float().mean()
            conf = confidences[mask].mean()
            ece += (mask.float().mean()) * torch.abs(acc - conf)
    return float(ece.item())


def _masked_loss(model: MaskedNodeModel, batch: MaskedBatch, device: torch.device) -> tuple[torch.Tensor, float]:
    node_features = batch.masked_features.to(device)
    adjacency = batch.batch.adjacency.to(device)
    node_mask = batch.batch.node_mask.to(device)
    logits = model(node_features, adjacency, node_mask)
    target_mask = batch.target_mask.to(device)
    target_labels = batch.target_labels.to(device)
    if target_mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0.0
    masked_logits = logits[target_mask]
    masked_labels = target_labels[target_mask]
    loss = nn.functional.cross_entropy(masked_logits, masked_labels)
    probs = nn.functional.softmax(masked_logits, dim=-1)
    ece_val = _ece(probs.detach(), masked_labels.detach())
    return loss, ece_val


def _coerce_config(config: PriorTrainingConfig | DictConfig | dict) -> PriorTrainingConfig:
    if isinstance(config, PriorTrainingConfig):
        return config
    """Train masked-node prior with the provided configuration."""
    if isinstance(config, DictConfig):
        cfg_obj = OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, dict):
        cfg_obj = config
    else:
        cfg_obj = asdict(config)

    dataset_cfg = DatasetConfig(**cfg_obj.get("dataset", {}))  # type: ignore[arg-type]
    optimizer_cfg = OptimConfig(**cfg_obj.get("optimizer", {}))  # type: ignore[arg-type]
    training_cfg = TrainLoopConfig(**cfg_obj.get("training", {}))  # type: ignore[arg-type]
    model_cfg = ModelConfig(**cfg_obj.get("model", {}))  # type: ignore[arg-type]

    return PriorTrainingConfig(
        seed=cfg_obj.get("seed", 42),
        device=cfg_obj.get("device", "cpu"),
        output_dir=cfg_obj.get("output_dir", "outputs/prior"),
        dataset=dataset_cfg,
        optimizer=optimizer_cfg,
        training=training_cfg,
        model=model_cfg,
    )


def train_prior_model(config: PriorTrainingConfig | DictConfig | dict) -> TrainingSummary:
    """Train masked-node prior with the provided configuration."""
    cfg = _coerce_config(config)
    cfg_dict = {
        "seed": cfg.seed,
        "device": cfg.device,
        "output_dir": cfg.output_dir,
        "dataset": asdict(cfg.dataset),
        "optimizer": asdict(cfg.optimizer),
        "training": asdict(cfg.training),
        "model": asdict(cfg.model),
    }

    _seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    smiles = _load_smiles(cfg.dataset)
    dataset = GraphDataset(smiles, cfg.dataset.max_nodes)
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        collate_fn=collate_graphs,
        drop_last=False,
    )

    model_cfg = ModelConfig(
        in_dim=cfg.model.in_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_classes=cfg.model.num_classes,
    )
    model = MaskedNodeModel(model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)

    best_loss = float("inf")
    patience_counter = 0
    best_path = output_dir / "masked_node_prior.pt"

    global_step = 0
    for epoch in range(cfg.training.epochs):
        epoch_loss = 0.0
        ece_running = 0.0
        steps = 0
        for batch in loader:
            steps += 1
            global_step += 1
            masked = mask_random_nodes(batch, cfg.training.mask_ratio)
            loss, ece_val = _masked_loss(model, masked, device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            ece_running += ece_val
        if steps == 0:
            continue
        epoch_loss /= steps
        avg_ece = ece_running / steps
        if epoch_loss + 1e-6 < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": asdict(model_cfg),
                    "atom_types": list(ATOM_TYPES),
                    "max_nodes": cfg.dataset.max_nodes,
                    "training_config": cfg_dict,
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.patience:
                break
        print(f"[Epoch {epoch+1}] loss={epoch_loss:.4f} ece={avg_ece:.4f}")

    if not best_path.exists():
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_config": asdict(model_cfg),
                "atom_types": list(ATOM_TYPES),
                "max_nodes": cfg.dataset.max_nodes,
                "training_config": cfg_dict,
            },
            best_path,
        )

    return TrainingSummary(checkpoint_path=best_path, best_loss=best_loss, epochs=epoch + 1)
