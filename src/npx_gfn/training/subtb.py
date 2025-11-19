"""SubTrajectory Balance trainer with conditional policy network."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from npx_gfn.data.features import build_context
from npx_gfn.envs.factorized_env import ActionMode, FactorizedEnv, FactorizedState
from npx_gfn.models.policy import PolicyConfig, PolicyNet
from npx_gfn.priors.refdist import ReferenceDistribution
from npx_gfn.training.metrics import MetricsLogger
from npx_gfn.training.utils import graph_from_smiles, mask_logits, tensorize_graph


RewardFn = Callable[[FactorizedState], float]


@dataclass
class SubTBConfig:
    max_nodes: int
    substitution_atoms: Tuple[str, ...]
    num_fragments: int
    lr: float = 1e-3
    device: str = "cpu"
    metrics_interval: int = 0
    metrics_samples: int = 128
    metrics_log_path: str | None = None
    metrics_refdist_path: str | None = None
    prior_bias_scale: float = 0.0
    prior_bias_refdist_path: str | None = None
    prior_bias_norm: str = "none"  # none or zero_mean


class SubTBTrainer:
    def __init__(self, env: FactorizedEnv, config: SubTBConfig, reward_fn: RewardFn, policy: PolicyNet) -> None:
        self.env = env
        self.config = config
        self.reward_fn = reward_fn
        self.policy = policy.to(config.device)
        self.device = torch.device(config.device)
        self.log_z = nn.Parameter(torch.tensor(0.0, device=self.device))
        self.optimizer = torch.optim.Adam(list(self.policy.parameters()) + [self.log_z], lr=config.lr)
        self.num_substitution = len(config.substitution_atoms)
        self.num_fragments = config.num_fragments
        self.content_offset = self.num_substitution
        self.reward_epsilon = 1e-6
        self.training_steps = 0
        self.metrics_interval = config.metrics_interval
        self.metrics_logger: MetricsLogger | None = None
        if config.metrics_interval > 0 and config.metrics_log_path:
            refdist = (
                ReferenceDistribution.load(config.metrics_refdist_path)
                if config.metrics_refdist_path
                else None
            )
            self.metrics_logger = MetricsLogger(
                log_path=config.metrics_log_path,
                sample_size=config.metrics_samples,
                reference=refdist,
            )
        self.prior_refdist: ReferenceDistribution | None = None
        if config.prior_bias_scale > 0 and config.prior_bias_refdist_path:
            self.prior_refdist = ReferenceDistribution.load(config.prior_bias_refdist_path)
        self.prior_bias_norm = config.prior_bias_norm.lower()

    def rollout(self, eval_mode: bool = False) -> dict[str, torch.Tensor | float | str | int]:
        state = self.env.reset()
        total_logprob = torch.zeros(1, device=self.device)
        log_flow = None
        done = False
        grad_ctx = torch.inference_mode() if eval_mode else contextlib.nullcontext()
        filtered_actions = 0
        rejected_actions = 0
        action_steps = 0
        with grad_ctx:
            while not done:
                smiles = state.to_smiles()
                graph = graph_from_smiles(smiles, max_nodes=self.config.max_nodes)
                node_features, adjacency, node_mask = tensorize_graph(graph, self.device)
                outputs = self.policy(node_features, adjacency, node_mask)
                if log_flow is None:
                    log_flow = outputs["log_flow"]
                masks = self.env.legal_actions(state)
                mode_mask = torch.from_numpy(masks.mode_mask).unsqueeze(0).to(self.device)
                mode_logits = mask_logits(outputs["mode_logits"], mode_mask)
                mode_dist = Categorical(logits=mode_logits)
                mode = int(mode_dist.sample().item())
                total_logprob = total_logprob + mode_dist.log_prob(torch.tensor(mode, device=self.device)).squeeze()

                if mode == ActionMode.TERMINATE:
                    _, done, _ = self.env.step(state, (mode, -1, -1))
                    break

                site_mask_tensor = torch.zeros_like(node_mask.squeeze(0).bool())
                np_mask = masks.site_mask
                limit = min(site_mask_tensor.shape[0], np_mask.shape[0])
                site_mask_tensor[:limit] = torch.from_numpy(np_mask[:limit]).to(self.device)
                site_mask = site_mask_tensor & node_mask.squeeze(0).bool()
                if not site_mask.any():
                    rejected_actions += 1
                    state, done, _ = self.env.step(state, (ActionMode.TERMINATE, -1, -1))
                    break
                site_logits = mask_logits(outputs["site_logits"], site_mask)
                site_dist = Categorical(logits=site_logits)
                site = int(site_dist.sample().item())
                total_logprob = total_logprob + site_dist.log_prob(torch.tensor(site, device=self.device)).squeeze()

                content_mask = torch.zeros(
                    self.num_substitution + self.num_fragments, dtype=torch.bool, device=self.device
                )
                fragment_mask = None
                if mode == ActionMode.SUBSTITUTE:
                    per_site_mask = self.env.valid_substitution_mask(state, site)
                    per_site_tensor = torch.from_numpy(per_site_mask).to(self.device)
                    if not per_site_tensor.any():
                        rejected_actions += 1
                        state, done, _ = self.env.step(state, (ActionMode.TERMINATE, -1, -1))
                        break
                    content_mask[: self.num_substitution] = per_site_tensor
                else:
                    fragment_mask = torch.from_numpy(masks.fragment_mask).to(self.device)
                    if not fragment_mask.any():
                        rejected_actions += 1
                        state, done, _ = self.env.step(state, (ActionMode.TERMINATE, -1, -1))
                        break
                    content_mask[self.content_offset : self.content_offset + self.num_fragments] = fragment_mask

                bias = torch.zeros(
                    self.num_substitution + self.num_fragments, dtype=torch.float32, device=self.device
                )
                if mode == ActionMode.SUBSTITUTE and self.prior_refdist and self.config.prior_bias_scale > 0:
                    site_bias = self._prior_bias_for_site(state, site)
                    if site_bias is not None:
                        bias[: self.num_substitution] = site_bias

                content_logits = mask_logits(outputs["content_logits"] + bias, content_mask)
                content_dist = Categorical(logits=content_logits)
                content_sample = int(content_dist.sample().item())
                total_logprob = total_logprob + content_dist.log_prob(
                    torch.tensor(content_sample, device=self.device)
                ).squeeze()

                if mode == ActionMode.SUBSTITUTE:
                    env_choice = content_sample
                else:
                    env_choice = content_sample - self.content_offset

                state, done, info = self.env.step(state, (mode, site, env_choice))
                action_steps += 1
                if info.get("filtered"):
                    filtered_actions += 1

        reward_value = max(self.reward_fn(state), self.reward_epsilon)
        reward_tensor = torch.tensor(reward_value, device=self.device)
        return {
            "log_flow": log_flow.squeeze(),
            "log_prob": total_logprob.squeeze(),
            "reward": reward_tensor,
            "reward_value": reward_value,
            "smiles": state.to_smiles(),
            "steps": state.step_count,
            "filtered_actions": filtered_actions,
            "rejected_actions": rejected_actions,
            "action_steps": action_steps,
        }

    def train_step(self, trajectories: int = 4) -> float:
        self.policy.train()
        losses = []
        for _ in range(trajectories):
            traj = self.rollout()
            log_reward = torch.log(traj["reward"])
            balance = traj["log_flow"] + traj["log_prob"] - log_reward - self.log_z
            losses.append(balance.pow(2))
        loss = torch.stack(losses).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=5.0)
        self.optimizer.step()
        self.training_steps += 1
        if self.metrics_logger and self.metrics_interval > 0:
            if self.training_steps % self.metrics_interval == 0:
                sample = self._sample_episodes(self.metrics_logger.sample_size)
                smiles, rewards, steps = sample["smiles"], sample["rewards"], sample["steps"]
                filtered_rates = sample["filtered_rates"]
                rejected_rates = sample["rejected_rates"]
                reward_std = float(np.std(rewards)) if rewards else 0.0
                percentiles = np.percentile(rewards, [25, 50, 75]).tolist() if rewards else [0.0, 0.0, 0.0]
                self.metrics_logger.log(
                    step=self.training_steps,
                    smiles_list=smiles,
                    rewards=rewards,
                    steps=steps,
                    filtered_rate=float(np.mean(filtered_rates)) if filtered_rates else 0.0,
                    rejected_rate=float(np.mean(rejected_rates)) if rejected_rates else 0.0,
                    reward_std=reward_std,
                    reward_p25=percentiles[0],
                    reward_p50=percentiles[1],
                    reward_p75=percentiles[2],
                )
        return float(loss.item())

    def _sample_episodes(self, count: int) -> dict[str, list]:
        smiles: list[str] = []
        rewards: list[float] = []
        steps: list[int] = []
        filtered_rates: list[float] = []
        rejected_rates: list[float] = []
        self.policy.eval()
        for _ in range(count):
            traj = self.rollout(eval_mode=True)
            smiles.append(traj["smiles"])  # type: ignore[index]
            rewards.append(float(traj["reward_value"]))  # type: ignore[index]
            steps.append(int(traj["steps"]))  # type: ignore[index]
            total_actions = max(1, int(traj["action_steps"]))  # type: ignore[index]
            filtered_rates.append(float(traj["filtered_actions"]) / total_actions)  # type: ignore[index]
            rejected_rates.append(float(traj["rejected_actions"]) / total_actions)  # type: ignore[index]
        self.policy.train()
        return {
            "smiles": smiles,
            "rewards": rewards,
            "steps": steps,
            "filtered_rates": filtered_rates,
            "rejected_rates": rejected_rates,
        }

    def _prior_bias_for_site(self, state: FactorizedState, site_idx: int) -> torch.Tensor | None:
        if not self.prior_refdist or self.config.prior_bias_scale <= 0:
            return None
        contexts = build_context(state.mol)
        if site_idx >= len(contexts):
            return None
        ctx = contexts[site_idx]
        env_key = {
            "is_ring": ctx["is_ring"],
            "degree": ctx["degree"],
            "is_aromatic": ctx["is_aromatic"],
        }
        dist = self.prior_refdist.distribution(env_key)
        global_dist = self.prior_refdist.global_distribution()
        bias = torch.zeros(self.num_substitution, dtype=torch.float32, device=self.device)
        scale = self.config.prior_bias_scale
        for idx, atom in enumerate(self.config.substitution_atoms):
            prob = dist.get(atom, global_dist.get(atom, 1.0 / self.num_substitution))
            prob = max(prob, 1e-6)
            bias[idx] = scale * math.log(prob)
        if self.prior_bias_norm == "zero_mean":
            bias = bias - bias.mean()
        return bias
