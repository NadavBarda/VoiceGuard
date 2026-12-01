"""Pluggable instance-space MIL pooling layers operating directly on window logits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from scam_mil.config import ModelConfig


@dataclass
class PoolingOutput:
    bag_logits: torch.Tensor
    per_bag_logits: list[torch.Tensor]
    per_bag_weights: list[torch.Tensor]


class MILPooling(nn.Module):
    """Base class for instance-space MIL pooling over ragged conversation bags."""

    def _pool_single_bag(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(
        self,
        flat_logits: torch.Tensor,
        bag_lengths: torch.Tensor | list[int],
    ) -> PoolingOutput:
        lengths = (
            bag_lengths.tolist()
            if isinstance(bag_lengths, torch.Tensor)
            else list(bag_lengths)
        )
        splits = torch.split(flat_logits.float(), lengths, dim=0)

        bag_logits: list[torch.Tensor] = []
        per_bag_weights: list[torch.Tensor] = []
        for bag_z in splits:
            if bag_z.numel() == 0:
                raise ValueError("Encountered empty bag (length 0) during MIL pooling")
            pooled, weights = self._pool_single_bag(bag_z)
            bag_logits.append(pooled)
            per_bag_weights.append(weights)

        return PoolingOutput(
            bag_logits=torch.stack(bag_logits, dim=0),
            per_bag_logits=list(splits),
            per_bag_weights=per_bag_weights,
        )


class LogSumExpPooling(MILPooling):
    """Smooth differentiable approximation to max-pooling in logit space.

    When `normalize_by_bag_size=True`, subtracts `log(N) / temperature` so negative
    bags of varying length do not drift upward as bag size `N` grows.
    """

    def __init__(
        self,
        temperature: float = 3.0,
        normalize_by_bag_size: bool = True,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.normalize_by_bag_size = bool(normalize_by_bag_size)

    def _pool_single_bag(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scaled = self.temperature * logits
        lse = torch.logsumexp(scaled, dim=0)
        if self.normalize_by_bag_size and logits.numel() > 1:
            lse = lse - math.log(logits.numel())
        bag_logit = lse / self.temperature
        weights = torch.softmax(scaled, dim=0)
        return bag_logit, weights


class TopKMeanPooling(MILPooling):
    """Bag-size invariant average of the top-k highest-scoring window logits."""

    def __init__(self, k: int = 2) -> None:
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)

    def _pool_single_bag(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k_eff = min(self.k, logits.numel())
        top_vals, top_idx = torch.topk(logits, k=k_eff, dim=0)
        bag_logit = top_vals.mean()
        weights = torch.zeros_like(logits)
        weights[top_idx] = 1.0 / k_eff
        return bag_logit, weights


class MaxPooling(MILPooling):
    """Classic MIL hard max pooling over window logits."""

    def _pool_single_bag(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_val, max_idx = torch.max(logits, dim=0)
        weights = torch.zeros_like(logits)
        weights[max_idx] = 1.0
        return max_val, weights


class NoisyORPooling(MILPooling):
    """Probabilistic Noisy-OR pooling `P(Y=1) = 1 - prod(1 - p_i)` computed in log space."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def _pool_single_bag(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # log(1 - p_i) = logsigmoid(-z_i)
        log_all_neg = F.logsigmoid(-logits).sum()
        bag_prob = (1.0 - torch.exp(log_all_neg)).clamp(self.eps, 1.0 - self.eps)
        bag_logit = torch.logit(bag_prob)
        probs = torch.sigmoid(logits)
        weights = probs / (probs.sum() + self.eps)
        return bag_logit, weights


def build_pooling(cfg: ModelConfig) -> MILPooling:
    if cfg.pooling == "lse":
        return LogSumExpPooling(
            temperature=cfg.lse_temperature,
            normalize_by_bag_size=cfg.lse_normalize_by_bag_size,
        )
    if cfg.pooling == "topk":
        return TopKMeanPooling(k=cfg.topk)
    if cfg.pooling == "max":
        return MaxPooling()
    if cfg.pooling == "noisy_or":
        return NoisyORPooling()
    raise ValueError(f"Unsupported pooling strategy: {cfg.pooling}")
