"""Composite MIL loss with strict negative-bag window supervision & positive-bag sparsity."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossOutput:
    total: torch.Tensor
    bag_bce: torch.Tensor
    neg_instance_bce: torch.Tensor
    pos_sparsity: torch.Tensor


class MILCompositeLoss(nn.Module):
    """Combines bag-level BCE with instance-level MIL regularization:

    1. Bag BCE: Binary cross-entropy between pooled bag logit and conversation label Y.
    2. Negative-bag instance BCE (Y=0): Enforces y_i = 0 across EVERY window of non-scam calls.
    3. Positive-bag sparsity (Y=1): Gently penalizes mean window probability so benign
       greetings/fillers inside scam calls do not saturate to 1.0.
    """

    def __init__(
        self,
        neg_instance_weight: float = 0.30,
        pos_sparsity_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.neg_instance_weight = float(neg_instance_weight)
        self.pos_sparsity_weight = float(pos_sparsity_weight)

    def forward(
        self,
        bag_logits: torch.Tensor,
        per_bag_logits: list[torch.Tensor],
        labels: torch.Tensor,
    ) -> LossOutput:
        bag_logits_f = bag_logits.float()
        labels_f = labels.float()
        bag_bce = F.binary_cross_entropy_with_logits(bag_logits_f, labels_f)

        zero = bag_bce.new_tensor(0.0)
        neg_losses: list[torch.Tensor] = []
        pos_sparsities: list[torch.Tensor] = []

        for z_bag, y in zip(per_bag_logits, labels_f):
            z_f = z_bag.float()
            if y.item() < 0.5:
                neg_losses.append(
                    F.binary_cross_entropy_with_logits(z_f, torch.zeros_like(z_f))
                )
            else:
                pos_sparsities.append(torch.sigmoid(z_f).mean())

        neg_inst_bce = torch.stack(neg_losses).mean() if neg_losses else zero
        pos_sparsity = torch.stack(pos_sparsities).mean() if pos_sparsities else zero

        total = (
            bag_bce
            + self.neg_instance_weight * neg_inst_bce
            + self.pos_sparsity_weight * pos_sparsity
        )
        return LossOutput(
            total=total,
            bag_bce=bag_bce,
            neg_instance_bce=neg_inst_bce,
            pos_sparsity=pos_sparsity,
        )
