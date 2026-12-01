"""Tests for MIL instance-space pooling layers and composite regularized loss."""

import torch

from scam_mil.model.losses import MILCompositeLoss
from scam_mil.model.pooling import (
    LogSumExpPooling,
    MaxPooling,
    NoisyORPooling,
    TopKMeanPooling,
)


def test_lse_pooling_bag_size_invariance_and_smooth_gradients():
    pool = LogSumExpPooling(temperature=3.0, normalize_by_bag_size=True)
    # Uniform negative bags of length 3 and length 12 should yield identical pooled logits.
    flat = torch.tensor([-2.5] * 3 + [-2.5] * 12, requires_grad=True)
    out = pool(flat, [3, 12])
    assert torch.allclose(out.bag_logits[0], torch.tensor(-2.5), atol=1e-5)
    assert torch.allclose(out.bag_logits[1], torch.tensor(-2.5), atol=1e-5)

    # Non-uniform bag: strictly positive gradient flows to ALL instances (no cold-start dead gradient).
    z = torch.tensor([-2.0, 0.5, 2.5, -1.0], requires_grad=True)
    out2 = pool(z, [4])
    out2.bag_logits.sum().backward()
    assert torch.all(z.grad > 0.0)
    assert z.grad[2] > z.grad[1] > z.grad[3] > z.grad[0]


def test_topk_max_and_noisy_or_pooling():
    z = torch.tensor([-3.0, 4.0, 2.0, -1.0, 0.0], requires_grad=True)

    topk_out = TopKMeanPooling(k=2)(z, [3, 2])
    # Bag 0: top-2 of [-3, 4, 2] -> mean(4, 2) = 3.0; Bag 1: mean(-1, 0) = -0.5
    assert torch.allclose(topk_out.bag_logits, torch.tensor([3.0, -0.5]), atol=1e-5)

    max_out = MaxPooling()(z, [3, 2])
    assert torch.allclose(max_out.bag_logits, torch.tensor([4.0, 0.0]), atol=1e-5)

    nor_out = NoisyORPooling()(z, [3, 2])
    p_bag0 = 1.0 - torch.prod(1.0 - torch.sigmoid(z[:3]))
    assert torch.allclose(torch.sigmoid(nor_out.bag_logits[0]), p_bag0, atol=1e-4)


def test_composite_mil_loss_components_and_backward():
    loss_fn = MILCompositeLoss(neg_instance_weight=0.3, pos_sparsity_weight=0.1)
    # Bag 0 is negative (Y=0) with 3 windows; Bag 1 is positive (Y=1) with 4 windows.
    flat = torch.tensor([-1.0, 2.0, -2.0, -3.0, -2.0, 3.0, -1.5], requires_grad=True)
    pooled = LogSumExpPooling(temperature=3.0)(flat, [3, 4])
    labels = torch.tensor([0.0, 1.0])

    loss_out = loss_fn(pooled.bag_logits, pooled.per_bag_logits, labels)
    assert loss_out.bag_bce.item() > 0.0
    assert loss_out.neg_instance_bce.item() > 0.0
    assert 0.0 < loss_out.pos_sparsity.item() < 1.0
    expected = (
        loss_out.bag_bce
        + 0.3 * loss_out.neg_instance_bce
        + 0.1 * loss_out.pos_sparsity
    )
    assert torch.allclose(loss_out.total, expected, atol=1e-6)

    loss_out.total.backward()
    assert flat.grad is not None and torch.isfinite(flat.grad).all()
