"""Losses for DL models (BLUEPRINT §8.3)."""

from __future__ import annotations


def focal_loss(logits, targets, mask, alpha: float = 0.25, gamma: float = 2.0):
    """Masked binary focal loss (Lin et al. 2017). ``mask`` excludes non-forest / invalid cells."""
    import torch
    import torch.nn.functional as F

    # invalid targets (NaN from label_any) are excluded and zero-filled BEFORE the loss, since
    # NaN * 0 is still NaN and would poison the gradients
    mask = mask.bool() & ~torch.isnan(targets)
    targets = torch.where(mask, targets, torch.zeros_like(targets))
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = a_t * (1 - p_t) ** gamma * bce
    mask = mask.float()
    loss = torch.where(mask > 0, loss, torch.zeros_like(loss))
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)
