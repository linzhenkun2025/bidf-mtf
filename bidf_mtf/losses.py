"""Loss functions: generation NLL (eq. 3-17) and auxiliary BCE (eq. 4-34)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def generation_loss(
    dist: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Negative log-likelihood over the final copy+vocab mixture distribution.

    Args:
        dist: (B, T, V) probability distribution, sums to 1 on the V axis.
        target: (B, T) target vocab ids.
        mask: (B, T) bool, valid target positions.
    """
    log_dist = torch.log(dist.clamp_min(1e-9))
    nll = F.nll_loss(
        log_dist.reshape(-1, dist.size(-1)),
        target.reshape(-1),
        reduction="none",
        ignore_index=-100,
    )
    nll = nll.reshape(target.shape) * mask.float()
    return nll.sum() / mask.float().sum().clamp_min(1.0)


def aux_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    entity_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy over the three A/B/C subtask heads.

    Args:
        logits: (B, E, 3) raw logits.
        labels: (B, E, 3) binary labels.
        entity_mask: (B, E) valid-entity mask.
    """
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss = loss * entity_mask.unsqueeze(-1).float()
    return loss.sum() / (entity_mask.float().sum().clamp_min(1.0) * 3)
