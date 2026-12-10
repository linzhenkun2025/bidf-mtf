"""Copy mechanism: node-level copy attention, vocab scatter, inference fusion.

Training (thesis eq. 4-28): the forward flow produces a word(token)-level copy
distribution over graph nodes; node probabilities are scattered into the shared
vocabulary with ``scatter_add`` (``index_add_``) so that repeated surface words
sum their copy mass.

Inference (thesis eq. 4-36):
  M_copy_mask  : subtask (b) probability >= 0.5 -> keep the entity's nodes;
  alpha_back   : normalized subtask (c) scores over kept entities/nodes;
  alpha_copy   = softmax(beta * alpha_back + alpha_forward) * M_copy_mask.

Normalization is always renormalized after masking. If the mask removes every
copy node for a sample (full-mask fallback), the forward copy distribution over
all nodes is used instead of producing an all-zero/un-normalizable vector.
"""

from __future__ import annotations

import torch

EPS = 1e-9


def scatter_copy(
    alpha_node: torch.Tensor,
    node_ids: torch.Tensor,
    vocab_size: int,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Scatter node copy probabilities into the vocab by node token id.

    Args:
        alpha_node: (B, N) copy probability per node, already normalized.
        node_ids: (B, N) vocab id of each node.
        node_mask: (B, N) valid-node mask.

    Returns:
        (B, V) copy mass per vocab entry. Entries for the same token sum.
    """
    B, N = alpha_node.shape
    alpha_node = alpha_node * node_mask.float()
    vocab_copy = alpha_node.new_zeros(B, vocab_size)
    for b in range(B):
        vocab_copy[b].index_add_(0, node_ids[b], alpha_node[b])
    return vocab_copy


def fuse_inference_copy(
    alpha_fwd: torch.Tensor,
    alpha_back: torch.Tensor,
    keep_mask: torch.Tensor,
    node_ids: torch.Tensor,
    vocab_size: int,
    beta: float,
    node_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse forward and reverse copy at inference.

    Returns:
        vocab_copy: (B, V) scattered fused copy distribution, renormalized.
        node_alpha: (B, N) fused node distribution after masking.
        fallback_used: (B,) bool, True where the full-mask fallback triggered.
    """
    B, N = alpha_fwd.shape
    if not node_mask.any(dim=1).all():
        raise ValueError("Every sample needs at least one valid entity-copy node")
    alpha_fwd = alpha_fwd * node_mask.to(alpha_fwd.dtype)
    alpha_fwd = alpha_fwd / alpha_fwd.sum(dim=1, keepdim=True).clamp_min(EPS)
    alpha_back = alpha_back * node_mask.to(alpha_back.dtype)
    alpha_back = alpha_back / alpha_back.sum(dim=1, keepdim=True).clamp_min(EPS)
    valid_keep = keep_mask & node_mask
    # Probability-space fusion matches the displayed thesis equation, with an
    # explicit valid-position mask, renormalization and all-masked fallback.
    scores = alpha_fwd + beta * alpha_back
    masked_scores = scores.masked_fill(~valid_keep, float("-inf"))
    fallback_used = ~valid_keep.any(dim=1)
    if fallback_used.any():
        masked_scores[fallback_used] = torch.log(alpha_fwd[fallback_used].clamp_min(EPS)).masked_fill(
            ~node_mask[fallback_used], float("-inf")
        )

    node_alpha = torch.softmax(masked_scores, dim=1)
    # Zero out invalid nodes explicitly (softmax over -1e9 can leave tiny mass).
    node_alpha = node_alpha * node_mask.float()
    node_sum = node_alpha.sum(dim=1, keepdim=True).clamp_min(EPS)
    node_alpha = node_alpha / node_sum

    vocab_copy = scatter_copy(node_alpha, node_ids, vocab_size, node_mask)
    v_sum = vocab_copy.sum(dim=1, keepdim=True).clamp_min(EPS)
    vocab_copy = vocab_copy / v_sum
    return vocab_copy, node_alpha, fallback_used
