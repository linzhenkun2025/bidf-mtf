"""Inference copy fusion: masking, renormalization, and full-mask fallback."""

from __future__ import annotations

import torch

from bidf_mtf.copy import fuse_inference_copy


def _inputs(b: int, n: int, v: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    alpha_fwd = torch.softmax(torch.randn(b, n, generator=g), dim=-1)
    alpha_back = torch.softmax(torch.randn(b, n, generator=g), dim=-1)
    node_ids = torch.randint(0, v, (b, n), generator=g)
    node_mask = torch.ones(b, n, dtype=torch.bool)
    return alpha_fwd, alpha_back, node_ids, node_mask


def test_full_mask_fallback_keeps_valid_distribution():
    b, n, v = 2, 5, 10
    alpha_fwd, alpha_back, node_ids, node_mask = _inputs(b, n, v)
    keep_mask = torch.zeros(b, n, dtype=torch.bool)  # every entity masked out

    vocab_copy, node_alpha, fallback = fuse_inference_copy(
        alpha_fwd, alpha_back, keep_mask, node_ids, v, beta=0.4, node_mask=node_mask
    )
    assert fallback.all()
    assert torch.isfinite(vocab_copy).all()
    assert torch.allclose(vocab_copy.sum(-1), torch.ones(b), atol=1e-5)
    assert torch.allclose(node_alpha.sum(-1), torch.ones(b), atol=1e-5)
    # Fallback uses forward copy: node_alpha follows alpha_fwd.
    assert torch.allclose(node_alpha, alpha_fwd, atol=1e-5)


def test_partial_mask_zeroes_masked_nodes():
    b, n, v = 1, 6, 10
    alpha_fwd, alpha_back, node_ids, node_mask = _inputs(b, n, v)
    keep_mask = torch.ones(b, n, dtype=torch.bool)
    keep_mask[0, 3:] = False

    _, node_alpha, fallback = fuse_inference_copy(
        alpha_fwd, alpha_back, keep_mask, node_ids, v, beta=0.4, node_mask=node_mask
    )
    assert not fallback.any()
    assert (node_alpha[0, 3:].abs() < 1e-6).all()
    assert torch.allclose(node_alpha.sum(-1), torch.ones(b), atol=1e-5)


def test_fused_copy_vocab_normalized(model, single_batch):
    model.eval()
    batch = single_batch
    h_enc = model.encode_graph(batch)
    prefix = batch["prefix_ids"]
    prefix_mask = batch["prefix_mask"]
    with torch.no_grad():
        dist = model.step_distribution(batch, h_enc, prefix, prefix_mask)
    assert torch.isfinite(dist["P"]).all()
    assert torch.allclose(dist["P"].sum(-1), torch.ones(1), atol=1e-5)
    assert torch.allclose(dist["vocab_copy"].sum(-1), torch.ones(1), atol=1e-5)
