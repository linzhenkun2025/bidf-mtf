"""Copy scatter: repeated surface words sum their copy mass (scatter_add)."""

from __future__ import annotations

import torch

from bidf_mtf.copy import scatter_copy


def test_same_word_copy_masses_sum():
    # Two nodes carry the same token id; their copy probabilities must add.
    alpha = torch.tensor([[0.3, 0.7, 0.2]])
    node_ids = torch.tensor([[5, 5, 9]])
    node_mask = torch.ones_like(node_ids, dtype=torch.bool)
    vocab_copy = scatter_copy(alpha, node_ids, vocab_size=12, node_mask=node_mask)
    assert torch.allclose(vocab_copy[0, 5], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(vocab_copy[0, 9], torch.tensor(0.2), atol=1e-6)
    assert vocab_copy[0, :5].sum() == 0


def test_padding_nodes_do_not_contribute(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    alpha_fwd = out["alpha_fwd"]
    node_mask = batch["node_mask"]
    # Invalid (pad) nodes must receive zero copy mass after masking.
    masked = alpha_fwd * (~node_mask).float().unsqueeze(1)
    assert masked.abs().max() < 1e-6


def test_scattered_copy_vocab_sums_to_one(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    alpha_fwd = out["alpha_fwd"]
    B, T, N = alpha_fwd.shape
    node_ids = batch["node_ids"].unsqueeze(1).expand(B, T, N)
    node_mask = batch["node_mask"].unsqueeze(1).expand(B, T, N)
    vocab_copy = scatter_copy(
        alpha_fwd.reshape(B * T, N),
        node_ids.reshape(B * T, N),
        model.vocab_size,
        node_mask.reshape(B * T, N),
    ).reshape(B, T, model.vocab_size)
    assert torch.allclose(vocab_copy.sum(-1), torch.ones(B, T), atol=1e-5)
