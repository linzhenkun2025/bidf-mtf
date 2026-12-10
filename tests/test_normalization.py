"""Probability normalization guarantees."""

from __future__ import annotations

import torch


def test_final_distribution_rows_sum_to_one(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    P = out["P"]
    assert torch.isfinite(P).all()
    assert (P >= -1e-6).all()
    sums = P.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_vocab_and_node_distributions_normalized(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    alpha_vocab = out["alpha_vocab"]
    assert torch.allclose(alpha_vocab.sum(-1), torch.ones_like(alpha_vocab.sum(-1)), atol=1e-5)
    alpha_fwd = out["alpha_fwd"]
    node_mask = batch["node_mask"].float().unsqueeze(1)
    node_sums = (alpha_fwd * node_mask).sum(-1)
    assert torch.allclose(node_sums, torch.ones_like(node_sums), atol=1e-5)


def test_mixture_weights_are_gate(model, batch):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    gate = out["copy_gate"]
    assert (gate >= 0).all() and (gate <= 1).all()
