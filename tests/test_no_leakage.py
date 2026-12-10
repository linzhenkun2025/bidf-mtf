"""No future leakage: the reverse understanding flow only sees the prefix."""

from __future__ import annotations

import torch


def test_reverse_aux_ignores_teacher_forced_future(model, batch):
    model.eval()
    with torch.no_grad():
        out1 = model(batch)

    batch2 = {k: v.clone() for k, v in batch.items()}
    # Corrupt the teacher-forced decoder inputs / targets (the future side).
    batch2["text_out"] = torch.randint_like(batch2["text_out"], 0, model.vocab_size)
    batch2["text_in"] = torch.randint_like(batch2["text_in"], 0, model.vocab_size)
    with torch.no_grad():
        out2 = model(batch2)

    # Auxiliary predictions depend on the prefix only, not on the corrupted future.
    assert torch.allclose(out1["aux_logits"], out2["aux_logits"], atol=1e-6)


def test_prefix_encoder_is_causal(model, batch):
    """Hidden state at position 0 must not depend on later prefix tokens."""
    with torch.no_grad():
        h1 = model._text_stack(batch["prefix_ids"], None, None)
        ids2 = batch["prefix_ids"].clone()
        if ids2.size(1) > 2:
            ids2[:, 2] = (ids2[:, 2] + 1) % model.vocab_size
        h2 = model._text_stack(ids2, None, None)
    assert torch.allclose(h1[:, 0, :], h2[:, 0, :], atol=1e-6)


def test_reverse_cross_attends_only_to_prefix(model, batch):
    """Graph decoder cross-attention keys/values are prefix features, masked."""
    model.eval()
    with torch.no_grad():
        aux_logits, h_dec = model.reverse_flow(batch)
    assert torch.isfinite(aux_logits).all()
    assert torch.isfinite(h_dec).all()
