"""Real-gradient smoke check: the toy training loss actually decreases.

This is a code-path sanity check only. It is not a benchmark and makes no
SOTA / paper-reproduction claim.
"""

from __future__ import annotations

import torch

from bidf_mtf.config import ModelConfig
from bidf_mtf.losses import aux_loss, generation_loss
from bidf_mtf.model import BiDFMTF


def _make_model(vocab, relations) -> BiDFMTF:
    cfg = ModelConfig(
        vocab_size=len(vocab),
        n_relations=len(relations),
        d_model=32,
        d_ff=64,
        n_heads_i=2,
        n_heads_e=2,
        n_heads_g=2,
        n_text_heads=2,
        n_graph_layers=2,
        n_text_layers=2,
        dropout=0.0,
    )
    return BiDFMTF(cfg, len(vocab))


def test_toy_training_loss_decreases(dataset, vocab, relations):
    model = _make_model(vocab, relations)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = [dataset.collate([dataset[i]]) for i in range(min(8, len(dataset)))]

    def epoch_avg_gen() -> float:
        model.train()
        total = 0.0
        for b in batches:
            out = model(b)
            lg = generation_loss(out["P"], b["text_out"], b["text_mask"])
            la = aux_loss(out["aux_logits"], b["aux_labels"], b["entity_mask"])
            loss = lg + 0.15 * la
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += lg.item()
        return total / len(batches)

    first = epoch_avg_gen()
    for _ in range(25):
        epoch_avg_gen()
    last = epoch_avg_gen()

    assert last < first, f"gen loss did not decrease: {first:.4f} -> {last:.4f}"
    assert torch.isfinite(torch.tensor(last))
