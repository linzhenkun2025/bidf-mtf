"""Parameter sharing between the forward and reverse flows."""

from __future__ import annotations

import torch

from bidf_mtf.config import ModelConfig
from bidf_mtf.losses import aux_loss
from bidf_mtf.model import BiDFMTF
from bidf_mtf.modules import GraphTransformerLayer, TextTransformerLayer


def test_single_shared_layer_instances(model):
    # Exactly one set of graph layers and one set of text layers exists; both
    # flows iterate these same ModuleLists (no duplicated copies per flow).
    graph_modules = [m for m in model.modules() if isinstance(m, GraphTransformerLayer)]
    text_modules = [m for m in model.modules() if isinstance(m, TextTransformerLayer)]
    assert len(graph_modules) == model.cfg.n_graph_layers
    assert len(text_modules) == model.cfg.n_text_layers

    # The forward encoder and reverse decoder reference the same graph layers.
    assert model.graph_layers[0] is graph_modules[0]
    assert model.text_layers[0] is text_modules[0]


def test_aux_detach_text_default():
    cfg = ModelConfig(vocab_size=10)
    assert cfg.aux_detach_text is True


def _build(vocab, relations, detach: bool) -> BiDFMTF:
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
        aux_detach_text=detach,
    )
    return BiDFMTF(cfg, len(vocab))


def test_aux_grad_skipped_on_text_side_when_detached(single_batch, vocab, relations):
    model = _build(vocab, relations, detach=True)
    aux_logits, _ = model.reverse_flow(single_batch)
    loss = aux_loss(aux_logits, single_batch["aux_labels"], single_batch["entity_mask"])
    loss.backward()

    text_grads = [p.grad for p in model.text_layers.parameters() if p.grad is not None]
    assert text_grads == []  # aux does not update the text side (original setup)
    graph_grads = [p.grad for p in model.graph_layers.parameters() if p.grad is not None]
    assert graph_grads  # graph side still trains from the aux objective


def test_aux_grad_flows_to_text_side_when_full_gradient(single_batch, vocab, relations):
    model = _build(vocab, relations, detach=False)
    aux_logits, _ = model.reverse_flow(single_batch)
    loss = aux_loss(aux_logits, single_batch["aux_labels"], single_batch["entity_mask"])
    loss.backward()

    text_grads = [p.grad for p in model.text_layers.parameters() if p.grad is not None]
    assert text_grads  # optional full-gradient variant updates the text side
