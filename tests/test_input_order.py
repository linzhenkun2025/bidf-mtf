"""Input-order / padding robustness properties."""

from __future__ import annotations

import torch


def test_padding_does_not_affect_valid_nodes(model, dataset):
    b1 = dataset.collate([dataset[0]])
    b2 = dataset.collate([dataset[0], dataset[1]])
    h1 = model.encode_graph(b1)
    h2 = model.encode_graph(b2)
    n = b1["node_ids"].shape[1]
    assert torch.allclose(h1[0], h2[0, :n], atol=1e-5)


def test_internal_mask_respects_entity_spans(batch):
    internal = batch["internal_mask"]
    ent = batch["ent_of_node"]
    B, N = ent.shape
    for b in range(B):
        for i in range(N):
            if ent[b, i] < 0:
                continue
            for j in range(N):
                if ent[b, j] < 0:
                    continue
                if ent[b, i] != ent[b, j]:
                    assert not internal[b, i, j]


def test_entity_pooling_matches_manual_mean(model, single_batch):
    h_enc = model.encode_graph(single_batch)
    rep = model._pool_entities(
        h_enc, single_batch["ent_of_node"], single_batch["entity_mask"].size(1)
    )
    ent = single_batch["ent_of_node"][0]
    for e in range(rep.size(1)):
        idx = ent == e
        if idx.any():
            manual = h_enc[0, idx].mean(dim=0)
            assert torch.allclose(rep[0, e], manual, atol=1e-5)


def test_graph_mask_excludes_padding(batch):
    graph_mask = batch["graph_mask"]
    node_mask = batch["node_mask"]
    B, N = node_mask.shape
    for b in range(B):
        for i in range(N):
            if not node_mask[b, i]:
                assert not graph_mask[b, i].any()
                assert not graph_mask[b, :, i].any()
