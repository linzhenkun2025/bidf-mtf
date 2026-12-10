"""Regression checks added during integrated acceptance review."""
import torch
from bidf_mtf.graph import make_aux_labels
from bidf_mtf.copy import fuse_inference_copy


def test_teacher_forcing_eos_sees_final_reference_token(dataset):
    sample = dataset[0]
    batch = dataset.collate([sample])
    y = sample['text_ids']
    assert batch['text_in'][0, :len(y)+1].tolist() == [dataset.vocab.bos_id] + y
    assert batch['text_out'][0, :len(y)+1].tolist() == y + [dataset.vocab.eos_id]


def test_next_entity_is_part_of_future_for_masking():
    labels = make_aux_labels([[4, 5]], [8, 4, 5], 1, unk_id=3, mode='span')
    assert labels == [[0, 1, 1]]


def test_unknown_does_not_shorten_entity_span():
    assert make_aux_labels([[4, 3, 5]], [4, 5], 0, unk_id=3, mode='span') == [[0, 0, 0]]


def test_probability_space_fusion_matches_documented_formula():
    forward = torch.tensor([[0.8, 0.2]])
    backward = torch.tensor([[0.3, 0.7]])
    keep = torch.ones(1, 2, dtype=torch.bool)
    _, alpha, _ = fuse_inference_copy(forward, backward, keep, torch.tensor([[0, 1]]), 2, .4, keep)
    assert torch.allclose(alpha, torch.softmax(forward+.4*backward, dim=-1))


def test_invalid_kept_node_does_not_block_all_masked_fallback():
    fwd = torch.tensor([[0.7, 0.3, 0.]])
    bwd = torch.tensor([[0.5, 0.5, 0.]])
    valid = torch.tensor([[True, True, False]])
    keep = torch.tensor([[False, False, True]])
    _, alpha, fallback = fuse_inference_copy(fwd, bwd, keep, torch.tensor([[0, 1, 2]]), 3, .4, valid)
    assert fallback.item()
    assert torch.allclose(alpha, fwd)


def test_title_is_attention_memory_but_not_copy_candidate(model, single_batch):
    model.eval()
    out = model(single_batch)
    title = single_batch['ent_of_node'] < 0
    assert title.any()
    assert torch.equal(out['alpha_fwd'].masked_select(title[:, None, :]), torch.zeros_like(out['alpha_fwd'].masked_select(title[:, None, :])))
    dist = model.step_distribution(single_batch, out['h_enc'], single_batch['prefix_ids'], single_batch['prefix_mask'])
    assert not dist['keep_mask'].masked_select(title).any()
    assert (dist['node_alpha'].masked_select(title) == 0).all()
