"""Shared pytest fixtures: tiny vocab, dataset, batch and model on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bidf_mtf.config import ModelConfig
from bidf_mtf.dataset import JsonlGraphDataset
from bidf_mtf.graph import collect_relations
from bidf_mtf.model import BiDFMTF
from bidf_mtf.vocab import Vocab

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "toy.jsonl"


@pytest.fixture(scope="session")
def records() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="session")
def relations(records: list[dict]) -> list[str]:
    return collect_relations(records)


@pytest.fixture(scope="session")
def vocab(records: list[dict]) -> Vocab:
    return Vocab.build(records)


@pytest.fixture(scope="session")
def dataset(records: list[dict], vocab: Vocab, relations: list[str]) -> JsonlGraphDataset:
    return JsonlGraphDataset(records, vocab, relations, seed=0)


def make_batch(dataset: JsonlGraphDataset, idx: list[int]) -> dict[str, torch.Tensor]:
    return dataset.collate([dataset[i] for i in idx])


@pytest.fixture
def batch(dataset: JsonlGraphDataset) -> dict[str, torch.Tensor]:
    return make_batch(dataset, [0, 1])


@pytest.fixture
def single_batch(dataset: JsonlGraphDataset) -> dict[str, torch.Tensor]:
    return make_batch(dataset, [0])


@pytest.fixture
def model(vocab: Vocab, relations: list[str]) -> BiDFMTF:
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
