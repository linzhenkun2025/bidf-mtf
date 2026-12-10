"""JSONL dataset and batch collation for BiDF-MTF."""

from __future__ import annotations

import json
import random
from typing import Dict, List, Sequence

import torch

from .graph import build_sample, make_aux_labels
from .vocab import Vocab


class JsonlGraphDataset:
    """In-memory dataset over records with title/entities/triples/text."""

    def __init__(
        self,
        records: Sequence[dict],
        vocab: Vocab,
        relations: List[str],
        max_prefix_len: int = 32,
        seed: int = 42,
        label_mode: str = "span",
    ):
        self.vocab = vocab
        self.relations = relations
        self.max_prefix_len = max_prefix_len
        self.label_mode = label_mode
        self.rng = random.Random(seed)
        self.samples = [build_sample(rec, vocab, relations) for rec in records]

    @classmethod
    def from_jsonl(
        cls,
        path: str,
        vocab: Vocab,
        relations: List[str],
        max_prefix_len: int = 32,
        seed: int = 42,
        label_mode: str = "span",
    ) -> "JsonlGraphDataset":
        records: List[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return cls(records, vocab, relations, max_prefix_len, seed, label_mode)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

    # ---- collation ----------------------------------------------------
    def collate(self, batch: List[dict]) -> Dict[str, torch.Tensor]:
        pad = self.vocab.pad_id
        bos = self.vocab.bos_id
        eos = self.vocab.eos_id
        unk = self.vocab.unk_id

        B = len(batch)
        N = max(len(s["node_ids"]) for s in batch)
        T = max(len(s["text_ids"]) for s in batch)
        E = max(s["n_entities"] for s in batch)

        node_ids = torch.full((B, N), pad, dtype=torch.long)
        node_pos = torch.zeros((B, N), dtype=torch.long)
        node_mask = torch.zeros((B, N), dtype=torch.bool)
        internal_mask = torch.zeros((B, N, N), dtype=torch.bool)
        graph_mask = torch.zeros((B, N, N), dtype=torch.bool)
        edge_rel = torch.full((B, N, N), -1, dtype=torch.long)
        ent_of_node = torch.full((B, N), -1, dtype=torch.long)
        entity_mask = torch.zeros((B, E), dtype=torch.bool)
        aux_labels = torch.zeros((B, E, 3), dtype=torch.float)

        text_in = torch.full((B, T + 1), pad, dtype=torch.long)
        text_out = torch.full((B, T + 1), pad, dtype=torch.long)
        text_mask = torch.zeros((B, T + 1), dtype=torch.bool)

        prefix_len: List[int] = []

        for b, s in enumerate(batch):
            nodes: List[int] = s["node_ids"]
            n = len(nodes)
            node_ids[b, :n] = torch.tensor(nodes, dtype=torch.long)
            node_mask[b, :n] = True
            ent_of_node[b, :n] = torch.tensor(s["ent_of_node"], dtype=torch.long)

            # Per-span position ids (position encoding resets per entity/title).
            for start, end in s["spans"]:
                node_pos[b, start:end] = torch.arange(end - start)

            # Internal space: same span.
            for start, end in s["spans"]:
                internal_mask[b, start:end, start:end] = True

            # Graph space: adjacency plus self-loops (N_G(v) ∪ {v}).
            for i in range(n):
                graph_mask[b, i, i] = True
                for j in range(n):
                    if s["adj"][i][j]:
                        graph_mask[b, i, j] = True
                        edge_rel[b, i, j] = s["edge_rel"][i][j]

            y: List[int] = s["text_ids"]
            t = len(y)
            text_in[b, 0] = bos
            text_in[b, 1 : t + 1] = torch.tensor(y, dtype=torch.long)
            text_out[b, :t] = torch.tensor(y, dtype=torch.long)
            text_out[b, t] = eos
            text_mask[b, : t + 1] = True

            # Sample a prefix boundary k in [1, t-1] for the reverse aux flow.
            k = self.rng.randint(1, max(1, t - 1))
            k = min(k, self.max_prefix_len)
            prefix_len.append(k)

            labels = make_aux_labels(
                s["entity_surface"], y, k, unk, mode=self.label_mode
            )
            e = len(labels)
            entity_mask[b, :e] = True
            aux_labels[b, :e] = torch.tensor(labels, dtype=torch.float)

        K = max(prefix_len) + 1  # +BOS
        prefix_ids = torch.full((B, K), pad, dtype=torch.long)
        prefix_mask = torch.zeros((B, K), dtype=torch.bool)
        for b, s in enumerate(batch):
            y = s["text_ids"]
            k = prefix_len[b]
            prefix_ids[b, 0] = bos
            prefix_ids[b, 1 : k + 1] = torch.tensor(y[:k], dtype=torch.long)
            prefix_mask[b, : k + 1] = True

        # External space: every valid node pair.
        external_mask = node_mask[:, :, None] & node_mask[:, None, :]

        return {
            "node_ids": node_ids,
            "node_pos": node_pos,
            "node_mask": node_mask,
            "internal_mask": internal_mask,
            "external_mask": external_mask,
            "graph_mask": graph_mask,
            "edge_rel": edge_rel,
            "ent_of_node": ent_of_node,
            "entity_mask": entity_mask,
            "aux_labels": aux_labels,
            "text_in": text_in,
            "text_out": text_out,
            "text_mask": text_mask,
            "prefix_ids": prefix_ids,
            "prefix_mask": prefix_mask,
            "prefix_len": torch.tensor(prefix_len, dtype=torch.long),
        }
