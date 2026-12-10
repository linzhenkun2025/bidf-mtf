"""Shared graph/text vocabulary.

The thesis shares one vocabulary between the knowledge graph and the target text
(section 5.1.2, item 1). This implementation keeps that single-vocab rule.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, List, Sequence

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


class Vocab:
    def __init__(self, stoi: Dict[str, int]):
        self.stoi = dict(stoi)
        self.itos = {v: k for k, v in self.stoi.items()}
        self.pad_id = stoi[PAD]
        self.bos_id = stoi[BOS]
        self.eos_id = stoi[EOS]
        self.unk_id = stoi[UNK]

    # ---- construction -------------------------------------------------
    @classmethod
    def build(
        cls,
        records: Sequence[dict],
        min_freq: int = 1,
        max_size: int | None = None,
    ) -> "Vocab":
        counter: Counter[str] = Counter()
        for rec in records:
            for word in rec.get("title", []):
                counter[word] += 1
            for entity in rec.get("entities", []):
                for word in entity:
                    counter[word] += 1
            for word in rec.get("text", []):
                counter[word] += 1
        stoi: Dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for word, freq in counter.most_common():
            if freq < min_freq:
                continue
            if max_size is not None and len(stoi) >= max_size:
                break
            if word not in stoi:
                stoi[word] = len(stoi)
        return cls(stoi)

    # ---- encoding -----------------------------------------------------
    def encode(self, words: Sequence[str]) -> List[int]:
        return [self.stoi.get(w, self.unk_id) for w in words]

    def decode(self, ids: Sequence[int]) -> List[str]:
        out: List[str] = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos.get(i, UNK))
        return out

    def __len__(self) -> int:
        return len(self.stoi)

    # ---- persistence --------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stoi, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            stoi = json.load(f)
        return cls(stoi)
