"""Generation CLI for a trained BiDF-MTF checkpoint.

Usage:
    python -m bidf_mtf.generate --checkpoint runs/toy/checkpoint.pt \
        --data data/toy.jsonl --index 0 --max-len 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import ModelConfig
from .dataset import JsonlGraphDataset
from .model import BiDFMTF
from .vocab import Vocab


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text with a BiDF-MTF checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--max-len", type=int, default=20)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    cfg = ModelConfig(**ckpt["config"])
    vocab = Vocab(ckpt["vocab"])
    relations = ckpt["relations"]

    records = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ds = JsonlGraphDataset(records, vocab, relations, seed=0)
    batch = ds.collate([ds[args.index]])
    batch = {k: v.to(args.device) for k, v in batch.items()}

    model = BiDFMTF(cfg, len(vocab))
    model.load_state_dict(ckpt["model_state"])
    model.to(args.device)
    model.eval()

    result = model.generate(batch, max_len=args.max_len)
    text = " ".join(vocab.decode(result["ids"]))
    print("input title:", " ".join(records[args.index]["title"]))
    print("entities:", records[args.index]["entities"])
    print("reference:", " ".join(records[args.index]["text"]))
    print("generated:", text)
    print("fallback steps:", result["fallback_steps"])


if __name__ == "__main__":
    main()
