"""Training CLI for BiDF-MTF.

Usage:
    python -m bidf_mtf.train --data data/toy.jsonl --output-dir runs/toy

The toy pipeline trains on a tiny closed-vocabulary JSONL dataset only to show
that the model can take a gradient and decrease the generation loss. It is not
a benchmark and does not reproduce any paper number.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .dataset import JsonlGraphDataset
from .graph import collect_relations
from .losses import aux_loss, generation_loss
from .model import BiDFMTF
from .vocab import Vocab


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_records(path: str) -> List[dict]:
    records: List[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_model(records: List[dict], cfg: ModelConfig) -> tuple[BiDFMTF, Vocab, List[str]]:
    relations = collect_relations(records)
    vocab = Vocab.build(records)
    cfg.vocab_size = len(vocab)
    cfg.n_relations = len(relations)
    model = BiDFMTF(cfg, len(vocab))
    return model, vocab, relations


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device)
    records = load_records(args.data)

    cfg = ModelConfig(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_graph_layers=args.n_graph_layers,
        n_text_layers=args.n_text_layers,
        dropout=args.dropout,
        beta_back=args.beta_back,
        mask_threshold=args.mask_threshold,
        aux_detach_text=not args.aux_full_gradient,
        label_mode=args.label_mode,
    )
    model, vocab, relations = build_model(records, cfg)
    model.to(device)

    ds = JsonlGraphDataset(
        records,
        vocab,
        relations,
        max_prefix_len=args.max_prefix_len,
        seed=args.seed,
        label_mode=args.label_mode,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=ds.collate,
    )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    history: List[dict] = []
    step = 0
    t0 = time.time()

    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_gen = 0.0
        epoch_aux = 0.0
        n_batches = 0
        opt.zero_grad()
        for batch_index, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch)
            loss_gen = generation_loss(
                out["P"], batch["text_out"], batch["text_mask"], cfg.label_smoothing
            )
            loss_aux = aux_loss(out["aux_logits"], batch["aux_labels"], batch["entity_mask"])
            loss = loss_gen + args.aux_weight * loss_aux
            group_size = min(args.grad_accum_steps, len(loader) - (batch_index // args.grad_accum_steps) * args.grad_accum_steps)
            loss = loss / group_size
            loss.backward()

            if (batch_index + 1) % args.grad_accum_steps == 0 or batch_index + 1 == len(loader):
                opt.step()
                opt.zero_grad()

            epoch_loss += loss.item() * group_size
            epoch_gen += loss_gen.item()
            epoch_aux += loss_aux.item()
            n_batches += 1
            step += 1

            if step % args.log_every == 0:
                history.append(
                    {
                        "epoch": epoch,
                        "step": step,
                        "loss": round(loss.item() * group_size, 6),
                        "loss_gen": round(loss_gen.item(), 6),
                        "loss_aux": round(loss_aux.item(), 6),
                    }
                )

        avg = epoch_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": epoch,
                "step": step,
                "epoch_loss": round(avg, 6),
                "epoch_gen": round(epoch_gen / max(n_batches, 1), 6),
                "epoch_aux": round(epoch_aux / max(n_batches, 1), 6),
            }
        )
        print(
            f"[epoch {epoch:02d}] loss={avg:.4f} "
            f"gen={epoch_gen / max(n_batches, 1):.4f} "
            f"aux={epoch_aux / max(n_batches, 1):.4f}"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "vocab": vocab.stoi,
            "relations": relations,
            "history": history,
        },
        out_dir / "checkpoint.pt",
    )
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)

    return {
        "history": history,
        "elapsed_sec": round(time.time() - t0, 2),
        "params": sum(p.numel() for p in model.parameters()),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BiDF-MTF (toy pipeline).")
    p.add_argument("--data", required=True, help="JSONL training data.")
    p.add_argument("--output-dir", default="runs/toy")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--aux-weight", type=float, default=0.15)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-prefix-len", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--n-graph-layers", type=int, default=2)
    p.add_argument("--n-text-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--beta-back", type=float, default=0.4)
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument(
        "--label-mode",
        choices=["span", "token"],
        default="span",
        help="A/B label matching: contiguous surface span (default) or any surface token hit.",
    )
    p.add_argument(
        "--aux-full-gradient",
        action="store_true",
        help="Let aux gradients flow into the text side (default: detach, matching the original GPU-saving setup).",
    )
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    result = train(parse_args())
    print(f"params={result['params']} elapsed={result['elapsed_sec']}s")
