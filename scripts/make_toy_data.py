"""Generate a small deterministic closed-vocabulary toy JSONL dataset.

The toy set exists only to exercise the training/generation code paths. It is
not derived from AGENDA or WebNLG and carries no benchmark significance.

Usage:
    python scripts/make_toy_data.py --out data/toy.jsonl --n 48
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ENTITY_POOL = [
    ["whisper", "detection"],
    ["audio", "streams"],
    ["vocal", "effort"],
    ["event", "model"],
    ["speech", "system"],
    ["error", "score"],
]

RELATIONS = ["USED-FOR", "CONJUNCTION", "PART-OF"]

TEMPLATES = [
    ["we", "present", "a", "{e1}", "for", "{e2}", "."],
    ["the", "{e1}", "uses", "{e2}", "in", "{e3}", "."],
    ["{e1}", "and", "{e2}", "help", "{e3}", "."],
    ["we", "evaluate", "the", "{e1}", "on", "{e2}", "."],
    ["the", "{e1}", "improves", "{e1}", "and", "{e2}", "."],
    ["this", "{e1}", "combines", "{e2}", "with", "{e3}", "."],
]

TITLE_WORDS = ["study", "novel", "approach", "for", "detection", "in", "audio", "this", "work"]


def make_record(rng: random.Random, idx: int) -> dict:
    chosen = rng.sample(range(len(ENTITY_POOL)), k=3)
    e1, e2, e3 = chosen
    entities = [ENTITY_POOL[i] for i in chosen]

    n_triples = rng.choice([2, 3])
    triples = []
    # Record-local entity indices 0,1,2 (the pool ids e1/e2/e3 are not stored).
    pairs = [(0, 1), (1, 2), (0, 2)]
    for h, t in pairs[:n_triples]:
        triples.append([h, rng.choice(RELATIONS), t])

    template = list(rng.choice(TEMPLATES))
    text = []
    for tok in template:
        if tok == "{e1}":
            text.extend(entities[0])
        elif tok == "{e2}":
            text.extend(entities[1])
        elif tok == "{e3}":
            text.extend(entities[2])
        else:
            text.append(tok)

    title = rng.sample(TITLE_WORDS, k=3)
    return {
        "id": f"toy-{idx:03d}",
        "title": title,
        "entities": entities,
        "triples": triples,
        "text": text,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/toy.jsonl")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    records = [make_record(rng, i) for i in range(args.n)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records to {out}")


if __name__ == "__main__":
    main()
