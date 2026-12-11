# bidf-mtf

An independent, runnable PyTorch reference implementation of **BiDF-MTF**
(Bi-Directional Flow for Multi-Spatial Interactive Transformers with
Fine-Grained Modeling), re-implemented from the thesis description.

> **Status.** This is a reference reconstruction written from the
> thesis text. The original author's code and trained weights have **not been
> located** and are not bundled here. The repository contains model code, unit
> tests, a toy training/generation smoke run, documentation and implementation
> notes. It does **not** claim to reproduce any paper BLEU / METEOR / ROUGE /
> content-coverage number, and no benchmark or SOTA result is reported.

- Source thesis: *Text Generation from Knowledge Graph with Bi-Directional Flow
  for Multi-Spatial Interactive Transformers with Fine-Grained Modeling*,
  dated 2021-11-23.
- Scope: a research manuscript, preserved source diagrams, a compact reference
  implementation, tests, and a toy smoke run. The manuscript reports the original
  study; benchmark reproduction with this code is not yet completed.

## Research documents

- [中文研究重建与发布说明（PDF）](docs/双向流研究重建与发布说明.pdf)
- [BiDF-MTF: Mention-Aware Bidirectional Learning for Graph-to-Text Generation (PDF)](paper/main.pdf) / [LaTeX](paper/main.tex) / [source ZIP](paper/arxiv-source-draft.zip)
- [Publication notes and author checks](docs/PUBLICATION-NOTES.md) / [v2 archived manuscript](paper/archive/v2/main.pdf)
- [Research package overview](docs/OVERVIEW.md) / [arXiv checklist](docs/ARXIV-CHECKLIST.md)
- [Original thesis figure collection (PDF)](docs/毕业论文原始模型图提取集.pdf) / [figure provenance and corrections](docs/ORIGINAL-FIGURES.md)
- [Historical evidence and claim boundaries](evidence/claim-boundaries.md)

![Original thesis Fig. 4-5: BiDF-MTF architecture](assets/thesis/fig-4-5.png)

**Research-paper revision v3.** The English manuscript is now organized around
mention-aware generation: problem, method, data/setup, historical comparisons,
ablations, and limitations. The new compact reference code remains distinct from
the original experiments. See [review responses](evidence/PAPER-REVIEW-RESPONSE.md)
and [publication notes](docs/PUBLICATION-NOTES.md). The independent reviewer
[passed the revised private draft](evidence/paper-review-round2.json), with no
remaining critical/major editorial defects; authorship, rights and submission
gates are still open. The v2 source/PDF are preserved
in `paper/archive/v2/` and Git history.

The paper and Chinese guide preserve original thesis Figs.4-3--4-9 with
PDF/printed-page locators. Native RGB and soft masks remain in `assets/thesis/`;
no AI upscaling was used. English captions provide keys to the Chinese labels.
Fig.4-4's original E/G swap is documented, not silently repainted. Separate
explanatory drawings are labeled as reconstructions, not source artwork.

## 1. Model overview

### 1.1 Word-level graph

Following section 4.2.1.1 (eq. 4-1), every word of every entity, plus every
word of the title (the title acts as one independent pseudo-entity), is a
graph node. Relations are **not** nodes; they are carried as relation ids /
relation matrices on edges. Each directed triple `(h, r, t)` also adds an
inverse edge `(t, r_inv, h)`.

Three attention spaces (fig. 4-4, eqs. 4-7 … 4-14) are computed on the same
node set and concatenated, then projected back to `d_model`:

| Space | Heads | Connectivity |
|-------|-------|---------------|
| Internal `I` | `n_heads_i` | words inside the same entity/title span |
| External `E` | `n_heads_e` | every valid node pair |
| Graph `G` | `n_heads_g` | first-order neighbours from the triples, GAT-style with relation bias, self-loops included |

### 1.2 Shared Transformer stacks and the two flows

The same `graph_layers` (**GraphTransformer**) and `text_layers`
(**TextTransformer**) module lists are shared by both flows in this compact
same-depth implementation. The original thesis permits different forward/backward
depths and shares common lower layers, not necessarily all layers. Original
Figs.4-5--4-7 show the role-specific routes; execution of cross-attention bypasses
is established by equations/prose rather than the raster boxes alone:

**Forward generation flow (main task, graph → text)**

- GraphTransformer: IEG self-attention + FFN; its decoder-encoder cross
  sublayer is **bypassed** (eqs. 4-19 … 4-21). Graph encoding is static and
  cached across decoding steps.
- TextTransformer (decoder): causal self-attention + cross-attention to the
  graph encoding + FFN (eqs. 4-25 … 4-27).
- Token-level copy attention over graph nodes; copy mass is scattered into the
  shared vocabulary with `scatter_add` (`index_add_`) so repeated surface words
  sum their copy probability. A sigmoid gate mixes copy and vocabulary
  distributions (eq. 4-28).

**Reverse understanding flow (auxiliary task, text prefix → graph nodes)**

- TextTransformer (encoder): causal self-attention + FFN; its cross sublayer is
  **bypassed** (eq. 4-29). It encodes only the already-generated **prefix**,
  so no future token leaks in.
- GraphTransformer (decoder): IEG self-attention + cross-attention to the prefix
  text features + FFN (eqs. 4-30 … 4-33).
- Three binary heads predict subtasks A / B / C per entity.

### 1.3 Auxiliary labels A / B / C

Let the target token sequence be `y`, a prefix boundary `k`, prefix `y[:k]`,
next token `y[k]`, and future tail `y[k:]`. Let `S_e` be the ordered surface
token ids of entity `e`. Two matching modes are provided; **`span` is the
default** and matches the thesis entity-mention notion.

**`span` mode (default):**

| Label | Rule (1 iff …) | Meaning |
|-------|----------------|---------|
| `A[e]` | the contiguous surface span of `e` occurs in `y[:k]` | entity already mentioned in the prefix |
| `B[e]` | the contiguous surface span of `e` occurs in `y[k:]` | entity may be mentioned later (next token included) |
| `C[e]` | `id(y[k]) ∈ S_e` | next token hits any surface word; not complete entity-start detection |

The next token is included in B's future region: it is still future when the
prefix ends at `k`. At an inside-entity boundary, full-span matching can miss
an ongoing partial mention; this remains an explicit alignment limitation.

**`token` mode (`--label-mode token`, token-aligned variant):** A/B fire on
*any* surface token appearing in the prefix / future tail, even when the full
contiguous span does not occur. This is a weaker token-level diagnostic; it is
not full entity-span semantics.

- **B allows duplicates:** B is an existence flag. If the entity reappears one
  or several times in the future tail, `B[e] = 1`; it is not a count and not a
  coverage penalty.
- **C is not relation classification.** C flags whether the next token hits an
  entity surface; it does not predict a relation type between entities.
- `UNK` never counts as a surface match. Matching is by shared vocabulary id.
- **Shared-word overlap:** when two entities share a surface word, `span` mode
  keeps them distinct (the full span must occur); `token` mode can fire for both
  on the shared word. An overlap regression test is included.

### 1.4 Inference copy fusion

At inference (eqs. 4-36 … 4-37), the reverse flow produces:

- `B` probability → threshold 0.5 → keep/mask matrix `M_copy_mask`; masked
  entities' copy positions are suppressed when the head is correct; this is not
  a no-repetition or factuality guarantee.
- `C` probability → normalized reverse copy distribution `α_back_copy`.

```
α_copy = softmax( β · α_back_copy + α_forward_copy ) ⊙ M_copy_mask
P(w)   = p · α_copy(w) + (1 − p) · α_vocab(w)
```

`β = 0.4` by default. After masking the distribution is renormalized. If the
mask removes **every** copy node for a sample (full-mask fallback), the forward
copy distribution over all valid nodes is used instead of an all-zero /
unnormalizable vector.

## 2. Project layout

```
bidf-mtf/
├── bidf_mtf/
│   ├── config.py        # ModelConfig / TrainConfig
│   ├── vocab.py         # shared graph/text vocabulary
│   ├── graph.py         # word-level graph + A/B/C label construction
│   ├── dataset.py       # JSONL dataset, collation, masks
│   ├── attention.py     # generic MHA + three-space IEG module
│   ├── modules.py       # shared Graph/Text Transformer layers
│   ├── copy.py          # scatter copy + masked inference fusion + fallback
│   ├── losses.py        # generation NLL + auxiliary BCE
│   ├── model.py         # BiDFMTF: forward / reverse flows, generation
│   ├── train.py         # training CLI
│   └── generate.py      # generation CLI
├── data/toy.jsonl       # deterministic closed-vocabulary toy set
├── scripts/make_toy_data.py
├── tests/               # property + smoke tests
├── reproduction/reproduction_record.json
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── DEVIATIONS.md
└── LICENSE              # All Rights Reserved, license choice pending
```

## 3. Quick start

```bash
# independent virtualenv (does not touch the global environment)
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# toy dataset (already committed; regenerate if needed)
.venv/bin/python scripts/make_toy_data.py --out data/toy.jsonl --n 48

# toy training smoke run
.venv/bin/python -m bidf_mtf.train \
    --data data/toy.jsonl --output-dir runs/toy --epochs 30

# greedy generation from a saved checkpoint
.venv/bin/python -m bidf_mtf.generate \
    --checkpoint runs/toy/checkpoint.pt --data data/toy.jsonl --index 0

# tests
.venv/bin/python -m pytest tests/ -q
```

### Record format (JSONL)

```json
{
  "id": "toy-000",
  "title": ["this", "in", "detection"],
  "entities": [["event", "model"], ["error", "score"], ["whisper", "detection"]],
  "triples": [[0, "PART-OF", 2], [2, "CONJUNCTION", 0]],
  "text": ["event", "model", "and", "error", "score", "help", "whisper", "detection", "."]
}
```

`triples` entries are `[head_entity_index, relation, tail_entity_index]`.

## 4. Training notes

- Objective: `L = L_gen + λ · L_aux`, `λ = 0.15` by default.
- `L_gen` is the token-level NLL over the copy+vocab mixture (eq. 3-17).
- `L_aux` is binary cross-entropy over the three A/B/C heads (eq. 4-34).
- **Aux gradient handling (original GPU-saving choice):** by default the prefix
  text features are detached before the reverse flow, so the auxiliary loss does
  not update the text side. Pass `--aux-full-gradient` to let aux gradients flow
  into the shared TextTransformer. See `DEVIATIONS.md` for the distinction.
- The reverse prefix boundary is sampled per record; `--max-prefix-len` caps it.
- Gradient accumulation is supported via `--grad-accum-steps` (the thesis uses
  4; the toy default is 1).

## 5. Configuration

| Flag | Default | Meaning |
|------|---------|---------|
| `--d-model` | 64 | hidden size (toy; paper uses 512/448 or 256) |
| `--d-ff` | 128 | FFN size (toy; paper uses 2048 / 1024) |
| `--n-graph-layers` | 2 | GraphTransformer depth |
| `--n-text-layers` | 2 | TextTransformer depth |
| `--beta-back` | 0.4 | reverse copy weight factor β |
| `--mask-threshold` | 0.5 | B-probability keep threshold |
| `--aux-weight` | 0.15 | λ on the auxiliary loss |
| `--aux-full-gradient` | off | do not detach text-side features for aux |
| `--label-mode` | `span` | A/B matching: contiguous span, or `token` any-token variant |
| `--max-prefix-len` | 32 | cap on reverse prefix length |

## 6. Tests

The suite checks: probability normalization, same-word copy summation, no future
leakage (reverse flow ignores the corrupted teacher-forced future; prefix encoder
is causal), A/B/C label rules (including B allowing repeats), full-mask
fallback, shared parameters, padding/order robustness, and a real-gradient toy
training loss decrease.

## 7. License

`LICENSE` is **All Rights Reserved** pending the owner's open-license decision.
No open license is chosen on the owner's behalf here.
