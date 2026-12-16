# BiDF-MTF

**Mention-Aware Bidirectional Learning for Graph-to-Text Generation**

BiDF-MTF couples graph-to-text generation with a prefix-conditioned understanding
flow. Rather than suppressing an entity as soon as it has appeared, the model
predicts whether that entity remains relevant to the text still to be generated.

[Paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Experiments](docs/EXPERIMENTS.md) · [Implementation details](DEVIATIONS.md)

![BiDF-MTF architecture](assets/thesis/fig-4-5.png)

## Method

1. **Word-level graph.** Entity names and an optional title are represented as
   token groups. Relations are edge attributes, including inverse edges.
2. **Three interaction spaces.** Internal attention models words within a name;
   graph attention models relation neighbors; global attention exchanges context
   across all source words. Their outputs are combined into graph representations.
3. **Forward generation.** A graph encoder supplies memory to an autoregressive
   text decoder. A pointer-generator mixture can emit vocabulary words or copy
   source tokens, summing copy mass for duplicate surface words.
4. **Backward understanding.** The text module encodes the generated prefix. The
   graph module attends to it and predicts three entity properties: **A**, already
   mentioned; **B**, mentioned in the remaining text; **C**, next entity to emit.
   A and B may both be positive. Common graph/text layers are shared between roles.
5. **Mention-aware copying.** B filters copy candidates and C corrects the forward
   copy scores at inference. Generation loss and auxiliary classification loss
   train shared representations; decoding feedback is a separate mechanism.

The backward flow classifies entities supplied in the input graph; it does not
extract a new knowledge graph. The original architecture image is retained. Its
blue/orange arrows indicate forward/backward roles. Source-image labels and their
E/G notation correction are explained in the paper's figure appendix.

## Results

The following are the **original study's reported results**, transcribed into the
paper's Tables 2–6. The current compact implementation has not been evaluated on
AGENDA or WebNLG. Dataset/setup, all comparison rows, ablations and source-table
locators are in [Experiments](docs/EXPERIMENTS.md); machine-readable values are in
[the experiment record](evidence/thesis-results.json).

### AGENDA

| Model | BLEU-4 | ROUGE-L | METEOR | Entity recall (CS) |
|---|---:|---:|---:|---:|
| Transformer | 14.03 | 27.35 | 19.12 | 0.578 |
| Graph Transformer (+) | 15.30 | 27.09 | 20.13 | 0.610 |
| MTF | 16.62 | 29.45 | 21.10 | 0.726 |
| **BiDF-MTF** | **17.63** | **30.81** | **22.87** | **0.836** |
| BART-Large (*) | 23.65 | — | 25.19 | — |

Compared with MTF, BiDF-MTF adds **1.01 BLEU-4** and **11.0 percentage points of
entity recall**. CS measures entity mention recall, not relation correctness.
BART-Large (*) is Ribeiro et al.'s plain variant without LMA/STA, reported under
their evaluation setup; it is a reference, not a matched-budget rerun. (+) denotes
an original-study reimplementation; (*) denotes a literature value.

### WebNLG

| Model | BLEU-4 | ROUGE-L | METEOR |
|---|---:|---:|---:|
| Transformer | 58.69 | 71.17 | 41.07 |
| MTF | 61.39 | 73.26 | 43.21 |
| **BiDF-MTF** | **61.56** | 72.97 | 42.91 |
| BART-Large (+) | 63.46 | 73.86 | 45.49 |

The change from MTF is **+0.17 BLEU-4**, with lower BLEU-1, BLEU-2, ROUGE-L and
METEOR. The WebNLG BART-Large (+) row is the original study's own reimplementation,
not the AGENDA literature row. The study gives mixed evidence on short
descriptions rather than a uniform win.

### Decoding feedback on AGENDA

| Inference variant | BLEU-4 | CS |
|---|---:|---:|
| No copying | 17.04 | 0.788 |
| Forward copying only | 17.16 | 0.806 |
| Forward copying + B mask | 17.32 | 0.820 |
| Backward copying only | 15.78 | 0.738 |
| Full BiDF-MTF | 17.63 | 0.836 |

Auxiliary training is retained in this comparison. Backward predictions work as
corrections to forward copying; replacing it with backward copying alone is
weaker. See the full [space and auxiliary-task ablations](docs/EXPERIMENTS.md).

## Data and implementation

| Dataset | Train / development / test | Mean entities | Mean reference words |
|---|---:|---:|---:|
| AGENDA | 38,720 / 1,000 / 1,000 | 12.4 | 140.3 |
| WebNLG | 18,102 / 872 / 971 | 4.0 | 24.2 |

These are the processed splits in the original study. Exact releases,
preprocessing hashes and evaluation signatures are not available. The repository
contains a compact PyTorch implementation and a 48-example synthetic dataset,
not downloaded benchmark data, original checkpoints or a complete benchmark
evaluation pipeline. [Implementation details](DEVIATIONS.md) enumerate the
relation-score, copy-attention, alignment, vocabulary and decoding differences.

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest tests -q

# A training/generation smoke run on synthetic data
.venv/bin/python -m bidf_mtf.train \
  --data data/toy.jsonl --output-dir runs/toy --epochs 30
.venv/bin/python -m bidf_mtf.generate \
  --checkpoint runs/toy/checkpoint.pt --data data/toy.jsonl --index 0
```

The tests exercise normalization, duplicate-word copy accumulation, prefix
isolation, parameter sharing, padding, label alignment and masked-copy fallback.
The toy run checks optimization and generation on a small training set; it is
not held-out or benchmark evidence. To reproduce the paper's performance, a
benchmark pipeline and the original settings must first be established.

### Input format

```json
{"id":"example","title":["graph","generation"],"entities":[["event","model"],["error","score"]],"triples":[[0,"RELATED-TO",1]],"text":["event","model","improves","error","score","."]}
```

Each JSONL record contains tokenized entities/text and triples
`[head_entity_index, relation, tail_entity_index]`. In the reference implementation,
A/B use exact contiguous surface matches by default; C is a next-token surface
hit. Partial names, aliases and pronouns remain alignment limitations. Auxiliary
text features are detached by default; `--aux-full-gradient` enables the alternate
route. Full-copy masking falls back to the normalized forward distribution.

## Limitations and sources

The reported study has no multi-seed uncertainty estimate, matched coverage
baseline, relation-level factuality measurement or decoding-cost comparison.
AGENDA and WebNLG differ in domain and structure as well as length, so their
contrast does not isolate length. The copy mask does not constrain the vocabulary
branch or guarantee factual correctness.

The paper derives from Zhenkun Lin's 2021 M.Eng. study. Its original Tables 5-5–5-9
are mapped to the [experiment record](evidence/thesis-results.json) and
[reported configuration](evidence/thesis-hyperparameters.json). AGENDA originates
in [Koncel-Kedziorski et al.](https://aclanthology.org/N19-1238/); the pretrained
reference is from [Ribeiro et al.](https://aclanthology.org/2021.nlp4convai-1.20/).
See the paper for the full bibliography.

## License

The current [LICENSE](LICENSE) reserves all rights. An open-source license has
not yet been selected; public source visibility alone would not grant reuse rights.
