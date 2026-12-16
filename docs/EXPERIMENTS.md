# Experiments

## Experimental record

The tables below report the original BiDF-MTF study, not runs of the compact code
in this repository. Source: Zhenkun Lin's 2021 M.Eng. thesis, Tables 5-5–5-9
(PDF pp.67–71 / printed pp.55–59), also presented in `paper/main.pdf`, Tables 2–6.
The [JSON record](../evidence/thesis-results.json) preserves all recorded rows and columns.
Original checkpoints, generated predictions, seeds and evaluator logs are not
available. The present code supplies a synthetic training/generation path; there
is no complete AGENDA/WebNLG preprocessing and evaluation pipeline here.

## Data and settings

| Dataset | Train | Development | Test | Mean entities | Mean reference words | Post-BPE vocabulary |
|---|---:|---:|---:|---:|---:|---:|
| AGENDA | 38,720 | 1,000 | 1,000 | 12.4 | 140.3 | 19,941 |
| WebNLG | 18,102 | 872 | 971 | 4.0 | 24.2 | 1,948 |

Post-BPE vocabularies 19,941/1,948 are reported in section5.1.2's preprocessing
prose; Table5-1 itself lists raw vocabularies24,100/2,100. These source locations
are distinct.

AGENDA pairs scientific concept graphs/titles with abstracts; WebNLG pairs RDF
triples with descriptions. Counts refer to the processed study data, not every
benchmark release. Exact WebNLG release/seen-unseen composition, preprocessing
hashes, multi-reference handling and metric signatures are not retained.

| Setting | AGENDA | WebNLG |
|---|---|---|
| Encoder / decoder depths | 6 / 6 | 4 / 2 |
| Graph / text widths | 448 / 512 | 256 / 256 |
| FFN width | 2,048 | 1,024 |
| Internal / global / graph heads | 3 / 5 / 8 | 1 / 3 / 4 |
| Decoder heads | 8 | 4 |
| Epochs | 30 | 15 |
| Dropout | 0.3 | 0.4 |
| MTF warmup (reported length; unit unverified) | 16,000 | 8,000 |
| Beam size / output limit | 5 / 430 | 3 / 100 |

Warmup units are not certified: the original prose uses a rounds/epochs term,
while the schedule is warmup/Noam; the actual step convention needs the original
configuration. The values are not verified epoch counts or a constant Adam rate.

Adam moments 0.9/0.98, Noam factor 0.5, label smoothing 0.1, and MTF batch24 were
reported. BiDF-MTF used batch16, gradient accumulation4, auxiliary weight0.15,
auxiliary warmup15,000, backward weight0.4 and keep threshold0.5. The backward
roles used the forward module depths. Auxiliary gradients did not update the
text-side features. AGENDA sampled prefixes were capped at200 tokens.
See [configuration record](../evidence/thesis-hyperparameters.json) for recorded
values and unresolved projection/scheduler interfaces.

## Metrics and baseline provenance

BLEU-4, ROUGE-L and METEOR are lexical measures. CS is **entity mention recall**,
not a relation-generation/factuality score. Exact entity matching and corpus
aggregation are incompletely documented. There is no significance test,
relation-level evaluation or latency comparison.

`+` denotes reimplementation in the original study; `*` denotes literature value.
Other rows retain their original unmarked status. The AGENDA BART row is
[plain BART-large in Ribeiro et al., Table3](https://aclanthology.org/2021.nlp4convai-1.20/),
without LMA/STA (23.65 BLEU/25.19 METEOR); it is not the STA variant
(25.66/25.74). Cross-paper rows are references, not harmonized reruns.

## Main comparisons

### AGENDA — original Table5-5 / paper Table2

| Model | BLEU-4 | ROUGE-L | METEOR | CS |
|---|---:|---:|---:|---:|
| Entity-Seq2seq | 8.84 | 26.06 | 14.91 | 0.383 |
| Graph2seq | 11.53 | 24.36 | 17.24 | 0.532 |
| GPT-2-Graph2seq | 12.23 | 27.66 | 17.61 | 0.513 |
| Transformer | 14.03 | 27.35 | 19.12 | 0.578 |
| Graph Transformer+ | 15.30 | 27.09 | 20.13 | 0.610 |
| MTF | 16.62 | 29.45 | 21.10 | 0.726 |
| BiDF-MTF | 17.63 | 30.81 | 22.87 | 0.836 |
| ReWriter* | 1.05 | — | 8.38 | — |
| BART-Large* | 23.65 | — | 25.19 | — |

BiDF-MTF minus MTF: **+1.01 BLEU-4, +1.36 ROUGE-L, +1.77 METEOR,
+0.110 CS (11.0 percentage points)**. The entity-recall gain is not evidence that
all additional mentions express correct relations. The BART reference remains
higher on its reported lexical metrics.

### WebNLG — original Table5-6 / paper Table3

| Model | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | METEOR |
|---|---:|---:|---:|---:|---:|
| Entity-Seq2seq | 73.70 | 61.49 | 44.67 | 67.38 | 35.30 |
| Graph2seq | 76.68 | 66.73 | 51.06 | 66.18 | 36.86 |
| Transformer | 82.58 | 73.64 | 58.69 | 71.17 | 41.07 |
| MTF | 85.17 | 76.38 | 61.39 | 73.26 | 43.21 |
| BiDF-MTF | 84.68 | 76.14 | 61.56 | 72.97 | 42.91 |
| BART-Large+ | 89.16 | 79.86 | 63.46 | 73.86 | 45.49 |
| GTR-LSTM* | — | — | 54.00 | — | 37.30 |

BiDF-MTF minus MTF: **+0.17 BLEU-4**, with **−0.49 BLEU-1 / −0.24 BLEU-2 /
−0.29 ROUGE-L / −0.30 METEOR**. The BART-Large+ row here is the original study's
reimplementation, unlike AGENDA's literature row.
The BART BLEU-4 difference is **1.90**, correcting the original prose's0.19.
WebNLG does not support a uniform improvement. Domain, graph structure and length
all differ from AGENDA, so the contrast does not isolate a long-text effect.

## Ablations on AGENDA

### Interaction spaces — original Table5-7 / paper Table4

| Variant | BLEU-4 | ROUGE-L | METEOR | CS |
|---|---:|---:|---:|---:|
| Internal only | 11.36 | 27.31 | 17.11 | 0.470 |
| Global only | 13.27 | 28.58 | 18.66 | 0.638 |
| Graph only | 13.99 | 29.10 | 19.52 | 0.650 |
| Graph + internal | 15.85 | 29.65 | 20.93 | 0.716 |
| Graph + global | 14.66 | 30.25 | 20.07 | 0.675 |
| All spaces (MTF) | 16.62 | 29.45 | 21.10 | 0.726 |

Head allocations change across variants. The table supports the combined
architecture's measured performance, not a same-capacity causal comparison.

### Auxiliary tasks, copying disabled — original Table5-8 / paper Table5

| Variant | BLEU-4 | ROUGE-L | METEOR | CS |
|---|---:|---:|---:|---:|
| A + B + C | 17.04 | 30.56 | 22.14 | 0.788 |
| Without A | 16.79 | 30.93 | 21.98 | 0.783 |
| Without B | 16.68 | 30.72 | 21.84 | 0.777 |
| Without C | 16.93 | 30.75 | 22.30 | 0.809 |

All heads do not improve every metric: removing C raises CS/METEOR. These runs
remove a training loss term; they are distinct from decoding feedback ablations.

### Copy feedback, auxiliary training retained — original Table5-9 / paper Table6

| Variant | BLEU-4 | ROUGE-L | METEOR | CS |
|---|---:|---:|---:|---:|
| No copying | 17.04 | 30.56 | 22.14 | 0.788 |
| Forward copying | 17.16 | 30.76 | 22.37 | 0.806 |
| Forward copying + B mask | 17.32 | 30.74 | 22.53 | 0.820 |
| Backward copying only | 15.78 | 30.48 | 21.12 | 0.738 |
| Full BiDF-MTF | 17.63 | 30.81 | 22.87 | 0.836 |

Feedback augments forward copying in these reported comparisons. It is not a
substitute: backward copying alone is weaker. A/B/C training contribution cannot
be isolated by subtracting scores across the two differently configured tables.

## Running the supplied implementation

See [README quick start](../README.md#quick-start). Tests and toy training are
engineering checks, not remeasurements of the tables above. The code uses compact
relation scoring, dot-product copy attention, a closed vocabulary and greedy
decoding. It lacks full relation-specific value matrices, BPE/Noam/beam search
and a benchmark evaluator. The source equation's post-softmax mask is completed
with explicit normalization and all-masked fallback in this implementation;
that completion is not certified as the historical execution.

A benchmark reproduction must first specify dataset release/splits, preprocessing
and mention alignment, exact architecture and optimization, checkpoint selection,
decoding and metric signatures, and save predictions plus seeds/logs. No command
in this repository currently claims to perform that complete reproduction.
