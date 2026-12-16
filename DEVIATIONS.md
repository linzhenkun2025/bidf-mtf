# Implementation deviations from the thesis

This document lists where the compact reference implementation deliberately
departs from the thesis description, and where it follows it. The reference is
a clean-room implementation from the thesis text; the original code/weights were
not available.

## Faithfully followed

- **Two flows.** Forward generation flow (GraphTransformer encoder →
  TextTransformer decoder) and reverse understanding flow (TextTransformer
  encoder → GraphTransformer decoder), with the cross sublayer bypassed in the
  encoder role and used in the decoder role (eqs. 4-19 … 4-33).
- **Three-space IEG attention.** Internal `I` (same span), external `E` (all
  valid nodes), graph `G` (triple neighbours + inverse edges + self-loops),
  concatenated and projected (eqs. 4-7 … 4-14).
- **Shared stacks.** One `graph_layers` and one `text_layers` ModuleList are
  reused by both flows.
- **Token-level copy.** Copy is over graph word nodes; node probabilities are
  scattered into the shared vocabulary with `scatter_add` so repeated surface
  words sum.
- **Auxiliary labels A/B/C.** Default `span` mode: A = contiguous entity
  surface span in the prefix, B = contiguous span in the future tail, C = next
  token hits the entity surface. C is a next-token entity hit, **not** a
  relation classification label. B is an existence flag and allows repeated
  mentions. A weaker `token` any-hit variant is available for diagnostics.
- **Inference fusion.** `softmax(β·α_back + α_forward) ⊙ M_mask`, β = 0.4,
  B-probability threshold 0.5 (eq. 4-36); copy/vocab gate mixture (eq. 4-37).
- **Static graph encoding cache**; reverse flow sees the prefix only (causal, no
  future leakage).
- **Objective.** `L = L_gen + λ·L_aux`, λ = 0.15; generation NLL (eq. 3-17),
  auxiliary BCE over three heads (eq. 4-34).

## Deliberate deviations

| # | Thesis | This implementation | Reason |
|---|--------|--------------------|--------|
| 1 | AGENDA: d_model 512, graph hidden 448, FFN 2048, 6 layers; WebNLG: 256, FFN 1024, 4/2 layers; heads I/E/G = 3/5/8 or 1/3/4 | Toy defaults: d_model 64, FFN 128, 2/2 layers, 2 heads per branch | CPU toy smoke run; dimensions are CLI/configurable |
| 2 | GAT branch uses a full per-relation matrix `W_r` on messages (eq. 4-13) | Shared value transform + per-relation attention bias; weighted bilinear q*k score instead of concatenation GAT; no per-relation value matrix | Compactness and parameter budget; relation still conditions attention |
| 3 | Beam search, beam 5 (AGENDA) / 3 (WebNLG), length penalty 1, length caps 430 / 100 | Greedy decoding only | Toy reference; beam search is a future extension |
| 4 | Aux loss does not update the decoder/text side under GPU memory pressure; gradient accumulation ×4 | Default `aux_detach_text=True` reproduces this; `--aux-full-gradient` enables gradients into the shared TextTransformer; accumulable via `--grad-accum-steps` | Keep the original default visible, expose the alternative explicitly |
| 5 | Reverse fragment sampled randomly; cap 200 tokens (AGENDA), uncapped (WebNLG) | Random prefix boundary per record, `--max-prefix-len` cap | Same behavior in miniature |
| 6 | subword-nmt BPE; shared vocab 19 941 (AGENDA) / 1 948 (WebNLG) | Whitespace tokens; small closed toy vocab | No BPE dependency in the toy pipeline |
| 7 | When flow depths differ, only the shared low layers are shared (footnote on p. 38) | All graph/text layers are shared between flows | Simplest defensible sharing scheme |
| 8 | Copy attention uses additive attention scores (background table 2-2) | Dot-product copy scores | Simpler, numerically stable; additive is a drop-in replacement |
| 9 | Optimizer Adam with Noam warmup/decay, special LR 0.5, β = 0.9/0.98; label smoothing 0.1; dropout 0.3/0.4 | Plain Adam, LR 1e-3; label smoothing not implemented in the CLI/loss (a helper argument is unused); dropout 0.1 | Toy training; schedule and smoothing remain unimplemented |
| 10 | Aux prediction per entity node | Word-node representations pooled (mean) to one entity vector before the A/B/C heads | Word-level graph; span pooling makes the A/B/C targets well defined |
| 11 | Full-mask copy behavior not specified | If every copy node is masked, fall back to forward copy over all valid nodes and renormalize; never emit an all-zero/un-normalizable distribution | Numerical safety; covered by `test_mask_fallback.py` |
| 12 | AGENDA / WebNLG experiments with BLEU, METEOR, ROUGE, CS | Synthetic toy dataset only; no benchmark numbers included | Round scope: code path and properties, not dataset reproduction |
| 13 | Entity mention judged at entity level | Default contiguous `span` match; `token` mode keeps any-surface-token hits as an explicit weaker variant (`--label-mode token`) | Span semantics match the thesis; token mode isolates the token-aligned diagnostic |

## Integrated acceptance repairs

- Teacher-forcing input is exactly `[BOS] + reference`, so EOS prediction observes the last reference token.
- B's future region includes the next token `y[k:]`; excluding it would contradict the keep mask when an entity is about to be emitted.
- Copy fusion implements documented probability-space addition, not log-product fusion; the correction is normalized over valid entity-word positions.
- Title tokens remain encoder/decoder attention memory, but are not copy candidates. All-mask fallback considers only valid entity-copy positions.
- Incomplete final gradient accumulation groups are stepped with their actual group size, not discarded across epochs.
- Unknown tokens do not shorten a full entity span into a false match.
- Default entity A/B matching is a reconstruction choice; C is next-token any-surface hit and does not mean complete entity-start detection. Exact B at an inside-entity boundary remains an alignment limitation.

## Open items (not implemented in this round)

- Beam search and length penalties.
- BPE/subword vocabulary.
- Noam warmup/decay schedule and label smoothing wiring into the CLI.
- Per-relation value matrices `W_r`.
- Training/evaluation on AGENDA or WebNLG.
