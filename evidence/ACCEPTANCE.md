# Integrated acceptance report

## Scope
Research reconstruction and code-path verification, **not** reproduction of AGENDA/WebNLG benchmark results. Historical results remain labeled `thesis-reported / not rerun`. No arXiv submission has been made. GitHub is private author-review staging.

## Final checks
- Fresh project-local Python 3.11 virtual environment installed successfully with pinned torch 2.15.0 / numpy 2.4.6 / pytest 9.2.0.
- Editable package install succeeded.
- **33 tests passed** in the final project environment (4.32 s).
- Real 30-epoch CPU toy training: generation NLL **3.098492 → 0.059190**, auxiliary BCE **0.644131 → 0.226770**, 272,388 parameters, 5.53 s.
- Toy training-set example generated `event model and error score help whisper detection .`, exactly matching that example's reference. Two inference fallback steps. This is a training-set smoke example, **not held-out quality or generalization evidence**.
- Chinese guide: 12 pages; English author-review paper: 9 pages; all pages have extractable text, no replacement glyphs or page-boundary overflow. Used figures and LaTeX source are self-contained. Remote arXiv compilation has not been tested.

## Repairs discovered in acceptance review
1. EOS teacher-forcing position had not seen the final reference token; corrected input to `[BOS] + full reference`.
2. B excluded the next token; corrected remaining reference to `y[k:]`, preventing contradictory future/next-entity labels.
3. Fusion code used a log-product while documentation specified probability-space addition; corrected and added a formula-equality test.
4. Title was treated as a copy candidate and could suppress all-mask fallback; now title remains attention memory but is excluded from copy. Fallback uses only valid entity-copy nodes.
5. Last incomplete gradient-accumulation groups were discarded; now stepped with actual group size.
6. Unknown tokens could shorten entity spans and produce false matches; corrected full-span matching.

## Retained limitations
- Graph branch is a compact weighted bilinear score with relation bias and shared V, **not** full per-relation W_r + concatenation GAT.
- Copy attention is dot-product rather than historical additive attention.
- Default A/B is contiguous entity-span matching; C is next-token any-surface hit. Inside-entity prefix boundaries, aliases, subwords and pronouns remain unresolved alignment limitations.
- Greedy decoding, closed toy vocabulary, plain Adam; no beam search, BPE, Noam scheduler or real dataset evaluation yet.
- Hard mask is not a factuality or no-repetition guarantee; vocabulary generation can still emit masked words.
- Original source code, model weights, predictions and logs were not recovered.
- Author list, advisor/coauthor consultation/consent, thesis/patent/institutional rights and code/paper licenses require human author review before public release.

## Evidence files
- `reproduction/reproduction_record.json`
- `reproduction/final-training-history.json`
- `evidence/document-validation.json`
- `evidence/thesis-results.json`
- `evidence/thesis-hyperparameters.json`
- `DEVIATIONS.md`
