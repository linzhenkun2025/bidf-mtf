# Response to independent review, round 1

The revised manuscript was rebuilt as a 15-page paper (7 original figures, 6 tables), with no TeX warnings. All benchmark values remain historical; no benchmark was rerun.

| Review item | Action |
|---|---|
| R1-C1 GPT-2 baseline | Replaced garbled sentence with the pretrained 117M GPT-2 decoder and retained Graph2seq copy mechanism. |
| R1-C2 references | Ribeiro and JointGT now use the formal Anthology URLs, venues and page ranges. |
| R1-C3 author/rights | Still an author gate, not fabricated. Publication notes and metadata explicitly retain name/list/affiliation/contact/rights/license consent gates. An institution/email is not invented merely to fill the title page. No external arXiv submission performed. |
| R1-M1 narrative | Related Work substantially rewritten, Method stripped of artwork/record caveats; baseline and hyperparameter prose states facts positively. One thesis-origin sentence retained in Introduction. Missing records/metric/config/fusion details consolidated in Sec4.3, scientific confounds in Sec6, code deviations in Appendix B. Abstract closes on the mechanism rather than a list of unresolved claims. |
| R1-M2 missing literature rows | Restored ReWriter* 1.05/8.38 and GTR-LSTM* 54.00/37.30 after checking original PDF67-68. Marked literature rows explicitly. |
| R1-M3 layout | Bibliography small with compact paragraph/list spacing; appendix floats changed from forced [p] full pages to smaller [!htbp] flows. PDF now15 pages, appendix intro shares MTF figure, space/forward share a page, backward shares reference-code notes. No sparse standalone reference tail. |
| R1-M4 figure Chinese labels | Kept exact original pixels as required. Added English keys in every relevant caption: forward/backward legend, graph/title/labels panels, I/G/E positions and original swap, beta/backward/forward/mask/fused copy labels. Source originals remain unchanged rather than replaced by generic drawings. |
| R1-M5 BART variant | Caption and Sec4.3 identify plain BART-large (no LMA/STA), Ribeiro Table3. |
| R1-M6 captions | Concise table captions use source table identifier and +/* row markers; global provenance is in Sec4.3. |
| R1-m1 English | Removed static-memory double negative. |
| R1-m2 fusion | Method and Appendix B now specify reference probability vectors summed then treated as softmax scores; historical fusion space unresolved in Sec4.3. |
| R1-m3 symbol fonts | Retained edge-set calligraphic E and external E subscript to match source diagram; neighborhood terms explicitly defined. |
| R1-m4 config | Added decoder heads8/4, MTF warmup16000/8000, subword-nmt0.3.6 and gradient detachment. |
| R1-m5 metadata | Title/abstract/comments now align with 15-page/7-figure/6-table paper. document validator will run after final manuscript. |
| R1-m6 unreferenced supplement images | Source ZIP generator only includes main.tex and actually referenced images; old source supplements remain project history, not bundle. |
| R1-m7 reference pages | Zhao checked official Anthology page:2481–2491; Chen AAAI original PDF downloaded from cdn.aaai.org/ojs/5747/5747-13-8972-1-10-20200513.pdf,8pages with first/last printed3438/3445,6author names correct. |
| R1-m8 raw vocab | Kept clearly named post-BPE row; raw vocabulary omitted as not needed for described model. |

## Still unresolved (not editorial defects repaired by fabrication)
Original configs/checkpoints/output/metric signatures are missing; entity pooling, multiword alignment, copy eligibility, fusion and scheduler interfaces cannot be certified against old execution. New code is distinct. No significance, faithfulness, latency or contemporary model benchmark is invented. These are explicit scientific/reproducibility limitations, not claims of successful reproduction. Human authorship/rights/account gates block actual public submission.
