# External evaluation · aggregate results

Source release `v1.1-external-evaluated`, commit `026d6999a7fed4de96b1d8a1a2ff265f07925b9f`.

150 real source documents were frozen, with 135 indexed and 41,693 chunks. The external evaluation uses five public datasets, 70 frozen holdout questions and 140 paired A/B slots. A ran Dense Top-5. B added document scope checking and on-demand expansion to adjacent chunks. Both used the same generator, model settings and context budget. The published repository contains aggregate results and a separate synthetic replay corpus.

| Metric | A | B |
| --- | ---: | ---: |
| Complete tasks | 22/70 (31.43%) | 21/70 (30.00%) |
| Partial tasks | 5/70 | 5/70 |
| Complete among indexed and unambiguous tasks | 22/47 | 21/47 |
| File Recall@5 | 48/68 | 48/68 |
| Strict span recall in context | 10/39 | 10/39 |
| Context covers all core facts | 23/70 | 23/70 |
| Valid citation IDs and coordinates | 132/132 | 70/70 |
| Assessable citations with support | 68/129 | 59/67 |
| Correct clarifications among expected clarifications | 0/15 | 14/15 |
| Incorrect clarifications | 0/55 | 0/55 |
| Explicit refusals justified by available context | 21/22 | 21/23 |
| P50 / P95 end-to-end, seconds | 6.15 / 7.92 | 5.82 / 8.27 |

| Dataset | Holdout | Complete A / B | Partial A / B |
| --- | ---: | ---: | ---: |
| FinanceBench | 17 | 1 / 1 | 1 / 1 |
| CFQA | 18 | 6 / 6 | 1 / 1 |
| CUAD | 14 | 0 / 0 | 0 / 0 |
| MultiDoc2Dial | 10 | 8 / 8 | 2 / 2 |
| TechQA | 11 | 7 / 6 | 1 / 1 |

Completion requires supported answers to the original task. Clarifications never count as completion. File and strict-span recall use only questions with the corresponding annotations. Refusal quality here conditions on the evidence actually available. In the two frozen unanswerable cases, the contract identity was also ambiguous. Both B responses correctly asked for scope clarification.

The 14 correct clarifications prevented wrong-contract answers and saved 14 generation calls. One unspecified company was missed. Fewer wrong-scope citations increased the support rate while the number of supported citations decreased. In the four paired generation cases where context changed, the additional context did not fill the missing evidence. Other failures included encrypted originals, disconnected financial tables, same-name or adjacent-year confusion, and refusal despite sufficient evidence.

126 successful generations returned 171,157 tokens. Including one recorded network failure, 127 requests were attempted. The public-rate estimate for known usage was USD 0.022582. The initial failed attempt has unknown usage and cost. This is a single fixed comparison and does not measure Agentic Auto superiority or establish production accuracy.

## Source attribution

No external documents or annotated cases are redistributed. Use the upstream sources for permitted access. [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) · [CFQA](https://github.com/ygan/CFQA) · [CUAD](https://www.atticusprojectai.org/cuad/) · [MultiDoc2Dial](https://huggingface.co/datasets/IBM/multidoc2dial) · [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)
