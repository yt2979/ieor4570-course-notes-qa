# Agent evaluation

I used 24 questions while building the agent. I compared it with one-pass RAG on a separate set of 12 questions, including six that needed multiple lectures. The [test questions](challenge-v1.json) were [frozen](challenge-v1.freeze.json) before the run. The reference page numbers were checked against the slides.

## Setup

Both methods used Gemini 3.5 Flash Lite, the same course index and citation checks, and up to six passages per search. One-pass RAG searched once and wrote one answer. The agent could search by part, read more sources, and fix invalid answers.

Gemini 3.5 Flash graded the answers with the method names hidden. It checked the facts, coverage, citations, and how each answer handled missing evidence. A full pass required both the citation and format checks and a pass on all four judge criteria. Failed requests count in the scores.

## Measurements

| Measurement (12 pairs, failures included) | Iterative agent | Ordinary RAG |
| --- | ---: | ---: |
| Model-judged end-to-end full pass | 11/12 (91.7%) | 7/12 (58.3%) |
| Cross-lecture full pass | 6/6 | 3/6 |
| Generation/retrieval/validation errors | 1 | 4 |
| Mean total method runtime | 6.17 s | 2.08 s |
| Median total method runtime | 5.21 s | 2.20 s |
| Reported generation input tokens | 220,799 | 55,925 |
| Reported generation output tokens | 6,469 | 3,637 |
| Actual generation calls, including failed cases | 63 | 11 |
| Mean estimated generation cost | $0.006868 | $0.002156 |
| Total estimated generation cost | $0.082412 | $0.025870 |

On these questions the agent covered more parts and used about three times as much time and generation cost. The costs use the reported token counts and [Vertex AI prices](https://cloud.google.com/model-garden/pricing) on December 10, 2026. They cover answer generation. The judge, search embeddings, and hosting have separate costs.

## What I found

- Both methods stopped during retrieval on one question about an unavailable deployment setting. That question counts as a failure for both.
- Some one-pass answers covered too little or gave citations that didn't support the part they were attached to.
- A model can miss a mistake even when a quote is real. This was a small model-graded test with silver reference answers. Human review is still pending.

[Per-question results](comparison-summary.json) · [Development checks](results-summary.json) · [Follow-up tests](RELIABILITY.md)
