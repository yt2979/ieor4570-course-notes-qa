# Frozen paired evaluation

This is an engineering evaluation report, separate from the student's DESIGN.md. Scores are from AI-authored silver references and a model judge; human semantic review remains pending.

## Protocol

The original 24 cases were used for development and are all labeled `dev`. The new 12-case challenge contains six cross-lecture cases, two single-lecture/paraphrase cases, two false-premise/ambiguity cases, one absent fact, and one supported-plus-missing case. A separate author checked all 22 reference anchors against original PDF pages across 15 decks. These checks confirm page locations, not expert-validated reference answers. The human-review worksheet remains blank.

Challenge bytes were frozen as SHA-256 `990eec8dfc813e02e79719e9f476b3d80a4225e3f90c0f9a8b37dc8ff16f1515`. Implementation commit `182184717534482dcae45861b076d1eccabbe15b` was committed before the implementation opened or generated answers for the new cases. The comparator records individual source-file hashes before loading the dataset and verifies they stay unchanged through the run. The new challenge was run once per method; development runs are not pooled into its results.

Both methods use Gemini 3.5 Flash Lite, the same hybrid FAISS/BM25 index, the same corpus version, top six passages per search, exact quote choices, source-ID constraints, and the same pointwise output validator. Both have a 2,500-token output cap per generation call; the agent can make multiple calls within its stated bounds.

- **Ordinary RAG:** search the full question unchanged once, with a deterministic prefilter to explicitly named selected lectures when present; read all returned passages; generate once; no repair.
- **Iterative agent:** plan 1–4 aspects, choose scoped queries and canonical reads, submit one supported or missing point for every aspect, and repair validation errors. Its upper bounds are 20 tool calls, 20 generation rounds, and 150 seconds. A point's declared required lectures must occur in its actual citations; inferred source targets are nonbinding search hints.

The shared seed is 4570. Execution order alternates between methods to reduce systematic order effects. Gemini 3.5 Flash judges randomly blinded A/B answers, using the question, frozen reference facts, and canonical reference/cited pages. The judge knows the effective selected scope; excluded reference pages are marked reference-only. It receives neither method names nor tool traces.

The four semantic criteria are factual correctness, every requested part addressed, citations supporting their associated claims, and appropriate uncertainty. **Model-judged end-to-end full pass** requires a successful generation, valid structured point/citation output, canonical source/read/quote/metadata/scope guards, and all four judge criteria. Historical expected-status matching is reported separately. All requested pairs, including generation failures and judge failures, remain in the denominator. Operational failures are not evidence that the course lacks an answer.

This protocol compares the combined retrieval-and-repair systems. It does not isolate a causal effect of planning. A one-pass model can produce a plausible raw answer that fails the shared citation or structure checks; that is an end-to-end failure here, rather than proof that every raw statement was factually wrong.

## Measurements

Results are written below from the completed frozen run. The machine-readable [paired summary](comparison-summary.json) contains per-case scores and file hashes; raw questions with outputs, lecture excerpts, full traces, and judge rationales remain private under `output/`.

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

All 12 blinded judgments completed, with zero judge errors. Seven cases passed for both methods, four passed only for the agent, none passed only for the baseline, and one failed for both. The agent had a 33.3 percentage-point higher full-pass rate in this run, with approximately 2.96 times the mean runtime and 3.19 times the estimated generation cost. This small sample is descriptive; it does not establish statistical superiority or human-rated accuracy.

The separate judge used 32,899 input and 9,255 output tokens, with estimated cost $0.132643. Cost estimates apply uncached standard prices checked on 2026-12-10: generator $0.30/$2.50 and judge $1.50/$9.00 per million input/output tokens. See [Vertex model pricing](https://cloud.google.com/model-garden/pricing). These estimates use reported tokens, not billing statements, and exclude query embeddings, indexing, Cloud Run/build/storage, cache discounts, and billing adjustments. Judge cost belongs to offline evaluation, not each deployed user request.

## Failure analysis and limits

- `challenge-cross-02`: ordinary RAG produced a session-storage part that declared both lecture sources but cited only one, so it failed the shared pointwise source guard. This is a validation failure, rather than a claim that every statement in the raw answer was wrong.
- `challenge-cross-04`: ordinary RAG marked an In Context Learning part missing but attached background citations and omitted its missing reason. It failed the same contract accepted outputs must satisfy.
- `challenge-cross-06`: ordinary RAG passed mechanical checks, but the judge rejected its query/index embedding-model consistency claim as insufficiently supported by the selected course citation. The agent passed all four criteria.
- `challenge-partial-01`: the agent answered the supported submission requirements and explicitly left the private deployment URL missing. Ordinary RAG omitted the missing reason and failed validation.
- `challenge-absent-01`: both methods failed during retrieval, before producing an accepted missing-information answer. This case stays failed. The exact two retrieval queries later succeeded in isolated diagnostic checks; the sanitized trace does not retain enough detail to assign the original cause more specifically. A retrieval error is not a successful abstention.

The accepted-citation precision of 1.0 for both methods measures canonical read/quote membership on accepted outputs only. It does not imply every answer was correct, nor erase failed cases. A literal quote can still be used for the wrong claim; the separate citation-support judgment can reject it. Reference-page recall also favors the broader iterative search (0.947 versus 0.886), while the baseline has higher page precision, MRR, and nDCG in this run. More searches can improve coverage while retrieving more irrelevant pages.

A separate public development demo connecting tool schemas and cache-aware prompt design needed 16 tool calls and 48.26 seconds locally. After excluding the KV Cache deck, another run correctly avoided that source but over-abstained on all three points, including the tool-schema component that could have been supported. The model can overbind named lectures to individual aspects and become too conservative. These development observations are not included in the 12-case scores. Latency can vary with the question, cold starts, and external model services.

All 24 development cases passed the deterministic guards with zero runtime errors after the implementation freeze; median local runtime was 4.60 seconds. Those cases were used while building the system and are explicitly not held out. See [development regression summary](results-summary.json). Neither this result nor the model judge replaces the pending human semantic review. No generation, retrieval, validation, or judge logic changed during that original frozen run. The later reliability patch at `ab4c24c` was made after inspecting these results, so its checks are recorded separately as seen-case regressions, not new held-out measurements. The historical counts and original failed case above remain unchanged. See [retrieval reliability](RELIABILITY.md).
