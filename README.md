# Course Notes Q&A

A study assistant for IEOR 4570. Connect ideas across lecture decks, get a separate explanation and PDF-page reference for each requested point, and inspect the search/read trail.

**[Open the deployed agent](https://course-notes-qa-896481216161.us-central1.run.app)** · Author: yt2979

Sign in with a Columbia Google account when prompted. The course library contains 16 lecture decks: 16 PDFs, 612 original pages, and 620 extracted passages. Setup and deployment guides are excluded. Source references use original PDF page numbers and link directly to the corresponding slide.

## Three tasks to try

Each task starts independently. Keep all course documents checked unless instructed otherwise. The grader should allow up to five minutes, although typical requests finish much sooner.

1. **Explain the agent loop.** Click **Explain tool calling**, then **Ask the materials**. Expect an explanation of the model requesting tools, the harness executing them, and returning results to the model. Under **Lecture references**, each source names the lecture file and its original PDF page. Click the reference to open the original PDF at that page. Supporting excerpts stay collapsed; citations to the same file and page share one reference. Expand **See how the agent checked this** to inspect search, read, and submission calls.
2. **Connect two lectures point by point.** Click **Connect two lectures**, then **Ask the materials**. The exact question is “Using Tool Calling and KV Cache, explain (1) how tool schemas enter the prompt, (2) why changing them affects cache reuse and cost, and (3) how to arrange a cache-friendly agent prompt.” Expect separate points for the schema, cache behavior, and prompt design, with a source chip on each supported point. Click a chip to open the named PDF at its original page. The final recommendation should connect evidence from both lectures. Uncheck only **Kv Cache** and ask again to try a partial answer. Expect the schema explanation with a Tool Calling page link and two points explaining that Kv Cache is outside the selection.
3. **Handle missing information.** Click **Test a missing answer**, then **Ask the materials**. The exact question is: “What is my exact final course grade for IEOR 4570?” Expect **Not established by the available evidence**, explaining that personal grade records are absent. It must not invent a numerical grade. For a partial answer, enter “Using Tool Calling, explain how a harness handles a tool request. Also, what exact final grade will I receive?” and ask again. Expect a supported harness explanation with its own PDF reference and a separate missing-grade point. To try source restrictions, keep only Tool Calling checked and ask the harness question alone; references must remain within that selection.

## Class concepts and implementation

| Menu group | Concept | Where it lives | Observable behavior |
| --- | --- | --- | --- |
| Tools and Harnesses | Structured output | `agent.py` tool schemas; `analysis.py` | The model declares 1–4 requested aspects and returns one supported or missing point per aspect. The server derives the overall status and per-point references. |
| Tools and Harnesses | Guardrails | `agent.py:run_agent`; `core.py:Corpus.read`, `validate_answer` | Allowlisted read-only tools, request-owned evidence, selected-scope restrictions, canonical reads and exact quote validation; repair feedback stays bounded. |
| RAG | Semantic RAG | `embeddings.py`, `retrieval.py`, `scripts/build_index.py` | Vertex text-embedding-005 vectors are searched with FAISS cosine similarity. |
| RAG | Hybrid search | `retrieval.py:HybridRetriever.search` | Dense and BM25 rankings are fused with reciprocal rank fusion; both streams respect selected scope. |
| RAG | Filesystem RAG | `scripts/build_corpus.py`, `core.py:Corpus.read` | The read tool opens canonical passage files inside an allowlisted course directory. |
| Evaluation | An offline eval suite | `evals/dataset.json`, `scripts/evaluate.py` | Silver examples have deterministic schema, source/read/quote, scope, and status checks. Development and frozen challenge runs are separated. |
| Evaluation | Model-as-a-judge with a reference and rubric | `scripts/judge.py`, `scripts/compare.py`, `evals/challenge-v1.json` | A different model grades blinded A/B answers against canonical pages and four criteria. Human semantic review remains pending. |

## How it works

The Gemini agent first plans the requested aspects, then chooses scoped searches and sources to read. A component can cite its own lecture; a connection point can require both. Explicitly named decks are binding evidence requirements, while model-inferred deck choices remain search hints that can be revised. The accepted aspects remain fixed so unresolved parts cannot disappear from the final submission. Submission is offered after an actual read (or a search with no results); source IDs are constrained to read evidence. Missing aspects explain whether evidence was not found, the source was not selected, or the retrieval budget was reached. Search combines dense and lexical retrieval. Request-local short source handles prevent transcription errors; canonical source IDs remain in the audit trace and final citations. The read tool supplies the full passage and selectable exact quotation spans. The web server adds each source filename and page URL from its trusted manifest; the model does not invent file links. The server resolves selected spans back to the canonical text before accepting a citation.

Each question owns its evidence state. There is no conversation memory. Runs are bounded by 20 model rounds, 20 tool calls, and 150 seconds. The web service allows two concurrent model runs, with a small per-instance hourly request cap. The default embedding transport retries temporary HTTP/network failures up to three client attempts using backoff and jitter, with a 30-second retry budget and 10-second per-attempt connect/read timeout. The remaining budget is passed to the authenticated transport and late responses are rejected; this does not guarantee exact wall-clock cancellation of an in-flight network call. Persistent failures retain safe status/category/attempt diagnostics in the trace and remain errors rather than being presented as proof that information is absent.

The agent retries a temporary answer-model failure once within the same model-call and time budgets. It honors the provider's retry delay and continues from the same plan and evidence. An exhausted model request reports the answer service separately from course search or a gap in the reference material.

When all named lectures are selected and the initial answer has citation gaps, the agent can check the unresolved points once more using pages already found by search. The comparison pass gives each required lecture a separate choice of exact quotations. The server verifies those choices and keeps previously supported points.

When a named lecture is excluded, the agent checks proposed answers against the original subquestions and selected passages in a separate model call. It can correct a mistaken source requirement on an independent point while keeping a point that needs the excluded lecture visible as a gap. The server accounts for every named lecture and verifies each retained citation against the passages it read. One bounded recheck can recover additional points from evidence already read.

The interface displays one card per requested point, its own lecture-file/page links, and explicit evidence gaps. Repeated citations to the same PDF page share one reference number. Optional supporting excerpts, tool inputs/results, request IDs, latency, and model token usage remain inspectable. Declared-point coverage is mechanical accounting, not a semantic accuracy score. This is a local audit trace; it is not a claim of OpenTelemetry/Langfuse integration.

## Run locally

Python 3.12+ and `uv` are required. Use Google Application Default Credentials with Vertex AI access to the configured project. No API keys are committed.

```sh
uv sync --frozen
# For the course owner / authorized build identity:
python3 scripts/prepare_corpus.py
uv run uvicorn app:app --host 127.0.0.1 --port 8018
```

`GOOGLE_CLOUD_PROJECT` defaults to `ieor-4570-f26-yt2979`; `GEMINI_MODEL` defaults to `vertex_ai/gemini-3.5-flash-lite`. Query embeddings use `text-embedding-005` in `us-central1`.

Course text, original lecture PDFs, and vectors are stored in a private versioned GCS artifact rather than this public repository. `corpus/artifact.json` pins its URI, SHA-256, and corpus version. Authorized builds download and verify it before building the image. To construct a separate corpus from locally owned PDFs:

```sh
uv run python scripts/build_corpus.py --help
uv run python scripts/build_index.py --help
```

## Validation and evaluation

```sh
uv run pytest tests -q
# Reproducible lexical baseline; no model/API calls:
uv run python scripts/evaluate.py --method bm25
# Real agent evaluation, explicitly incurs Vertex API usage:
uv run python scripts/evaluate.py --live --limit 5
uv run python scripts/evaluate.py --live --limit 24
```

Reports under `output/evals/` record the corpus/dataset versions, actual retrieval method, errors, outputs, tool traces, tokens, and timing. Failed runs count in the denominator. The default offline run disables paid query embeddings and evaluates BM25; it does not measure hybrid retrieval. Page recall uses unverified silver reference pages and can miss equally valid recap pages. Exact-quote validation proves text membership, not that every claim is correct or complete. `evals/human-review.csv` is the blank review worksheet; the project does not claim human-verified accuracy.

The original 24 cases were used during development, including prompt debugging; their stored labels have been changed to `dev`. They are not an untouched holdout. The new 12-case suite was authored separately from the implementation, its page anchors checked against original PDFs, and its bytes frozen before the implementation opened it. All cases remain AI-authored silver examples with `reference_verified: false`; the human-review worksheets are blank.

For the paired protocol and measurements, see [evaluation report](evals/REPORT.md) and [safe paired summary](evals/comparison-summary.json). For the historical frozen implementation (`1821847`, before the later retrieval reliability patch), model-judged end-to-end full pass was 11/12 for the iterative agent and 7/12 for ordinary RAG; the six cross-lecture cases were 6/6 versus 3/6. Mean method runtime was 6.17 versus 2.08 seconds, with approximately 3.19 times the estimated generation cost for the agent. The one shared retrieval failure remains failed in that original report. Later transport fixes, the observed judge false positive, and targeted answerability/source-dependency regressions are documented separately in [reliability follow-up](evals/RELIABILITY.md). These are small-sample silver/model-judged measurements, not human accuracy. The ordinary RAG baseline uses the full question unchanged, one hybrid top-six retrieval (prefiltered to explicitly named selected lectures when present), reads all returned passages, and makes exactly one generation call with no repair. Both methods use the same generator, corpus, quote choices, source-ID constraints, point validation, and 2,500-token output cap per generation call. The agent can make several scoped searches and repair invalid submissions. This comparison measures that combined system difference; it does not isolate planning alone.

```sh
# Reproduce the protocol explicitly; reusing this seen set is a regression, not a new holdout:
uv run python scripts/compare.py --dataset evals/challenge-v1.json --split all --live --judge --seed 4570 --output output/comparisons/seen-rerun.json --summary output/comparisons/seen-rerun-summary.json
```

Implementation hashes are saved before loading the dataset and checked after the run. The two method orders alternate; judge labels are randomly blinded A/B using the recorded seed. The judge uses a different model and checks facts, completeness, claim support from citations, and appropriate uncertainty against canonical reference/cited pages and selected scope. Generation and judge failures remain in the denominator. The full raw reports stay private under `output/`; public summaries omit answers, lecture text, and judge rationales. Re-running these questions after inspecting results is a regression check, not a new held-out experiment.

## Deployment

`Dockerfile` builds the locked Python environment. `cloudbuild.yaml` downloads the private course artifact, builds/pushes the image, and deploys `course-notes-qa` to Cloud Run in `us-central1` with IAP. The build identity reads the private corpus using its existing project permissions; runtime model calls use the Cloud Run service identity. `/health` reports the deployed corpus version and dense-index readiness.

## Limits and remaining submission items

An earlier hosted run rejected all three parts when only Kv Cache was excluded. The agent now checks proposed corrections to per-part source requirements. The [reliability follow-up](evals/RELIABILITY.md) records the reproduction and retest. Planning and evidence interpretation still depend on the model. Check the cited pages, particularly when a question is ambiguous about which parts require a named lecture.

Extraction is text-only: six pages have no extractable text, and diagrams/equations can lose layout or symbols. Retrieval can miss useful sources, and the model can misinterpret a valid quotation. Use the visible evidence when studying. Questions and retrieved excerpts are sent to Google Vertex AI; the app does not persist chat history.

The student-authored `DESIGN.md` and the live presentation or working-demo recording are separate submission deliverables.
