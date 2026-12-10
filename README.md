# Course Notes Q&A

I built this for IEOR 4570 to look up answers across lectures and open the slides used in the answer.

[Open the app](https://course-notes-qa-896481216161.us-central1.run.app/) and sign in with a Columbia Google account. The app uses 16 lecture decks.

## Try it

- Click **Explain tool calling**, then **Ask the materials**. Open a source link to see the original PDF page.
- Click **Connect two lectures** to ask about tool schemas and KV Cache. Uncheck **Kv Cache** and run the same question to try the source filter.
- Click **Test a missing answer** to see what happens when you ask for a personal grade.

Expand **See how the agent checked this** to see its searches and the pages it read.

## How it works

The agent breaks a question into parts and uses hybrid search to find slides by meaning and keywords. It reads the matching pages before answering. The structured output gives each part its own sources or a reason the information is missing. The server checks each quote against the pages the agent read.

The search uses slide text, so it can miss details in diagrams. Questions and retrieved excerpts go to Gemini through Vertex AI.

## Evaluation

On 12 fixed questions, a second model scored 11/12 full passes for the agent and 7/12 for one-pass RAG. The agent took longer and used more model tokens. [Results and test setup](evals/REPORT.md#measurements)

## Run locally

You need Python 3.12+, `uv`, and `gcloud`. Sign in to `gcloud` with access to the private course corpus and set up Application Default Credentials for Vertex AI.

```sh
uv sync --frozen
uv run python scripts/prepare_corpus.py
uv run uvicorn app:app --port 8018
```

Run tests with `uv run pytest tests -q` after setting up the corpus. The Cloud Run build uses [cloudbuild.yaml](cloudbuild.yaml).
