# Course Notes Q&A

## User story

The idea for this project came from reviewing the IEOR 4570 slides. One question I tried was about tool calling and the KV cache. To understand why changing a tool definition affects caching, I needed to look at two different lectures. I also wanted to know how I should order the prompt. Finding an answer was only half the work, since I still needed to find the right slides to check it.

I built a Q&A app around the course PDFs. A student can select lectures, ask a question, and click on the page numbers in the answer to open the original PDF. I wanted the lecture selection to matter. For instance, if I remove KV Cache from my selection, I should still get an explanation of tool calling, even if the app cannot answer the caching questions.

## Design

There are 16 lecture decks, with 612 pages in total. I indexed the text into 620 chunks and stored the PDFs and index in private GCS storage. The app runs on Cloud Run and calls Gemini through Vertex AI. Gemini first splits the question into one to four parts. It can then search the selected lectures and read the relevant pages before writing an answer. The materials are read-only, and students can see the searches and page reads in the interface.

I used hybrid search from the RAG lecture because some questions contain specific terms while others describe a concept without using the same words as the slides. From Tools and Harnesses, I used structured output to give each part its own answer, citations, or reason for missing evidence. I also added a guardrail on the server: the cited quote must exist on a page the agent actually read, and that page must come from a selected lecture.

## Evaluation

I had 24 questions that I used while developing the app. For the comparison, I set aside another 12 questions and froze them before generating any answers. Half of these questions needed more than one lecture. I also included questions with incorrect assumptions and questions that the slides could not fully answer.

I wanted to see whether the extra retrieval steps were actually useful, so I compared my agent with a one-pass RAG implementation. Both used Gemini 3.5 Flash-Lite, the same index, and the same citation checks. The main difference was that my agent could search again when it needed more information or had to fix an answer. I used Gemini 3.5 Flash to grade the answers without telling it which method produced them. It checked the facts, whether all parts were covered, whether the citations supported the answers, and how missing information was handled. To count as a full pass, a response also had to pass the format and citation checks. I kept failed requests in the results.

| | Agent | One-pass RAG |
| --- | ---: | ---: |
| Full pass | 11/12 | 7/12 |
| Cross-lecture questions | 6/6 | 3/6 |
| Generation, retrieval, or validation errors | 1 | 4 |
| Average runtime | 6.17 s | 2.08 s |

The cross-lecture results were the most relevant to my original problem. The agent got all six questions through the checks, while RAG got three. It was slower, though. I checked the 22 reference page numbers against the PDFs, but the reference answers are still silver labels and have not been fully reviewed for correctness by a person. Twelve questions is also a small test set.

See [REPORT.md](evals/REPORT.md) for the full comparison.

## Token cost

In the same run, the agent averaged 18,400 input tokens and 539 output tokens per question. Using the uncached [Vertex AI prices](https://cloud.google.com/model-garden/pricing) of $0.30 and $2.50 per million input and output tokens respectively, I get an estimated cost of $0.006868 per question. One-pass RAG cost $0.002156. The repeated model calls for planning, tool use, and corrections explain much of the difference. These numbers only cover answer generation, before any cache discounts, and exclude embeddings, indexing, hosting, storage, and grading.

## Metrics

If other students start using the app, I would first check whether the cited pages actually answer their questions. I would also measure how many answerable parts survive when a lecture is removed. For performance, I would track p95 response time, the proportion of requests returning 503, and the token cost per question. I already log runtime, model calls, retries, and token counts, so I can use those logs to see which questions are particularly slow or expensive.

## Risks

While testing the lecture filter, I found that removing KV Cache sometimes caused the agent to drop all three answers, even though the Tool Calling lecture was still available. I changed the logic to check each part separately. The targeted tests went from 7/10 to 10/10. I saw the same problem again in a later live run, however. It returned zero answers on the first attempt and one on the next, with a Tool Calling citation and explanations for the two missing parts. I still need to make this more consistent.

I also ran into a 503 after two successful searches. I added a limit on retries for temporary retrieval and model errors. When I simulated a timeout, the request finished on retry with the correct citations. I could not confirm the cause of the original failure.

There was a grading mistake in another test. An answer said the information was missing, but its structured output marked the part as supported and gave a background citation. The judge passed it anyway. I would like to spend more time manually checking these cases. Search is also limited to slide text, so diagrams can be missed.

See [RELIABILITY.md](evals/RELIABILITY.md) for the follow-up tests.
