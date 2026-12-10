# Retrieval reliability follow-up

The original frozen comparison measured implementation `1821847`, before this patch. Its 11/12 agent and 7/12 ordinary-RAG full-pass scores, six cross-lecture scores of 6/6 and 3/6, and shared retrieval failure remain unchanged in [the original report](REPORT.md). Later checks use already-inspected cases and are regression checks, not a new held-out benchmark.

## Diagnosis

The shared failed case stopped during retrieval: the agent made two generation calls before search failed, while ordinary RAG failed before generation. The old layers replaced underlying exceptions with generic messages, so the retained trace cannot establish the historical HTTP code or original cause. A targeted cloud-audit query found no recoverable error entry for the run interval. No claim is made that the original error was specifically 429.

Nine later boundary-instrumented requests (the two original queries plus a control, repeated three times) returned HTTP 200, one 768-dimensional vector, and six hybrid results each. The original question also completed end-to-end with `insufficient_information`, explaining that course materials do not establish the team's private deployed model configuration. This shows present recovery, not the historical cause.

## Changes in `ab4c24c`

- Retry transient 408/429/500/502/503/504 responses and timeout/connection failures, with exponential backoff and jitter, at most three client attempts.
- Keep a 30-second retry budget per embedding batch and a default 10-second connect/read timeout per attempt. Pass the remaining budget to the authenticated transport, honor numeric or HTTP-date Retry-After, and reject late responses. Synchronous HTTP/authentication calls are not guaranteed to be interrupted at an exact wall-clock deadline.
- Disable the default authenticated transport's hidden 401 replays. Normal pre-request credential refresh remains enabled. Permanent input/permission errors are not retried by the client.
- Preserve only a whitelisted error category, safe HTTP status, attempt count, and retryable flag through dense retrieval and both generation methods. Raw exception messages, credentials, questions, and response bodies are not added to public diagnostics or retry logs.
- Preserve failure semantics: persistent retrieval failures are errors, with no silent fallback presented as a missing-information answer. Recovered requests still use hybrid retrieval, selected-scope filtering, canonical reads, and exact quote guards.

Google's [quota troubleshooting guidance](https://docs.cloud.google.com/docs/quotas/troubleshoot) recommends exponential backoff with jitter for transient throttling. The particular attempt counts, budgets, and failure policy above are project choices.

## Verification

192 automated tests passed. New tests cover transient recovery, exhaustion, permanent errors, network failures, both Retry-After formats, budget consumption, late-success rejection, response cleanup, diagnostic sanitization, real authenticated-transport 401 behavior, and a 503-to-success integration retaining hybrid scope/read/quote guards. These use controlled failure injection; no claim is made that the external service can never fail.

The independent read-only review reproduced both hidden 401 replays and late-success acceptance before their fixes, then confirmed the corrections. Code for the follow-up was frozen at `ab4c24c` before rerunning the seen question set. Full raw diagnostics and outputs remain private under `output/`.

## Seen-case paired regression

The same twelve already-inspected cases were rerun once per method using the original shared corpus, model, output cap, seeded order and blinded judge. Frozen code hashes remained unchanged during this follow-up; all twelve judgments completed with zero judge errors. See [safe regression summary](retrieval-regression-summary.json).

| Regression measurement | Agent | Ordinary RAG |
| --- | ---: | ---: |
| Model-judge reported full pass (one known agent false positive) | 12/12 | 8/12 |
| Expected-status and deterministic source guards | 11/12 | 10/12 |
| Runtime/retrieval/validation errors | 0 | 2 |
| Original failed case, challenge-absent-01 | Retrieval recovered; status incorrectly answered | Correct missing-information answer |
| Mean method runtime | 8.03 s | 1.89 s |
| Mean estimated generation-only cost | $0.006019 | $0.002279 |

Both methods completed retrieval for the original failed case. The baseline correctly used `insufficient_information`. The agent text acknowledged missing information but incorrectly marked its point `supported`/`answered` and attached an unrelated background citation; the model judge failed to catch this contradiction. The deterministic expected-status check failed for that output, so the reported 12/12 model score is not evidence that all twelve outputs were correct. The baseline's two remaining errors occurred after generation, not during retrieval. The generation-only cost estimate uses the original report's same checked prices and exclusions. Stochastic generation and service timing can vary across runs; this follow-up does not isolate a causal quality or cost gain from the retry patch. In particular, 12/12 is the **judge-reported score on seen questions and includes a known false positive**, not new held-out accuracy, and it does not overwrite the original 11/12 score.

## Additional issue revealed by the follow-up

A subsequent engineering inspection found the missing-information status contradiction above despite all four model-judge booleans being true. This is a documented judge false positive, not a completed human review. The follow-up is not being relabeled or rescored to hide it. A separate answerability-status regression is being used to verify the correction, including supported negative facts and mixed supported/missing questions.

## Answerability and selected-source correction

The later generator guidance was strengthened without relaxing source guards: supported means the requested fact itself is established; saying the requested value is unavailable must produce a missing point with no background citations. Directly evidenced negative facts remain supported. Planning now states that globally named lectures belong across the union of aspects: an independent component uses its own lecture, while only a true connection needs both. Excluding a lecture should leave independent supported components intact.

A ten-run targeted development regression used three repeats of the unavailable private-configuration question, three repeats of the scoped Tool Calling/KV Cache demo with only Tool Calling selected, two supported negative-fact cases, one mixed supported/missing case, and one supported cross-lecture case. Before this guidance change, 7/10 passed the state/source checks: all three scoped runs over-abstained. After the change, 10/10 passed; every scoped run retained its first supported component using only selected-source citations, and every unknown configuration run had missing status with no citations. See [answerability regression summary](answerability-regression-summary.json).

These are repeated, previously seen development cases, not ten independent new questions or human-verified semantic accuracy. The paired regression table above belongs to the earlier reliability-only commit `ab4c24c`, before this answerability adjustment, and retains its documented judge false positive. The original frozen comparison still belongs to `1821847` and remains unchanged.

Answerability guidance implementation commit: `671409bc61bf3e3a4d06f58ef5ae5334ac0fef65`.

## Earlier hosted verification

Hosted revision `course-notes-qa-00007-g56` (runtime source `97b1497`, including answerability guidance `671409b`) was verified after deployment:

- The original failed configuration question returned a missing-information answer with no citations or service error: 31.33 seconds, five tool calls.
- The normal Tool Calling/KV Cache demo returned three supported points, with original-PDF references to Tool Calling page19 and KV Cache pages17–18: 11.02 seconds, eleven tool calls.
- A broader source-selection variant **still failed to preserve the independent component**: leaving fifteen decks selected and excluding only KV Cache yielded all three points missing, including the Tool Calling component (10.39 seconds, eleven tool calls).

This run exposed a fixed-plan problem. The agent had no way to correct a lecture requirement attached to an independent part. Two later local runs of the same question and selection exhausted their tool budgets on the old code, even after reading a Tool Calling passage.

## Scoped answer repair

The agent now separates the original subquestions from provisional lecture assignments. When a requested lecture is excluded, a separate model call checks supported points against the original question and the canonical passages the agent read. A well-supported independent point can shed an incorrectly assigned excluded lecture. A dependent point remains a gap. The server checks that the final plan still accounts for all named lectures and that each citation stays within the selected material. A single recheck using already-read evidence can recover more useful points. The agent retains the validated result if that recheck fails.

Three development reruns of the exact fifteen-deck filter all returned one supported schema explanation and two gaps for the excluded Kv Cache lecture. The supported answers linked to Tool Calling page 15 or 19. Selecting all sixteen decks again yielded three supported points. An isolated question about the Kv Cache lecture returned a gap with no citations when that deck was excluded. A question about schema changes and cache invalidation sometimes separated the documented effect on prompt text from the specific cache mechanism. It cited the former and left the latter unresolved.

The automated suite covers overassigned and omitted dependencies, invalid sibling proposals, quote and scope guards, and review timeouts. The scope check uses model judgment about what each part requires. These reruns check previously inspected behavior and leave the original frozen comparison scores intact.

## Answer model recovery

A later hosted run on revision `course-notes-qa-00009-tzm` returned HTTP 503 after 28.34 seconds with fifteen decks selected. Both course searches succeeded. The trace stopped before the agent read a passage or submitted an answer. The earlier exception handler discarded the underlying cause at the model boundary. The retained evidence locates the failure after retrieval and cannot establish the upstream exception type or HTTP code.

The live agent retries one temporary model failure within the original request deadline and the twenty-call model budget. It retries the same generation round with its existing tool results and respects a provider `Retry-After` value. The retry uses a copy of the original messages and tool schema so a failed SDK attempt cannot alter the next one. Permanent HTTP rejections and known local errors do not retry. A persistent model failure returns a service error with a run ID, safe category, numeric status when available, and attempt count. It leaves the answer status for actual evidence gaps. Model-call counts include failed attempts, while token counts reflect usage returned by the provider.

Regression checks injected a timeout immediately after retrieval on the real API path for the all-deck and fifteen-deck demo questions. Both requests resumed, returned the expected per-part statuses, and linked to the original PDFs. Automated tests also cover permanent provider responses, SDK-mapped retry delays, retry exhaustion and the time and call limits. These checks exercise a controlled failure and the same seen demo questions.

## Citation completion for comparisons

One all-deck demo request returned an HTTP 200 partial answer after it read Tool Calling page 14 and Kv Cache page 17. Both cross-lecture points initially cited only Kv Cache. The validator detected the omitted Tool Calling citations, but the model abandoned both points during repair even though the relevant pages had been found.

For a multi-lecture question with all named decks selected, one focused comparison pass can recover points whose required lectures already have search hits. It can read up to two more of those hits using the canonical read tool. Each candidate point has a separate quote choice for every required lecture. A repaired point still needs real read evidence and an answer based on the cited passages. The agent retains valid siblings and preserves the original validated result if the optional pass fails. It stays within the existing request budgets.

Replaying the failed search and read sequence with the live model recovered both unresolved points. The recovered response cited Tool Calling page 23 for its discussion of tool definitions as prompts and Kv Cache pages 17 and 18 for the linked explanations. This is a regression on a known request. The original frozen benchmark scores are recorded separately.
