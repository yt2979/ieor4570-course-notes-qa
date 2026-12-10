# Follow-up tests

I reran questions I had already seen after fixing retrieval and citation issues. The original 12-question scores are in the [evaluation report](REPORT.md).

## Retrieval

In the original comparison, both methods failed during search on the same question. I could run both searches later, but the old logs did not show why the first run failed. I added retries for short-lived network and service errors and kept the failure category in the trace.

| Follow-up on the same 12 questions | Agent | One-pass RAG |
| --- | ---: | ---: |
| Model-graded pass | 12/12 | 8/12 |
| Expected answer status and deterministic checks | 11/12 | 9/12 |
| Requests that failed | 0 | 2 |

The judge missed one agent error. The answer said the fact was missing, yet the agent marked it supported and attached a background citation. [Full follow-up results](retrieval-regression-summary.json)

## Selected lectures

When KV Cache was unchecked, the agent sometimes dropped the tool schema answer even though Tool Calling was still selected. I added a check that lets a part use its own lecture when the evidence supports it. The ten [targeted checks](answerability-regression-summary.json) went from 7/10 to 10/10 after the first change. The live demo can still vary. One later run with KV Cache unchecked returned 0/3, then returned 1/3 on retry.

## Model and citation checks

After a hosted request failed between searching and reading, I added one retry for temporary answer-model errors. Tests inject a timeout after search and check that the request can finish with the right sources.

A separate repair uses pages already found by search to check missing parts of a two-lecture answer. On the failed comparison example, it recovered the two missing parts with Tool Calling page 23 and KV Cache pages 17 and 18.
