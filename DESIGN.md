
User story
This idea comes from reviewing IEOR 4570 slides. I try to answer the question that involves tool calling and the KV cache. To understand why changing the tool definition will influence caching, I need to look at two different lectures. Additionally, I want to know how to assign the order of prompts. Finding the answer is half of the word becasue I need to find the proper slide to verify my answer. 
I develop a Q&A app around class PDF files. Students can choose lectures, ask some questions, and then click the page number in the answer to open the original PDF file. I hope the selection of answers can actually matter. For instance, if I remove “KV cache” from the choice. Although the app cannot answer the questions related to cache, I still can get the explanations of tool calling. 
## Design
There are a total of 16 lectures and a total of 612 pages. I will divide the text into 620 chunks, and then store the PDFs and index in private GCS storage. This app runs on Cloud Run and then through Vertex AI to call Gemini. Gemini will split the question into Part One to Part Four, then search the selected lectures and read the related pages. Finally produce the answer. These materials are read-only; students can see the searches and page reads in the interface.
I used the hybrid search method in RAG lectures. Some questions contain specific terms, and other questions describe a concept. But do not use the same word in the slide. From Tools and Harnesses, I use the structured output feature to give each part an independent answer, citations, or missing evidence. Additionally, I add a guardrail on the server: the citation must exist on a page the agent actually read, and that page must come from a selected lecture.
## Evaluation
During the development of this application, I prepared 24 questions. To compare, I selected 12 other questions and froze them before generating any answers. Half of the questions needed more than one lecture. I also made some mistakes and some questions that the slide cannot answer. 
In order to verify whether or not these extra searching steps are useful, I compare my agent with one-pass RAG. Both these two use Gemini 3.5 Flash-Lite, the same index, and the same citation checks. The main difference is that when my agent needs more information or must correct an answer, it can search again. I use Gemini 3.5 Flash to judge the answer without telling it which method produced it. It checks facts, whether all parts support citations, and how to deal with the missing info. A response must pass the format and citation check to count as a full pass. I include the requests that were not approved in the results.

| | Agent | One-pass RAG |
| --- | ---: | ---: |
| Full pass | 11/12 | 7/12 |
| Cross-lecture questions | 6/6 | 3/6 |
| Generation, retrieval, or validation errors | 1 | 4 |
| Average runtime | 6.17 s | 2.08 s |


The cross-lecture result is related to my initial problem. That agent passed verification of all six problems. But RAG only passed three. However, the processing speed is relatively slow. I checked  22 reference page numbers against the PDFs, but the reference answers are still silver labels and have not been fully reviewed for correctness by a person. 12 questions are still a small sample size as a test set. 
## Token cost
In the same round of running, this agent averaged 18,400 input tokens and 539 output tokens per question. Using the uncached [Vertex AI prices](https://cloud.google.com/model-garden/pricing) of $0.30 and $2.50 per million input and output tokens, respectively, I get an estimated cost of $0.006868 per question. One-pass RAG cost is 0.002156 dollars per question. The repeated model calls for planning, tool use, and corrections to give the explanation of the differences. These numbers only contain answer generation; they do not consider any cache discount and do not include embedding, indexing, hosting, storage, and grading.

## Metrics
If other students begin to use this app, I will check whether or not all quoted pages actually answer their questions first. In addition, when a lecture is removed, I will measure how many answerable parts survive. From the aspect of performance, I will track the 95% response time,  the proportion of requests returning 503, and the token cost per question. I already log runtime, model calls, retries, and token counts, so I can use those logs to see which questions are significantly slow or expensive.

## Risks
After testing the lecture filter, I find that removing KV cache will cause the agent to sometimes discard all three answers. Although tool calling lecture can still be used, I modified the logic. I check each part separately. The targeted tests went from 7/10 to 10/10. However, during the later live run, I met the same question again. It returned zero answers on the first attempt and one on the next, with a Tool Calling citation and explanations for the two missing parts. I still need to make this more consistent.
Otherwise, after two successful searches, I met a 503 error.  I added a limit on retries for temporary retrieval and model errors. When I simulated a timeout, the request finished on retry with the correct citations. I cannot confirm the reason for the first failure. 
There is judging mistake during another test. An answer said the information was missing, but its structured output marked the part as supported and gave a background citation. The judge passed it anyway.  I would like to spend more time checking these kinds of situations. Search is also limited to slide text, so diagrams can be missed.





