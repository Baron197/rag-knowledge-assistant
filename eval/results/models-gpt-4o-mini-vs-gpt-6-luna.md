# gpt-4o-mini vs gpt-6-luna

Same 28 questions, 7 follow-up conversations, corpus, prompts, `text-embedding-3-small`
embeddings and k=4. `gpt-4o-mini` ran on 2026-10-29 ([vector](eval-20261029T030407Z.md),
[hybrid](eval-20261029T030606Z.md)), `gpt-6-luna` on 2026-12-25 with reasoning effort `none`
([vector](eval-20261225T033603Z.md), [hybrid](eval-20261225T033600Z.md)).

| | vector: 4o-mini | vector: 6-luna | hybrid: 4o-mini | hybrid: 6-luna |
|---|---|---|---|---|
| Context recall@k | 1.000 | 1.000 | 1.000 | 1.000 |
| Recall@1 | 1.000 | 1.000 | 0.957 | 0.957 |
| MRR | 1.000 | 1.000 | 0.978 | 0.978 |
| Refusal accuracy | 1.000 | 1.000 | 1.000 | 1.000 |
| Follow-ups with history, Recall@1 | 0.857 | 1.000 | 0.857 | 1.000 |
| Follow-ups with history, MRR | 0.929 | 1.000 | 0.929 | 1.000 |
| Ragas faithfulness \* | 0.955 | 1.000 | 0.970 | 1.000 |
| Ragas answer_relevancy \* | 0.917 | 0.926 | 0.964 | 0.930 |
| Ragas context_precision \* | 0.964 | 0.993 | 0.975 | 0.978 |
| Ragas context_recall \* | 1.000 | 1.000 | 1.000 | 1.000 |
| Avg words per answer | 30.8 | 23.4 | 31.6 | 23.0 |
| Avg cost / query | $0.000232 | $0.000157 | $0.000232 | $0.000156 |
| Avg latency / query | 1787 ms | 1414 ms | 1464 ms | 1491 ms |

\* Each Ragas column was judged by its own model, so these rows mix two changes: the
answers and the judge. Context precision and recall do not depend on the answers at all.

## Same judge for both

To separate the two, the saved `gpt-4o-mini` answers were scored again by `gpt-6-luna`
(vector mode):

| Vector mode, both judged by `gpt-6-luna` | 4o-mini answers | 6-luna answers |
|---|---|---|
| Ragas faithfulness | 0.989 | 1.000 |
| Ragas answer_relevancy | 0.945 | 0.926 |

As a check that this judge is not simply generous, it also scored three deliberately wrong
answers: all three got faithfulness 0.

## Reading

- **Quality is a tie.** With one judge, both models score within about 0.02 of each other.
  On 23 answerable questions that is noise, not a ranking.
- **Cost drops by about a third**, from cheaper tokens and shorter answers.
- **Retrieval is identical** for single questions: it depends on the embeddings, not the
  chat model. The follow-up gain is one question: *"What happens if I go over it?"* moved from rank 2 to rank 1,
because the new model worded the standalone question differently.
- Latency is about the same; the runs were two months apart, so small gaps mean nothing.
