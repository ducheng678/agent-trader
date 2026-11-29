# rag-knowledge-v1 (rag-memory suite, knowledge corpus)

40 queries against the AGT-08 knowledge corpus (`knowledge/`), each with a
request time (`as_of`) and the labelled relevant document ids. Six cases must
be refused ("no supporting document"): four off-topic questions and two asked
before the relevant documents' `as_of` (point in time).

Every label is a **model draft** (`label_status: draft`). The numbers are
retrieval diagnostics; they never count towards a release gate.

```bash
python scripts/evals/rag_knowledge.py            # table
python scripts/evals/rag_knowledge.py --check    # enforce manifest floors
```

Metrics: Recall@5 and MRR over answerable cases (a document counts when any
of its chunks is returned), refusal accuracy and false-support count over the
must-refuse cases.

Results at commit time (draft labels):

| system | Recall@5 | MRR | refusal accuracy | false support |
|---|---|---|---|---|
| legacy-exact-token (before) | 0.3382 | 0.3529 | 1.0 | 0 |
| bm25 | 0.9853 | 0.9706 | 1.0 | 0 |
| vector | 0.9853 | 0.9706 | 1.0 | 0 |
| hybrid-no-rerank | 0.9853 | 0.9265 | 1.0 | 0 |
| hybrid-rerank (after) | 0.9853 | 0.9706 | 1.0 | 0 |

The cases were written by the same author as the corpus, so they overstate
real-world recall; human-written queries are the next step.
