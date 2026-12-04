# Corrective RAG — Cybersecurity Q&A

A CRAG-inspired implementation: adds a **retrieval-grading and self-correction loop** on top
of the same retrieve-then-generate backbone used in the sibling [naive-rag](../naive-rag)
implementation, so the two repos are a direct, controlled comparison of two distinct RAG
architectures on the same document collection.

## Approach

```
query --retrieve(k=5)--> grade each chunk (correct / ambiguous / incorrect)
  --if nothing graded "correct"--> rewrite query --> retrieve again
  --generate only from chunks that passed grading-->
answer (or "I don't know" if nothing ever passed)
```

This follows the architecture of **Corrective Retrieval-Augmented Generation** (Yan et al.,
2024): a lightweight evaluator judges retrieval quality *before* generation, rather than
trusting retrieval blindly the way naive-rag does.

1. **Document collection and chunking** — identical to naive-rag (`docs/`, `ingest.py`),
   so the comparison between the two architectures isn't confounded by different data.
2. **Retrieval** (`retrieve.py`) — the same dense cosine-similarity search as naive-rag, but
   returns 5 candidates instead of 3, since grading is expected to discard some of them.
3. **Grading** (`grade.py`) — the architectural addition. The CRAG paper trains a small T5
   model as a dedicated evaluator; this implementation replaces that with a transparent
   heuristic (embedding similarity plus lexical keyword overlap) that keeps the same
   three-way contract — `correct` / `ambiguous` / `incorrect` — so a trained classifier
   could be dropped in later without touching the pipeline. This simplification is
   documented in code, not hidden.
4. **Correction** (`rewrite.py`, used from `pipeline.py`) — if nothing graded `correct`,
   the query is stripped to its bare keywords and retrieval is retried with a wider `k`.
   The CRAG paper falls back to a live web search at this point; this implementation has no
   web search available, since the assignment's document collection is closed, so
   "correction" here means recovering a bad retrieval through query rewriting rather than
   reaching outside the corpus.
5. **Generation** (`pipeline.py`) — only chunks that survived grading (or the corrected
   retry) are placed in the prompt. If nothing ever passes, the pipeline answers
   "I don't know" instead of generating from irrelevant context, which is the behaviour
   naive-rag cannot guarantee.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Same two local models as naive-rag (`all-MiniLM-L6-v2`, `flan-t5-small`), downloaded once on
first run. No API key, no GPU required.

## Dependencies

`numpy`, `sentence-transformers`, `transformers`, `torch` — pinned in `requirements.txt`.

## Execution

```sh
python ingest.py
python pipeline.py --trace "What is phishing?"     # shows retrieval + grading + decision
python pipeline.py "What is the capital of France?" # out-of-corpus: watch it decline, not guess
python test_pipeline.py                             # self-check
```

Example trace on an in-corpus question — everything grades `correct` on the first pass, so
no correction fires:

```
$ python pipeline.py --trace "What is phishing?"
  retrieved 5 chunks for: 'What is phishing?'
    [  correct] score=0.859 overlap=1.00 phishing.txt
    [  correct] score=0.591 overlap=1.00 social_engineering.txt
    [  correct] score=0.580 overlap=1.00 phishing.txt
    [  correct] score=0.578 overlap=1.00 phishing.txt
    [  correct] score=0.493 overlap=1.00 mfa.txt

Q: What is phishing?
A: a social engineering attack
Sources: mfa.txt, phishing.txt, social_engineering.txt
Correction fired: False
```

Now contrast with a question the corpus cannot answer — every candidate grades `incorrect`
on both the original and the rewritten query, and the correction loop fires:

```
$ python pipeline.py --trace "What is the capital of France?"
  retrieved 5 chunks for: 'What is the capital of France?'
    [incorrect] score=0.078 overlap=0.00 vpn.txt
    [incorrect] score=0.077 overlap=0.00 ransomware.txt
    [incorrect] score=0.067 overlap=0.00 ransomware.txt
    [incorrect] score=0.063 overlap=0.00 malware.txt
    [incorrect] score=0.059 overlap=0.00 encryption.txt
  no confidently-correct chunk; correcting query -> 'capital france'
    [incorrect] score=0.060 overlap=0.00 ransomware.txt
    ... (8 candidates total on the retry, all still incorrect)

Q: What is the capital of France?
A: I don't know based on the given context.
Sources: (none)
Correction fired: True
```

(both traces above are captured output from real runs, not illustrative)

Compare this to naive-rag on the same question: it has no grading step, so it generates an
answer from whatever it retrieved regardless of relevance.
