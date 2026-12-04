"""
Corrective RAG (CRAG-inspired) pipeline: retrieve -> grade -> correct -> generate.

This is what makes it architecturally distinct from naive-rag, not just a different
retriever: it evaluates its own retrieval before trusting it, and actively repairs a bad
retrieval instead of generating from it anyway.

    python pipeline.py "What is phishing?"
    python pipeline.py --trace "What is phishing?"   # print every stage
"""

import sys

from backend import generate
from grade import grade_all
from retrieve import retrieve
from rewrite import rewrite_query

PROMPT = """Answer the question using only the context below. If the context does not
contain the answer, say "I don't know based on the given context."

Context:
{context}

Question: {question}
Answer:"""


def answer(question: str, k: int = 5, trace: bool = False) -> tuple[str, list[str], bool]:
    """Returns (answer_text, source_filenames, corrected). `corrected` is True if the
    rewrite-and-retry step fired."""
    hits = retrieve(question, k=k)
    grades = grade_all(question, hits)
    corrected = False

    if trace:
        print(f"  retrieved {len(hits)} chunks for: {question!r}")
        for g in grades:
            print(f"    [{g.label:>9}] score={g.hit.score:.3f} overlap={g.keyword_overlap:.2f} {g.hit.source}")

    usable = [g.hit for g in grades if g.label != "incorrect"]

    # Correction: if nothing graded as clearly correct, rewrite the query to bare keywords
    # and retrieve again with a wider net before giving up.
    if not any(g.label == "correct" for g in grades):
        corrected = True
        rewritten = rewrite_query(question)
        if trace:
            print(f"  no confidently-correct chunk; correcting query -> {rewritten!r}")
        retry_hits = retrieve(rewritten, k=k + 3)
        retry_grades = grade_all(rewritten, retry_hits)
        if trace:
            for g in retry_grades:
                print(f"    [{g.label:>9}] score={g.hit.score:.3f} overlap={g.keyword_overlap:.2f} {g.hit.source}")
        better = [g.hit for g in retry_grades if g.label != "incorrect"]
        if better:
            usable = better

    if not usable:
        return "I don't know based on the given context.", [], corrected

    context = "\n\n".join(h.text for h in usable)
    reply = generate(PROMPT.format(context=context, question=question))
    return reply, sorted({h.source for h in usable}), corrected


if __name__ == "__main__":
    args = sys.argv[1:]
    trace = "--trace" in args
    args = [a for a in args if a != "--trace"]
    q = " ".join(args) or "What is phishing?"
    reply, sources, corrected = answer(q, trace=trace)
    print(f"\nQ: {q}\nA: {reply}\nSources: {', '.join(sources) or '(none)'}\nCorrection fired: {corrected}")
