"""
Minimal runnable self-check. Proves two things naive-rag cannot claim: the grader correctly
separates relevant from irrelevant evidence, and the pipeline refuses to confidently answer
from context that does not actually address the question.

    python ingest.py && python test_pipeline.py
"""

from grade import grade_hit
from retrieve import Hit, retrieve
from pipeline import answer


def test_grader_accepts_relevant_evidence():
    hits = retrieve("What is phishing?", k=3)
    grades = [grade_hit("What is phishing?", h) for h in hits]
    assert any(g.label == "correct" for g in grades), "expected at least one 'correct' grade for an in-corpus query"


def test_grader_rejects_irrelevant_evidence():
    fake = Hit(text="The Eiffel Tower is a famous landmark in Paris, France.", source="unrelated.txt", score=0.05)
    g = grade_hit("What is ransomware?", fake)
    assert g.label == "incorrect", f"expected 'incorrect' for unrelated text, got {g.label}"


def test_pipeline_answers_in_corpus_question():
    reply, sources, _ = answer("What is multi-factor authentication?")
    assert reply and "mfa.txt" in sources


def test_pipeline_declines_out_of_corpus_question():
    # Nothing in the cybersecurity corpus addresses this; the pipeline must say so rather
    # than hallucinate an answer, and the correction loop should have fired trying to help.
    reply, sources, corrected = answer("What is the capital of France?")
    assert corrected, "expected the correction loop to fire on an out-of-corpus question"
    assert "don't know" in reply.lower() or not sources


if __name__ == "__main__":
    test_grader_accepts_relevant_evidence()
    print("ok: grader accepts relevant evidence")
    test_grader_rejects_irrelevant_evidence()
    print("ok: grader rejects irrelevant evidence")
    test_pipeline_answers_in_corpus_question()
    print("ok: pipeline answers an in-corpus question correctly")
    test_pipeline_declines_out_of_corpus_question()
    print("ok: pipeline corrects and declines an out-of-corpus question")
    print("\nAll checks passed.")
