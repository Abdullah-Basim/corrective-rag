"""
The relevance-grading step that makes this Corrective RAG rather than Naive RAG.

The original CRAG paper (Yan et al., 2024) trains a small T5 model as a dedicated "retrieval
evaluator" that scores each retrieved document as Correct, Ambiguous, or Incorrect. This
implementation keeps the same three-way grading contract and the same downstream control
flow, but replaces the trained evaluator with a transparent, zero-dependency heuristic:
cosine similarity from the embedding model, combined with lexical keyword overlap between
the query and the chunk. This is a deliberate simplification, not an oversight.

ponytail: a heuristic grader, not a trained one. Swap `grade_hit` for a real classifier
(or an LLM-as-judge call) if the project needs grading accuracy beyond what a similarity
threshold gives; nothing else in the pipeline needs to change, since grade_hit's contract
(one of "correct" / "ambiguous" / "incorrect") stays the same either way.
"""

import re
from dataclasses import dataclass

from retrieve import Hit

CORRECT_THRESHOLD = 0.45
INCORRECT_THRESHOLD = 0.25
_STOPWORDS = {"what", "is", "a", "an", "the", "how", "does", "do", "of", "in", "to", "for", "and", "are"}


@dataclass
class Grade:
    hit: Hit
    label: str  # "correct" | "ambiguous" | "incorrect"
    keyword_overlap: float


def _keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def grade_hit(query: str, hit: Hit) -> Grade:
    q_words = _keywords(query)
    overlap = len(q_words & _keywords(hit.text)) / max(len(q_words), 1)

    if hit.score >= CORRECT_THRESHOLD and overlap > 0:
        label = "correct"
    elif hit.score < INCORRECT_THRESHOLD and overlap == 0:
        label = "incorrect"
    else:
        label = "ambiguous"
    return Grade(hit=hit, label=label, keyword_overlap=overlap)


def grade_all(query: str, hits: list[Hit]) -> list[Grade]:
    return [grade_hit(query, h) for h in hits]
