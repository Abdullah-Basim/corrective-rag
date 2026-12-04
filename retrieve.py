"""Dense retrieval, same mechanism as naive-rag. Returns more candidates than naive-rag by
default (k=5 instead of 3), because the grading step downstream is expected to discard some
of them."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend import embed

INDEX_PATH = Path(__file__).parent / "index.npz"


@dataclass
class Hit:
    text: str
    source: str
    score: float


def _load_index():
    if not INDEX_PATH.exists():
        raise SystemExit("No index found. Run `python ingest.py` first.")
    data = np.load(INDEX_PATH, allow_pickle=True)
    return data["chunks"], data["sources"], data["vectors"]


def retrieve(query: str, k: int = 5) -> list[Hit]:
    chunks, sources, vectors = _load_index()
    q = embed([query])[0]
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [Hit(text=str(chunks[i]), source=str(sources[i]), score=float(scores[i])) for i in top]
