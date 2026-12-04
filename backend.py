"""
Shared, local-only model backend. Identical choice to the naive-rag repo, kept here too
because each implementation is a standalone, independently runnable repository.

Embeddings: sentence-transformers all-MiniLM-L6-v2. Generation: google/flan-t5-small. Both
free, local, no API key, CPU-friendly for a document collection this size.
"""

from functools import lru_cache

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-small"


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _generator():
    from transformers import pipeline

    return pipeline("text2text-generation", model=GEN_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vecs = _embedder().encode(list(texts), normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def generate(prompt: str, max_new_tokens: int = 200) -> str:
    out = _generator()(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"].strip()
