"""Ingestion, identical chunking strategy to naive-rag. Separate index file, separate repo.

    python ingest.py
"""

from pathlib import Path

import numpy as np

from backend import embed

DOCS_DIR = Path(__file__).parent / "docs"
INDEX_PATH = Path(__file__).parent / "index.npz"

CHUNK_CHARS = 500
CHUNK_OVERLAP = 100


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 1 > size:
            chunks.append(current)
            current = current[-overlap:] + " " + para
        else:
            current = f"{current} {para}".strip()
    if current:
        chunks.append(current)
    return chunks


def ingest() -> None:
    chunks: list[str] = []
    sources: list[str] = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for piece in chunk_text(text):
            chunks.append(piece)
            sources.append(path.name)

    if not chunks:
        raise SystemExit(f"No .txt files found in {DOCS_DIR}")

    vectors = embed(chunks)
    np.savez(INDEX_PATH, chunks=np.array(chunks, dtype=object), sources=np.array(sources, dtype=object), vectors=vectors)
    print(f"Indexed {len(chunks)} chunks from {len(set(sources))} documents -> {INDEX_PATH}")


if __name__ == "__main__":
    ingest()
