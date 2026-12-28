"""Turn text into vectors.

Two backends behind one interface. `SMARTDOC_EMBEDDER` picks one:

- `sentence-transformers` gives real semantic search but downloads a model;
- `hashing` needs no download, so tests and offline machines work. It matches
  shared words rather than meaning.
"""
from __future__ import annotations

import logging
import os
import re
from typing import List, Protocol

import numpy as np

log = logging.getLogger(__name__)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WORD = re.compile(r"[a-z0-9']+")


class Embedder(Protocol):
    name: str
    dimension: int

    def encode(self, texts: List[str]) -> np.ndarray: ...


def _unit(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product is cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class HashingEmbedder:
    """The hashing trick: each word lands in a fixed bucket."""

    def __init__(self, dimension: int = 384):
        self.name = "hashing"
        self.dimension = dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in WORD.findall(text.lower()):
                # Python's hash() is salted per process, so use a stable one.
                bucket = int.from_bytes(word.encode()[:8].ljust(8, b"\0"), "little")
                out[row, bucket % self.dimension] += 1.0
        return _unit(out)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = f"sentence-transformers:{model_name}"
        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str]) -> np.ndarray:
        return _unit(np.asarray(self._model.encode(texts), dtype=np.float32))


def build_embedder(backend: str | None = None, model_name: str | None = None) -> Embedder:
    backend = (backend or os.getenv("SMARTDOC_EMBEDDER", "auto")).lower()
    model_name = model_name or os.getenv("SMARTDOC_EMBED_MODEL", DEFAULT_MODEL)
    if backend == "hashing":
        return HashingEmbedder()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if backend != "auto":
        raise ValueError(f"Unknown embedder {backend!r}.")
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as exc:
        log.warning("Falling back to hashing embeddings: %s", exc)
        return HashingEmbedder()
