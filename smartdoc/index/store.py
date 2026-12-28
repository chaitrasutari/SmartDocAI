"""Vector stores: Pinecone for deployments, NumPy for local runs and tests."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Protocol

import numpy as np

from .chunker import Chunk

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float


class VectorStore(Protocol):
    name: str

    def upsert(self, chunks: List[Chunk], vectors: np.ndarray) -> int: ...
    def query(self, vector: np.ndarray, top_k: int, doc_id: str | None) -> List[Hit]: ...
    def delete_document(self, doc_id: str) -> int: ...


class NumpyStore:
    """Exact search over vectors held in memory.

    Fine up to roughly 100k chunks; past that use Pinecone or FAISS.
    """

    def __init__(self):
        self.name = "numpy"
        self._vectors: Dict[str, np.ndarray] = {}
        self._meta: Dict[str, Chunk] = {}

    def upsert(self, chunks: List[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk needs exactly one vector.")
        for chunk, vector in zip(chunks, vectors):
            self._vectors[chunk.chunk_id] = np.asarray(vector, dtype=np.float32)
            self._meta[chunk.chunk_id] = chunk
        return len(chunks)

    def query(self, vector: np.ndarray, top_k: int = 5, doc_id: str | None = None) -> List[Hit]:
        ids = [cid for cid, chunk in self._meta.items() if doc_id in (None, chunk.doc_id)]
        if not ids:
            return []
        matrix = np.stack([self._vectors[cid] for cid in ids])
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        best = np.argsort(-scores)[:top_k]
        return [Hit(ids[i], self._meta[ids[i]].doc_id, self._meta[ids[i]].page,
                    self._meta[ids[i]].text, round(float(scores[i]), 4)) for i in best]

    def delete_document(self, doc_id: str) -> int:
        ids = [cid for cid, chunk in self._meta.items() if chunk.doc_id == doc_id]
        for cid in ids:
            self._vectors.pop(cid, None)
            self._meta.pop(cid, None)
        return len(ids)


class PineconeStore:
    """Pinecone index. Chunk text is kept in the vector metadata."""

    def __init__(self, index_name: str, dimension: int, api_key: str | None = None,
                 client=None):
        self.name = f"pinecone:{index_name}"
        if client is None:
            from pinecone import Pinecone

            client = Pinecone(api_key=api_key or os.environ["PINECONE_API_KEY"])
        self._index = client.Index(index_name)
        self.dimension = dimension

    def upsert(self, chunks: List[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk needs exactly one vector.")
        items = [{"id": c.chunk_id, "values": [float(v) for v in vec],
                  "metadata": {"doc_id": c.doc_id, "page": c.page, "text": c.text}}
                 for c, vec in zip(chunks, vectors)]
        for start in range(0, len(items), 100):  # Pinecone's batch limit
            self._index.upsert(vectors=items[start:start + 100])
        return len(items)

    def query(self, vector: np.ndarray, top_k: int = 5, doc_id: str | None = None) -> List[Hit]:
        response = self._index.query(
            vector=[float(v) for v in vector], top_k=top_k, include_metadata=True,
            filter={"doc_id": doc_id} if doc_id else None)
        hits = []
        for match in response.get("matches", []):
            meta = match.get("metadata", {})
            hits.append(Hit(match["id"], meta.get("doc_id", ""), int(meta.get("page", 0)),
                            meta.get("text", ""), round(float(match.get("score", 0)), 4)))
        return hits

    def delete_document(self, doc_id: str) -> int:
        self._index.delete(filter={"doc_id": doc_id})
        return -1  # Pinecone does not report how many it removed


def build_store(dimension: int, backend: str | None = None) -> VectorStore:
    backend = (backend or os.getenv("SMARTDOC_VECTOR_STORE", "auto")).lower()
    index_name = os.getenv("PINECONE_INDEX", "smartdoc")
    if backend == "numpy":
        return NumpyStore()
    if backend == "pinecone":
        return PineconeStore(index_name, dimension)
    if backend != "auto":
        raise ValueError(f"Unknown vector store {backend!r}.")
    if os.getenv("PINECONE_API_KEY"):
        try:
            return PineconeStore(index_name, dimension)
        except Exception as exc:
            log.warning("Falling back to the in-memory store: %s", exc)
    return NumpyStore()
