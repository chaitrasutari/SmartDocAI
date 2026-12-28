"""The ingest, search and ask pipeline, with every backend injected."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import List

from .index import Chunk, chunk_pages, build_embedder, build_store, Hit
from .ocr import Page, extract_text
from .qa import Answer, build_reader, summarize
from .storage import build_metadata_store, build_object_store

log = logging.getLogger(__name__)


def document_id(data: bytes) -> str:
    """Content hash, so the same file ingested twice keeps one id."""
    return hashlib.sha256(data).hexdigest()[:16]


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    pages: int
    chunks: int
    ocr_source: str
    summary: str
    stored_at: str | None


class Pipeline:
    def __init__(self, embedder=None, store=None, reader=None, metadata=None,
                 objects=None, textract_client=None):
        self.embedder = embedder or build_embedder()
        self.store = store or build_store(self.embedder.dimension)
        self.reader = reader or build_reader()
        self.metadata = metadata or build_metadata_store()
        self.objects = objects or build_object_store()
        self.textract_client = textract_client

    def backends(self) -> dict:
        return {"embedder": self.embedder.name, "vector_store": self.store.name,
                "reader": self.reader.name, "metadata": self.metadata.name,
                "objects": self.objects.name}

    def ingest(self, data: bytes, filename: str, max_summary_sentences: int = 5) -> IngestResult:
        if not data:
            raise ValueError("The file is empty.")
        pages: List[Page] = extract_text(data, filename, self.textract_client)
        if not pages:
            raise ValueError("No text could be read from this file.")

        doc_id = document_id(data)
        chunks = chunk_pages(doc_id, pages)
        if chunks:
            self.store.delete_document(doc_id)  # re-ingest replaces, not duplicates
            self.store.upsert(chunks, self.embedder.encode([c.text for c in chunks]))

        full_text = "\n".join(p.text for p in pages)
        summary = summarize(full_text, max_summary_sentences)
        stored_at = self.objects.put(f"documents/{doc_id}/{filename}", data)
        self.metadata.save({"doc_id": doc_id, "filename": filename, "pages": len(pages),
                            "chunks": len(chunks), "ocr_source": pages[0].source,
                            "summary": summary, "stored_at": stored_at})
        return IngestResult(doc_id, filename, len(pages), len(chunks),
                            pages[0].source, summary, stored_at)

    def search(self, query: str, top_k: int = 5, doc_id: str | None = None) -> List[Hit]:
        if not query.strip():
            raise ValueError("The query is empty.")
        return self.store.query(self.embedder.encode([query])[0], top_k, doc_id)

    def ask(self, question: str, top_k: int = 5, doc_id: str | None = None):
        hits = self.search(question, top_k, doc_id)
        return self.reader.answer(question, hits) if hits else None
