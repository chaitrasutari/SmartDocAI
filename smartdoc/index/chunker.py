"""Split pages into overlapping chunks that keep their page number."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from ..ocr import Page

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    page: int
    text: str


def split_text(text: str, max_chars: int = 900, overlap_chars: int = 150) -> List[str]:
    """Split on sentence boundaries, keeping chunks under `max_chars`.

    Consecutive chunks share about `overlap_chars`, so an answer that straddles
    a boundary still appears whole in one chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be at least 0 and less than max_chars")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    pieces: List[str] = []
    for sentence in SENTENCE_END.split(text):
        # A sentence longer than a whole chunk is cut on a character boundary.
        while len(sentence) > max_chars:
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if sentence:
            pieces.append(sentence)

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > max_chars:
            chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = f"{tail} {piece}".strip() if tail else piece
        else:
            current = f"{current} {piece}".strip() if current else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(doc_id: str, pages: Iterable[Page], **kwargs) -> List[Chunk]:
    out: List[Chunk] = []
    for page in pages:
        for i, text in enumerate(split_text(page.text, **kwargs)):
            out.append(Chunk(doc_id, f"{doc_id}:p{page.number}:c{i}", page.number, text))
    return out
