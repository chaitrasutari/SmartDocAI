"""Turn a document into pages of text.

Three readers, tried in this order by `extract_text`:

1. the PDF's own embedded text, which is exact and free;
2. AWS Textract, for scans, which is what the project description names;
3. Tesseract, for scans without AWS.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

log = logging.getLogger(__name__)


@dataclass
class Page:
    number: int
    text: str
    source: str  # which reader produced it


def embedded_pdf_text(data: bytes) -> List[Page]:
    """Read the text layer of a PDF. Empty for a pure scan."""
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(i, text, "pdf-text"))
    return pages


def textract_text(data: bytes, client=None, region: str | None = None) -> List[Page]:
    """OCR with AWS Textract. One page per request, which suits Lambda."""
    import boto3

    client = client or boto3.client("textract", region_name=region)
    response = client.detect_document_text(Document={"Bytes": data})
    lines = [b["Text"] for b in response.get("Blocks", []) if b.get("BlockType") == "LINE"]
    return [Page(1, "\n".join(lines), "textract")] if lines else []


def tesseract_text(data: bytes) -> List[Page]:
    """OCR with local Tesseract, for machines without AWS."""
    import io

    import pytesseract
    from PIL import Image

    text = pytesseract.image_to_string(Image.open(io.BytesIO(data))).strip()
    return [Page(1, text, "tesseract")] if text else []


def extract_text(data: bytes, filename: str = "", textract_client=None) -> List[Page]:
    """Read `data` with the first reader that returns anything.

    Each reader's failure is logged and the next one runs, so a missing AWS
    credential or Tesseract binary does not stop ingestion.
    """
    readers = []
    if filename.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        readers.append(("pdf-text", lambda: embedded_pdf_text(data)))
    readers.append(("textract", lambda: textract_text(data, textract_client)))
    readers.append(("tesseract", lambda: tesseract_text(data)))

    for name, reader in readers:
        try:
            pages = reader()
        except Exception as exc:
            log.warning("%s reader failed: %s", name, exc)
            continue
        if pages:
            return pages
    return []
