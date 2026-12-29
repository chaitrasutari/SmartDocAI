import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from smartdoc.api.app import app, state
from smartdoc.index import Hit, HashingEmbedder, NumpyStore, chunk_pages, split_text
from smartdoc.ocr import Page, extract_text
from smartdoc.pipeline import Pipeline, document_id
from smartdoc.qa import SentenceReader, summarize
from smartdoc.storage import MemoryMetadataStore, S3ObjectStore

LEASE = (
    "The tenant shall pay rent of 1450 dollars on the first day of each month. "
    "The security deposit is 2900 dollars and is returned within 30 days of move out. "
    "Pets are not permitted without the written consent of the landlord. "
    "The tenant is responsible for electricity, gas and internet service. "
    "The landlord maintains the roof, the plumbing and the heating system. "
    "This lease runs for twelve months beginning on the first of March."
)


def pdf_bytes(text: str = LEASE) -> bytes:
    """A small real PDF with a text layer, built with pypdf."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    # pypdf has no text drawing, so write a tiny content stream by hand.
    from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject

    lines = [text[i:i + 70] for i in range(0, len(text), 70)]
    body = "BT /F1 11 Tf 40 740 Td 14 TL\n" + "".join(
        f"({line.replace('(', '').replace(')', '')}) Tj T*\n" for line in lines) + "ET"
    stream = DecodedStreamObject()
    stream.set_data(body.encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject()
    font.update({NameObject("/Type"): NameObject("/Font"),
                 NameObject("/Subtype"): NameObject("/Type1"),
                 NameObject("/BaseFont"): NameObject("/Helvetica")})
    resources = DictionaryObject()
    fonts = DictionaryObject()
    fonts[NameObject("/F1")] = writer._add_object(font)
    resources[NameObject("/Font")] = fonts
    page[NameObject("/Resources")] = resources
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture
def pipeline():
    return Pipeline(embedder=HashingEmbedder(), store=NumpyStore(),
                    reader=SentenceReader(), metadata=MemoryMetadataStore())


@pytest.fixture
def client(pipeline):
    state["pipeline"] = pipeline
    with TestClient(app) as c:
        yield c
    state.clear()


# ---------- chunking ----------

def test_split_respects_the_size_limit_and_overlaps():
    chunks = split_text(LEASE, max_chars=120, overlap_chars=30)
    assert len(chunks) > 1
    assert all(len(c) <= 150 for c in chunks)  # limit plus the carried-over tail
    assert chunks[1].startswith(chunks[0][-30:][:10])


def test_split_cuts_a_sentence_longer_than_one_chunk():
    chunks = split_text("word " * 300, max_chars=100, overlap_chars=0)
    assert all(len(c) <= 100 for c in chunks)


def test_split_of_empty_text_gives_nothing():
    assert split_text("   \n  ") == []


@pytest.mark.parametrize("max_chars,overlap", [(0, 0), (100, 100), (100, -1)])
def test_split_rejects_bad_sizes(max_chars, overlap):
    with pytest.raises(ValueError):
        split_text("text", max_chars=max_chars, overlap_chars=overlap)


def test_chunks_keep_their_page_number():
    chunks = chunk_pages("d1", [Page(1, LEASE, "pdf-text"), Page(2, LEASE, "pdf-text")],
                         max_chars=120, overlap_chars=20)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids are unique


# ---------- embeddings and search ----------

def test_hashing_embeddings_are_unit_length_and_stable():
    embedder = HashingEmbedder()
    vectors = embedder.encode(["rent is due monthly", "rent is due monthly"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], vectors[1])


def test_empty_text_embeds_without_dividing_by_zero():
    assert np.linalg.norm(HashingEmbedder().encode([""])[0]) == 0.0


def test_store_upsert_rejects_a_vector_count_mismatch():
    chunks = chunk_pages("d", [Page(1, LEASE, "pdf-text")], max_chars=100, overlap_chars=0)
    assert len(chunks) > 1
    with pytest.raises(ValueError):
        NumpyStore().upsert(chunks, np.zeros((1, 384), dtype=np.float32))


def test_store_filters_by_document():
    store, embedder = NumpyStore(), HashingEmbedder()
    for doc in ("a", "b"):
        chunks = chunk_pages(doc, [Page(1, LEASE, "pdf-text")])
        store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    hits = store.query(embedder.encode(["security deposit"])[0], top_k=5, doc_id="a")
    assert hits and {h.doc_id for h in hits} == {"a"}


def test_deleting_a_document_empties_the_index():
    store, embedder = NumpyStore(), HashingEmbedder()
    chunks = chunk_pages("a", [Page(1, LEASE, "pdf-text")])
    store.upsert(chunks, embedder.encode([c.text for c in chunks]))
    assert store.delete_document("a") == len(chunks)
    assert store.query(embedder.encode(["rent"])[0], 5, None) == []


# ---------- summary and answers ----------

def test_summary_is_shorter_and_keeps_order():
    summary = summarize(LEASE, max_sentences=2)
    sentences = [s for s in summary.split(". ") if s]
    assert len(sentences) <= 2 and len(summary) < len(LEASE)
    assert LEASE.index(sentences[0][:20]) < LEASE.index(sentences[-1][:20])


def test_short_text_is_returned_whole():
    assert summarize("One sentence only.", 5) == "One sentence only."


def test_reader_finds_the_right_sentence(pipeline):
    pipeline.ingest(pdf_bytes(), "lease.pdf")
    answer = pipeline.ask("What is the security deposit?")
    assert answer is not None and "2900" in answer.answer


def test_reader_returns_nothing_for_an_unrelated_question(pipeline):
    pipeline.ingest(pdf_bytes(), "lease.pdf")
    assert pipeline.ask("zzzz qqqq") is None


# ---------- ingestion ----------

def test_ingest_reads_the_pdf_text_layer(pipeline):
    result = pipeline.ingest(pdf_bytes(), "lease.pdf")
    assert result.ocr_source == "pdf-text" and result.chunks >= 1
    assert pipeline.metadata.get(result.doc_id)["filename"] == "lease.pdf"


def test_the_same_file_keeps_one_id_and_is_not_duplicated(pipeline):
    first = pipeline.ingest(pdf_bytes(), "lease.pdf")
    second = pipeline.ingest(pdf_bytes(), "lease.pdf")
    assert first.doc_id == second.doc_id
    assert len(pipeline.store._meta) == second.chunks


def test_ingest_rejects_an_empty_file(pipeline):
    with pytest.raises(ValueError):
        pipeline.ingest(b"", "empty.pdf")


def test_ingest_rejects_a_file_with_no_readable_text(pipeline):
    with pytest.raises(ValueError, match="No text"):
        pipeline.ingest(b"\x00\x01\x02 not a document", "junk.bin")


def test_document_id_is_a_content_hash():
    assert document_id(b"abc") == document_id(b"abc") != document_id(b"abd")


def test_textract_is_used_when_there_is_no_text_layer(pipeline):
    class FakeTextract:
        def detect_document_text(self, Document):
            return {"Blocks": [{"BlockType": "LINE", "Text": "Scanned invoice total 42"},
                               {"BlockType": "WORD", "Text": "ignored"}]}

    pipeline.textract_client = FakeTextract()
    result = pipeline.ingest(b"\x89PNG fake scan bytes", "scan.png")
    assert result.ocr_source == "textract"
    assert "42" in pipeline.ask("What is the total?").answer


def test_a_failing_reader_falls_through_to_the_next():
    class Broken:
        def detect_document_text(self, Document):
            raise RuntimeError("no credentials")

    assert extract_text(b"not a document", "x.png", Broken()) == []


# ---------- object store ----------

def test_s3_object_store_round_trip():
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="docs")
        store = S3ObjectStore("docs", client=client)
        assert store.put("a/b.pdf", b"bytes") == "s3://docs/a/b.pdf"
        assert store.get("a/b.pdf") == b"bytes"


# ---------- API ----------

def test_health_lists_the_backends(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backends"]["vector_store"] == "numpy"


def test_api_ingest_search_and_ask(client):
    ingested = client.post("/ingest", files={"file": ("lease.pdf", pdf_bytes(),
                                                      "application/pdf")}).json()
    doc_id = ingested["doc_id"]
    assert client.get(f"/documents/{doc_id}").json()["pages"] == 1
    assert len(client.get("/documents").json()["documents"]) == 1

    hits = client.get("/search", params={"q": "who maintains the plumbing",
                                         "doc_id": doc_id}).json()["hits"]
    assert hits and hits[0]["score"] > 0
    answered = client.get("/ask", params={"q": "What is the monthly rent?"}).json()
    assert "1450" in answered["answer"]


def test_api_rejects_an_unreadable_upload(client):
    r = client.post("/ingest", files={"file": ("x.bin", b"\x00junk", "application/octet-stream")})
    assert r.status_code == 400


def test_api_rejects_a_too_large_upload(client):
    big = b"%PDF-" + b"\x00" * (20 * 1024 * 1024)
    assert client.post("/ingest", files={"file": ("big.pdf", big, "application/pdf")}
                       ).status_code == 413


def test_api_rejects_an_empty_query(client):
    assert client.get("/search", params={"q": "  "}).status_code == 400


def test_ask_with_nothing_indexed_says_so(client):
    body = client.get("/ask", params={"q": "anything"}).json()
    assert body["answer"] is None and "Nothing" in body["message"]


def test_unknown_document_is_a_404(client):
    assert client.get("/documents/nope").status_code == 404


# ---------- the real reader, when the weights are available ----------

def test_span_reader_extracts_and_abstains():
    """Skipped unless transformers and the SQuAD 2.0 weights are present.

    transformers v5 removed the question-answering pipeline, so SpanReader
    calls the model directly; this guards that path against both versions.
    """
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from smartdoc.qa import SpanReader

    try:
        reader = SpanReader()
    except Exception as exc:                       # no weights, no network
        pytest.skip(f"QA weights unavailable: {exc}")

    hits = [Hit("c1", "d", 1, "The monthly retainer is 14,500 dollars, invoiced "
                "on the first business day of each month.", 0.9)]
    answer = reader.answer("What is the monthly retainer?", hits)
    assert answer is not None and "14,500" in answer.answer and answer.page == 1
    assert reader.answer("Who won the 1998 World Cup?", hits) is None
