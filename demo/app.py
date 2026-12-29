"""Gradio demo of SmartDoc AI: upload a document, then ask it questions.

On a Hugging Face Space the real backends load, since sentence-transformers and
the SQuAD 2.0 model are in demo/requirements.txt. Run locally without them and
the pipeline falls back to hashing embeddings and the sentence reader, which
still works but retrieves by shared words rather than meaning.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smartdoc.pipeline import Pipeline  # noqa: E402

pipeline = Pipeline()
BACKENDS = pipeline.backends()


def backend_note() -> str:
    real_embeddings = BACKENDS["embedder"].startswith("sentence-transformers")
    real_reader = BACKENDS["reader"].startswith("span")
    quality = ("Running the real models." if real_embeddings and real_reader
               else "Running offline fallbacks, so retrieval is weaker than the "
                    "deployed version.")
    return (f"**Backends.** Embeddings: `{BACKENDS['embedder']}` · "
            f"Reader: `{BACKENDS['reader']}` · Index: `{BACKENDS['vector_store']}`. "
            f"{quality}")


def ingest(file) -> tuple[str, str, dict]:
    """Read and index an uploaded document."""
    if file is None:
        return "Choose a file first.", "", {}
    path = Path(file)
    try:
        result = pipeline.ingest(path.read_bytes(), path.name)
    except ValueError as exc:
        return f"Could not read it: {exc}", "", {}

    status = (f"**Indexed `{result.filename}`** — {result.pages} page(s), "
              f"{result.chunks} chunks, text read by `{result.ocr_source}`.")
    return status, result.summary, {"doc_id": result.doc_id}


def ask(question: str, state: dict) -> tuple[str, list]:
    """Answer a question over everything indexed so far."""
    if not (question or "").strip():
        return "Type a question.", []
    if not state:
        return "Upload and index a document first.", []
    try:
        answer = pipeline.ask(question, top_k=5, doc_id=state.get("doc_id"))
    except ValueError as exc:
        return f"{exc}", []
    if answer is None:
        return ("Nothing in the document answers that. The reader abstains rather "
                "than inventing an answer."), []
    rows = [[f"{hit.score:.3f}", hit.page, hit.text[:300]]
            for hit in pipeline.search(question, 5, state.get("doc_id"))]
    return (f"**{answer.answer}**\n\nFrom page {answer.page}, "
            f"confidence {answer.score:.2f}, read by `{answer.backend}`."), rows


NOTES = """
### How it works

The document is read by the first reader that returns text: the PDF's own text
layer, then AWS Textract, then Tesseract. The text is split into overlapping
chunks that keep their page numbers, embedded, and indexed. A question retrieves
the closest chunks, and the reader extracts the answer from them, so every
answer carries the page it came from.

### What to try

Upload any PDF with a text layer and ask something it actually contains. Then
ask something it does not, and watch the reader abstain instead of guessing.

### Limits

Scans need OCR, and on this demo no AWS credentials are configured, so a scanned
PDF falls through to Tesseract and may return nothing. The index lives in memory
and is lost when the Space restarts. There is no authentication or separation
between visitors: anything uploaded is searchable by whoever is using the demo
next, so do not upload anything confidential.
"""

with gr.Blocks(title="SmartDoc AI") as demo:
    gr.Markdown("# SmartDoc AI\nUpload a document, get a summary, then ask it "
                "questions and see the page each answer came from.")
    gr.Markdown(backend_note())
    state = gr.State({})

    with gr.Row():
        with gr.Column():
            upload = gr.File(label="Document (PDF works best)",
                             file_types=[".pdf", ".png", ".jpg", ".jpeg"],
                             type="filepath")
            index_button = gr.Button("Read and index", variant="primary")
            status = gr.Markdown()
            summary = gr.Textbox(label="Extractive summary", lines=5,
                                 interactive=False)
        with gr.Column():
            question = gr.Textbox(label="Question", lines=2,
                                  placeholder="What does the document say about…")
            ask_button = gr.Button("Ask", variant="primary")
            answer = gr.Markdown()
            passages = gr.Dataframe(headers=["Score", "Page", "Retrieved text"],
                                    label="What retrieval returned", wrap=True)

    gr.Markdown(NOTES)

    index_button.click(ingest, upload, [status, summary, state])
    ask_button.click(ask, [question, state], [answer, passages])
    question.submit(ask, [question, state], [answer, passages])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
