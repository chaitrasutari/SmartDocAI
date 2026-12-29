"""Streamlit demo of SmartDoc AI: upload a document, then ask it questions.

Streamlit Community Cloud allows about 1 GB of memory, so this picks smaller
checkpoints than the defaults in smartdoc/: MiniLM for embeddings and a MiniLM
SQuAD 2.0 reader, which still abstains when the document has no answer.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# Chosen to fit the memory limit; the full-size defaults live in smartdoc/.
os.environ.setdefault("SMARTDOC_QA_MODEL", "deepset/minilm-uncased-squad2")
os.environ.setdefault("SMARTDOC_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

from smartdoc.pipeline import Pipeline  # noqa: E402

st.set_page_config(page_title="SmartDoc AI", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the models, about a minute the first time…")
def build_pipeline():
    pipeline = Pipeline()
    return pipeline, pipeline.backends()


pipeline, backends = build_pipeline()

st.title("SmartDoc AI")
st.caption("Upload a document, get a summary, then ask it questions and see "
           "the page each answer came from.")

real = backends["embedder"].startswith("sentence-transformers") and \
    backends["reader"].startswith("span")
st.caption(f"Embeddings `{backends['embedder']}` · Reader `{backends['reader']}` · "
           f"Index `{backends['vector_store']}` — "
           f"{'running the real models' if real else 'running offline fallbacks'}.")

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
    st.session_state.history = []

left, right = st.columns([2, 3], gap="large")

with left:
    uploaded = st.file_uploader("Document", type=["pdf", "png", "jpg", "jpeg"])
    if uploaded is not None and st.button("Read and index", type="primary"):
        try:
            result = pipeline.ingest(uploaded.getvalue(), uploaded.name)
        except ValueError as exc:
            st.error(f"Could not read it: {exc}")
        else:
            st.session_state.doc_id = result.doc_id
            st.session_state.history = []
            st.success(f"Indexed **{result.filename}** — {result.pages} page(s), "
                       f"{result.chunks} chunks, text read by `{result.ocr_source}`.")
            st.text_area("Extractive summary", result.summary, height=180,
                         disabled=True)

with right:
    if st.session_state.doc_id is None:
        st.info("Upload a PDF with a text layer, then ask it something it "
                "contains — and then something it does not, to see the reader "
                "decline rather than guess.")
    else:
        question = st.text_input("Question",
                                 placeholder="What does the document say about…")
        if st.button("Ask", type="primary") and question.strip():
            answer = pipeline.ask(question, top_k=5, doc_id=st.session_state.doc_id)
            hits = pipeline.search(question, 5, st.session_state.doc_id)
            st.session_state.history.insert(0, (question, answer, hits))

        for question, answer, hits in st.session_state.history:
            st.markdown(f"**{question}**")
            if answer is None:
                st.warning("Nothing in the document answers that. The reader "
                           "abstains rather than inventing an answer.")
            else:
                st.success(f"**{answer.answer}**")
                st.caption(f"Page {answer.page} · confidence {answer.score:.2f} "
                           f"· `{answer.backend}`")
            with st.expander("What retrieval returned"):
                st.dataframe(pd.DataFrame(
                    [{"Score": h.score, "Page": h.page, "Text": h.text[:300]}
                     for h in hits]), hide_index=True, width="stretch")
            st.divider()

st.markdown("""
### How it works

The document is read by the first reader that returns text: the PDF's own text
layer, then AWS Textract, then Tesseract. The text is split into overlapping
chunks that keep their page numbers, embedded, and indexed. A question
retrieves the closest chunks, and the reader extracts the answer from them, so
every answer carries its page.

### Limits

No AWS credentials are configured here, so a scanned PDF falls through to
Tesseract and may return nothing. The index lives in memory and is lost when
the app sleeps. There is no separation between visitors, so do not upload
anything confidential.
""")
