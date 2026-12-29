"""FastAPI service. The same app runs under Lambda through handler.py."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from ..pipeline import Pipeline

log = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = int(os.getenv("SMARTDOC_MAX_UPLOAD_BYTES", 20 * 1024 * 1024))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build one only if nothing was injected, so a caller or a test can supply
    # its own pipeline without the startup hook replacing it.
    state.setdefault("pipeline", Pipeline())
    log.info("Backends: %s", state["pipeline"].backends())
    yield
    state.clear()


app = FastAPI(title="SmartDoc AI", version="1.0.0", lifespan=lifespan)


def pipeline() -> Pipeline:
    if "pipeline" not in state:  # Lambda imports the app without the lifespan
        state["pipeline"] = Pipeline()
    return state["pipeline"]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backends": pipeline().backends()}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_BYTES} bytes.")
    try:
        result = pipeline().ingest(raw, file.filename or "upload")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return result.__dict__


@app.get("/documents")
def documents(limit: int = Query(50, ge=1, le=500)) -> dict:
    return {"documents": pipeline().metadata.list(limit)}


@app.get("/documents/{doc_id}")
def document(doc_id: str) -> dict:
    record = pipeline().metadata.get(doc_id)
    if not record:
        raise HTTPException(404, "No such document.")
    return record


@app.get("/search")
def search(q: str, top_k: int = Query(5, ge=1, le=50), doc_id: str | None = None) -> dict:
    try:
        hits = pipeline().search(q, top_k, doc_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"query": q, "hits": [h.__dict__ for h in hits]}


@app.get("/ask")
def ask(q: str, top_k: int = Query(5, ge=1, le=50), doc_id: str | None = None) -> dict:
    try:
        answer = pipeline().ask(q, top_k, doc_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if answer is None:
        return {"question": q, "answer": None,
                "message": "Nothing in the indexed documents answers this."}
    return {"question": q, **answer.__dict__}
