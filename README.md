# SmartDoc AI

Document summarization and question answering. Upload a PDF or a scan, and the
service reads it, indexes it for semantic search, and answers questions with the
page the answer came from.

```
upload ──> read text ──> chunk ──> embed ──> vector index
             (PDF text layer, Textract, Tesseract)          │
                                                   search ──┴──> answer + page
```

## Demo

![A two-page agreement indexed, two questions answered with their page numbers, and a third declined](demo/demo.gif)

*Recorded against the real models: `all-MiniLM-L6-v2` embeddings and BERT
fine-tuned on SQuAD 2.0. Answers come back as exact spans with the page they
came from, and the last question is declined because the document does not
cover it.*

**Before and after.** `demo/before-after.mp4` runs the same document and the
same three questions through both sets of backends side by side: hashing
vectors with word-overlap answering on the left, `all-MiniLM-L6-v2` with BERT
on the right. The fallback returns whole sentences; the real reader returns the
span, and both decline the question the document cannot answer.

`demo/streamlit_app.py` lets you upload a document, get a summary, ask
questions, and see the retrieved passages behind each answer. It deploys to
Streamlit Community Cloud for free.

That host allows about 1 GB of memory, so the demo picks smaller checkpoints
than this library's defaults: MiniLM for embeddings and `deepset/minilm-uncased-squad2`
for answering, which still abstains when a document has no answer. Its
requirements also pin the CPU-only PyTorch wheel, because the default PyPI
build bundles CUDA and costs about 505 MB on import alone.

## Endpoints

| Route | What it does |
|---|---|
| `POST /ingest` | Read a file, index it, store the original, return a summary |
| `GET /search?q=` | Semantic search over the chunks, with scores |
| `GET /ask?q=` | An answer with its page and the text it came from |
| `GET /documents` | Everything ingested |
| `GET /documents/{id}` | One document's record |
| `GET /health` | Status and which backends are live |

```bash
pip install -r requirements.txt
uvicorn smartdoc.api.app:app --reload

curl -F file=@lease.pdf http://localhost:8000/ingest
curl "http://localhost:8000/ask?q=What+is+the+security+deposit"
```

```json
{
  "question": "What is the security deposit",
  "answer": "2900 dollars",
  "score": 0.91,
  "page": 1,
  "chunk_id": "4f2a9c1e7b3d:p1:c0",
  "backend": "span:deepset/bert-base-cased-squad2"
}
```

## Backends

Each stage has a production backend and a local one, so the service runs with no
cloud account and no model download. Every stage falls back on its own, and
`GET /health` reports what is actually in use.

| Stage | Production | Local fallback |
|---|---|---|
| OCR | AWS Textract | The PDF text layer, then Tesseract |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Hashing vectors |
| Vector index | Pinecone | NumPy, exact search in memory |
| Answering | BERT fine-tuned on SQuAD 2.0 | Sentence word overlap |
| Records | MongoDB | In memory |
| Files | S3 or MinIO | Not stored |

The fallbacks are weaker, and honestly so: hashing vectors match shared words
rather than meaning, and the sentence reader cannot abstain the way a SQuAD 2.0
model does. Use them for development and tests, not for real retrieval quality.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SMARTDOC_EMBEDDER` | `auto` | `sentence-transformers`, `hashing`, `auto` |
| `SMARTDOC_READER` | `auto` | `span`, `sentence`, `auto` |
| `SMARTDOC_VECTOR_STORE` | `auto` | `pinecone`, `numpy`, `auto` |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | unset, `smartdoc` | Pinecone index |
| `MONGODB_URI` | unset | Records go to memory when unset |
| `SMARTDOC_BUCKET`, `S3_ENDPOINT_URL` | unset | S3 or MinIO for originals |
| `SMARTDOC_MAX_UPLOAD_BYTES` | `20971520` | Largest accepted file |
| `AWS_REGION` | — | Needed by Textract |

With MongoDB and MinIO locally:

```bash
docker compose up -d                 # MongoDB and MinIO
export MONGODB_URI=mongodb://localhost:27017 SMARTDOC_BUCKET=smartdoc
export S3_ENDPOINT_URL=http://localhost:9000
uvicorn smartdoc.api.app:app
```

## Deploy to Lambda

`smartdoc/api/handler.py` wraps the same app with Mangum, so API Gateway serves
the routes above. The heavier backends need a container image rather than a zip,
and the embedding and QA models should be baked into the image or mounted from
EFS, since downloading them on a cold start is slow.

## Test

```bash
SMARTDOC_EMBEDDER=hashing SMARTDOC_READER=sentence pytest
```

31 tests covering chunk boundaries and overlap, embedding stability, document
filtering and deletion, Textract through a fake client, the S3 round trip
through moto, and the API's handling of empty, unreadable and oversized uploads.

## Notes and limits

- `doc_id` is a hash of the file, so ingesting the same file twice replaces its
  chunks instead of duplicating them.
- Chunks overlap by about 150 characters, so an answer spanning a boundary
  still appears whole in one chunk.
- Textract is called one page at a time with `detect_document_text`, which reads
  printed text but not tables or forms. Those need `analyze_document`.
- The NumPy index lives in one process and is lost on restart. Use Pinecone for
  anything that must survive.
- There is no authentication or tenant separation.
