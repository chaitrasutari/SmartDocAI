"""Document records: MongoDB in deployments, a dictionary in tests."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Protocol

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MetadataStore(Protocol):
    name: str

    def save(self, record: dict) -> dict: ...
    def get(self, doc_id: str) -> dict | None: ...
    def list(self, limit: int) -> List[dict]: ...
    def delete(self, doc_id: str) -> bool: ...


class MemoryMetadataStore:
    def __init__(self):
        self.name = "memory"
        self._records: Dict[str, dict] = {}

    def save(self, record: dict) -> dict:
        record = {**record, "updated_at": _now()}
        self._records[record["doc_id"]] = record
        return record

    def get(self, doc_id: str) -> dict | None:
        return self._records.get(doc_id)

    def list(self, limit: int = 50) -> List[dict]:
        return sorted(self._records.values(), key=lambda r: r["updated_at"],
                      reverse=True)[:limit]

    def delete(self, doc_id: str) -> bool:
        return self._records.pop(doc_id, None) is not None


class MongoMetadataStore:
    """One document per ingested file, keyed by doc_id."""

    def __init__(self, uri: str, database: str = "smartdoc",
                 collection: str = "documents", client=None):
        from pymongo import MongoClient

        self.name = f"mongodb:{database}.{collection}"
        self._client = client or MongoClient(uri, serverSelectionTimeoutMS=3000)
        self._collection = self._client[database][collection]
        self._collection.create_index("doc_id", unique=True)

    def save(self, record: dict) -> dict:
        record = {**record, "updated_at": _now()}
        self._collection.update_one({"doc_id": record["doc_id"]}, {"$set": record},
                                    upsert=True)
        return record

    def get(self, doc_id: str) -> dict | None:
        return self._collection.find_one({"doc_id": doc_id}, {"_id": 0})

    def list(self, limit: int = 50) -> List[dict]:
        return list(self._collection.find({}, {"_id": 0})
                    .sort("updated_at", -1).limit(limit))

    def delete(self, doc_id: str) -> bool:
        return self._collection.delete_one({"doc_id": doc_id}).deleted_count > 0


def build_metadata_store(uri: str | None = None) -> MetadataStore:
    """Use MongoDB when MONGODB_URI is set and reachable, else memory."""
    uri = uri or os.getenv("MONGODB_URI")
    if not uri:
        return MemoryMetadataStore()
    try:
        store = MongoMetadataStore(uri)
        store._client.admin.command("ping")
        return store
    except Exception as exc:
        log.warning("MongoDB unavailable, keeping metadata in memory: %s", exc)
        return MemoryMetadataStore()
