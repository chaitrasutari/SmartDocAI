"""Original files: S3 or MinIO when configured, otherwise nowhere."""
from __future__ import annotations

import logging
import os
from typing import Protocol

log = logging.getLogger(__name__)


class ObjectStore(Protocol):
    name: str

    def put(self, key: str, data: bytes, content_type: str) -> str | None: ...
    def get(self, key: str) -> bytes: ...


class NullObjectStore:
    """Keeps nothing. Text is already indexed, so ingestion still works."""

    name = "none"

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream"):
        return None

    def get(self, key: str) -> bytes:
        raise KeyError("No object store is configured.")


class S3ObjectStore:
    """Works with S3 and with MinIO, which speaks the same API."""

    def __init__(self, bucket: str, endpoint_url: str | None = None, client=None):
        import boto3

        self.name = f"s3:{bucket}"
        self.bucket = bucket
        self._client = client or boto3.client("s3", endpoint_url=endpoint_url)

    def put(self, key: str, data: bytes,
            content_type: str = "application/octet-stream") -> str:
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data,
                                ContentType=content_type)
        return f"s3://{self.bucket}/{key}"

    def get(self, key: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()


def build_object_store() -> ObjectStore:
    bucket = os.getenv("SMARTDOC_BUCKET")
    if not bucket:
        return NullObjectStore()
    try:
        return S3ObjectStore(bucket, os.getenv("S3_ENDPOINT_URL"))
    except Exception as exc:
        log.warning("Object store unavailable: %s", exc)
        return NullObjectStore()
