"""Shared Delta table schema and Spark identifier utilities."""
from __future__ import annotations

import re
from typing import Any


GOLD_FIELDS = {
    "chunk_id": "string", "document_id": "string", "source_version": "string",
    "fingerprint": "string", "artifact_path": "string", "content": "string",
    "chunk_json": "string", "embedding": "array<float>", "source_path": "string",
    "access_status": "string", "acl_json": "string", "acl_principals": "array<string>",
    "alarm_code": "string",
    "equipment_codes": "string", "equipment_code_values": "array<string>",
    "chunk_number": "bigint", "source_name": "string",
}
STATE_FIELDS = {
    "document_id": "string", "fingerprint": "string", "artifact_path": "string",
    "deleted": "boolean", "attempt_fingerprint": "string", "error_code": "string",
    "sync_token": "string",
}


class StorageConflict(RuntimeError):
    """A document changed unexpectedly; stop instead of overwriting it."""


def _identifier(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_]\w*\.[A-Za-z_]\w*", name, re.ASCII):
        raise ValueError("Table must be a three-part Unity Catalog name")
    return ".".join(f"`{part}`" for part in name.split("."))


def _schema(fields: dict[str, str]) -> str:
    return ", ".join(f"`{key}` {kind}" for key, kind in fields.items())


def _row(value: Any) -> dict:
    return value.asDict(recursive=True) if hasattr(value, "asDict") else dict(value)


def _text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


def _ensure(spark, name: str, fields: dict[str, str], create: bool, cdf: bool) -> None:
    table = _identifier(name)
    if not spark.catalog.tableExists(name):
        if not create:
            raise RuntimeError("Required Delta table does not exist; request approved setup")
        properties = " TBLPROPERTIES (delta.enableChangeDataFeed = true)" if cdf else ""
        spark.sql(f"CREATE TABLE {table} ({_schema(fields)}) USING DELTA{properties}").collect()
    actual = {f.name: f.dataType.simpleString() for f in spark.table(name).schema.fields}
    if actual != fields:
        raise RuntimeError("Delta schema mismatch; explicit reviewed migration required")
    detail = _row(spark.sql(f"DESCRIBE DETAIL {table}").first())
    if str(detail.get("format", "")).lower() != "delta":
        raise RuntimeError("Expected Delta table")
    if cdf and str((detail.get("properties") or {}).get("delta.enableChangeDataFeed", "")).lower() != "true":
        raise RuntimeError("Gold Change Data Feed is disabled; request approved configuration")


