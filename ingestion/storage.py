"""Spark Connect / Delta adapters for ingestion. No Spark import or I/O at import time."""
from __future__ import annotations

import json
import math
import re
from uuid import uuid4
from typing import Any


GOLD_FIELDS = {
    "chunk_id": "string", "document_id": "string", "source_version": "string",
    "fingerprint": "string", "artifact_path": "string", "content": "string",
    "chunk_json": "string", "embedding": "array<float>", "source_path": "string",
    "acl_json": "string", "alarm_code": "string", "equipment_codes": "string",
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


class GoldStore:
    """Publish one document snapshot in one Delta MERGE.

    Deploy one writer job with max concurrent runs=1. Reads before and after the
    MERGE detect stale state; Delta itself supplies the atomic transaction.
    No tombstone row is inserted into the searchable source table.
    """

    def __init__(self, spark, table: str):
        self.__spark = spark
        self.__name = table
        self.__table = _identifier(table)

    def ensure_schema(self, create: bool = False) -> None:
        _ensure(self.__spark, self.__name, GOLD_FIELDS, create, cdf=True)

    def current(self, document_id: str) -> dict | None:
        _text(document_id, "document_id")
        found = self.__spark.sql(
            f"SELECT DISTINCT fingerprint, artifact_path FROM {self.__table} WHERE document_id = :document_id",
            args={"document_id": document_id},
        ).collect()
        if not found:
            return None
        if len(found) != 1:
            raise StorageConflict("Gold contains multiple versions for one document")
        state = _row(found[0])
        _text(state.get("fingerprint"), "Gold fingerprint")
        _text(state.get("artifact_path"), "Gold artifact path")
        return {**state, "deleted": False}

    def read_rows(self, document_id: str) -> list[dict]:
        """Recover a committed artifact without calling models again."""
        _text(document_id, "document_id")
        return [_row(row) for row in self.__spark.sql(
            f"SELECT * FROM {self.__table} WHERE document_id = :document_id ORDER BY chunk_number",
            args={"document_id": document_id},
        ).collect()]

    def publish(self, document_id: str, fingerprint: str, artifact_path: str,
                rows: list[dict], expected_fingerprint: str | None,
                deleted: bool = False) -> int:
        _text(document_id, "document_id")
        _text(fingerprint, "fingerprint")
        _text(artifact_path, "artifact_path")
        if deleted and rows:
            raise ValueError("Deletion must have no incoming chunks")
        if not deleted and not rows:
            raise ValueError("Refusing an empty replacement")
        keys = set()
        ordinals = set()
        for row in rows:
            self.__validate(row, document_id, fingerprint, artifact_path)
            if row["chunk_id"] in keys:
                raise ValueError("Duplicate chunk ID")
            keys.add(row["chunk_id"])
            ordinal = row["chunk_number"]
            if ordinal in ordinals:
                raise ValueError("Duplicate chunk ordinal")
            ordinals.add(ordinal)
        if ordinals != set(range(len(rows))):
            raise ValueError("Chunk ordinals must be contiguous and document-local")

        previous = self.current(document_id)
        observed = previous["fingerprint"] if previous else None
        if not deleted and previous and observed == fingerprint and previous["artifact_path"] == artifact_path:
            if self.__verify_keys(document_id, fingerprint, keys):
                return len(rows)
            raise StorageConflict("Previously published Gold fingerprint has inconsistent chunks")
        if observed != expected_fingerprint:
            raise StorageConflict("Gold version changed before publication")
        if deleted and previous is None:
            return 0
        self.__merge(document_id, expected_fingerprint, rows)
        if not self.__verify_keys(document_id, fingerprint, keys):
            raise StorageConflict("Gold readback did not match the published document")
        return len(rows)

    def __validate(self, row: dict, document_id: str, fingerprint: str, artifact_path: str) -> None:
        if set(row) != set(GOLD_FIELDS):
            raise ValueError("Invalid Gold row fields")
        if (row["document_id"], row["fingerprint"], row["artifact_path"]) != (document_id, fingerprint, artifact_path):
            raise ValueError("Gold row must belong to the current publication")
        for key in ("chunk_id", "source_version", "source_path", "source_name", "content", "chunk_json", "acl_json"):
            _text(row[key], key)
        if type(row["chunk_number"]) is not int or row["chunk_number"] < 0:
            raise ValueError("chunk_number must be a nonnegative integer")
        chunk = json.loads(row["chunk_json"])
        if not isinstance(chunk, dict) or not isinstance(chunk.get("content"), list):
            raise ValueError("Structured chunk_json is missing content")
        if any(not isinstance(part, str) for part in chunk["content"]) or row["content"] != "\n".join(chunk["content"]):
            raise ValueError("Searchable text differs from chunk_json")
        acl = json.loads(row["acl_json"])
        if acl is None or not isinstance(acl, (list, dict)):
            raise ValueError("ACL must be a structured authorization value")
        if not acl:
            raise ValueError("ACL must not be empty")
        if row["alarm_code"] is not None and not isinstance(row["alarm_code"], str):
            raise ValueError("alarm_code must be a string or null")
        codes = json.loads(row["equipment_codes"])
        if not isinstance(codes, list) or any(not isinstance(code, str) or not code.strip() for code in codes):
            raise ValueError("equipment_codes must encode an array of nonempty strings")
        vector = row["embedding"]
        if (not isinstance(vector, list) or len(vector) != 1024 or
                any(type(x) not in (float, int) or not math.isfinite(x) or abs(x) > 3.4028234e38 for x in vector)
                or not any(vector)):
            raise ValueError("Invalid 1024-dimensional vector")

    def __merge(self, document_id: str, expected_fingerprint: str | None, rows: list[dict]) -> None:
        view = "alarm_gold_stage_" + uuid4().hex
        spark = self.__spark
        # A typed empty source enables the deletion path without a second write.
        staged = spark.createDataFrame(
            [tuple([float(x) for x in row[key]] if key == "embedding" else row[key] for key in GOLD_FIELDS)
             for row in rows], _schema(GOLD_FIELDS))
        staged.createOrReplaceTempView(view)
        assignments = ", ".join(f"t.`{key}` = s.`{key}`" for key in GOLD_FIELDS)
        columns = ", ".join(f"`{key}`" for key in GOLD_FIELDS)
        values = ", ".join(f"s.`{key}`" for key in GOLD_FIELDS)
        # The predicate on the unmatched target branch is mandatory. Restrict
        # stale rows to both document and expected version; never delete other docs.
        statement = f"""
            MERGE INTO {self.__table} AS t
            USING (SELECT * FROM `{view}` WHERE document_id = :document_id) AS s
            ON t.document_id = s.document_id AND t.chunk_id = s.chunk_id
            WHEN MATCHED AND t.fingerprint <=> :expected_fingerprint THEN
              UPDATE SET {assignments}
            WHEN NOT MATCHED THEN INSERT ({columns}) VALUES ({values})
            WHEN NOT MATCHED BY SOURCE AND
              t.document_id = :document_id AND t.fingerprint <=> :expected_fingerprint THEN DELETE
        """
        try:
            spark.sql(statement, args={"document_id": document_id,
                                        "expected_fingerprint": expected_fingerprint}).collect()
        finally:
            spark.catalog.dropTempView(view)

    def __verify_keys(self, document_id: str, fingerprint: str, expected: set[str]) -> bool:
        found = [_row(row) for row in self.__spark.sql(
            f"SELECT chunk_id, fingerprint FROM {self.__table} WHERE document_id = :document_id",
            args={"document_id": document_id},
        ).collect()]
        return (len(found) == len(expected) and {row["chunk_id"] for row in found} == expected
                and all(row["fingerprint"] == fingerprint for row in found))


class StateStore:
    """Downstream ledger; failures never erase the last successful publication."""

    def __init__(self, spark, table: str):
        self.__spark = spark
        self.__name = table
        self.__table = _identifier(table)

    def ensure_schema(self, create: bool = False) -> None:
        _ensure(self.__spark, self.__name, STATE_FIELDS, create, cdf=False)

    def get(self, document_id: str) -> dict | None:
        _text(document_id, "document_id")
        rows = self.__spark.sql(f"SELECT * FROM {self.__table} WHERE document_id = :document_id",
                                args={"document_id": document_id}).collect()
        if len(rows) > 1:
            raise StorageConflict("Duplicate downstream ledger entries")
        return _row(rows[0]) if rows else None

    def record_success(self, document_id: str, fingerprint: str, artifact_path: str, deleted: bool) -> None:
        _text(document_id, "document_id")
        _text(fingerprint, "fingerprint")
        _text(artifact_path, "artifact_path")
        previous = self.get(document_id)
        if previous and previous["fingerprint"] == fingerprint and previous["deleted"] == deleted:
            if previous["artifact_path"] != artifact_path:
                raise StorageConflict("Identical fingerprint has another artifact")
            token = previous["sync_token"]
        else:
            token = uuid4().hex
        self.__upsert(dict(document_id=document_id, fingerprint=fingerprint, artifact_path=artifact_path,
                           deleted=deleted, attempt_fingerprint=fingerprint, error_code=None, sync_token=token))

    def record_failure(self, document_id: str, fingerprint: str, error_code: str) -> None:
        _text(document_id, "document_id")
        _text(fingerprint, "fingerprint")
        _text(error_code, "error code")
        previous = self.get(document_id) or dict(document_id=document_id, fingerprint=None, artifact_path=None,
                                                 deleted=False, sync_token=None)
        self.__upsert({**previous, "attempt_fingerprint": fingerprint, "error_code": error_code})

    def sync_pending(self) -> dict[str, str]:
        rows = [_row(row) for row in self.__spark.sql(
            f"SELECT document_id, sync_token FROM {self.__table} WHERE sync_token IS NOT NULL").collect()]
        if len(rows) != len({row["document_id"] for row in rows}):
            raise StorageConflict("Duplicate pending ledger entries")
        return {row["document_id"]: row["sync_token"] for row in rows}

    def mark_synced(self, tokens: dict[str, str]) -> None:
        # Compare and clear only tokens included in the successful sync. Newer
        # pending changes remain pending even if status was read concurrently.
        if not tokens:
            return
        for document_id, token in tokens.items():
            _text(document_id, "document_id")
            _text(token, "sync token")
            self.__spark.sql(
                f"UPDATE {self.__table} SET sync_token = NULL WHERE document_id = :document_id AND sync_token = :token",
                args={"document_id": document_id, "token": token},
            ).collect()

    def __upsert(self, row: dict) -> None:
        view = "alarm_state_stage_" + uuid4().hex
        self.__spark.createDataFrame([tuple(row[key] for key in STATE_FIELDS)],
                                      _schema(STATE_FIELDS)).createOrReplaceTempView(view)
        assignments = ", ".join(f"t.`{key}` = s.`{key}`" for key in STATE_FIELDS if key != "document_id")
        columns = ", ".join(f"`{key}`" for key in STATE_FIELDS)
        values = ", ".join(f"s.`{key}`" for key in STATE_FIELDS)
        try:
            self.__spark.sql(f"""MERGE INTO {self.__table} AS t USING `{view}` AS s
                ON t.document_id = s.document_id
                WHEN MATCHED THEN UPDATE SET {assignments}
                WHEN NOT MATCHED THEN INSERT ({columns}) VALUES ({values})""").collect()
        finally:
            self.__spark.catalog.dropTempView(view)
