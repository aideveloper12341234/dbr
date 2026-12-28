"""Atomic Gold document publication and readback."""
from __future__ import annotations

import json
import math
import struct
from typing import Any
from uuid import uuid4

from ingestion.chunking.contracts import canonical_acl
from ingestion.storage.delta_schema import GOLD_FIELDS, StorageConflict, _ensure, _identifier, _row, _schema, _text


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

    def has_unverified(self) -> bool:
        """Block search synchronization if any persisted row lacks verified access."""
        return bool(self.__spark.sql(
            f"SELECT 1 FROM {self.__table} WHERE access_status IS NULL "
            "OR access_status <> 'verified' LIMIT 1").collect())

    def publications(self) -> list[dict]:
        """Enumerate committed generations without assuming absent documents were deleted."""
        rows = [_row(row) for row in self.__spark.sql(
            f"SELECT DISTINCT document_id, fingerprint, artifact_path FROM {self.__table}").collect()]
        ids = set()
        for row in rows:
            for key in ("document_id", "fingerprint", "artifact_path"):
                _text(row.get(key), f"Gold {key}")
            if row["document_id"] in ids:
                raise StorageConflict("Gold contains multiple versions for one document")
            ids.add(row["document_id"])
        return rows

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

    def verify(self, document_id: str, rows: list[dict]) -> bool:
        """Check full committed row parity, including Spark float32 rounding."""
        expected = sorted(rows, key=lambda row: row["chunk_number"])
        actual = self.read_rows(document_id)
        if len(actual) != len(expected):
            raise StorageConflict("Gold readback row count differs")
        for found, wanted in zip(actual, expected):
            if set(found) != set(GOLD_FIELDS) or set(wanted) != set(GOLD_FIELDS):
                raise StorageConflict("Gold readback schema differs")
            if any(found[key] != wanted[key] for key in GOLD_FIELDS
                   if key not in {"embedding", "chunk_json", "acl_json", "equipment_codes"}):
                raise StorageConflict("Gold readback metadata or content differs")
            try:
                self.__validate(found, document_id, wanted["fingerprint"], wanted["artifact_path"])
                self.__validate(wanted, document_id, wanted["fingerprint"], wanted["artifact_path"])
                if (json.loads(found["chunk_json"]) != json.loads(wanted["chunk_json"])
                        or self.__acl(found) != self.__acl(wanted)
                        or sorted(json.loads(found["equipment_codes"])) != sorted(json.loads(wanted["equipment_codes"]))):
                    raise StorageConflict("Gold readback structured metadata differs")
                if self.__float32(found["embedding"]) != self.__float32(wanted["embedding"]):
                    raise StorageConflict("Gold readback embedding differs")
            except (ValueError, TypeError, OverflowError, struct.error) as exc:
                raise StorageConflict("Gold readback structured data or embedding is invalid") from exc
        return True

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
        if rows:
            identity = {(row["source_version"], row["source_path"], row["source_name"],
                         row["access_status"], self.__acl(row)) for row in rows}
            if len(identity) != 1:
                raise ValueError("Chunk source and permission metadata must match the document generation")

        previous = self.current(document_id)
        observed = previous["fingerprint"] if previous else None
        if not deleted and previous and observed == fingerprint:
            if previous["artifact_path"] != artifact_path:
                raise StorageConflict("Identical Gold fingerprint has another artifact")
            self.verify(document_id, rows)
            return len(rows)
        if observed != expected_fingerprint:
            raise StorageConflict("Gold version changed before publication")
        if deleted and previous is None:
            return 0
        self.__merge(document_id, expected_fingerprint, rows)
        self.verify(document_id, rows)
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
        self.__acl(row)
        if row["alarm_code"] is not None and not isinstance(row["alarm_code"], str):
            raise ValueError("alarm_code must be a string or null")
        codes = json.loads(row["equipment_codes"])
        if (not isinstance(codes, list) or any(not isinstance(code, str) or not code.strip()
                                                or code != code.strip() for code in codes)):
            raise ValueError("equipment_codes must encode an array of nonempty code IDs")
        native_codes = row["equipment_code_values"]
        if (codes != sorted(set(codes)) or not isinstance(native_codes, list)
                or native_codes != codes):
            raise ValueError("equipment_code_values must match canonical exact code IDs")
        self.__float32(row["embedding"])

    @staticmethod
    def __acl(row: dict) -> str:
        status = row["access_status"]
        principals = row["acl_principals"]
        if status == "pending_unverified":
            if row["acl_json"] != "[]" or not isinstance(principals, list) or principals != []:
                raise ValueError("Unverified access must not contain any asserted principal")
            return "[]"
        if status != "verified":
            raise ValueError("Invalid Gold access_status")
        canonical = canonical_acl(row["acl_json"])
        if not isinstance(principals, list) or principals != json.loads(canonical):
            raise ValueError("acl_principals must match canonical authoritative ACL exactly")
        return canonical

    @staticmethod
    def __float32(vector: Any) -> list[float]:
        if (not isinstance(vector, list) or len(vector) != 1024 or
                any(type(x) not in (float, int) or not math.isfinite(x) or abs(x) > 3.4028234e38 for x in vector)):
            raise ValueError("Invalid 1024-dimensional vector")
        rounded = [struct.unpack("!f", struct.pack("!f", x))[0] for x in vector]
        if not any(rounded):
            raise ValueError("Zero embedding after float32 conversion")
        return rounded

    def __merge(self, document_id: str, expected_fingerprint: str | None, rows: list[dict]) -> None:
        view = "alarm_gold_stage_" + uuid4().hex
        spark = self.__spark
        # A typed empty source enables the deletion path without a second write.
        staged = spark.createDataFrame(
            [tuple(self.__float32(row[key]) if key == "embedding" else row[key] for key in GOLD_FIELDS)
             for row in rows], _schema(GOLD_FIELDS))
        staged.createOrReplaceTempView(view)
        assignments = ", ".join(f"t.`{key}` = s.`{key}`" for key in GOLD_FIELDS)
        columns = ", ".join(f"`{key}`" for key in GOLD_FIELDS)
        values = ", ".join(f"s.`{key}`" for key in GOLD_FIELDS)
        # Gate the complete source (including explicit deletes) using the Gold
        # snapshot in the same statement. A concurrent change after the pre-read
        # otherwise permits unmatched inserts before post-commit validation notices.
        # The job still requires a single writer and Delta optimistic concurrency.
        statement = f"""
            MERGE INTO {self.__table} AS t
            USING (
              WITH existing AS (
                SELECT {columns} FROM {self.__table} WHERE document_id = :document_id
              ), incoming AS (
                SELECT {columns} FROM `{view}` WHERE document_id = :document_id
              ), eligible AS (
                SELECT COUNT(*) AS n FROM existing
                HAVING (:expected_fingerprint IS NULL AND COUNT(*) = 0)
                  OR (:expected_fingerprint IS NOT NULL AND COUNT(*) > 0 AND
                      SUM(CASE WHEN fingerprint <=> :expected_fingerprint THEN 0 ELSE 1 END) = 0)
              )
              SELECT i.*, false AS delete_row FROM incoming i CROSS JOIN eligible
              UNION ALL
              SELECT e.*, true AS delete_row FROM existing e
                LEFT ANTI JOIN incoming i ON e.chunk_id = i.chunk_id CROSS JOIN eligible
            ) AS s
            ON t.document_id = s.document_id AND t.chunk_id = s.chunk_id
            WHEN MATCHED AND s.delete_row AND t.fingerprint <=> :expected_fingerprint THEN DELETE
            WHEN MATCHED AND NOT s.delete_row AND t.fingerprint <=> :expected_fingerprint THEN
              UPDATE SET {assignments}
            WHEN NOT MATCHED AND NOT s.delete_row THEN INSERT ({columns}) VALUES ({values})
        """
        try:
            spark.sql(statement, args={"document_id": document_id,
                                        "expected_fingerprint": expected_fingerprint}).collect()
        finally:
            spark.catalog.dropTempView(view)
