"""Downstream ingestion ledger and durable Vector Search sync state."""
from __future__ import annotations

from uuid import uuid4

from ingestion.storage.delta_schema import STATE_FIELDS, StorageConflict, _ensure, _identifier, _row, _schema, _text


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

    def record_success(self, document_id: str, fingerprint: str, artifact_path: str, deleted: bool,
                       *, force_sync: bool = False) -> None:
        _text(document_id, "document_id")
        _text(fingerprint, "fingerprint")
        _text(artifact_path, "artifact_path")
        if type(deleted) is not bool or type(force_sync) is not bool:
            raise ValueError("deleted and force_sync must be booleans")
        previous = self.get(document_id)
        if previous and previous["fingerprint"] == fingerprint and previous["deleted"] == deleted:
            if previous["artifact_path"] != artifact_path:
                raise StorageConflict("Identical fingerprint has another artifact")
        # Always *propose* a fresh token. SQL preserves the live token for an
        # identical success so a concurrent mark_synced cannot resurrect it.
        self.__upsert(dict(document_id=document_id, fingerprint=fingerprint, artifact_path=artifact_path,
                           deleted=deleted, attempt_fingerprint=fingerprint, error_code=None, sync_token=uuid4().hex),
                      previous=previous, force_sync=force_sync)
        current = self.get(document_id)
        if not current or (current["fingerprint"], current["artifact_path"], current["deleted"]) != (fingerprint, artifact_path, deleted):
            raise StorageConflict("Ledger changed before success was recorded")

    def record_failure(self, document_id: str, fingerprint: str, error_code: str) -> None:
        _text(document_id, "document_id")
        _text(fingerprint, "fingerprint")
        _text(error_code, "error code")
        previous = self.get(document_id)
        row = dict(document_id=document_id, fingerprint=None, artifact_path=None,
                   deleted=False, sync_token=None, attempt_fingerprint=fingerprint, error_code=error_code)
        self.__upsert(row, previous=previous, failure=True)

    def committed_documents(self) -> list[str]:
        """Enumerate live acknowledged Gold documents, never infer tombstones."""
        rows = [_row(row) for row in self.__spark.sql(
            f"SELECT document_id FROM {self.__table} WHERE fingerprint IS NOT NULL AND deleted = false").collect()]
        ids = [row.get("document_id") for row in rows]
        for document_id in ids:
            _text(document_id, "committed document ID")
        if len(ids) != len(set(ids)):
            raise StorageConflict("Duplicate committed ledger document IDs")
        return ids

    def sync_pending(self) -> dict[str, str]:
        rows = [_row(row) for row in self.__spark.sql(
            f"SELECT document_id, sync_token FROM {self.__table} WHERE sync_token IS NOT NULL").collect()]
        for row in rows:
            _text(row.get("document_id"), "pending document ID")
            _text(row.get("sync_token"), "pending sync token")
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

    def __upsert(self, row: dict, previous: dict | None, *, failure: bool = False, force_sync: bool = False) -> None:
        view = "alarm_state_stage_" + uuid4().hex
        self.__spark.createDataFrame([tuple(row[key] for key in STATE_FIELDS)],
                                      _schema(STATE_FIELDS)).createOrReplaceTempView(view)
        columns = ", ".join(f"`{key}`" for key in STATE_FIELDS)
        values = ", ".join(f"s.`{key}`" for key in STATE_FIELDS)
        if failure:
            # A failed attempt may annotate the ledger, but never overwrite the
            # last successful generation or a token concurrently cleared by sync.
            assignments = "t.attempt_fingerprint = s.attempt_fingerprint, t.error_code = s.error_code"
        else:
            assignments = ", ".join(f"t.`{key}` = s.`{key}`" for key in STATE_FIELDS
                                    if key not in {"document_id", "sync_token"})
            assignments += (", t.sync_token = CASE WHEN :force_sync = false AND t.fingerprint <=> s.fingerprint "
                            "AND t.deleted = s.deleted THEN t.sync_token ELSE s.sync_token END")
        try:
            self.__spark.sql(f"""MERGE INTO {self.__table} AS t USING `{view}` AS s
                ON t.document_id = s.document_id
                WHEN MATCHED AND t.fingerprint <=> :previous_fingerprint
                  AND t.artifact_path <=> :previous_path AND t.deleted <=> :previous_deleted
                  THEN UPDATE SET {assignments}
                WHEN NOT MATCHED AND :had_previous = false THEN INSERT ({columns}) VALUES ({values})""",
                args={"previous_fingerprint": previous.get("fingerprint") if previous else None,
                      "previous_path": previous.get("artifact_path") if previous else None,
                      "previous_deleted": previous.get("deleted") if previous else None,
                      "had_previous": previous is not None,
                      **({"force_sync": force_sync} if not failure else {})}).collect()
        finally:
            self.__spark.catalog.dropTempView(view)
