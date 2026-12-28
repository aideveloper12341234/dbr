"""Offline tests of the SQL adapters. The fake records and evaluates only the
SQL contract; actual Delta/Spark execution remains an approved live smoke test.
"""
from copy import deepcopy
import json
import re

import pytest

from ingestion.storage.gold_store import GoldStore
from ingestion.storage.state_store import StateStore
from ingestion.storage.delta_schema import StorageConflict, GOLD_FIELDS, STATE_FIELDS


GOLD = "catalog.schema.gold"
STATE = "catalog.schema.ledger"


class Result:
    def __init__(self, rows):
        self.rows = rows

    def collect(self):
        return deepcopy(self.rows)

    def first(self):
        return self.collect()[0] if self.rows else None


class Field:
    def __init__(self, name, kind):
        self.name = name
        self.dataType = type("DataType", (), {"simpleString": lambda _: kind})()


class Frame:
    def __init__(self, spark, values, schema):
        self.spark = spark
        self.rows = values
        self.columns = re.findall(r"`(\w+)`\s+[^,]+", schema)

    def createOrReplaceTempView(self, name):
        self.spark.views[name] = [dict(zip(self.columns, row)) for row in self.rows]


class Catalog:
    def __init__(self, spark):
        self.spark = spark

    def tableExists(self, name):
        return name in self.spark.schemas

    def dropTempView(self, view):
        del self.spark.views[view]


class SparkDouble:
    def __init__(self):
        self.gold = {}
        self.ledger = {}
        self.views = {}
        self.calls = []
        self.schemas = {GOLD: GOLD_FIELDS.copy(), STATE: STATE_FIELDS.copy()}
        self.cdf = True
        self.before_gold_merge = None
        self.before_ledger_merge = None
        self.catalog = Catalog(self)

    def table(self, name):
        fields = [Field(key, kind) for key, kind in self.schemas[name].items()]
        return type("Table", (), {"schema": type("Schema", (), {"fields": fields})()})()

    def createDataFrame(self, rows, schema):
        return Frame(self, rows, schema)

    def sql(self, sql, args=None):
        args = args or {}
        sql = " ".join(sql.split())
        self.calls.append((sql, deepcopy(args)))
        doc = args.get("document_id")
        if sql.startswith("DESCRIBE DETAIL"):
            return Result([{"format": "delta", "properties": {"delta.enableChangeDataFeed": str(self.cdf).lower()}}])
        if sql.startswith("SELECT 1 FROM") and "access_status IS NULL OR access_status <> 'verified' LIMIT 1" in sql:
            return Result([{"1": 1}] if any(row.get("access_status") != "verified" for row in self.gold.values()) else [])
        if sql.startswith("SELECT DISTINCT document_id, fingerprint, artifact_path"):
            values = {(r["document_id"], r["fingerprint"], r["artifact_path"]) for r in self.gold.values()}
            return Result([dict(document_id=d, fingerprint=f, artifact_path=p) for d, f, p in sorted(values)])
        if sql.startswith("SELECT DISTINCT fingerprint"):
            values = {(r["fingerprint"], r["artifact_path"]) for r in self.gold.values() if r["document_id"] == doc}
            return Result([{"fingerprint": x, "artifact_path": y} for x, y in values])
        if sql.startswith("SELECT chunk_id"):
            return Result([{k: r[k] for k in ("chunk_id", "fingerprint")} for r in self.gold.values() if r["document_id"] == doc])
        if sql.startswith("SELECT * FROM") and "`gold`" in sql:
            return Result(sorted([r for r in self.gold.values() if r["document_id"] == doc], key=lambda r: r["chunk_number"]))
        if sql.startswith("MERGE") and "`gold`" in sql:
            assert "ON t.document_id = s.document_id AND t.chunk_id = s.chunk_id" in sql
            assert "HAVING (:expected_fingerprint IS NULL AND COUNT(*) = 0)" in sql
            assert "SUM(CASE WHEN fingerprint <=> :expected_fingerprint THEN 0 ELSE 1 END) = 0" in sql
            assert "SELECT i.*, false AS delete_row FROM incoming i CROSS JOIN eligible" in sql
            assert "LEFT ANTI JOIN incoming i ON e.chunk_id = i.chunk_id CROSS JOIN eligible" in sql
            assert "WHEN MATCHED AND s.delete_row AND t.fingerprint <=> :expected_fingerprint THEN DELETE" in sql
            assert "WHEN MATCHED AND NOT s.delete_row AND t.fingerprint <=> :expected_fingerprint" in sql
            assert "WHEN NOT MATCHED AND NOT s.delete_row THEN INSERT" in sql
            assert "WHEN NOT MATCHED BY SOURCE" not in sql
            assert sql.count("MERGE INTO") == 1
            columns = ", ".join(f"`{key}`" for key in GOLD_FIELDS)
            table = ".".join(f"`{part}`" for part in GOLD.split("."))
            assert f"SELECT {columns} FROM {table} WHERE document_id = :document_id" in sql
            view = re.search(r"SELECT " + re.escape(columns) + r" FROM `(alarm_gold_stage_\w+)`", sql).group(1)
            incoming = {r["chunk_id"]: r for r in self.views[view]}
            assert all(r["document_id"] == doc for r in incoming.values())
            expected = args["expected_fingerprint"]
            if self.before_gold_merge:
                self.before_gold_merge(self)
                self.before_gold_merge = None
            existing = [row for row in self.gold.values() if row["document_id"] == doc]
            eligible = (not existing if expected is None else
                        bool(existing) and all(row["fingerprint"] == expected for row in existing))
            if not eligible:
                return Result([])
            # Emulate the guard plus explicit scoped MERGE action rows.
            for key, row in list(self.gold.items()):
                if row["document_id"] == doc and row["fingerprint"] == expected and key not in incoming:
                    del self.gold[key]
            for key, row in incoming.items():
                previous = self.gold.get(key)
                if not previous or (previous["document_id"] == doc and previous["fingerprint"] == expected):
                    self.gold[key] = deepcopy(row)
            return Result([])
        if sql.startswith("SELECT * FROM") and "`ledger`" in sql:
            return Result([self.ledger[doc]] if doc in self.ledger else [])
        if sql.startswith("MERGE") and "`ledger`" in sql:
            view = re.search(r"USING `(alarm_state_stage_\w+)`", sql).group(1)
            row = self.views[view][0]
            if self.before_ledger_merge:
                self.before_ledger_merge(self)
                self.before_ledger_merge = None
            current = self.ledger.get(row["document_id"])
            assert "t.fingerprint <=> :previous_fingerprint" in sql
            assert ":had_previous = false" in sql
            if current is None:
                if not args["had_previous"]:
                    self.ledger[row["document_id"]] = deepcopy(row)
            elif ((current["fingerprint"], current["artifact_path"], current["deleted"]) ==
                  (args["previous_fingerprint"], args["previous_path"], args["previous_deleted"])):
                if "UPDATE SET t.attempt_fingerprint = s.attempt_fingerprint, t.error_code = s.error_code" in sql:
                    current.update(attempt_fingerprint=row["attempt_fingerprint"], error_code=row["error_code"])
                else:
                    assert "THEN t.sync_token ELSE s.sync_token END" in sql
                    token = current["sync_token"] if not args["force_sync"] and (current["fingerprint"], current["deleted"]) == (row["fingerprint"], row["deleted"]) else row["sync_token"]
                    self.ledger[row["document_id"]] = {**deepcopy(row), "sync_token": token}
            return Result([])
        if sql.startswith("SELECT document_id FROM") and "fingerprint IS NOT NULL AND deleted = false" in sql:
            return Result([{"document_id": r["document_id"]} for r in self.ledger.values()
                           if r["fingerprint"] is not None and r["deleted"] is False])
        if sql.startswith("SELECT document_id, sync_token"):
            return Result([{"document_id": r["document_id"], "sync_token": r["sync_token"]}
                           for r in self.ledger.values() if r["sync_token"] is not None])
        if sql.startswith("UPDATE"):
            assert "WHERE document_id = :document_id AND sync_token = :token" in sql
            if self.ledger[doc]["sync_token"] == args["token"]:
                self.ledger[doc]["sync_token"] = None
            return Result([])
        raise AssertionError(f"Unexpected SQL: {sql}")


def row(doc, fingerprint, ordinal=0, **updates):
    text = "alarm instructions"
    value = dict(document_id=doc, chunk_id=f"{doc}/{ordinal}", source_version=fingerprint,
                 fingerprint=fingerprint, artifact_path=f"/Volumes/c/s/v/{doc}/{fingerprint}.json",
                 content=text, chunk_json=json.dumps({"content": [text]}), embedding=[1.0] + [0.0] * 1023,
                 source_path=f"/Volumes/c/s/b/{doc}.pdf", access_status="verified", acl_json='["group-1"]',
                 acl_principals=["group-1"], alarm_code="A-001",
                 equipment_codes='["E-123"]', equipment_code_values=["E-123"],
                 chunk_number=ordinal, source_name=f"{doc}.pdf")
    return {**value, **updates}


def publish(gold, doc, fingerprint, count, expected=None, deleted=False):
    rows = [row(doc, fingerprint, index) for index in range(count)]
    path = f"/Volumes/c/s/v/{doc}/{fingerprint}.json"
    return gold.publish(doc, fingerprint, path, rows, expected, deleted=deleted)


def test_merge_replaces_one_document_and_removes_stale_chunks():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    assert publish(gold, "A", "v1", 3) == 3
    assert publish(gold, "B", "v1", 2) == 2
    spark.calls.clear()
    assert publish(gold, "A", "v2", 1, "v1") == 1
    merges = [(sql, args) for sql,args in spark.calls if sql.startswith("MERGE")]
    assert len(merges) == 1
    assert merges[0][1] == {"document_id": "A", "expected_fingerprint": "v1"}
    assert set(spark.gold) == {"A/0", "B/0", "B/1"}
    assert gold.current("A")["fingerprint"] == "v2"
    assert gold.read_rows("B")[1]["chunk_number"] == 1
    assert not spark.views


def test_tombstone_is_not_written_into_search_index():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 2)
    publish(gold, "B", "v1", 2)
    assert publish(gold, "A", "deleted", 0, "v1", True) == 0
    assert gold.current("A") is None
    assert set(spark.gold) == {"B/0", "B/1"}
    assert publish(gold, "A", "deleted", 0, None, True) == 0


def test_retry_and_stale_writer_detection():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 1)
    spark.calls.clear()
    assert publish(gold, "A", "v1", 1, None) == 1
    assert not any(sql.startswith("MERGE") for sql,_ in spark.calls)
    with pytest.raises(StorageConflict, match="changed"):
        publish(gold, "A", "v2", 1, None)
    assert gold.current("A")["fingerprint"] == "v1"


def test_document_id_is_bound_not_interpolated():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    doc = "opaque' OR 1=1 --"
    publish(gold, doc, "v1", 1)
    assert all(doc not in sql for sql, args in spark.calls)
    assert any(args.get("document_id") == doc for _, args in spark.calls)
    with pytest.raises(ValueError):
        GoldStore(spark, "bad;`name`")


@pytest.mark.parametrize("updates", [
    {"content": ""}, {"embedding": [1.0]}, {"embedding": [float("nan")] * 1024},
    {"embedding": [0.0] * 1024}, {"embedding": [float("inf")] * 1024},
    {"acl_json": "null"}, {"acl_json": "[]"}, {"acl_json": '["PUBLIC"]'},
    {"acl_json": '{"group":"all"}'}, {"acl_json": '[1]'}, {"embedding": [1e-100] * 1024},
    {"chunk_json": '{"content":["different"]}'},
    {"document_id": "other"}, {"chunk_number": 9}, {"equipment_codes": '"invalid"'},
])
def test_invalid_gold_rows_leave_previous_publication_untouched(updates):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 1)
    before = deepcopy(spark.gold)
    incoming = row("A", "v2", **updates)
    with pytest.raises(ValueError):
        gold.publish("A", "v2", incoming["artifact_path"], [incoming], "v1")
    assert spark.gold == before


def test_empty_replacement_rejected():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    with pytest.raises(ValueError, match="empty"):
        publish(gold, "A", "v1", 0)


def test_schema_requires_cdf_and_exact_types():
    spark = SparkDouble()
    GoldStore(spark, GOLD).ensure_schema()
    StateStore(spark, STATE).ensure_schema()
    spark.cdf = False
    with pytest.raises(RuntimeError, match="Change Data Feed"):
        GoldStore(spark, GOLD).ensure_schema()
    spark.schemas[GOLD]["embedding"] = "array<double>"
    with pytest.raises(RuntimeError, match="schema mismatch"):
        GoldStore(spark, GOLD).ensure_schema()


def test_state_retains_last_success_on_failed_update_and_marks_sync():
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_success("A", "v1", "artifact1", False)
    first = state.sync_pending()
    state.record_failure("A", "v2", "OCR_ERROR")
    current = state.get("A")
    assert (current["fingerprint"], current["attempt_fingerprint"], current["error_code"]) == ("v1", "v2", "OCR_ERROR")
    assert first == state.sync_pending()
    state.record_success("A", "v2", "artifact2", False)
    second = state.sync_pending()
    assert second != first
    state.mark_synced(first)
    assert second == state.sync_pending()
    state.mark_synced(second)
    assert not state.sync_pending()
    state.record_success("A", "v2", "artifact2", False)
    assert not state.sync_pending()  # repeat success is idempotent
    assert state.get("A")["error_code"] is None


def test_new_failure_and_confirmed_deletion_in_ledger():
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_failure("A", "v1", "SOURCE_ERROR")
    assert state.get("A")["fingerprint"] is None
    assert not state.sync_pending()
    state.record_success("A", "v1", "artifact1", False)
    state.record_success("A", "deleted", "tombstone-artifact", True)
    assert state.get("A")["deleted"]
    assert "A" in state.sync_pending()


@pytest.mark.parametrize("race", ["newer", "deleted", "first_insert"])
def test_stale_merge_guard_blocks_even_new_unmatched_chunk_ids(race):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    if race != "first_insert":
        publish(gold, "A", "v1", 1)
    publish(gold, "B", "other", 1)

    def change(spark):
        for key in list(spark.gold):
            if spark.gold[key]["document_id"] == "A":
                del spark.gold[key]
        if race != "deleted":
            spark.gold["A/0"] = row("A", "v3")

    spark.before_gold_merge = change
    with pytest.raises(StorageConflict, match="readback"):
        publish(gold, "A", "v2", 2, None if race == "first_insert" else "v1")
    assert set(spark.gold) == ({"B/0"} if race == "deleted" else {"B/0", "A/0"})
    if race != "deleted":
        assert spark.gold["A/0"]["fingerprint"] == "v3"
    assert not spark.views


def test_verify_rejects_same_keys_and_fingerprint_but_corrupt_data():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 1)
    expected = row("A", "v1")
    spark.gold["A/0"]["embedding"][5] = .25
    with pytest.raises(StorageConflict, match="embedding differs"):
        gold.verify("A", [expected])
    with pytest.raises(StorageConflict, match="embedding differs"):
        publish(gold, "A", "v1", 1)
    spark.gold["A/0"] = row("A", "v1", source_name="bogus.pdf")
    with pytest.raises(StorageConflict, match="metadata or content"):
        gold.verify("A", [expected])


def test_verify_normalizes_json_and_float32_storage():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = row("A", "v1", chunk_json='{"source": "x", "content": ["alarm instructions"]}',
                   embedding=[0.123456789] + [0.0] * 1023)
    gold.publish("A", "v1", incoming["artifact_path"], [incoming], None)
    reordered = {**incoming, "chunk_json": '{"content":["alarm instructions"],"source":"x"}'}
    assert gold.verify("A", [reordered])
    assert spark.gold["A/0"]["embedding"][0] != incoming["embedding"][0]


def test_publications_returns_one_generation_per_id_and_rejects_mixed_versions():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 2)
    publish(gold, "B", "v2", 1)
    assert gold.publications() == [
        {"document_id": "A", "fingerprint": "v1", "artifact_path": row("A", "v1")["artifact_path"]},
        {"document_id": "B", "fingerprint": "v2", "artifact_path": row("B", "v2")["artifact_path"]},
    ]
    spark.gold["A/1"] = row("A", "v3", 1)
    with pytest.raises(StorageConflict, match="multiple versions"):
        gold.publications()


@pytest.mark.parametrize("operation", ["same_success", "failure"])
def test_sync_clear_is_not_resurrected_by_concurrent_ledger_update(operation):
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_success("A", "v1", "artifact1", False)
    assert state.sync_pending()
    spark.before_ledger_merge = lambda spark: spark.ledger["A"].update(sync_token=None)
    if operation == "same_success":
        state.record_success("A", "v1", "artifact1", False)
    else:
        state.record_failure("A", "v2", "error")
    assert not state.sync_pending()
    assert state.get("A")["fingerprint"] == "v1"


def test_stale_ledger_success_cannot_overwrite_newer_publication():
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_success("A", "v1", "artifact1", False)
    spark.before_ledger_merge = lambda spark: spark.ledger["A"].update(
        fingerprint="v3", artifact_path="artifact3", sync_token="new")
    with pytest.raises(StorageConflict, match="Ledger changed"):
        state.record_success("A", "v2", "artifact2", False)
    assert state.get("A")["fingerprint"] == "v3"
    assert state.sync_pending() == {"A": "new"}


def test_same_fingerprint_with_other_artifact_is_conflict():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 1)
    incoming = row("A", "v1", artifact_path="wrong-artifact")
    with pytest.raises(StorageConflict, match="another artifact"):
        gold.publish("A", "v1", "wrong-artifact", [incoming], "v1")
    assert gold.current("A")["artifact_path"] == row("A", "v1")["artifact_path"]


@pytest.mark.parametrize("changed", [
    {"source_version": "unexpected"}, {"acl_json": '["other-group"]', "acl_principals": ["other-group"]},
    {"source_path": "/Volumes/c/s/v/wrong.pdf"}, {"source_name": "other.pdf"},
])
def test_document_publication_rejects_inconsistent_source_or_acl(changed):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = [row("A", "v1"), row("A", "v1", 1, **changed)]
    with pytest.raises(ValueError, match="metadata must match"):
        gold.publish("A", "v1", incoming[0]["artifact_path"], incoming, None)
    assert not spark.gold


def test_committed_documents_excludes_tombstones_and_new_failures():
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_success("live", "v1", "artifact", False)
    state.record_failure("live", "v2", "error")
    state.record_success("deleted", "tombstone", "tombstone-artifact", True)
    state.record_failure("new-failure", "v1", "error")
    assert state.committed_documents() == ["live"]
    spark.ledger["duplicate-key"] = deepcopy(spark.ledger["live"])
    with pytest.raises(StorageConflict, match="Duplicate committed"):
        state.committed_documents()

def test_republish_same_fingerprint_can_force_fresh_sync_token():
    spark = SparkDouble()
    state = StateStore(spark, STATE)
    state.record_success("A", "same", "artifact", False)
    first = state.sync_pending()
    state.mark_synced(first)
    state.record_success("A", "same", "artifact", False)
    assert not state.sync_pending()
    state.record_success("A", "same", "artifact", False, force_sync=True)
    second = state.sync_pending()
    assert second and second != first
    state.mark_synced(first)
    assert state.sync_pending() == second

@pytest.mark.parametrize("changed", [
    {"acl_principals": []}, {"acl_principals": ["PUBLIC"]}, {"acl_principals": ["group-1", "group-2"]},
    {"acl_principals": ["Group-1"]}, {"acl_principals": ["group-1", "group-1"]},
    {"acl_principals": "group-1"}, {"acl_json": '["group-1","group-2"]',
     "acl_principals": ["group-2", "group-1"]},
    {"equipment_code_values": []}, {"equipment_code_values": ["E-1234"]},
    {"equipment_code_values": ["e-123"]}, {"equipment_code_values": "E-123"},
    {"equipment_codes": '["E-123","E-123"]', "equipment_code_values": ["E-123","E-123"]},
    {"equipment_codes": '["E-200","E-123"]', "equipment_code_values": ["E-200","E-123"]},
])
def test_reject_invalid_native_filter_arrays_before_any_write(changed):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = row("A", "v1", **changed)
    with pytest.raises(ValueError):
        gold.publish("A", "v1", incoming["artifact_path"], [incoming], None)
    assert not spark.gold
    assert not any(sql.startswith("MERGE") for sql, _ in spark.calls)


def test_native_filter_arrays_persist_and_are_verified_exactly():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = row("A", "v1", acl_json='["group-2","group-1"]', acl_principals=["group-1","group-2"],
                   equipment_codes='["E-123","E-200"]', equipment_code_values=["E-123","E-200"])
    gold.publish("A", "v1", incoming["artifact_path"], [incoming], None)
    assert gold.verify("A", [incoming])
    assert spark.gold["A/0"]["acl_principals"] == ["group-1", "group-2"]
    assert spark.gold["A/0"]["equipment_code_values"] == ["E-123", "E-200"]
    spark.gold["A/0"]["equipment_code_values"].append("E-1234")
    with pytest.raises(StorageConflict, match="metadata"):
        gold.verify("A", [incoming])


def test_empty_equipment_set_is_valid_but_acl_must_remain_nonempty():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = row("A", "v1", equipment_codes="[]", equipment_code_values=[])
    gold.publish("A", "v1", incoming["artifact_path"], [incoming], None)
    assert gold.verify("A", [incoming])
    assert spark.gold["A/0"]["equipment_code_values"] == []


@pytest.mark.parametrize("column", ["access_status", "acl_principals", "equipment_code_values"])
def test_old_schema_requires_explicit_reviewed_migration_even_with_create_flag(column):
    spark = SparkDouble()
    spark.schemas[GOLD].pop(column)
    with pytest.raises(RuntimeError, match="explicit reviewed migration"):
        GoldStore(spark, GOLD).ensure_schema(create=True)
    assert not any("ALTER TABLE" in sql or "CREATE TABLE" in sql for sql, _ in spark.calls)


def test_unverified_rows_may_be_published_without_fabricated_principals_but_block_search():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    assert not gold.has_unverified()
    publish(gold, "verified", "v1", 1)
    assert not gold.has_unverified()
    incoming = row("unknown", "v1", access_status="pending_unverified", acl_json="[]", acl_principals=[])
    gold.publish("unknown", "v1", incoming["artifact_path"], [incoming], None)
    assert gold.verify("unknown", [incoming])
    assert gold.has_unverified()
    assert spark.gold["unknown/0"]["acl_principals"] == []
    resolved = row("unknown", "v2")
    gold.publish("unknown", "v2", resolved["artifact_path"], [resolved], "v1")
    assert not gold.has_unverified()


@pytest.mark.parametrize("changes", [
    {"access_status": None}, {"access_status": "public"}, {"access_status": "VERIFIED"},
    {"access_status": "pending_unverified"},
    {"access_status": "pending_unverified", "acl_json": "[]", "acl_principals": ["group-1"]},
    {"access_status": "pending_unverified", "acl_json": '["*"]', "acl_principals": []},
    {"access_status": "pending_unverified", "acl_json": None, "acl_principals": []},
    {"access_status": "verified", "acl_json": "[]", "acl_principals": []},
])
def test_invalid_access_status_or_unverified_principal_fails_before_publication(changes):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = row("A", "v1", **changes)
    with pytest.raises(ValueError):
        gold.publish("A", "v1", incoming["artifact_path"], [incoming], None)
    assert not spark.gold


def test_mixed_access_status_within_document_is_rejected():
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    incoming = [row("A", "v1"), row("A", "v1", 1, access_status="pending_unverified",
                                    acl_json="[]", acl_principals=[])]
    with pytest.raises(ValueError, match="permission metadata"):
        gold.publish("A", "v1", incoming[0]["artifact_path"], incoming, None)
    assert not spark.gold


@pytest.mark.parametrize("status", [None, "unknown", "pending_unverified"])
def test_has_unverified_fails_closed_for_null_and_unrecognized_persisted_status(status):
    spark = SparkDouble()
    gold = GoldStore(spark, GOLD)
    publish(gold, "A", "v1", 1)
    spark.gold["A/0"]["access_status"] = status
    assert gold.has_unverified()


def test_merge_explicit_projection_handles_reordered_preexisting_gold_columns():
    spark = SparkDouble()
    spark.schemas[GOLD] = dict(reversed(list(GOLD_FIELDS.items())))
    gold = GoldStore(spark, GOLD)
    gold.ensure_schema()
    initial = [row("A", "v1"), row("A", "v1", 1)]
    gold.publish("A", "v1", initial[0]["artifact_path"], initial, None)
    updated = [row("A", "v2")]
    gold.publish("A", "v2", updated[0]["artifact_path"], updated, "v1")
    assert gold.verify("A", updated)
    assert len(spark.gold) == 1