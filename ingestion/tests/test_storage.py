"""Offline tests of the SQL adapters. The fake records and evaluates only the
SQL contract; actual Delta/Spark execution remains an approved live smoke test.
"""
from copy import deepcopy
import json
import re

import pytest

from ingestion.storage import GoldStore, StateStore, StorageConflict, GOLD_FIELDS, STATE_FIELDS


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
        if sql.startswith("SELECT DISTINCT fingerprint"):
            values = {(r["fingerprint"], r["artifact_path"]) for r in self.gold.values() if r["document_id"] == doc}
            return Result([{"fingerprint": x, "artifact_path": y} for x, y in values])
        if sql.startswith("SELECT chunk_id"):
            return Result([{k: r[k] for k in ("chunk_id", "fingerprint")} for r in self.gold.values() if r["document_id"] == doc])
        if sql.startswith("SELECT * FROM") and "`gold`" in sql:
            return Result(sorted([r for r in self.gold.values() if r["document_id"] == doc], key=lambda r: r["chunk_number"]))
        if sql.startswith("MERGE") and "`gold`" in sql:
            assert "ON t.document_id = s.document_id AND t.chunk_id = s.chunk_id" in sql
            assert "WHEN MATCHED AND t.fingerprint <=> :expected_fingerprint" in sql
            assert "WHEN NOT MATCHED BY SOURCE AND t.document_id = :document_id AND t.fingerprint <=> :expected_fingerprint THEN DELETE" in sql
            assert sql.count("MERGE INTO") == 1
            view = re.search(r"SELECT \* FROM `(alarm_gold_stage_\w+)`", sql).group(1)
            incoming = {r["chunk_id"]: r for r in self.views[view]}
            assert all(r["document_id"] == doc for r in incoming.values())
            expected = args["expected_fingerprint"]
            # Emulate the guarded, doc-scoped MERGE branches. Independent
            # assertions above check the SQL conditions, not merely the result.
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
            self.ledger[row["document_id"]] = deepcopy(row)
            return Result([])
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
                 source_path=f"/Volumes/c/s/b/{doc}.pdf", acl_json='["group-1"]', alarm_code="A-001",
                 equipment_codes='["E-123"]', chunk_number=ordinal, source_name=f"{doc}.pdf")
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
    {"acl_json": "null"}, {"acl_json": "[]"}, {"chunk_json": '{"content":["different"]}'},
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
