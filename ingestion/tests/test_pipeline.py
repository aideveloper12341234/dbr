"""Offline integration tests through the actual ingestion job orchestration."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from ingestion.config import Config
from ingestion.contracts import canonical_acl, gold_rows, vector_checked
from ingestion.pipeline import IngestionPipeline
from ingestion.run import main
from ingestion.storage import GOLD_FIELDS


ENV = {
    "BRONZE_ROOT": "/Volumes/test/raw/volume/docs",
    "BRONZE_MANIFEST_TABLE": "test.raw.manifest",
    "GOLD_ARTIFACT_ROOT": "/Volumes/test/gold/volume/artifacts",
    "GOLD_TABLE": "test.gold.chunks",
    "INGESTION_STATE_TABLE": "test.gold.ledger",
    "INGESTION_RECIPE_VERSION": "v1",
    "VECTOR_SEARCH_ENDPOINT": "approved-ep",
    "VECTOR_SEARCH_INDEX": "test.gold.idx",
}


def make_doc(key, version="1", status="landed", name=None, acl='["group-a"]', checksum=None):
    return dict(document_id=key, source_version=version,
                path=ENV["BRONZE_ROOT"] + "/" + (name or key + ".pdf"),
                acl_json=acl, arrival_status=status, confirmed_deleted=status == "deleted",
                content_sha256=checksum)


class Source:
    def __init__(self):
        self.docs = {}
        self.blobs = {}
        self.reads = 0
        self.stale = False

    def put(self, key, content, version="1", **kwargs):
        self.docs[key] = make_doc(key, version, **kwargs)
        self.blobs[key] = content

    def list_documents(self):
        return deepcopy(list(self.docs.values()))

    def read(self, doc):
        self.reads += 1
        return self.blobs[doc["document_id"]]

    def assert_current(self, doc):
        if self.stale or self.docs[doc["document_id"]] != doc:
            raise RuntimeError("source changed")


class Reader:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def read(self, name, blob):
        self.calls += 1
        if self.fail:
            raise RuntimeError("reader failed")
        return [{"section": "Section", "pages": [1], "content": [line],
                 "tables": [], "images": [], "document_metadata": {"document_name": name},
                 "alarm_name": "P-101"}
                for line in blob.decode().splitlines() if line.strip()]


class Embeddings:
    def __init__(self):
        self.calls = 0
        self.invalid = False

    def embed(self, texts):
        self.calls += 1
        return [[0.0] * 1024 if self.invalid else [1.0] + [0.0] * 1023 for _ in texts]


class Artifacts:
    def __init__(self):
        self.items = {}

    def load(self, key, fingerprint):
        return deepcopy(self.items.get((key, fingerprint)))

    def save(self, key, fingerprint, payload):
        if (key, fingerprint) in self.items:
            assert self.items[key, fingerprint] == payload
        self.items[key, fingerprint] = deepcopy(payload)
        return ENV["GOLD_ARTIFACT_ROOT"] + "/" + key + "/" + fingerprint + ".json"


class Gold:
    def __init__(self):
        self.data = {}
        self.commits = 0
        self.fail = False

    def current(self, key):
        if not self.data.get(key):
            return None
        row = self.data[key][0]
        return {"fingerprint": row["fingerprint"], "artifact_path": row["artifact_path"], "deleted": False}

    def read_rows(self, key):
        return deepcopy(self.data[key])

    def publish(self, key, fingerprint, path, rows, expected_fingerprint, deleted=False):
        previous = self.current(key)
        assert expected_fingerprint == (previous["fingerprint"] if previous else None)
        if self.fail:
            raise RuntimeError("Gold commit failed")
        assert path
        for row in rows:
            assert set(row) == set(GOLD_FIELDS)
            assert row["document_id"] == key and row["artifact_path"] == path
            assert row["fingerprint"] == fingerprint
            assert row["content"] == "\n".join(json.loads(row["chunk_json"])["content"])
            assert len(row["embedding"]) == 1024
        if deleted:
            assert not rows
            self.data.pop(key, None)
        else:
            assert rows
            self.data[key] = deepcopy(rows)
        self.commits += 1


class State:
    def __init__(self):
        self.data = {}
        self.pending = {}
        self.crash = False

    def get(self, key):
        return deepcopy(self.data.get(key))

    def record_success(self, key, fingerprint, path, deleted):
        if self.crash:
            raise RuntimeError("ledger unavailable")
        old = self.data.get(key, {})
        if old.get("fingerprint") != fingerprint or old.get("deleted") != deleted:
            self.pending[key] = fingerprint
        self.data[key] = dict(fingerprint=fingerprint, artifact_path=path, deleted=deleted)

    def record_failure(self, key, fingerprint, error_code):
        self.data.setdefault(key, {}).update(attempt_fingerprint=fingerprint, error_code=error_code)

    def sync_pending(self):
        return deepcopy(self.pending)

    def mark_synced(self, tokens):
        for key, val in tokens.items():
            if self.pending.get(key) == val:
                del self.pending[key]


class Index:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def sync(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("sync failed")


@pytest.fixture
def rig():
    cfg = Config.from_env(ENV)
    source, reader, embed = Source(), Reader(), Embeddings()
    artifacts, gold, state, index = Artifacts(), Gold(), State(), Index()
    rig = SimpleNamespace(cfg=cfg, source=source, reader=reader, embed=embed,
                          artifacts=artifacts, gold=gold, state=state, index=index)
    rig.pipeline = lambda config=cfg: IngestionPipeline(
        config, source, reader, embed, artifacts, gold, state, index)
    rig.run = lambda: rig.pipeline().run()
    return rig


def test_job_initial_then_unchanged_zero_processing(rig):
    rig.source.put("A", b"Alarm P-101\nTable content")
    rig.source.put("B", b"Other source")
    output = []
    assert main([], env=ENV, builder=lambda config, **kw: rig.pipeline(config), output=output.append) == 0
    assert json.loads(output[0])["published"] == 2
    assert rig.gold.commits == 2 and rig.index.calls == 1
    before = rig.reader.calls, rig.embed.calls, rig.source.reads, rig.gold.commits, rig.index.calls
    assert rig.run().unchanged == 2
    assert before == (rig.reader.calls, rig.embed.calls, rig.source.reads, rig.gold.commits, rig.index.calls)
    a = rig.gold.data["A"][0]
    assert json.loads(a["acl_json"]) == ["group-a"]
    assert json.loads(a["equipment_codes"]) == ["P-101"]
    assert a["alarm_code"] == "P-101"
    assert json.loads(a["chunk_json"])["document_metadata"]["source_id"] == "A"


def test_update_replaces_stale_chunks_only_and_stable_ids(rig):
    rig.source.put("A", b"First\nSecond")
    rig.source.put("B", b"Unrelated")
    rig.run()
    old = rig.gold.data["A"][0]["chunk_id"]
    other = deepcopy(rig.gold.data["B"])
    rig.source.put("A", b"Updated", "2")
    report = rig.run()
    assert report.published == 1 and report.unchanged == 1
    assert len(rig.gold.data["A"]) == 1 and rig.gold.data["A"][0]["chunk_id"] == old
    assert rig.gold.data["A"][0]["source_version"] == "2"
    assert rig.gold.data["B"] == other


def test_new_document_only(rig):
    rig.source.put("A", b"First")
    rig.run()
    rig.source.put("B", b"Second")
    report = rig.run()
    assert report.published == 1 and report.unchanged == 1
    assert rig.reader.calls == 2 and rig.embed.calls == 2


def test_rename_replaces_stable_document_not_duplicate(rig):
    rig.source.put("A", b"First")
    rig.run()
    key = rig.gold.data["A"][0]["chunk_id"]
    rig.source.put("A", b"First", name="renamed.pdf")
    assert rig.run().published == 1
    assert list(rig.gold.data) == ["A"]
    assert rig.gold.data["A"][0]["chunk_id"] == key
    assert rig.gold.data["A"][0]["source_name"] == "renamed.pdf"


def test_hash_fallback_unchanged_and_recipe_change(rig):
    blob = b"First"
    rig.source.put("A", blob, None, checksum=hashlib.sha256(blob).hexdigest())
    rig.run()
    assert rig.run().unchanged == 1
    changed = Config.from_env(ENV | {"INGESTION_RECIPE_VERSION": "v2"})
    assert rig.pipeline(changed).run().published == 1
    assert rig.embed.calls == 2


def test_confirmed_delete_never_infers_from_absence(rig):
    rig.source.put("A", b"First")
    rig.source.put("B", b"Second")
    rig.run()
    del rig.source.docs["A"]
    assert rig.run().deleted == 0
    assert "A" in rig.gold.data
    rig.source.docs["A"] = make_doc("A", "2", status="deleted")
    report = rig.run()
    assert report.deleted == 1 and report.synced
    assert list(rig.gold.data) == ["B"]
    assert rig.state.data["A"]["deleted"] is True
    assert rig.run().unchanged == 2
    assert rig.embed.calls == 2


def test_failed_changed_document_retains_last_good_and_retries(rig):
    rig.source.put("A", b"First")
    rig.run()
    last = deepcopy(rig.gold.data["A"])
    rig.source.put("A", b"Changed", "2")
    rig.reader.fail = True
    assert rig.run().failed == 1
    assert rig.gold.data["A"] == last
    rig.reader.fail = False
    assert rig.run().published == 1
    assert rig.gold.data["A"][0]["content"] == "Changed"


def test_invalid_vectors_no_publish(rig):
    rig.source.put("A", b"First")
    rig.embed.invalid = True
    assert rig.run().failed == 1
    assert rig.gold.commits == 0 and not rig.artifacts.items
    rig.embed.invalid = False
    assert rig.run().published == 1


def test_empty_document_not_embedded(rig):
    rig.source.put("A", b"  ")
    assert rig.run().failed == 1
    assert rig.embed.calls == 0 and rig.gold.commits == 0


def test_commit_failure_reuses_checkpoint_without_models(rig):
    rig.source.put("A", b"First")
    rig.gold.fail = True
    assert rig.run().failed == 1
    assert rig.gold.commits == 0 and len(rig.artifacts.items) == 1
    rig.gold.fail = False
    assert rig.run().published == 1
    assert rig.reader.calls == rig.embed.calls == 1


@pytest.mark.parametrize("artifact_missing", [False, True])
def test_crash_after_gold_commit_reconciles(rig, artifact_missing):
    rig.source.put("A", b"First")
    rig.state.crash = True
    assert rig.run().failed == 1
    assert rig.gold.commits == 1 and rig.index.calls == 0
    if artifact_missing:
        rig.artifacts.items.clear()
    rig.state.crash = False
    report = rig.run()
    assert report.recovered == 1 and report.synced
    assert rig.gold.commits == 1 and rig.reader.calls == rig.embed.calls == 1


def test_stale_source_rejected_before_publish(rig):
    rig.source.put("A", b"First")
    rig.source.stale = True
    assert rig.run().failed == 1
    assert rig.gold.commits == 0


def test_sync_failure_retry_no_model_calls_or_gold_changes(rig):
    rig.source.put("A", b"First")
    rig.index.fail = True
    report = rig.run()
    assert report.published == 1 and report.sync_failed and not report.success
    assert rig.state.pending
    rig.index.fail = False
    report = rig.run()
    assert report.unchanged == 1 and report.synced
    assert not rig.state.pending and rig.index.calls == 2
    assert rig.gold.commits == rig.reader.calls == rig.embed.calls == 1


def test_corrupt_checkpoint_fails_closed(rig):
    rig.source.put("A", b"First")
    rig.gold.fail = True
    rig.run()
    for payload in rig.artifacts.items.values():
        payload["source_version"] = "wrong"
    rig.gold.fail = False
    assert rig.run().failed == 1
    assert rig.gold.commits == 0 and rig.embed.calls == 1


@pytest.mark.parametrize("acl", ['[]', '["*"]', '["all"]', '{}', 'not json'])
def test_invalid_acl_never_publishes(rig, acl):
    rig.source.put("A", b"First", acl=acl)
    assert rig.run().failed == 1
    assert rig.gold.commits == rig.reader.calls == rig.embed.calls == 0


@pytest.mark.parametrize("key,value", [
    ("GOLD_TABLE", "bad; DROP TABLE anything"),
    ("GOLD_ARTIFACT_ROOT", ENV["BRONZE_ROOT"] + "/artifact"),
    ("EMBEDDING_DIMENSION", "7"),
    ("EMBEDDING_ENDPOINT", "different-model"),
    ("VECTOR_SEARCH_ENDPOINT", ""),
    ("ALLOW_MANAGED_OCR", "maybe"),
])
def test_config_rejects_unsafe_or_incompatible_values(key, value):
    with pytest.raises(ValueError):
        Config.from_env(ENV | {key: value})


def test_entrypoint_config_only_does_not_build():
    messages = []
    def forbidden_builder(*args, **kwargs):
        raise AssertionError("No workspace calls allowed")
    assert main(["--check-config"], env=ENV, builder=forbidden_builder, output=messages.append) == 0
    assert "no Databricks calls" in messages[0]
    assert main(["--check-config"], env={}, builder=forbidden_builder) == 1


@pytest.mark.parametrize("bad", [[float("nan")] * 1024, [float("inf")] * 1024,
                                  [0.0] * 1024, [1e-60] * 1024, [1.0], [True] * 1024])
def test_checkpoint_vector_validator(bad):
    with pytest.raises(ValueError):
        vector_checked(bad, 1024)


def test_sync_only_never_reads_manifest_or_models(rig):
    rig.source.put("A", b"First")
    rig.index.fail = True
    assert rig.run().sync_failed
    rig.index.fail = False

    def unavailable():
        raise RuntimeError("Bronze unavailable")

    rig.source.list_documents = unavailable
    before = rig.reader.calls, rig.embed.calls, rig.gold.commits
    output = []
    assert main(["--sync-only"], env=ENV, builder=lambda config, **kw: rig.pipeline(config),
                output=output.append) == 0
    assert json.loads(output[0])["synced"]
    assert before == (rig.reader.calls, rig.embed.calls, rig.gold.commits)