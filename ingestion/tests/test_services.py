import hashlib
import json
from io import BytesIO
from types import SimpleNamespace as NS

import pytest

from ingestion.source import BronzeSource
from ingestion.embeddings import EmbeddingService
from ingestion.artifacts import Artifacts
from ingestion.indexing import IndexSynchronizer


class Row(dict):
    def asDict(self, recursive=False):
        return dict(self)


class Column:
    def __init__(self, name):
        self.name = name

    def __eq__(self, value):
        return lambda row: row[self.name] == value


class Frame:
    def __init__(self, rows):
        self.rows = [Row(x) for x in rows]

    def __getitem__(self, key):
        return Column(key)

    def filter(self, predicate):
        return Frame([x for x in self.rows if predicate(x)])

    def limit(self, count):
        return Frame(self.rows[:count])

    def collect(self):
        return self.rows

    def toLocalIterator(self):
        return iter(self.rows)

    def count(self):
        return len(self.rows)

    def select(self, *names):
        return Frame([{name: row[name] for name in names} for row in self.rows])

    def first(self):
        return self.rows[0] if self.rows else None


class Spark:
    def __init__(self, rows):
        self.rows = rows

    def table(self, name):
        return Frame(self.rows)


class Files:
    def __init__(self, data=None):
        self.data = data or {}
        self.downloads = []

    def download(self, path):
        self.downloads.append(path)
        if path not in self.data:
            raise FileNotFoundError(path)
        return NS(contents=BytesIO(self.data[path]))

    def upload(self, path, content, overwrite):
        assert overwrite is False
        if path in self.data:
            raise FileExistsError(path)
        self.data[path] = content.read()

    def create_directory(self, path):
        pass


ROOT = "/Volumes/test/bronze/documents"
PATH = ROOT + "/sample.pdf"


def doc(**changes):
    return dict(document_id="site/item", source_version="v1", path=PATH,
                arrival_status="landed", confirmed_deleted=False,
                acl_json='["engineer","dispatcher"]', content_sha256=None) | changes


def test_source_canonical_permissions_and_reliable_version_no_read():
    files = Files({PATH: b"document"})
    spark = Spark([doc()])
    bronze = BronzeSource(spark, NS(files=files), "test.bronze.docs", ROOT)
    listed = bronze.list_documents()
    assert listed[0]["acl_json"] == '["dispatcher","engineer"]'
    assert files.downloads == []
    assert bronze.read(listed[0]) == b"document"
    bronze.assert_current(listed[0])
    spark.rows[0]["acl_json"] = '["new-principal"]'
    with pytest.raises(ValueError, match="manifest changed"):
        bronze.assert_current(listed[0])


def test_hash_fallback_and_changed_bytes_detected():
    files = Files({PATH: b"version one"})
    bronze = BronzeSource(Spark([doc(source_version=None)]), NS(files=files), "test.bronze.docs", ROOT)
    pinned = bronze.list_documents()[0]
    assert pinned["content_sha256"] == hashlib.sha256(b"version one").hexdigest()
    bronze.assert_current(pinned)
    files.data[PATH] = b"version two"
    with pytest.raises(ValueError, match="manifest changed"):
        bronze.assert_current(pinned)
    with pytest.raises(ValueError, match="checksum"):
        bronze.read(pinned)


@pytest.mark.parametrize("changes", [
    {"acl_json": None}, {"acl_json": "[]"}, {"acl_json": '[""]'}, {"acl_json": '"all"'},
    {"path": ROOT + "/../outside.pdf"}, {"path": ROOT + "-other/file.pdf"},
    {"document_id": ""}, {"arrival_status": "deleted"}, {"confirmed_deleted": True},
    {"content_sha256": "fake-hash"},
])
def test_source_invalid_manifest_fails_closed(changes):
    bronze = BronzeSource(Spark([doc(**changes)]), NS(files=Files()), "t.b.d", ROOT)
    with pytest.raises(ValueError):
        bronze.list_documents()


def test_source_explicit_tombstones_and_duplicate_ids():
    deleted = doc(arrival_status="deleted", confirmed_deleted=True)
    bronze = BronzeSource(Spark([deleted]), NS(files=Files()), "t.b.d", ROOT)
    assert bronze.list_documents()[0]["confirmed_deleted"]
    with pytest.raises(ValueError, match="Only landed"):
        bronze.read(deleted)
    with pytest.raises(ValueError, match="duplicate"):
        BronzeSource(Spark([doc(), doc()]), NS(files=Files()), "t.b.d", ROOT).list_documents()


class Endpoint:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def query(self, name, input):
        self.calls.append((name, input))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return NS(data=reply)


def embedding(index, values):
    return NS(index=index, embedding=values)


def test_embedding_batches_reconstruct_index_order_and_retry():
    api = Endpoint([TimeoutError(), [embedding(1, [2, 1]), embedding(0, [1, 0])],
                    [embedding(0, [3, 4])]])
    sleeps = []
    service = EmbeddingService(NS(serving_endpoints=api), "bge", 2, 2, sleep=sleeps.append)
    assert service.embed(["one", "two", "three"]) == [[1., 0.], [2., 1.], [3., 4.]]
    assert api.calls == [("bge", ["one", "two"]), ("bge", ["one", "two"]), ("bge", ["three"])]
    assert sleeps == [1]


@pytest.mark.parametrize("reply", [
    [embedding(0, [1, 0])],
    [embedding(0, [1, 0]), embedding(0, [2, 0])],
    [embedding(0, [1]), embedding(1, [2, 0])],
    [embedding(0, [1, 0]), embedding(1, [float("nan"), 0])],
    [embedding(0, [1, 0]), embedding(1, [float("inf"), 0])],
    [embedding(0, [1, 0]), embedding(1, [0, 0])],
    [embedding(0, [1, 0]), embedding(1, [True, 0])],
    [embedding(0, [1, 0]), embedding(1, [1e-100, 0])],
])
def test_embedding_invalid_vectors_or_counts(reply):
    api = Endpoint([reply])
    with pytest.raises(ValueError):
        EmbeddingService(NS(serving_endpoints=api), "bge", 2).embed(["first", "second"])


def test_embedding_rejects_empty_before_calls_and_retry_exhaustion():
    api = Endpoint([TimeoutError(), TimeoutError(), TimeoutError()])
    sleeps = []
    service = EmbeddingService(NS(serving_endpoints=api), "bge", 2, sleep=sleeps.append)
    with pytest.raises(ValueError):
        service.embed(["  "])
    assert not api.calls
    with pytest.raises(TimeoutError):
        service.embed(["one"])
    assert len(api.calls) == 3 and sleeps == [1, 2]


def test_artifacts_immutable_readback_and_checksum():
    files = Files()
    store = Artifacts(NS(files=files), "/Volumes/test/gold/chunks")
    assert store.load("doc/../id", "f1") is None
    payload = {"chunks": [{"content": ["sample"]}], "vectors": [[1, 2]]}
    path = store.save("doc/../id", "f1", payload)
    assert path.startswith("/Volumes/test/gold/chunks/") and "/../" not in path
    assert store.load("doc/../id", "f1") == payload
    assert store.save("doc/../id", "f1", payload) == path
    with pytest.raises(ValueError, match="conflict"):
        store.save("doc/../id", "f1", {"changed": True})
    envelope = json.loads(files.data[path])
    envelope["payload"]["vectors"][0][0] = 9
    files.data[path] = json.dumps(envelope).encode()
    with pytest.raises(ValueError, match="checksum"):
        store.load("doc/../id", "f1")


def test_artifact_missing_does_not_hide_service_failure():
    files = Files()
    def forbidden(path):
        raise PermissionError("forbidden")
    files.download = forbidden
    with pytest.raises(PermissionError):
        Artifacts(NS(files=files), "/Volumes/test/gold/chunks").load("doc", "v")


class IndexAPI:
    def __init__(self):
        self.triggered = False
        self.sync_calls = []
        self.index = NS(endpoint_name="approved", primary_key="chunk_id", index_type="DELTA_SYNC",
                        delta_sync_index_spec=NS(source_table="gold.rag.chunks", pipeline_type="TRIGGERED",
                            embedding_vector_columns=[NS(name="embedding", embedding_dimension=2)],
                            pipeline_id="pipeline"),
                        status=NS(ready=True, indexed_row_count=1, detailed_state="ONLINE"))

    def get_index(self, name):
        assert name == "gold.rag.index"
        return self.index

    def sync_index(self, index_name):
        self.sync_calls.append(index_name)
        self.triggered = True

    def query_index(self, **kwargs):
        assert kwargs["filters_json"] == '{"chunk_id": "chunk"}'
        assert kwargs["query_vector"] == [1., 0.]
        return NS(result=NS(data_array=[["chunk", "v1", 1.0]]))


def index_fixture(state="COMPLETED"):
    api = IndexAPI()
    endpoint = NS(name="approved", endpoint_type="STANDARD", endpoint_status=NS(state="ONLINE"))
    def list_updates(pipeline_id):
        assert pipeline_id == "pipeline"
        updates = [NS(update_id="prior", state="COMPLETED")]
        if api.triggered and state is not None:
            updates.insert(0, NS(update_id="new", state=state))
        return NS(updates=updates)
    client = NS(vector_search_indexes=api,
                vector_search_endpoints=NS(list_endpoints=lambda: [endpoint]),
                pipelines=NS(list_updates=list_updates))
    elapsed = [0.]
    def sleep(seconds):
        elapsed[0] += seconds
    spark = Spark([{"chunk_id": "chunk", "fingerprint": "v1", "embedding": [1., 0.]}])
    sync = IndexSynchronizer(client, spark, "approved", "gold.rag.index", "gold.rag.chunks", 2,
                             timeout=2, interval=1, clock=lambda: elapsed[0], sleep=sleep)
    return sync, api, endpoint


def test_index_triggered_update_verified_not_stale_ready():
    sync, api, _ = index_fixture()
    sync.sync()
    assert api.sync_calls == ["gold.rag.index"]


def test_index_unobserved_update_times_out_even_if_ready():
    sync, api, _ = index_fixture(None)
    with pytest.raises(TimeoutError):
        sync.sync()
    assert api.triggered


def test_index_failure_and_mismatch_fail_closed():
    sync, _, _ = index_fixture("FAILED")
    with pytest.raises(RuntimeError, match="sync failed"):
        sync.sync()
    sync, api, _ = index_fixture()
    api.index.primary_key = "chunk_number"
    with pytest.raises(ValueError, match="Gold contract"):
        sync.sync()
    assert not api.triggered
    sync, api, endpoint = index_fixture()
    endpoint.endpoint_status.state = "OFFLINE"
    with pytest.raises(ValueError, match="ONLINE STANDARD"):
        sync.sync()
    assert not api.triggered


def test_index_explicit_column_selection_cannot_omit_acl_or_searchable_content():
    sync, api, _ = index_fixture()
    api.index.delta_sync_index_spec.columns_to_sync = ["content", "document_id"]
    with pytest.raises(ValueError, match="omits searchable evidence"):
        sync.sync()
    assert not api.triggered
    sync, api, _ = index_fixture()
    api.index.delta_sync_index_spec.columns_to_index = ["chunk_json"]
    with pytest.raises(ValueError, match="omits hybrid-search"):
        sync.sync()
    assert not api.triggered