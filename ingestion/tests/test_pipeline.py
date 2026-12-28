"""Offline integration tests through the actual ingestion job orchestration."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from ingestion.config import Config
from ingestion.chunking.contracts import canonical_acl, gold_rows, vector_checked
from ingestion.pipeline.orchestrator import IngestionPipeline
from ingestion.run import main
from ingestion.storage.delta_schema import GOLD_FIELDS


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
        self.pin_fail = set()

    def put(self, key, content, version="1", **kwargs):
        self.docs[key] = make_doc(key, version, **kwargs)
        self.blobs[key] = content

    def list_documents(self):
        return deepcopy(list(self.docs.values()))

    def pin(self, doc):
        if doc["document_id"] in self.pin_fail:
            raise OSError("Cannot read versionless source")
        doc = deepcopy(doc)
        if doc["arrival_status"] == "landed" and not doc["source_version"] and not doc["content_sha256"]:
            doc["content_sha256"] = hashlib.sha256(self.blobs[doc["document_id"]]).hexdigest()
        return doc

    def read(self, doc):
        self.reads += 1
        return self.blobs[doc["document_id"]]

    def assert_current(self, doc):
        if self.stale or self.pin(self.docs[doc["document_id"]]) != doc:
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

    def exists(self, key, fingerprint):
        return (key, fingerprint) in self.items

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

    def has_unverified(self):
        return any(row["access_status"] != "verified" for rows in self.data.values() for row in rows)

    def publications(self):
        return [dict(document_id=key, fingerprint=rows[0]["fingerprint"],
                     artifact_path=rows[0]["artifact_path"]) for key, rows in self.data.items()]

    def read_rows(self, key):
        return deepcopy(self.data[key])

    def verify(self, key, rows):
        def normalized(records):
            return {row["chunk_id"]: dict(row, chunk_json=json.loads(row["chunk_json"])) for row in records}
        if normalized(rows) != normalized(self.data[key]):
            raise RuntimeError("Gold parity failure")
        return True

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

    def record_success(self, key, fingerprint, path, deleted, *, force_sync=False):
        if self.crash:
            raise RuntimeError("ledger unavailable")
        old = self.data.get(key, {})
        if force_sync or old.get("fingerprint") != fingerprint or old.get("deleted") != deleted:
            self.pending[key] = fingerprint
        self.data[key] = dict(fingerprint=fingerprint, artifact_path=path, deleted=deleted)

    def record_failure(self, key, fingerprint, error_code):
        self.data.setdefault(key, {}).update(attempt_fingerprint=fingerprint, error_code=error_code)

    def committed_documents(self):
        return [key for key, row in self.data.items() if row.get("fingerprint") and not row.get("deleted")]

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
    assert rig.gold.commits == 0 and [x.get("kind") for x in rig.artifacts.items.values()] == ["extraction"]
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
    assert rig.gold.commits == 0 and len(rig.artifacts.items) == 3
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


def test_unchanged_missing_artifact_restored_without_model_or_index_calls(rig):
    rig.source.put("A", b"First")
    assert rig.run().published == 1
    rig.artifacts.items.clear()
    before = rig.reader.calls, rig.embed.calls, rig.gold.commits, rig.index.calls
    report = rig.run()
    assert report.recovered == 1 and report.success
    assert rig.artifacts.items
    assert before == (rig.reader.calls, rig.embed.calls, rig.gold.commits, rig.index.calls)


def test_source_advances_after_gold_commit_and_ledger_crash(rig):
    rig.source.put("A", b"Old exact evidence")
    rig.state.crash = True
    assert rig.run().failed == 1
    rig.state.crash = False
    rig.source.put("A", b"New version", "2")
    rig.reader.fail = True
    report = rig.run()
    assert report.failed == 1 and report.recovered == 1 and report.synced
    assert rig.gold.data["A"][0]["content"] == "Old exact evidence"
    assert rig.state.data["A"]["fingerprint"] == rig.gold.data["A"][0]["fingerprint"]
    assert rig.state.data["A"]["error_code"] == "RuntimeError"


def test_sync_only_reconciles_previous_commit_even_if_source_and_artifact_disappear(rig):
    rig.source.put("A", b"First")
    rig.state.crash = True
    assert rig.run().failed == 1
    rig.source.docs.clear()
    rig.artifacts.items.clear()
    rig.state.crash = False
    report = rig.pipeline().run(sync_only=True)
    assert report.recovered == 1 and report.synced and report.success
    assert rig.reader.calls == rig.embed.calls == rig.gold.commits == 1
    assert rig.artifacts.items


def test_corrupt_committed_rows_are_not_reconciled(rig):
    rig.source.put("A", b"First")
    rig.state.crash = True
    assert rig.run().failed == 1
    rig.state.crash = False
    rig.gold.data["A"][0]["content"] = "Corrupt content"
    report = rig.pipeline().run(sync_only=True)
    assert report.sync_failed and not report.success
    assert rig.index.calls == 0


def test_pin_failure_isolated_to_one_versionless_document(rig):
    rig.source.put("A", b"Unavailable", None)
    rig.source.pin_fail.add("A")
    rig.source.put("B", b"Good")
    report = rig.run()
    assert report.failed == 1 and report.published == 1
    assert list(rig.gold.data) == ["B"]
    assert rig.reader.calls == rig.embed.calls == 1


def test_missing_gold_without_tombstone_or_source_is_not_healthy(rig):
    rig.source.put("A", b"First")
    assert rig.run().success
    rig.source.docs.clear()
    rig.gold.data.clear()
    report = rig.pipeline().run(sync_only=True)
    assert report.sync_failed and not report.success
    assert rig.index.calls == 1


def test_republish_same_fingerprint_after_gold_loss_forces_sync(rig):
    rig.source.put("A", b"First")
    rig.run()
    rig.gold.data.clear()
    report = rig.run()
    assert report.published == 1 and report.synced
    assert rig.index.calls == 2 and rig.embed.calls == 1


@pytest.mark.parametrize("key,value", [
    ("EQUIPMENT_CODE_PATTERN", ""),
    ("EQUIPMENT_CODE_PATTERN", ".*"),
    ("GOLD_ARTIFACT_ROOT", ENV["BRONZE_ROOT"].upper().replace("/VOLUMES/", "/Volumes/") + "/artifacts"),
    ("GOLD_ARTIFACT_ROOT", "/Volumes/example/gold/volume/\ninvalid"),
])
def test_additional_invalid_config_contracts(key, value):
    with pytest.raises(ValueError):
        Config.from_env(ENV | {key: value})


def test_real_reader_formats_via_job_pipeline(rig):
    from io import BytesIO
    import pymupdf
    import docx
    import openpyxl
    import pptx
    from pptx.util import Inches
    from ingestion.readers.document_reader import DocumentReader

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 150), "PDF alarm P-101")
        rig.source.put("pdf", pdf.tobytes(), name="manual.pdf")
    word = docx.Document()
    word.add_paragraph("Word alarm P-102")
    out = BytesIO()
    word.save(out)
    rig.source.put("word", out.getvalue(), name="manual.docx")
    workbook = openpyxl.Workbook()
    workbook.active.append(["Name of alarm", "Alarm text/description"])
    workbook.active.append(["Alarm P-103", "Workbook evidence"])
    out = BytesIO()
    workbook.save(out)
    rig.source.put("excel", out.getvalue(), name="alarms.xlsx")
    slides = pptx.Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[6])
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1)).text = "Slide alarm P-104"
    out = BytesIO()
    slides.save(out)
    rig.source.put("slides", out.getvalue(), name="slides.pptx")

    def unexpected_ocr(blob):
        pytest.fail("No raster content expected")

    actual_reader = DocumentReader(unexpected_ocr)
    def builder(config, **kwargs):
        return IngestionPipeline(config, rig.source, actual_reader, rig.embed,
                                 rig.artifacts, rig.gold, rig.state, rig.index)

    output = []
    assert main([], env=ENV, builder=builder, output=output.append) == 0
    assert json.loads(output[-1])["published"] == 4
    for key, code in zip(("pdf", "word", "excel", "slides"), ("P-101", "P-102", "P-103", "P-104")):
        assert code in rig.gold.data[key][0]["content"]
        assert code in json.loads(rig.gold.data[key][0]["equipment_codes"])
    assert main([], env=ENV, builder=builder, output=output.append) == 0
    assert json.loads(output[-1])["unchanged"] == 4
    assert rig.embed.calls == 4 and rig.gold.commits == 4 and rig.index.calls == 1


def test_long_real_docx_split_preserving_all_text_and_codes(rig):
    from io import BytesIO
    import docx
    from ingestion.readers.document_reader import DocumentReader
    from ingestion.chunking.token_budget import TokenBudget

    words = [f"word{i}" for i in range(700)] + ["P-101", "condition", "end"]
    original = " ".join(words)
    word = docx.Document()
    word.add_paragraph(original)
    stream = BytesIO()
    word.save(stream)
    rig.source.put("A", stream.getvalue(), name="large.docx")
    cfg = Config.from_env(ENV | {"EMBEDDING_BATCH_SIZE": "2"})
    reader = DocumentReader(lambda _: pytest.fail("No OCR expected"))
    pipeline = IngestionPipeline(cfg, rig.source, reader, rig.embed, rig.artifacts,
                                 rig.gold, rig.state, rig.index)
    assert pipeline.run().published == 1
    rows = rig.gold.data["A"]
    assert len(rows) > 2
    assert " ".join(row["content"] for row in rows).split() == words
    assert all(TokenBudget.fits(row["content"]) and len(row["content"].encode("utf-8")) <= 480 for row in rows)
    assert any("P-101" in row["equipment_code_values"] for row in rows)
    assert all(row["acl_principals"] == ["group-a"] for row in rows)
    chunks = [json.loads(row["chunk_json"]) for row in rows]
    for i, row in enumerate(chunks):
        segment = row["chunk_segment"]
        assert segment["segment"] == i and segment["segment_count"] == len(chunks)
        assert original[segment["start"]:segment["end"]] == rows[i]["content"]
        assert row["document_metadata"]["document_name"] == "large.docx"


@pytest.mark.parametrize("unit", ["ﬃ", "İ", "각", "ﷺ", "é", "𠀀", "🙂", "ß", "Ａ", "K", "Ω", "Å"])
def test_conservative_multilingual_budget_and_no_truncation(unit):
    import unicodedata
    from ingestion.chunking.token_budget import TokenBudget
    from ingestion.chunking.contracts import chunk_text
    text = (unit * 700) + " P-101 end"
    chunk = {"content": [text], "tables": [{"data": [["A", "B"]]}],
             "images": ["doc#image"], "document_metadata": {"document_name": "doc"}}
    parts = TokenBudget.split(chunk, text, 3)
    assert len(parts) > 1
    cursor = 0
    for index, part in enumerate(parts):
        segment = part["chunk_segment"]
        assert segment["source_chunk"] == 3 and segment["segment"] == index
        content = chunk_text(part)
        assert TokenBudget.fits(content)
        assert len(content.encode("utf-8")) <= 480
        assert len(unicodedata.normalize("NFKD", content.casefold()).encode("utf-8")) <= 480
        assert len(unicodedata.normalize("NFD", content.lower()).encode("utf-8")) <= 480
        assert len(unicodedata.normalize("NFKD", content).casefold().encode("utf-8")) <= 480
        assert text[cursor:segment["start"]].strip() == ""
        assert content == text[segment["start"]:segment["end"]]
        cursor = segment["end"]
        assert part["tables"] == chunk["tables"] and part["images"] == chunk["images"]
    assert text[cursor:].strip() == ""
    assert any("P-101" in chunk_text(part) for part in parts)


def test_preserves_paragraph_and_equipment_code_boundary():
    from ingestion.chunking.token_budget import TokenBudget
    from ingestion.chunking.contracts import chunk_text
    text = "a " * 235 + "Paragraph 1.\nP-101 alarm detail " + "b " * 250
    parts = TokenBudget.split({"content": [text]}, text.strip(), 0)
    assert any("P-101" in chunk_text(part) for part in parts)
    assert all(TokenBudget.fits(chunk_text(part)) for part in parts)


def test_batch_two_failure_resumes_only_missing_batches(rig):
    rig.source.put("A", b"First\nSecond\nThird\nFourth\nFifth")
    cfg = Config.from_env(ENV | {"EMBEDDING_BATCH_SIZE": "2"})
    calls = []
    original = rig.embed.embed
    def flaky(texts):
        calls.append(list(texts))
        if len(calls) == 2:
            raise TimeoutError("model unavailable")
        return original(texts)
    rig.embed.embed = flaky
    first = rig.pipeline(cfg).run()
    assert first.failed == 1 and rig.gold.commits == 0
    assert rig.reader.calls == 1 and rig.source.reads == 1
    assert [x["kind"] for x in rig.artifacts.items.values()] == ["extraction", "embedding_batch"]
    second = rig.pipeline(cfg).run()
    assert second.published == 1 and second.synced
    assert rig.reader.calls == 1 and rig.source.reads == 1
    assert calls == [["First", "Second"], ["Third", "Fourth"], ["Third", "Fourth"], ["Fifth"]]
    assert len(rig.gold.data["A"]) == 5


def test_corrupt_batch_checkpoint_fails_closed(rig):
    rig.source.put("A", b"First\nSecond")
    cfg = Config.from_env(ENV | {"EMBEDDING_BATCH_SIZE": "1"})
    calls = []
    original = rig.embed.embed
    def flaky(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise TimeoutError("retry")
        return original(texts)
    rig.embed.embed = flaky
    assert rig.pipeline(cfg).run().failed == 1
    for item in rig.artifacts.items.values():
        if item.get("kind") == "embedding_batch":
            item["texts_sha256"] = "wrong"
    assert rig.pipeline(cfg).run().failed == 1
    assert len(calls) == 2 and rig.gold.commits == 0


def test_quarantined_pending_manifest_row_does_not_block_healthy_or_sync(rig):
    rig.source.put("old", b"old")
    rig.index.fail = True
    assert rig.run().sync_failed
    rig.index.fail = False
    rig.source.docs["bad"] = {"document_id": "bad", "manifest_error": "INVALID_MANIFEST_METADATA"}
    rig.source.put("new", b"new")
    report = rig.run()
    assert report.failed == 1 and report.published == 1 and report.synced
    assert set(rig.gold.data) == {"old", "new"}
    assert rig.state.data["bad"]["error_code"] == "INVALID_MANIFEST_METADATA"
    assert not rig.state.pending


def test_duplicate_manifest_stays_globally_fatal_with_no_writes(rig):
    doc = make_doc("A")
    rig.source.list_documents = lambda: [doc, dict(doc)]
    with pytest.raises(ValueError, match="unique stable"):
        rig.run()
    assert not rig.gold.data and not rig.artifacts.items


def test_recipe_includes_internal_chunking_and_schema_contract():
    from ingestion.chunking.token_budget import TokenBudget
    cfg = Config.from_env(ENV)
    assert cfg.recipe_version == ENV["INGESTION_RECIPE_VERSION"] + "|" + TokenBudget.RECIPE



def test_actual_sharepoint_state_job_first_repeat_changed_no_index(rig):
    from io import BytesIO
    import docx
    from ingestion.source.bronze import BronzeSource
    from ingestion.readers.document_reader import DocumentReader
    from ingestion.chunking.contracts import digest
    from test_services import Spark, Files

    cfg = Config.from_env(ENV | {
        "BRONZE_MANIFEST_TABLE": "test.raw.sharepoint_file_state",
        "BRONZE_SOURCE_FORMAT": "sharepoint_file_state",
        "RESTRICTED_GOLD_ONLY": "true",
        "VECTOR_SEARCH_ENDPOINT": "", "VECTOR_SEARCH_INDEX": "",
    })
    path = cfg.bronze_root + "/manual.docx"

    def word_bytes(text):
        document = docx.Document()
        document.add_paragraph(text)
        out = BytesIO()
        document.save(out)
        return out.getvalue()

    first = word_bytes("SharePoint alarm P-101")
    raw = {"source_key": "ops-site", "drive_id": "drive-1", "item_id": "item-1",
           "source_name": "Operations", "file_name": "manual.docx",
           "sharepoint_url": "https://example.test/manual.docx",
           "size_bytes": len(first), "bronze_path": "dbfs:" + path,
           "sha256": hashlib.sha256(first).hexdigest(),
           "incremental_status": "NEW", "is_active": True, "last_modified": "2026-12-25",
           "last_seen_at": "2026-12-29", "discovered_from_page": "page"}
    spark = Spark([raw])
    files = Files({path: first})
    source = BronzeSource(spark, SimpleNamespace(files=files), cfg.manifest_table, cfg.bronze_root,
                          source_format=cfg.source_format)
    reader = DocumentReader(lambda _: pytest.fail("Native document should not need OCR"))
    pipeline = IngestionPipeline(cfg, source, reader, rig.embed, rig.artifacts, rig.gold, rig.state, None)
    key = digest(["drive-1", "item-1"])

    report = pipeline.run()
    assert report.success and report.published == 1 and report.sync_skipped
    assert report.pending_sync_documents == 1 and not report.synced and rig.index.calls == 0
    row = rig.gold.data[key][0]
    assert row["access_status"] == "pending_unverified"
    assert row["acl_json"] == "[]" and row["acl_principals"] == []
    assert row["content"] == "SharePoint alarm P-101"
    assert json.loads(row["chunk_json"])["document_metadata"]["source_tracking"]["source_key"] == "ops-site"
    old_id = row["chunk_id"]

    raw.update(incremental_status="UNCHANGED", last_seen_at="2026-12-30")
    before = len(files.downloads), rig.embed.calls, rig.gold.commits
    report = pipeline.run()
    assert report.success and report.unchanged == 1 and report.sync_skipped
    assert before == (len(files.downloads), rig.embed.calls, rig.gold.commits)

    changed = word_bytes("Changed alarm P-102")
    files.data[path] = changed
    raw.update(sha256=hashlib.sha256(changed).hexdigest(), size_bytes=len(changed),
               incremental_status="CHANGED")
    report = pipeline.run()
    assert report.success and report.published == 1 and report.pending_sync_documents == 1
    assert rig.gold.data[key][0]["chunk_id"] == old_id
    assert rig.gold.data[key][0]["content"] == "Changed alarm P-102"
    assert rig.embed.calls == 2 and rig.gold.commits == 2

    raw.update(is_active=False, incremental_status="REMOVED")
    report = pipeline.run()
    assert report.success and report.deleted == 0
    assert key in rig.gold.data and rig.index.calls == 0


def test_unverified_dataset_never_syncs_even_if_index_adapter_injected(rig):
    cfg = Config.from_env(ENV | {
        "BRONZE_SOURCE_FORMAT": "sharepoint_file_state", "RESTRICTED_GOLD_ONLY": "true",
        "VECTOR_SEARCH_ENDPOINT": "", "VECTOR_SEARCH_INDEX": "",
    })
    rig.source.put("A", b"Restricted alarm", acl="[]")
    rig.source.docs["A"]["access_status"] = "pending_unverified"
    rig.source.docs["A"]["source_metadata"] = {"source_key": "ops"}
    report = rig.pipeline(cfg).run()
    assert report.success and report.sync_skipped and not report.synced
    assert rig.index.calls == 0 and rig.state.pending


def test_tracking_config_requires_restriction_and_no_index():
    values = ENV | {"BRONZE_SOURCE_FORMAT": "sharepoint_file_state",
                    "VECTOR_SEARCH_ENDPOINT": "", "VECTOR_SEARCH_INDEX": ""}
    with pytest.raises(ValueError, match="RESTRICTED_GOLD_ONLY"):
        Config.from_env(values)
    with pytest.raises(ValueError, match="Leave Vector Search"):
        Config.from_env(values | {"RESTRICTED_GOLD_ONLY": "true", "VECTOR_SEARCH_ENDPOINT": "bad-ep",
                                  "VECTOR_SEARCH_INDEX": "test.gold.idx"})
    assert Config.from_env(values | {"RESTRICTED_GOLD_ONLY": "true"}).index_endpoint == ""
