"""Daily incremental ingestion; pure orchestration with injected services."""
import json
import logging
from ingestion.chunking.contracts import access_values, digest, gold_rows, publication_fingerprint
from ingestion.pipeline.run_report import RunReport
from ingestion.pipeline.document_processor import DocumentProcessor

log = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, config, source, reader, embeddings, artifacts, gold, state, index):
        self.__cfg = config
        self.__source = source
        self.__processor = DocumentProcessor(config, source, reader, embeddings, artifacts)
        self.__artifacts = artifacts
        self.__gold = gold
        self.__state = state
        self.__index = index

    def run(self, *, sync_only=False) -> RunReport:
        report = RunReport()
        if not sync_only:
            self.__ingest(report)
        self.__sync(report)
        return report

    def __ingest(self, report):
        # Validate manifest identity before making any changes. Pin fallback bytes
        # per document, so one unavailable versionless file cannot block others.
        docs = list(self.__source.list_documents())
        ids = [doc.get("document_id") for doc in docs]
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("Manifest requires unique stable document IDs")
        for doc in docs:
            if doc.get("manifest_error"):
                report.failed += 1
                log.error("document_quarantined stage=manifest id_hash=%s error=%s",
                          digest(doc["document_id"])[:16], "INVALID_MANIFEST_METADATA")
                self.__record_failure(doc["document_id"], "unknown", "INVALID_MANIFEST_METADATA")
                continue
            if doc.get("arrival_status") != "landed" and not (
                    doc.get("arrival_status") == "deleted" and doc.get("confirmed_deleted") is True):
                continue
            report.planned += 1
            fingerprint = "unknown"
            try:
                doc = self.__source.pin(doc)
                version, fingerprint = self.__identity(doc)
                outcome = self.__process(doc, version, fingerprint)
                setattr(report, outcome, getattr(report, outcome) + 1)
            except Exception as exc:
                report.failed += 1
                log.error("document_failed id_hash=%s error=%s", digest(doc["document_id"])[:16],
                          type(exc).__name__)
                self.__record_failure(doc["document_id"], fingerprint, type(exc).__name__)

    def __record_failure(self, key, fingerprint, error_code):
        try:
            self.__state.record_failure(key, fingerprint, error_code)
        except Exception:
            log.error("failed_to_record_document_failure id_hash=%s", digest(key)[:16])

    def __sync(self, report):
        try:
            self.__reconcile(report)
            pending = self.__state.sync_pending()
            report.pending_sync_documents = len(pending)
            # Gold ingestion does not depend on an index. Never clear pending
            # tokens without a successful approved sync. Never index unverified ACLs.
            if self.__index is None:
                report.sync_skipped = True
                log.info("Vector Search skipped: no approved endpoint; Gold remains available")
                return
            if self.__gold.has_unverified():
                report.sync_skipped = True
                log.warning("Vector Search skipped: unverified source access")
                return
            if pending:
                self.__index.sync()
                self.__state.mark_synced(pending)
                report.synced = True
                report.pending_sync_documents = len(self.__state.sync_pending())
        except Exception as exc:
            log.error("index_sync_failed error=%s", type(exc).__name__)
            report.sync_failed = True

    def __reconcile(self, report):
        # Gold is the commit authority, even if the upstream version changes.
        publications = self.__gold.publications()
        live = {row["document_id"] for row in publications}
        if set(self.__state.committed_documents()) - live:
            raise RuntimeError("Ledger contains a live publication absent from Gold; reconcile the tombstone or restore data")
        for committed in publications:
            key = committed["document_id"]
            state = self.__state.get(key) or {}
            if self.__matches(state, committed):
                continue
            self.__recover(key, committed)
            if state.get("error_code") and state.get("attempt_fingerprint") not in (
                    None, committed["fingerprint"]):
                self.__state.record_failure(key, state["attempt_fingerprint"], state["error_code"])
            report.recovered += 1

    @staticmethod
    def __matches(state, committed):
        return (state.get("fingerprint") == committed["fingerprint"]
                and not state.get("deleted")
                and state.get("artifact_path") == committed["artifact_path"])

    def __identity(self, doc):
        status = doc.get("arrival_status")
        version = doc.get("source_version")
        content_hash = doc.get("content_sha256")
        if status == "deleted":
            if not version:
                raise ValueError("Confirmed tombstone requires a source version")
            return version, digest([doc["document_id"], version, "deleted"])
        if not version and not content_hash:
            raise ValueError("Document requires an upstream version or verified SHA256")
        version = version or f"sha256:{content_hash}"
        return version, publication_fingerprint(
            doc, version, self.__cfg.recipe_version, self.__cfg.embedding_endpoint,
            self.__cfg.embedding_dimension, self.__cfg.equipment_code_pattern)

    def __process(self, doc, version, fingerprint):
        key = doc["document_id"]
        old = self.__gold.current(key)
        state = self.__state.get(key) or {}
        prior = old["fingerprint"] if old else None
        if doc["arrival_status"] == "deleted":
            return self.__delete(doc, version, fingerprint, old, state)

        if old and prior == fingerprint:
            if (self.__matches(state, old) and not state.get("error_code")
                    and self.__artifacts.exists(key, fingerprint)):
                return "unchanged"
            # The artifact can be restored from self-describing committed rows;
            # verify full Gold parity before updating the ledger.
            self.__recover(key, old)
            return "recovered"

        return self.__publish(doc, version, fingerprint, prior)

    def __delete(self, doc, version, fingerprint, old, state):
        key = doc["document_id"]
        self.__source.assert_current(doc)
        if (state.get("fingerprint") == fingerprint and state.get("deleted") is True and not old
                and not state.get("error_code") and self.__artifacts.exists(key, fingerprint)):
            return "unchanged"
        path = self.__artifacts.save(key, fingerprint, {
            "document_id": key, "fingerprint": fingerprint, "source_version": version,
            "deleted": True,
        })
        self.__source.assert_current(doc)
        if old:
            self.__gold.publish(key, fingerprint, path, [], old["fingerprint"], deleted=True)
        self.__state.record_success(key, fingerprint, path, True, force_sync=bool(old))
        return "deleted"

    def __publish(self, doc, version, fingerprint, prior):
        key = doc["document_id"]
        payload = self.__artifacts.load(key, fingerprint)
        if payload is None:
            payload = self.__processor.process(doc, version, fingerprint)
        self.__validated_rows(doc, version, fingerprint, payload, "")
        path = self.__artifacts.save(key, fingerprint, payload)
        rows = self.__validated_rows(doc, version, fingerprint, payload, path)
        self.__source.assert_current(doc)
        self.__gold.publish(key, fingerprint, path, rows, prior)
        self.__state.record_success(key, fingerprint, path, False, force_sync=True)
        return "published"

    def __recover(self, key, committed):
        fingerprint, expected_path = committed["fingerprint"], committed["artifact_path"]
        payload = self.__artifacts.load(key, fingerprint)
        if payload is None:
            rows = self.__gold.read_rows(key)
            if not rows:
                raise ValueError("Cannot recover committed document with no rows")
            rows = sorted(rows, key=lambda row: row["chunk_number"])
            chunks = [json.loads(row["chunk_json"]) for row in rows]
            publication = chunks[0].get("ingestion_publication")
            if (not isinstance(publication, dict)
                    or set(publication) != {"recipe", "model", "dimension", "code_pattern", "content_sha256", "access_status", "source_metadata"}
                    or any(chunk.get("ingestion_publication") != publication for chunk in chunks)):
                raise ValueError("Gold publication metadata missing or inconsistent; explicit migration required")
            first = rows[0]
            payload = {
                "document_id": key, "fingerprint": fingerprint,
                "source_version": first["source_version"], "source_path": first["source_path"],
                "acl_json": first["acl_json"],
                **publication,
                "count": len(chunks), "chunks": chunks,
                "vectors": [row["embedding"] for row in rows],
            }
        if payload.get("document_id") != key or payload.get("fingerprint") != fingerprint:
            raise ValueError("Committed checkpoint identity mismatch")
        doc = {"document_id": key, "path": payload["source_path"], "acl_json": payload["acl_json"],
               "content_sha256": payload.get("content_sha256"), "access_status": payload["access_status"],
               "source_metadata": payload.get("source_metadata", {})}
        rows = self.__validated_rows(doc, payload["source_version"], fingerprint,
                                     payload, expected_path, current_recipe=False)
        self.__gold.verify(key, rows)
        path = self.__artifacts.save(key, fingerprint, payload)
        if path != expected_path:
            raise ValueError("Recovered artifact location differs from Gold")
        self.__state.record_success(key, fingerprint, path, False)

    def __validated_rows(self, doc, version, fingerprint, payload, path, current_recipe=True):
        config = {"recipe": self.__cfg.recipe_version, "model": self.__cfg.embedding_endpoint,
                  "dimension": self.__cfg.embedding_dimension,
                  "code_pattern": self.__cfg.equipment_code_pattern}
        if not current_recipe:
            config = {k: payload.get(k) for k in config}
            if (config["dimension"] != 1024 or config["model"] != "databricks-bge-large-en"
                    or not isinstance(config["recipe"], str) or not config["recipe"]
                    or not isinstance(config["code_pattern"], str) or not config["code_pattern"]):
                raise ValueError("Invalid recovered publication configuration")
        access_status, acl_json = access_values(doc)
        expected = {"document_id": doc["document_id"], "fingerprint": fingerprint,
                    "source_version": version, "source_path": doc["path"],
                    "acl_json": acl_json, "access_status": access_status,
                    "source_metadata": doc.get("source_metadata", {}),
                    "content_sha256": doc.get("content_sha256"), **config}
        if any(payload.get(key) != val for key, val in expected.items()):
            raise ValueError("Checkpoint metadata mismatch")
        if publication_fingerprint(doc, version, config["recipe"], config["model"],
                                   config["dimension"], config["code_pattern"]) != fingerprint:
            raise ValueError("Checkpoint fingerprint mismatch")
        chunks, vectors = payload.get("chunks"), payload.get("vectors")
        if not isinstance(chunks, list) or not isinstance(vectors, list) or payload.get("count") != len(chunks):
            raise ValueError("Checkpoint chunk/vector count mismatch")
        return gold_rows(doc, fingerprint, version, chunks, vectors, path,
                         config["dimension"], config["code_pattern"], config["recipe"], config["model"])
