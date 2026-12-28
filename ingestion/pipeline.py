"""Daily incremental ingestion; pure orchestration with injected services."""
from dataclasses import dataclass, asdict
import hashlib
import logging
from pathlib import PurePosixPath
from .contracts import canonical_acl, chunk_text, digest, gold_rows

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    planned: int = 0
    published: int = 0
    deleted: int = 0
    unchanged: int = 0
    recovered: int = 0
    failed: int = 0
    synced: bool = False
    sync_failed: bool = False

    @property
    def success(self):
        return self.failed == 0 and not self.sync_failed

    def as_dict(self):
        return asdict(self) | {"success": self.success}


class IngestionPipeline:
    def __init__(self, config, source, reader, embeddings, artifacts, gold, state, index):
        self.__cfg = config
        self.__source = source
        self.__reader = reader
        self.__embeddings = embeddings
        self.__artifacts = artifacts
        self.__gold = gold
        self.__state = state
        self.__index = index

    def run(self) -> RunReport:
        report = RunReport()
        # Materialize and validate the authoritative manifest before any changes.
        docs = list(self.__source.list_documents())
        ids = [doc.get("document_id") for doc in docs]
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("Manifest requires unique stable document IDs")
        for doc in docs:
            if doc.get("arrival_status") != "landed" and not (
                    doc.get("arrival_status") == "deleted" and doc.get("confirmed_deleted") is True):
                continue
            report.planned += 1
            fingerprint = "unknown"
            try:
                source_version, fingerprint = self.__identity(doc)
                outcome = self.__process(doc, source_version, fingerprint)
                setattr(report, outcome, getattr(report, outcome) + 1)
            except Exception as exc:
                report.failed += 1
                # IDs are stable opaque identifiers; don't log full paths, source text or exceptions.
                log.error("document_failed id_hash=%s error=%s", digest(doc["document_id"])[:16],
                          type(exc).__name__)
                try:
                    self.__state.record_failure(doc["document_id"], fingerprint, type(exc).__name__)
                except Exception:
                    log.error("failed_to_record_document_failure id_hash=%s", digest(doc["document_id"])[:16])
        self.__sync(report)
        return report

    def sync_only(self) -> RunReport:
        """Retry the durable pending index sync without reading any source documents."""
        report = RunReport()
        self.__sync(report)
        return report

    def __sync(self, report):
        try:
            pending = self.__state.sync_pending()
            if pending:
                self.__index.sync()
                self.__state.mark_synced(pending)
                report.synced = True
        except Exception as exc:
            log.error("index_sync_failed error=%s", type(exc).__name__)
            report.sync_failed = True

    def __identity(self, doc):
        status = doc.get("arrival_status")
        version = doc.get("source_version")
        content_hash = doc.get("content_sha256")
        if not version and not content_hash and status != "deleted":
            raise ValueError("Document requires an upstream version or verified SHA256")
        if status == "deleted":
            if not version:
                raise ValueError("Confirmed tombstone requires a source version")
            return version, digest([doc["document_id"], version, "deleted"])
        acl = canonical_acl(doc["acl_json"])
        version = version or f"sha256:{content_hash}"
        return version, digest({
            "document_id": doc["document_id"], "version": version,
            "sha256": content_hash, "path": doc["path"], "acl": acl,
            "recipe": self.__cfg.recipe_version,
            "model": self.__cfg.embedding_endpoint,
            "dimension": self.__cfg.embedding_dimension,
            "code_pattern": self.__cfg.equipment_code_pattern,
        })

    def __process(self, doc, version, fingerprint):
        key = doc["document_id"]
        old = self.__gold.current(key)
        state = self.__state.get(key) or {}
        prior = old["fingerprint"] if old else None
        deleted = doc["arrival_status"] == "deleted"
        if deleted:
            self.__source.assert_current(doc)
            if state.get("fingerprint") == fingerprint and state.get("deleted") is True and not old:
                return "unchanged"
            path = self.__artifacts.save(key, fingerprint, {
                "document_id": key, "fingerprint": fingerprint, "source_version": version,
                "deleted": True,
            })
            self.__source.assert_current(doc)
            if old:
                self.__gold.publish(key, fingerprint, path, [], prior, deleted=True)
            self.__state.record_success(key, fingerprint, path, True)
            return "deleted"

        if old and prior == fingerprint:
            if (state.get("fingerprint") == fingerprint and not state.get("deleted")
                    and state.get("artifact_path") == old["artifact_path"]
                    and not state.get("error_code")):
                return "unchanged"
            # Commit succeeded before ledger update. Restore the artifact, if needed,
            # directly from the committed rows (no OCR or embedding).
            payload = self.__artifacts.load(key, fingerprint)
            if payload is None:
                rows = sorted(self.__gold.read_rows(key), key=lambda row: row["chunk_number"])
                if not rows:
                    raise ValueError("Cannot recover committed document with no rows")
                import json
                payload = self.__payload(doc, version, fingerprint,
                                         [json.loads(row["chunk_json"]) for row in rows],
                                         [row["embedding"] for row in rows])
            self.__validated_rows(doc, version, fingerprint, payload, old["artifact_path"])
            path = self.__artifacts.save(key, fingerprint, payload)
            if path != old["artifact_path"]:
                raise ValueError("Recovered artifact location differs from Gold")
            self.__source.assert_current(doc)
            self.__state.record_success(key, fingerprint, path, False)
            return "recovered"

        payload = self.__artifacts.load(key, fingerprint)
        if payload is None:
            blob = self.__source.read(doc)
            if len(blob) > self.__cfg.max_document_bytes:
                raise ValueError("Document exceeds configured size limit")
            if doc.get("content_sha256") and hashlib.sha256(blob).hexdigest() != doc["content_sha256"]:
                raise ValueError("Bronze bytes do not match planned content hash")
            name = PurePosixPath(doc["path"]).relative_to(self.__cfg.bronze_root).as_posix()
            chunks = self.__reader.read(name, blob)
            if not chunks:
                raise ValueError("No searchable chunks")
            texts = [chunk_text(chunk) for chunk in chunks]
            vectors = self.__embeddings.embed(texts)
            payload = self.__payload(doc, version, fingerprint, chunks, vectors)
        # Validate before durable checkpoint; revalidate before publication.
        self.__validated_rows(doc, version, fingerprint, payload, "")
        path = self.__artifacts.save(key, fingerprint, payload)
        rows = self.__validated_rows(doc, version, fingerprint, payload, path)
        self.__source.assert_current(doc)
        self.__gold.publish(key, fingerprint, path, rows, prior)
        self.__state.record_success(key, fingerprint, path, False)
        return "published"

    def __payload(self, doc, version, fingerprint, chunks, vectors):
        return {"document_id": doc["document_id"], "fingerprint": fingerprint,
                "source_version": version, "source_path": doc["path"],
                "acl_json": canonical_acl(doc["acl_json"]),
                "recipe": self.__cfg.recipe_version, "model": self.__cfg.embedding_endpoint,
                "dimension": self.__cfg.embedding_dimension, "count": len(chunks),
                "chunks": chunks, "vectors": vectors}

    def __validated_rows(self, doc, version, fingerprint, payload, path):
        expected = {"document_id": doc["document_id"], "fingerprint": fingerprint,
                    "source_version": version, "source_path": doc["path"],
                    "acl_json": canonical_acl(doc["acl_json"]),
                    "recipe": self.__cfg.recipe_version, "model": self.__cfg.embedding_endpoint,
                    "dimension": self.__cfg.embedding_dimension}
        if any(payload.get(key) != val for key, val in expected.items()):
            raise ValueError("Checkpoint metadata mismatch")
        chunks, vectors = payload.get("chunks"), payload.get("vectors")
        if not isinstance(chunks, list) or not isinstance(vectors, list) or payload.get("count") != len(chunks):
            raise ValueError("Checkpoint chunk/vector count mismatch")
        return gold_rows(doc, fingerprint, version, chunks, vectors, path,
                         self.__cfg.embedding_dimension, self.__cfg.equipment_code_pattern)
