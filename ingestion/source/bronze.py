"""Read upstream-owned Bronze manifest snapshots and actual landed file bytes."""
import hashlib
import json
import posixpath
import re
from contextlib import closing


class BronzeSource:
    def __init__(self, spark, client, table: str, root: str, max_document_bytes: int = 100 * 1024**2):
        self.__spark = spark
        self.__client = client
        self.__table = table
        if not root.startswith("/Volumes/") or posixpath.normpath(root) != root.rstrip("/"):
            raise ValueError("Bronze root must be a normalized Unity Catalog volume path")
        self.__root = root.rstrip("/") + "/"
        if type(max_document_bytes) is not int or max_document_bytes <= 0:
            raise ValueError("Invalid maximum document size")
        self.__max_document_bytes = max_document_bytes

    def __normalize(self, raw: dict) -> dict:
        document_id = raw.get("document_id")
        version = raw.get("source_version")
        path = raw.get("path")
        status = raw.get("arrival_status")
        deleted = raw.get("confirmed_deleted")
        checksum = raw.get("content_sha256")
        self.__validate_id(document_id)
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise ValueError("Invalid source version")
        if (not isinstance(path, str) or not path.startswith(self.__root)
                or posixpath.normpath(path) != path or "\\" in path
                or any(ord(c) < 32 for c in path) or path == self.__root):
            raise ValueError("Source path escapes or is not a file under the Bronze root")
        if not isinstance(status, str) or status not in {"landed", "pending", "deleted"} or type(deleted) is not bool:
            raise ValueError("Invalid arrival status or deletion confirmation")
        if (status == "deleted") != deleted:
            raise ValueError("Deletion status lacks explicit confirmation or contradicts arrival status")
        try:
            acl = json.loads(raw.get("acl_json"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Missing or invalid ACL JSON") from exc
        if (not isinstance(acl, list) or not acl
                or any(not isinstance(x, str) or not x.strip() or x != x.strip() or x.casefold() in {"*", "all", "public"}
                       for x in acl)):
            raise ValueError("ACL must contain authoritative nonempty principal IDs")
        if checksum is not None:
            if not isinstance(checksum, str) or not re.fullmatch("[0-9a-fA-F]{64}", checksum):
                raise ValueError("Invalid upstream content SHA256")
            checksum = checksum.lower()
        return dict(document_id=document_id, source_version=version, path=path,
                    acl_json=json.dumps(sorted(set(acl)), separators=(",", ":"),
                                        ensure_ascii=False),
                    arrival_status=status, confirmed_deleted=deleted,
                    content_sha256=checksum)

    def pin(self, raw: dict) -> dict:
        """Pin a single normalized document; byte-read failures stay document-local."""
        doc = self.__normalize(raw)
        if doc["arrival_status"] == "landed" and doc["source_version"] is None and not doc["content_sha256"]:
            # A mutable filename or modified timestamp is not a version. Pin real bytes.
            doc["content_sha256"] = hashlib.sha256(self.read(doc)).hexdigest()
        return doc

    @staticmethod
    def __validate_id(document_id) -> None:
        if (not isinstance(document_id, str) or not document_id.strip()
                or document_id != document_id.strip() or any(ord(c) < 32 for c in document_id)):
            raise ValueError("Missing or invalid stable document ID")

    def list_documents(self) -> list[dict]:
        # Validate identity coverage before quarantine: ambiguous IDs cannot be
        # safely associated with existing Gold rows. SDK errors remain fatal.
        rows = [row.asDict(recursive=True)
                for row in self.__spark.table(self.__table).toLocalIterator()]
        ids = [row.get("document_id") for row in rows]
        for doc_id in ids:
            self.__validate_id(doc_id)
        if len(ids) != len(set(ids)):
            raise ValueError("Upstream manifest contains duplicate document IDs")
        docs = []
        for raw in rows:
            try:
                docs.append(self.__normalize(raw))
            except ValueError:
                # Never propagate untrusted metadata in the quarantine record.
                docs.append({"document_id": raw["document_id"],
                             "manifest_error": "INVALID_MANIFEST_METADATA"})
        return docs

    def read(self, doc: dict) -> bytes:
        normalized = self.__normalize(doc)
        if normalized["arrival_status"] != "landed":
            raise ValueError("Only landed documents may be read")
        response = self.__client.files.download(normalized["path"])
        if response.contents is None:
            raise ValueError("Bronze file is missing binary content")
        data = bytearray()
        with closing(response.contents) as stream:
            while True:
                remaining = self.__max_document_bytes - len(data)
                block = stream.read(min(1024**2, remaining + 1))
                if not isinstance(block, bytes):
                    raise ValueError("Bronze file is missing binary content")
                if not block:
                    break
                data.extend(block)
                if len(data) > self.__max_document_bytes:
                    raise ValueError("Bronze document exceeds configured byte limit")
        if not data:
            raise ValueError("Bronze file is empty or missing binary content")
        length = getattr(response, "content_length", None)
        if length is not None and length != len(data):
            raise ValueError("Bronze download length does not match declared content length")
        data = bytes(data)
        if normalized["content_sha256"] and hashlib.sha256(data).hexdigest() != normalized["content_sha256"]:
            raise ValueError("Bronze bytes changed or upstream checksum does not match")
        return data

    def assert_current(self, doc: dict) -> None:
        # Column expressions safely bind the ID as data, not interpolated SQL.
        df = self.__spark.table(self.__table)
        rows = df.filter(df["document_id"] == doc["document_id"]).limit(2).collect()
        if len(rows) != 1:
            raise ValueError("Upstream manifest changed or document ID is ambiguous")
        raw = rows[0].asDict(recursive=True)
        current = self.pin(raw)
        if current != doc:
            raise ValueError("Source manifest changed during processing")
        # A checksum pins bytes even if the landing path is mutable.
        # If pin() computed the fallback hash it already downloaded the current
        # bytes. A checksum supplied by upstream still requires verification.
        if current["arrival_status"] == "landed" and raw.get("content_sha256"):
            self.read(current)
