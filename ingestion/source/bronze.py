"""Read upstream-owned Bronze manifests and SharePoint file-state snapshots."""
import hashlib
import json
import posixpath
import re
from contextlib import closing

from ingestion.chunking.contracts import digest


class BronzeSource:
    def __init__(self, spark, client, table: str, root: str, max_document_bytes: int = 100 * 1024**2,
                 source_format: str = "manifest"):
        self.__spark = spark
        self.__client = client
        self.__table = table
        if not root.startswith("/Volumes/") or posixpath.normpath(root) != root.rstrip("/"):
            raise ValueError("Bronze root must be a normalized Unity Catalog volume path")
        self.__root = root.rstrip("/") + "/"
        if type(max_document_bytes) is not int or max_document_bytes <= 0:
            raise ValueError("Invalid maximum document size")
        self.__max_document_bytes = max_document_bytes
        if source_format not in {"manifest", "sharepoint_file_state"}:
            raise ValueError("Unsupported Bronze source format")
        self.__source_format = source_format

    @staticmethod
    def __validate_id(document_id) -> None:
        if (not isinstance(document_id, str) or not document_id.strip()
                or document_id != document_id.strip() or any(ord(c) < 32 for c in document_id)):
            raise ValueError("Missing or invalid stable document ID")

    def __identity(self, raw):
        if self.__source_format == "manifest":
            doc_id = raw.get("document_id")
            self.__validate_id(doc_id)
            return doc_id
        for field in ("source_key", "drive_id", "item_id"):
            self.__validate_id(raw.get(field))
        return digest([raw["drive_id"], raw["item_id"]])

    @staticmethod
    def __checksum(checksum):
        if checksum is None:
            return None
        if not isinstance(checksum, str) or not re.fullmatch("[0-9a-fA-F]{64}", checksum):
            raise ValueError("Invalid upstream content SHA256")
        return checksum.lower()

    def __source_metadata(self, raw: dict) -> dict:
        fields = ("source_key", "drive_id", "item_id")
        for field in fields:
            self.__validate_id(raw.get(field))
        metadata = {field: raw[field] for field in fields}
        for field in ("source_name", "file_name", "sharepoint_url"):
            value = raw.get(field)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Invalid upstream source metadata")
                metadata[field] = value
        size = raw.get("size_bytes")
        if size is not None:
            if type(size) is not int or size < 0:
                raise ValueError("Invalid upstream tracking size")
            metadata["size_bytes"] = size
        # Volatile discovery timestamps/status must not change document fingerprint.
        return metadata

    @staticmethod
    def __tracking_path(raw):
        path = raw.get("bronze_path")
        if isinstance(path, str) and path.startswith("dbfs:/Volumes/"):
            return path.removeprefix("dbfs:")
        return path

    def __outside_tracking_scope(self, raw):
        path = self.__tracking_path(raw)
        if not isinstance(path, str):
            return False
        # Only a clean, absolute UC file path can be discarded as out-of-scope.
        # A malformed or directory/root path must still go through strict validation.
        parts = path.split("/")
        clean_file = (len(parts) >= 6 and parts[:2] == ["", "Volumes"]
                      and all(part not in {"", ".", ".."} for part in parts[2:])
                      and posixpath.normpath(path) == path and "\\" not in path
                      and not any(ord(char) < 32 or ord(char) == 127 for char in path))
        return clean_file and path != self.__root.rstrip("/") and not path.startswith(self.__root)

    def __from_row(self, raw: dict) -> dict:
        if self.__source_format == "manifest":
            return self.__normalize(raw)
        document_id = self.__identity(raw)
        active = raw.get("is_active")
        status = raw.get("incremental_status")
        if type(active) is not bool:
            raise ValueError("Invalid upstream active flag")
        if active and (not isinstance(status, str) or status.upper() not in {"NEW", "CHANGED", "UNCHANGED"}):
            raise ValueError("Unsupported active SharePoint tracking status")
        path = self.__tracking_path(raw)
        checksum = self.__checksum(raw.get("sha256") or None)
        return self.__normalize({
            "document_id": document_id,
            "source_version": f"sha256:{checksum}" if checksum else None,
            "path": path, "acl_json": "[]", "access_status": "pending_unverified",
            "arrival_status": "landed" if active else "pending",
            "confirmed_deleted": False, "content_sha256": checksum,
            "source_metadata": self.__source_metadata(raw),
        })

    def __normalize(self, raw: dict) -> dict:
        document_id = raw.get("document_id")
        version = raw.get("source_version")
        path = raw.get("path")
        status = raw.get("arrival_status")
        deleted = raw.get("confirmed_deleted")
        checksum = self.__checksum(raw.get("content_sha256"))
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

        if self.__source_format == "sharepoint_file_state":
            # The tracking table contains no authoritative ACLs. Never invent
            # grants, and never treat inactivity as a confirmed deletion.
            if acl != [] or raw.get("access_status") != "pending_unverified" or deleted:
                raise ValueError("Unverified SharePoint tracking ACL or deletion is invalid")
            metadata = raw.get("source_metadata")
            if not isinstance(metadata, dict):
                raise ValueError("Missing upstream source metadata")
            metadata = self.__source_metadata(metadata)
            if document_id != digest([metadata["drive_id"], metadata["item_id"]]):
                raise ValueError("SharePoint tracking identity mismatch")
            if version != (f"sha256:{checksum}" if checksum else None):
                raise ValueError("SharePoint tracking version mismatch")
            extra = {"source_metadata": metadata, "access_status": "pending_unverified"}
        else:
            if (not isinstance(acl, list) or not acl
                    or any(not isinstance(x, str) or not x.strip() or x != x.strip()
                           or x.casefold() in {"*", "all", "public"} for x in acl)):
                raise ValueError("ACL must contain authoritative nonempty principal IDs")
            extra = {}

        return dict(document_id=document_id, source_version=version, path=path,
                    acl_json=json.dumps(sorted(set(acl)), separators=(",", ":"), ensure_ascii=False),
                    arrival_status=status, confirmed_deleted=deleted,
                    content_sha256=checksum, **extra)

    def pin(self, raw: dict) -> dict:
        """Pin a single normalized document; byte-read failures stay document-local."""
        doc = self.__normalize(raw)
        if doc["arrival_status"] == "landed" and doc["source_version"] is None and not doc["content_sha256"]:
            # A mutable filename or modified timestamp is not a version. Pin real bytes.
            checksum = hashlib.sha256(self.read(doc)).hexdigest()
            doc["content_sha256"] = checksum
            if self.__source_format == "sharepoint_file_state":
                doc["source_version"] = f"sha256:{checksum}"
        return doc

    def list_documents(self) -> list[dict]:
        # Validate identity coverage before quarantine: ambiguous IDs cannot be
        # safely associated with existing Gold rows. SDK errors remain fatal.
        rows = [row.asDict(recursive=True)
                for row in self.__spark.table(self.__table).toLocalIterator()]
        if self.__source_format == "sharepoint_file_state":
            rows = [row for row in rows if not self.__outside_tracking_scope(row)]
        ids = [self.__identity(row) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Upstream manifest contains duplicate document IDs")
        docs = []
        for raw, doc_id in zip(rows, ids):
            try:
                docs.append(self.__from_row(raw))
            except ValueError:
                # Never propagate untrusted metadata in the quarantine record.
                docs.append({"document_id": doc_id, "manifest_error": "INVALID_MANIFEST_METADATA"})
        return docs

    def read(self, doc: dict) -> bytes:
        normalized = self.__normalize(doc)
        if normalized["arrival_status"] != "landed":
            raise ValueError("Only landed documents may be read")
        tracked_size = normalized.get("source_metadata", {}).get("size_bytes")
        if tracked_size is not None and tracked_size > self.__max_document_bytes:
            raise ValueError("Bronze tracking size exceeds configured byte limit")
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
        if tracked_size is not None and tracked_size != len(data):
            raise ValueError("Bronze download length does not match upstream tracking size")
        data = bytes(data)
        if normalized["content_sha256"] and hashlib.sha256(data).hexdigest() != normalized["content_sha256"]:
            raise ValueError("Bronze bytes changed or upstream checksum does not match")
        return data

    def assert_current(self, doc: dict) -> None:
        # Column expressions safely bind the ID as data, not interpolated SQL.
        df = self.__spark.table(self.__table)
        if self.__source_format == "sharepoint_file_state":
            metadata = doc["source_metadata"]
            df = df.filter(df["drive_id"] == metadata["drive_id"])
            df = df.filter(df["item_id"] == metadata["item_id"])
            checksum_field = "sha256"
        else:
            df = df.filter(df["document_id"] == doc["document_id"])
            checksum_field = "content_sha256"
        if self.__source_format == "sharepoint_file_state":
            raw_rows = [row.asDict(recursive=True) for row in df.toLocalIterator()]
            raw_rows = [row for row in raw_rows if not self.__outside_tracking_scope(row)]
        else:
            raw_rows = [row.asDict(recursive=True) for row in df.limit(2).collect()]
        if len(raw_rows) != 1:
            raise ValueError("Upstream manifest changed or document ID is ambiguous")
        raw = raw_rows[0]
        current = self.pin(self.__from_row(raw))
        if current != doc:
            raise ValueError("Source manifest changed during processing")
        # If pin() computed the fallback hash it already downloaded the current
        # bytes. A checksum supplied by upstream still requires verification.
        if current["arrival_status"] == "landed" and raw.get(checksum_field):
            self.read(current)
