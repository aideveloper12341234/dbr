"""Immutable versioned Gold Volume checkpoints: integrity, identity and readback."""
import hashlib
import json
import posixpath
from contextlib import closing
from io import BytesIO


class Artifacts:
    @staticmethod
    def __encoded(value) -> bytes:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")

    @staticmethod
    def __exists_conflict(exc: Exception) -> bool:
        return (isinstance(exc, FileExistsError)
                or getattr(exc, "status_code", None) == 409
                or getattr(exc, "error_code", None) in {"RESOURCE_ALREADY_EXISTS", "ALREADY_EXISTS"})

    @staticmethod
    def __missing(exc: Exception) -> bool:
        return (isinstance(exc, FileNotFoundError)
                or getattr(exc, "status_code", None) == 404
                or getattr(exc, "error_code", None) in {"NOT_FOUND", "RESOURCE_DOES_NOT_EXIST"})
    def __init__(self, client, root: str):
        if not root.startswith("/Volumes/") or posixpath.normpath(root) != root.rstrip("/"):
            raise ValueError("Artifact root must be a normalized Unity Catalog volume path")
        self.__client, self.__root = client, root.rstrip("/")

    def __path(self, document_id: str, fingerprint: str) -> str:
        if not isinstance(document_id, str) or not document_id or not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Artifact identity must be nonempty")
        doc_key = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
        version_key = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
        return f"{self.__root}/{doc_key}/{version_key}.json"

    def __read(self, path: str) -> bytes:
        with closing(self.__client.files.download(path).contents) as stream:
            return stream.read()

    def exists(self, document_id: str, fingerprint: str) -> bool:
        """Check metadata only; permission or transport failures are not absence."""
        path = self.__path(document_id, fingerprint)
        try:
            self.__client.files.get_metadata(path)
        except Exception as exc:
            if self.__missing(exc):
                return False
            raise
        return True

    def load(self, document_id: str, fingerprint: str) -> dict | None:
        try:
            data = self.__read(self.__path(document_id, fingerprint))
        except Exception as exc:
            if self.__missing(exc):
                return None
            raise
        envelope = json.loads(data)
        if not isinstance(envelope, dict) or set(envelope) != {
            "document_id", "fingerprint", "payload", "payload_sha256"
        }:
            raise ValueError("Invalid artifact envelope")
        if envelope["document_id"] != document_id or envelope["fingerprint"] != fingerprint:
            raise ValueError("Artifact identity mismatch")
        payload = envelope["payload"]
        if not isinstance(payload, dict) or hashlib.sha256(self.__encoded(payload)).hexdigest() != envelope["payload_sha256"]:
            raise ValueError("Artifact checksum mismatch")
        return payload

    def save(self, document_id: str, fingerprint: str, payload: dict) -> str:
        if not isinstance(payload, dict):
            raise ValueError("Artifact payload must be an object")
        path = self.__path(document_id, fingerprint)
        envelope = dict(document_id=document_id, fingerprint=fingerprint, payload=payload,
                        payload_sha256=hashlib.sha256(self.__encoded(payload)).hexdigest())
        target = self.__encoded(envelope)
        existing = self.load(document_id, fingerprint)
        if existing is None:
            self.__client.files.create_directory(posixpath.dirname(path))
            # Explicitly never overwrite a versioned checkpoint.
            try:
                self.__client.files.upload(path, BytesIO(target), overwrite=False)
            except Exception as exc:
                # An identical concurrent create is safe, but never overwrite or
                # hide a conflicting payload or an unrelated service failure.
                if not self.__exists_conflict(exc):
                    raise
                existing = self.load(document_id, fingerprint)
                if existing is None or self.__encoded(existing) != self.__encoded(payload):
                    raise ValueError("Immutable artifact identity conflict") from exc
        elif self.__encoded(existing) != self.__encoded(payload):
            raise ValueError("Immutable artifact identity conflict")
        if self.__read(path) != target:
            raise ValueError("Artifact readback failed")
        return path
