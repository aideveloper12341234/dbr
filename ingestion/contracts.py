"""Stable identity and validation for the Gold search contract."""
import hashlib
import json
import math
import re
import struct
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def canonical_acl(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("ACL must be an authoritative JSON array")
    obj = json.loads(raw)
    if not isinstance(obj, list) or not obj or any(
            not isinstance(x, str) or not x.strip() or x != x.strip() for x in obj):
        raise ValueError("ACL must contain explicit nonblank principal IDs")
    # A wildcard is not an explicit principal. Never invent public access.
    if any(x.casefold() in {"*", "all", "public"} for x in obj):
        raise ValueError("Wildcard/public ACL is not an approved authorization contract")
    return json.dumps(sorted(set(obj)), ensure_ascii=False, separators=(",", ":"))


def vector_checked(vector, dimension: int) -> list[float]:
    if not isinstance(vector, (list, tuple)) or len(vector) != dimension:
        raise ValueError("Incorrect embedding dimension")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or abs(x) > 3.4028234e38 for x in vector):
        raise ValueError("Invalid float32 embedding value")
    if not any(struct.pack("!f", float(x)) not in {b"\x00" * 4, b"\x80\x00\x00\x00"} for x in vector):
        raise ValueError("Zero embedding after float32 conversion")
    return [float(x) for x in vector]


def chunk_text(chunk: dict) -> str:
    content = chunk.get("content")
    if not isinstance(content, list) or not all(isinstance(x, str) for x in content):
        raise ValueError("Chunk content must be a list of text")
    text = "\n".join(x.strip() for x in content if x.strip())
    if not text:
        raise ValueError("No searchable chunk content")
    return text


def gold_rows(doc: dict, fingerprint: str, source_version: str, chunks: list[dict],
              vectors: list, artifact_path: str, dimension: int, code_pattern: str) -> list[dict]:
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("Chunk/vector count mismatch")
    rows = []
    for ordinal, (chunk, vector) in enumerate(zip(chunks, vectors)):
        text = chunk_text(chunk)
        metadata = chunk.get("document_metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Invalid chunk source metadata")
        metadata = dict(metadata, source_id=doc["document_id"], source_version=source_version,
                        source_path=doc["path"])
        source_name = metadata.get("document_name") or doc["path"].rsplit("/", 1)[-1]
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("Invalid source name")
        metadata["document_name"] = source_name
        chunk = dict(chunk, document_metadata=metadata,
                     content=[x.strip() for x in chunk["content"] if x.strip()])
        codes = sorted({match.group(0).upper() for match in re.finditer(code_pattern, text, re.I)})
        alarm = chunk.get("alarm_name")
        if alarm is not None and not isinstance(alarm, str):
            raise ValueError("Alarm name must be text")
        rows.append({
            "chunk_id": digest([doc["document_id"], ordinal]),
            "document_id": doc["document_id"],
            "source_version": source_version, "fingerprint": fingerprint,
            "artifact_path": artifact_path, "content": text,
            "chunk_json": json.dumps(chunk, ensure_ascii=False, allow_nan=False),
            "embedding": vector_checked(vector, dimension),
            "source_path": doc["path"], "acl_json": canonical_acl(doc["acl_json"]),
            "alarm_code": alarm or "", "equipment_codes": json.dumps(codes, separators=(",", ":")),
            "chunk_number": ordinal, "source_name": source_name,
        })
    if len({row["chunk_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate chunk IDs")
    return rows
