"""Document extraction and bounded embedding, with immutable resumable checkpoints."""
import hashlib
import logging
from pathlib import PurePosixPath

from ingestion.chunking.contracts import access_values, chunk_text, digest, vector_checked
from ingestion.chunking.token_budget import TokenBudget

log = logging.getLogger(__name__)


class DocumentProcessor:
    def __init__(self, config, source, reader, embeddings, artifacts):
        self.__cfg = config
        self.__source = source
        self.__reader = reader
        self.__embeddings = embeddings
        self.__artifacts = artifacts

    def process(self, doc, version, fingerprint):
        access_status, acl_json = access_values(doc)
        base = {"document_id": doc["document_id"], "fingerprint": fingerprint,
                "source_version": version, "source_path": doc["path"],
                "acl_json": acl_json, "access_status": access_status,
                "source_metadata": doc.get("source_metadata", {}),
                "content_sha256": doc.get("content_sha256"),
                "recipe": self.__cfg.recipe_version, "model": self.__cfg.embedding_endpoint,
                "dimension": self.__cfg.embedding_dimension,
                "code_pattern": self.__cfg.equipment_code_pattern}
        stage = "extraction"
        try:
            chunks, texts = self.__extraction(doc, base)
            stage = "embedding_batch"
            vectors = self.__embed(base, texts)
        except Exception as exc:
            log.error("document_processing_failed stage=%s id_hash=%s error=%s",
                      stage, digest(doc["document_id"])[:16], type(exc).__name__)
            raise
        return {**base, "count": len(chunks), "chunks": chunks, "vectors": vectors}

    def __extraction(self, doc, base):
        key = digest([base["fingerprint"], "extraction"])
        item = self.__artifacts.load(base["document_id"], key)
        if item is None:
            chunks = self.__extract(doc)
            texts = [chunk_text(chunk) for chunk in chunks]
            item = {**base, "kind": "extraction", "count": len(chunks),
                    "texts_sha256": digest(texts), "chunks": chunks}
            self.__artifacts.save(base["document_id"], key, item)
        chunks = item.get("chunks")
        self.__metadata(item, {**base, "kind": "extraction"})
        if not isinstance(chunks, list) or not chunks or item.get("count") != len(chunks):
            raise ValueError("Extraction checkpoint chunk count mismatch")
        texts = [chunk_text(chunk) for chunk in chunks]
        if item.get("texts_sha256") != digest(texts) or not all(TokenBudget.fits(text) for text in texts):
            raise ValueError("Extraction checkpoint text or token budget mismatch")
        return chunks, texts

    def __extract(self, doc):
        blob = self.__source.read(doc)
        if len(blob) > self.__cfg.max_document_bytes:
            raise ValueError("Document exceeds configured size limit")
        if doc.get("content_sha256") and hashlib.sha256(blob).hexdigest() != doc["content_sha256"]:
            raise ValueError("Bronze bytes do not match planned content hash")
        name = PurePosixPath(doc["path"]).relative_to(self.__cfg.bronze_root).as_posix()
        originals = self.__reader.read(name, blob)
        if not originals:
            raise ValueError("No searchable chunks")
        return [segment for ordinal, chunk in enumerate(originals)
                for segment in TokenBudget.split(chunk, chunk_text(chunk), ordinal)]

    def __embed(self, base, texts):
        results = []
        size = self.__cfg.embedding_batch_size
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            expected = {**base, "kind": "embedding_batch", "start": start,
                        "end": start + len(batch), "count": len(batch), "texts_sha256": digest(batch)}
            key = digest([base["fingerprint"], "embedding_batch", expected["start"],
                          expected["end"], expected["texts_sha256"]])
            item = self.__artifacts.load(base["document_id"], key)
            if item is None:
                vectors = self.__vectors(self.__embeddings.embed(batch), len(batch))
                item = {**expected, "vectors": vectors}
                self.__artifacts.save(base["document_id"], key, item)
            self.__metadata(item, expected)
            results.extend(self.__vectors(item.get("vectors"), len(batch)))
        return results

    def __vectors(self, values, count):
        if not isinstance(values, list) or len(values) != count:
            raise ValueError("Embedding checkpoint vector count mismatch")
        return [vector_checked(vector, self.__cfg.embedding_dimension) for vector in values]

    @staticmethod
    def __metadata(payload, expected):
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError("Checkpoint metadata mismatch")
