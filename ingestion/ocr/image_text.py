"""Attach extracted OCR text and image provenance to a chunk."""
from __future__ import annotations

from typing import Callable

from ingestion.chunking.chunk import Chunk
from ingestion.ocr.image_normalizer import ImageNormalizer
from ingestion.ocr.image_format_rejected import ImageFormatRejected
from ingestion.ocr.service_error import OCRServiceError

class ImageText:
    def __init__(self, recognize: Callable[[bytes], str]):
        self.__recognize = recognize

    def extract(self, chunk: Chunk, ref: str, blob: bytes):
        chunk.images.append(ref)
        try:
            normalized = ImageNormalizer.normalize(blob)
            text = self.__recognize(normalized)
            if not isinstance(text, str):
                raise OCRServiceError("OCR callable returned an invalid text result")
        except ImageFormatRejected as exc:
            chunk.review(ref, "image_format_rejected", str(exc))
            return
        # All genuine service failures propagate and block the document.
        if text.strip():
            chunk.add(text)
        else:
            chunk.review(ref, "no_readable_text", "OCR returned no readable text")
