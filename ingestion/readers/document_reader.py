"""Dispatch source-preserving document readers for supported formats."""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import Callable

from ingestion.readers.excel_reader import ExcelReader
from ingestion.ocr.image_text import ImageText
from ingestion.readers.pdf_reader import PDFReader
from ingestion.readers.powerpoint_reader import PowerPointReader
from ingestion.readers.word_reader import WordReader

class DocumentReader:
    """Return nonempty searchable chunks for a single source document."""

    def __init__(self, ocr: Callable[[bytes], str]):
        images = ImageText(ocr)
        excel = ExcelReader()
        self.__readers = {
            ".pdf": PDFReader(images), ".docx": WordReader(images),
            ".xlsx": excel, ".xlsm": excel, ".pptx": PowerPointReader(images),
        }

    def read(self, name: str, blob: bytes) -> list[dict]:
        if not isinstance(name, str) or not name.strip() or not blob:
            raise ValueError("Document name and bytes required")
        suffix = PurePosixPath(name).suffix.lower()
        if suffix not in self.__readers:
            raise ValueError(f"Unsupported document extension: {suffix}")
        emitted, skipped_reviews = [], []
        for chunk in self.__readers[suffix].read(name, blob):
            if not chunk.content:
                if suffix == ".pptx" or chunk.reviews:
                    skipped_reviews.extend(chunk.reviews)
                    skipped_reviews.append({
                        "document_name": name,
                        "reference": f"{name}#section={chunk.section}",
                        "classification": "no_searchable_chunk",
                        "reason": "No searchable text; excluded visual-only or unreadable region",
                    })
                    continue
                raise ValueError("Unexpected empty chunk")
            emitted.append(chunk.wire())
        if not emitted:
            raise ValueError("No searchable chunks in document; manual review required")
        if skipped_reviews:
            emitted[0].setdefault("image_format_reviews", []).extend(skipped_reviews)
        return emitted
