"""Databricks-managed OCR (no calls at import time)."""
from __future__ import annotations

import json
import time

from ingestion.ocr.image_format_rejected import ImageFormatRejected
from ingestion.ocr.service_error import OCRServiceError
from ingestion.ocr.table_text import TableText

class ManagedOCR:
    """Extract text from normalized image bytes using the workspace Spark session."""

    def __init__(self, spark, *, enabled=True, attempts=3, sleep=time.sleep):
        if type(attempts) is not int or attempts < 1:
            raise ValueError("OCR attempts must be positive")
        self.__spark = spark
        self.__enabled = enabled
        self.__attempts = attempts
        self.__sleep = sleep

    def extract(self, blob: bytes) -> str:
        if not self.__enabled:
            raise OCRServiceError("Managed OCR has not been approved")
        for attempt in range(self.__attempts):
            try:
                return self.__extract_once(blob)
            except OCRServiceError as exc:
                if attempt + 1 == self.__attempts or not self.__transient(exc.__cause__):
                    raise
                self.__sleep(min(2 ** attempt, 8))

    @staticmethod
    def __transient(cause):
        return (isinstance(cause, (TimeoutError, ConnectionError))
                or getattr(cause, "status_code", None) in {408, 429, 500, 502, 503, 504})

    def __extract_once(self, blob):
        try:
            row = (self.__spark.createDataFrame([(bytearray(blob),)], "content binary")
                   .selectExpr("CAST(ai_parse_document(content) AS STRING) AS j").first())
            if row is None:
                raise OCRServiceError("OCR parser returned no result")
            data = json.loads(row.j)
        except OCRServiceError:
            raise
        except Exception as exc:
            raise OCRServiceError(f"OCR call failed: {type(exc).__name__}") from exc
        return self.__read_result(data)

    @staticmethod
    def __read_result(data) -> str:
        if not isinstance(data, dict):
            raise OCRServiceError("OCR response is not an object")
        errors = data.get("error_status")
        if errors is not None and not isinstance(errors, list):
            raise OCRServiceError("OCR response has invalid error_status")
        if errors:
            if all(
                isinstance(e, dict) and isinstance(e.get("error_message"), str)
                and e["error_message"].strip().casefold().startswith("unsupported file format:")
                for e in errors
            ):
                raise ImageFormatRejected("parser rejected normalized image format")
            raise OCRServiceError("OCR parser reported a non-format or mixed failure")
        document = data.get("document")
        if not isinstance(document, dict) or not isinstance(document.get("elements"), list):
            raise OCRServiceError("OCR response has no valid document/element structure")
        items = []
        for element in document["elements"]:
            if not isinstance(element, dict) or not isinstance(element.get("type"), str):
                raise OCRServiceError("OCR response contains an invalid element")
            if element["type"] == "figure":
                continue  # Descriptions of pictures are not OCR.
            content = element.get("content")
            if content is None:
                continue
            if not isinstance(content, str):
                raise OCRServiceError("OCR element content must be text")
            value = content.strip()
            if element["type"] == "table":
                parser = TableText()
                parser.feed(value)
                parser.close()
                value = "".join(parser.parts).strip()
            if value:
                items.append(value)
        return "\n".join(items)
