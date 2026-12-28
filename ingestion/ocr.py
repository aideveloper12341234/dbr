"""Image normalization and Databricks-managed OCR (no calls at import time)."""
from __future__ import annotations

import json
import math
import warnings
from html.parser import HTMLParser
from io import BytesIO


class ImageFormatRejected(ValueError):
    """A specific image cannot be decoded or is explicitly rejected by the parser."""


class OCRServiceError(RuntimeError):
    """A service or result-contract failure, not an unreadable image."""


def normalize_image(blob: bytes) -> bytes:
    """Validate raster bytes and encode a bounded, white-backed RGB PNG."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not blob:
        raise ImageFormatRejected("empty image bytes")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(blob)) as image:
                if image.format in {"WMF", "EMF", "EPS", "PDF"}:
                    raise ImageFormatRejected("vector image requires a supported renderer")
                w, h = image.size
                if min(w, h) <= 0 or w * h > 50_000_000:
                    raise ImageFormatRejected("image dimensions outside decode limit")
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageFormatRejected("multi-frame image requires manual review")
                image.load()
                image = ImageOps.exif_transpose(image)
                scale = min(1, 8192 / max(image.size), math.sqrt(16_000_000 / (image.width * image.height)))
                if scale < 1:
                    image.thumbnail(
                        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                        Image.Resampling.LANCZOS,
                    )
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                out = BytesIO()
                rgb.save(out, "PNG")
                return out.getvalue()
    except ImageFormatRejected:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageFormatRejected(f"invalid or unsupported image: {type(exc).__name__}") from exc


class _TableText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.parts.append(" | ")
        if tag == "tr":
            self.parts.append("\n")


class ManagedOCR:
    """Extract text from normalized image bytes using the workspace Spark session."""

    def __init__(self, spark):
        self.__spark = spark

    def extract(self, blob: bytes) -> str:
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
        if errors:
            if isinstance(errors, list) and all(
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
                parser = _TableText()
                parser.feed(value)
                parser.close()
                value = "".join(parser.parts).strip()
            if value:
                items.append(value)
        return "\n".join(items)
