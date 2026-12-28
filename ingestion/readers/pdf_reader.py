"""Native PDF text, table and image-region extraction."""
from __future__ import annotations

import math
import re
from typing import Iterable

from ingestion.chunking.chunk import Chunk, words
from ingestion.ocr.image_text import ImageText

class PDFReader:
    def __init__(self, images: ImageText):
        self.__images = images

    def read(self, name: str, blob: bytes) -> Iterable[Chunk]:
        import pymupdf as fitz

        with fitz.open(stream=blob, filetype="pdf") as doc:
            current = Chunk(name, "Preamble", metadata={"document_type": "pdf"})
            for p, page in enumerate(doc, 1):
                events = []
                # Suppress native blocks only when table extraction actually produced text.
                # An empty detected grid must not make its underlying native text disappear.
                tables = []
                for t in page.find_tables().tables:
                    rows = t.extract()
                    if not any(words(value) for row in rows for value in row):
                        continue
                    tables.append(t)
                    events.append((t.bbox[1], t.bbox[0], "table", (rows, list(t.bbox))))
                for x0, y0, x1, y1, text, *tail in page.get_text("blocks"):
                    if tail and tail[-1] != 0:
                        continue
                    if any(fitz.Rect(t.bbox).contains(fitz.Rect(x0, y0, x1, y1)) for t in tables):
                        continue
                    events.append((y0, x0, "text", text))
                for info in page.get_image_info(xrefs=True):
                    rect = fitz.Rect(info["bbox"])
                    bounds = page.rect * page.derotation_matrix
                    # Preserve validated notebook header-logo convention.
                    if (not rect.is_empty and all(map(math.isfinite, rect)) and bounds.contains(rect)
                            and rect.y1 < bounds.height * .12):
                        # Keep the validated header-logo OCR optimization, but record the
                        # omission rather than silently losing the source location.
                        events.append((rect.y0, rect.x0, "header_image", rect))
                        continue
                    events.append((rect.y0, rect.x0, "image", rect))
                if not any(event[2] != "header_image" for event in events):
                    events.append((0, 0, "image", page.rect * page.derotation_matrix))
                for _, __, kind, payload in sorted(events, key=lambda event: event[:2]):
                    if kind == "text":
                        for line in payload.splitlines():
                            if re.match(r"^\d+\s+\S", line.strip()):
                                if current.content or current.images or current.tables:
                                    yield current
                                current = Chunk(name, line.strip(), metadata={"document_type": "pdf"})
                            if words(line):
                                if p not in current.pages:
                                    current.pages.append(p)
                                current.add(line)
                    else:
                        if p not in current.pages:
                            current.pages.append(p)
                        if kind == "table":
                            current.table(payload[0], page=p, bbox=payload[1])
                        else:
                            ref = f"{name}#page={p}&bbox={tuple(payload)}"
                            if kind == "header_image":
                                current.images.append(ref)
                                current.review(ref, "header_image_skipped",
                                               "Separate-region OCR skipped by header-logo convention")
                            else:
                                self.__render_image(current, page, payload, ref)
            if current.pages or current.content:
                yield current

    def __render_image(self, chunk, page, region, ref):
        """Render visible PDF region, bounding allocation before pixmap creation."""
        import pymupdf as fitz

        def review(reason):
            chunk.images.append(ref)
            chunk.review(ref, "pdf_render_skipped", reason)
        if not all(map(math.isfinite, region)) or region.is_empty or region.is_infinite:
            return review("invalid source rectangle")
        clip = (region * page.rotation_matrix) & page.rect
        if clip.is_empty or not all(map(math.isfinite, clip)):
            return review("region does not intersect this page")
        w, h = clip.width, clip.height
        dpi = min(200, int(72 * min(8190 / w, 8190 / h, 3998 / math.sqrt(w * h))))
        if dpi < 1:
            return review("area exceeds raster size limit even at 1 DPI")
        reason = "empty or oversized raster"
        for resolution in dict.fromkeys((dpi, max(1, dpi // 2))):
            extent = (clip * fitz.Matrix(resolution / 72, resolution / 72)).irect
            if not (0 < extent.width <= 8192 and 0 < extent.height <= 8192
                    and extent.width * extent.height <= 16_000_000):
                continue
            pix = None
            try:
                pix = page.get_pixmap(clip=clip, dpi=resolution)
                if not (0 < pix.width <= 8192 and 0 < pix.height <= 8192
                        and pix.width * pix.height <= 16_000_000):
                    continue
                png = pix.tobytes("png")
            except Exception as exc:
                if "invalid bandwriter header dimensions/setup" not in str(exc).lower():
                    raise RuntimeError(f"PDF render failed at {resolution} DPI") from exc
                reason = f"{type(exc).__name__} at {resolution} DPI"
                continue
            finally:
                pix = None
            self.__images.extract(chunk, ref, png)
            return
        review(reason)
