"""Source-preserving document extraction based on the validated notebook."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PurePosixPath
from typing import Callable, Iterable

from .ocr import ImageFormatRejected, OCRServiceError, normalize_image


def _words(value) -> str:
    return "" if value is None else str(value).strip()


@dataclass
class _Chunk:
    name: str
    section: str
    pages: list[int] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    reviews: list[dict] = field(default_factory=list)

    def add(self, value):
        value = _words(value)
        if value:
            self.content.append(value)

    def table(self, rows, **attributes):
        rows = [list(row) for row in rows]
        self.tables.append(dict(data=rows, **attributes))
        if not rows:
            return
        header = [_words(v) for v in rows[0]]
        self.add(" | ".join(x for x in header if x))
        for row in rows[1:]:
            self.add(" | ".join(
                f"{header[i] if i < len(header) and header[i] else 'Column '+str(i+1)}: {_words(v)}"
                for i, v in enumerate(row) if _words(v)))

    def review(self, reference, classification, reason):
        self.reviews.append({
            "document_name": self.name, "reference": reference,
            "classification": classification, "reason": reason,
        })

    def wire(self) -> dict:
        if not self.content:
            raise ValueError("No searchable text in chunk")
        record = dict(section=self.section, pages=self.pages, content=self.content,
                      tables=self.tables, images=self.images,
                      document_metadata={**self.metadata, "document_name": self.name}, **self.extra)
        if self.reviews:
            record["image_format_reviews"] = self.reviews
        return record


class _ImageText:
    def __init__(self, recognize: Callable[[bytes], str]):
        self.__recognize = recognize

    def extract(self, chunk: _Chunk, ref: str, blob: bytes):
        chunk.images.append(ref)
        try:
            normalized = normalize_image(blob)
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


class _PDFReader:
    def __init__(self, images: _ImageText):
        self.__images = images

    def read(self, name: str, blob: bytes) -> Iterable[_Chunk]:
        import pymupdf as fitz

        with fitz.open(stream=blob, filetype="pdf") as doc:
            current = _Chunk(name, "Preamble", metadata={"document_type": "pdf"})
            for p, page in enumerate(doc, 1):
                events = []
                tables = list(page.find_tables().tables)
                for t in tables:
                    events.append((t.bbox[1], t.bbox[0], "table", (t.extract(), list(t.bbox))))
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
                        continue
                    events.append((rect.y0, rect.x0, "image", rect))
                if not events:
                    events.append((0, 0, "image", page.rect * page.derotation_matrix))
                for _, __, kind, payload in sorted(events, key=lambda event: event[:2]):
                    if kind == "text":
                        for line in payload.splitlines():
                            if re.match(r"^\d+\s+\S", line.strip()):
                                if current.content or current.images or current.tables:
                                    yield current
                                current = _Chunk(name, line.strip(), metadata={"document_type": "pdf"})
                            if _words(line):
                                if p not in current.pages:
                                    current.pages.append(p)
                                current.add(line)
                    else:
                        if p not in current.pages:
                            current.pages.append(p)
                        if kind == "table":
                            current.table(payload[0], bbox=payload[1])
                        else:
                            ref = f"{name}#page={p}&bbox={tuple(payload)}"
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


class _ExcelReader:
    def read(self, name: str, blob: bytes) -> Iterable[_Chunk]:
        from openpyxl import load_workbook
        wb = load_workbook(BytesIO(blob), read_only=True, data_only=True)
        primary = {"name of alarm": "alarm_name", "alarm text/description": "description",
                   "condition logic": "condition_logic"}
        try:
            for sh in wb.worksheets:
                it = iter(sh.values)
                headers = list(next(it, ()))
                for number, row in enumerate(it, 2):
                    pairs = [{"header": _words(headers[i]) if i < len(headers) and _words(headers[i])
                              else f"Column {i+1}", "value": _words(v)}
                             for i, v in enumerate(row) if _words(v)]
                    if not pairs:
                        continue
                    c = _Chunk(name, f"{sh.title} - Row {number}", metadata={"document_type": "xlsx"},
                               extra=dict(sheet_name=sh.title, row_number=number, cells=pairs))
                    c.add(f"Sheet: {sh.title}")
                    c.add(f"Row: {number}")
                    for pair in pairs:
                        h, v = pair["header"], pair["value"]
                        c.add(f"{h}: {v}")
                        if h.casefold() in primary:
                            c.extra[primary[h.casefold()]] = v
                    yield c
        finally:
            wb.close()


class _PowerPointReader:
    def __init__(self, images: _ImageText):
        self.__images = images

    @staticmethod
    def __walk(shapes):
        from pptx.enum.shapes import MSO_SHAPE_TYPE as T
        for shape in shapes:
            if shape.shape_type == T.GROUP:
                yield from _PowerPointReader.__walk(shape.shapes)
            else:
                yield shape

    def read(self, name: str, blob: bytes) -> Iterable[_Chunk]:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE as T
        for n, slide in enumerate(Presentation(BytesIO(blob)).slides, 1):
            title = slide.shapes.title
            c = _Chunk(name, (title.text if title is not None else "") or f"Slide {n}",
                       metadata={"document_type": "pptx"}, extra={"slide_number": n})
            for shape in self.__walk(slide.shapes):
                if shape.has_text_frame:
                    c.add(shape.text)
                if shape.has_table:
                    c.table([[x.text for x in row.cells] for row in shape.table.rows])
                if shape.shape_type == T.PICTURE:
                    self.__images.extract(c, f"{name}#slide={n}&shape={shape.shape_id}",
                                          shape.image.blob)
            yield c


class _WordReader:
    def __init__(self, images: _ImageText):
        self.__images = images

    def read(self, name: str, blob: bytes) -> Iterable[_Chunk]:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        from docx.oxml.ns import qn
        doc = Document(BytesIO(blob))
        c = _Chunk(name, "Document", metadata={"document_type": "docx"})
        for element in doc.element.body:
            if element.tag == qn("w:p"):
                p = Paragraph(element, doc)
                if p.style and p.style.name == "Heading 1" and _words(p.text):
                    if c.content or c.images or c.tables:
                        yield c
                    c = _Chunk(name, p.text, metadata={"document_type": "docx"})
                c.add(p.text)
            elif element.tag == qn("w:tbl"):
                c.table([[cell.text for cell in row.cells] for row in Table(element, doc).rows])
            for img in element.iter(qn("a:blip")):
                rid = img.get(qn("r:embed"))
                if not rid:
                    raise ValueError("Linked image in DOCX: manual review required")
                part = doc.part.related_parts[rid]
                self.__images.extract(c, f"{name}#{part.partname}", part.blob)
        if c.content or c.images or c.tables:
            yield c


class DocumentReader:
    """Return nonempty searchable chunks for a single source document."""

    def __init__(self, ocr: Callable[[bytes], str]):
        images = _ImageText(ocr)
        excel = _ExcelReader()
        self.__readers = {
            ".pdf": _PDFReader(images), ".docx": _WordReader(images),
            ".xlsx": excel, ".xlsm": excel, ".pptx": _PowerPointReader(images),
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
