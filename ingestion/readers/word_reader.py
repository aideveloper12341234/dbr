"""Word native paragraphs, tables and embedded image extraction."""
from __future__ import annotations

from io import BytesIO
from typing import Iterable

from ingestion.chunking.chunk import Chunk, words
from ingestion.ocr.image_text import ImageText

class WordReader:
    def __init__(self, images: ImageText):
        self.__images = images

    def read(self, name: str, blob: bytes) -> Iterable[Chunk]:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        from docx.oxml.ns import qn
        doc = Document(BytesIO(blob))
        c = Chunk(name, "Document", metadata={"document_type": "docx"})
        for element in doc.element.body:
            if element.tag == qn("w:p"):
                p = Paragraph(element, doc)
                if p.style and p.style.name == "Heading 1" and words(p.text):
                    if c.content or c.images or c.tables:
                        yield c
                    c = Chunk(name, p.text, metadata={"document_type": "docx"})
                c.add(p.text)
            elif element.tag == qn("w:tbl"):
                c.table([[cell.text for cell in row.cells] for row in Table(element, doc).rows])
            for img in element.iter(qn("a:blip")):
                rid = img.get(qn("r:embed"))
                if not rid or rid not in doc.part.related_parts:
                    # Never fetch external linked images. Record only the relationship ID,
                    # not the external URL, and preserve native content for manual review.
                    relationship = rid or img.get(qn("r:link")) or "unknown"
                    ref = f"{name}#image_relationship={relationship}"
                    c.images.append(ref)
                    c.review(ref, "image_format_rejected", "linked or missing embedded image")
                    continue
                part = doc.part.related_parts[rid]
                self.__images.extract(c, f"{name}#{part.partname}", part.blob)
        if c.content or c.images or c.tables:
            yield c
