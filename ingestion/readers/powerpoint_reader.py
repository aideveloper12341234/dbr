"""PowerPoint slide text, tables and embedded pictures."""
from __future__ import annotations

from io import BytesIO
from typing import Iterable

from ingestion.chunking.chunk import Chunk
from ingestion.ocr.image_text import ImageText

class PowerPointReader:
    def __init__(self, images: ImageText):
        self.__images = images

    @staticmethod
    def __walk(shapes):
        from pptx.enum.shapes import MSO_SHAPE_TYPE as T
        for shape in shapes:
            if shape.shape_type == T.GROUP:
                yield from PowerPointReader.__walk(shape.shapes)
            else:
                yield shape

    def read(self, name: str, blob: bytes) -> Iterable[Chunk]:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE as T
        from pptx.shapes.picture import Picture
        for n, slide in enumerate(Presentation(BytesIO(blob)).slides, 1):
            title = slide.shapes.title
            c = Chunk(name, (title.text if title is not None else "") or f"Slide {n}",
                       metadata={"document_type": "pptx"}, extra={"slide_number": n})
            for shape in self.__walk(slide.shapes):
                if shape.has_text_frame:
                    c.add(shape.text)
                if shape.has_table:
                    c.table([[x.text for x in row.cells] for row in shape.table.rows])
                # A picture inserted into a PowerPoint placeholder keeps its PLACEHOLDER
                # shape type; check its concrete picture class as well as the enum.
                if shape.shape_type == T.PICTURE or isinstance(shape, Picture):
                    ref = f"{name}#slide={n}&shape={shape.shape_id}"
                    try:
                        blob = shape.image.blob
                    except (KeyError, ValueError, AttributeError) as exc:
                        c.images.append(ref)
                        c.review(ref, "image_format_rejected",
                                 f"missing or invalid embedded image: {type(exc).__name__}")
                    else:
                        self.__images.extract(c, ref, blob)
            yield c
