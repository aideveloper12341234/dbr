"""Offline reader fixtures; no Databricks services or private documents."""
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ingestion.ocr import ImageFormatRejected, ManagedOCR, OCRServiceError, normalize_image
from ingestion.readers import DocumentReader


def image_bytes(mode="RGB", fmt="PNG", size=(72, 30)):
    Image = pytest.importorskip("PIL.Image")
    img = Image.new(mode, size, (255, 0, 0, 0) if mode == "RGBA" else "red")
    out = BytesIO()
    img.save(out, fmt)
    return out.getvalue()


def docx_bytes(with_image=True, with_text=True):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    if with_text:
        doc.add_heading("Operating Procedure", 1)
        doc.add_paragraph("Native pump alarm")
        table = doc.add_table(rows=2, cols=2)
        for row, vals in zip(table.rows, [["Equipment", "Pressure"], ["P101", "40 psi"]]):
            for cell, value in zip(row.cells, vals):
                cell.text = value
    if with_image:
        doc.add_picture(BytesIO(image_bytes()))
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def test_normalization_white_alpha_and_size():
    Image = pytest.importorskip("PIL.Image")
    png = normalize_image(image_bytes("RGBA"))
    with Image.open(BytesIO(png)) as result:
        assert result.mode == "RGB"
        assert result.format == "PNG"
        assert result.getpixel((0, 0)) == (255, 255, 255)
    large = normalize_image(image_bytes(size=(9000, 20)))
    with Image.open(BytesIO(large)) as result:
        assert max(result.size) <= 8192
    with pytest.raises(ImageFormatRejected):
        normalize_image(b"corrupt image")
    with pytest.raises(ImageFormatRejected):
        normalize_image(b"")
    out = BytesIO()
    single = Image.new("RGB", (10, 10), "white")
    single.save(out, "TIFF", save_all=True, append_images=[single.copy()])
    with pytest.raises(ImageFormatRejected, match="multi-frame"):
        normalize_image(out.getvalue())


def test_docx_native_tables_and_ocr_content():
    seen = []
    def ocr(blob):
        seen.append(blob)
        assert blob.startswith(b"\x89PNG\r\n\x1a\n")
        return "Visible OCR label"
    chunks = DocumentReader(ocr).read("manual.docx", docx_bytes())
    text = "\n".join(chunks[0]["content"])
    assert "Native pump alarm" in text
    assert "Equipment: P101" in text
    assert "Pressure: 40 psi" in text
    assert "Visible OCR label" in text
    assert chunks[0]["tables"][0]["data"][1] == ["P101", "40 psi"]
    assert len(seen) == 1
    assert chunks[0]["images"][0].startswith("manual.docx#/word/media/")
    assert chunks[0]["document_metadata"]["document_name"] == "manual.docx"


def test_corrupt_embedded_docx_image_preserves_native_content():
    good = docx_bytes()
    bad = BytesIO()
    with ZipFile(BytesIO(good)) as original, ZipFile(bad, "w") as altered:
        for info in original.infolist():
            value = original.read(info.filename)
            altered.writestr(info, b"invalid image bytes" if info.filename.startswith("word/media/") else value)
    called = []
    chunks = DocumentReader(lambda b: called.append(b)).read("bad.docx", bad.getvalue())
    assert not called
    assert any("Native pump alarm" in line for line in chunks[0]["content"])
    assert chunks[0]["image_format_reviews"][0]["classification"] == "image_format_rejected"


def test_no_readable_image_and_genuine_failure():
    chunks = DocumentReader(lambda _: "").read("manual.docx", docx_bytes())
    assert chunks[0]["image_format_reviews"][0]["classification"] == "no_readable_text"
    assert all(line.strip() for line in chunks[0]["content"])
    with pytest.raises(ValueError, match="No searchable chunks"):
        DocumentReader(lambda _: "").read("imageonly.docx", docx_bytes(with_text=False))
    def rejected(_):
        raise ImageFormatRejected("unsupported format")
    assert DocumentReader(rejected).read("manual.docx", docx_bytes())[0]["image_format_reviews"][0]["classification"] == "image_format_rejected"
    def failed(_):
        raise OCRServiceError("HTTP 503")
    with pytest.raises(OCRServiceError):
        DocumentReader(failed).read("manual.docx", docx_bytes())


def test_pdf_reading_order_image_region_and_page_provenance():
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 120), "Native Alarm")
        page.insert_image(fitz.Rect(72, 160, 200, 230), stream=image_bytes())
        page = doc.new_page()
        page.insert_text((72, 120), "Second page native")
        raw = doc.tobytes()
    calls = []
    def ocr(blob):
        calls.append(blob)
        return "OCR Region"
    rows = DocumentReader(ocr).read("alarm.pdf", raw)
    text = "\n".join(rows[0]["content"])
    assert text.index("Native Alarm") < text.index("OCR Region") < text.index("Second page native")
    assert rows[0]["pages"] == [1, 2]
    assert "alarm.pdf#page=1&bbox=" in rows[0]["images"][0]
    assert len(calls) == 1


def test_scanned_pdf_no_text_cannot_be_published():
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_image(fitz.Rect(72, 160, 200, 230), stream=image_bytes())
        raw = doc.tobytes()
    with pytest.raises(ValueError, match="No searchable chunks"):
        DocumentReader(lambda _: "").read("scan.pdf", raw)
    assert DocumentReader(lambda _: "Scanned label").read("scan.pdf", raw)[0]["content"] == ["Scanned label"]


def test_xlsx_alarm_columns_and_empty_cells():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "ALARMS"
    wb.active.append(["Name of alarm", "Alarm text/description", "Condition logic", None])
    wb.active.append(["High pressure", "P101 trips", "P > 40", 0])
    wb.active.append([None, None, None])
    out = BytesIO()
    wb.save(out)
    def no_ocr(_):
        pytest.fail("Workbook should not submit native cells to OCR")
    rows = DocumentReader(no_ocr).read("alerts.xlsx", out.getvalue())
    assert len(rows) == 1
    row = rows[0]
    assert row["row_number"] == 2 and row["sheet_name"] == "ALARMS"
    assert row["alarm_name"] == "High pressure" and row["condition_logic"] == "P > 40"
    assert "Alarm text/description: P101 trips" in row["content"]
    assert "Column 4: 0" in row["content"]
    assert row["cells"][3]["value"] == "0"


def test_powerpoint_native_table_image_and_empty_slide_review():
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text_frame.text = "Alarm A"
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "Equipment"
    table.cell(0, 1).text = "Pressure"
    table.cell(1, 0).text = "P101"
    table.cell(1, 1).text = "40 psi"
    slide.shapes.add_picture(BytesIO(image_bytes()), Inches(1), Inches(4))
    presentation.slides.add_slide(presentation.slide_layouts[6])
    out = BytesIO()
    presentation.save(out)
    rows = DocumentReader(lambda _: "Slide OCR").read("manual.pptx", out.getvalue())
    assert len(rows) == 1 and rows[0]["slide_number"] == 1
    assert "Alarm A" in rows[0]["content"]
    assert "Slide OCR" in rows[0]["content"]
    assert "Equipment: P101 | Pressure: 40 psi" in rows[0]["content"]
    assert "manual.pptx#slide=1&shape=" in rows[0]["images"][0]
    assert rows[0]["image_format_reviews"][0]["classification"] == "no_searchable_chunk"


def test_empty_and_unsupported_sources():
    reader = DocumentReader(lambda _: "")
    with pytest.raises(ValueError):
        reader.read("empty.pdf", b"")
    with pytest.raises(ValueError, match="Unsupported document"):
        reader.read("unknown.txt", b"text")
    with pytest.raises(Exception):
        reader.read("broken.pdf", b"bad PDF")


class FakeSpark:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def createDataFrame(self, rows, schema):
        self.calls.append((rows, schema))
        return self

    def selectExpr(self, expression):
        assert "ai_parse_document(content)" in expression
        return self

    def first(self):
        return SimpleNamespace(j=json.dumps(self.payload))


def test_managed_ocr_text_tables_excludes_figures():
    spark = FakeSpark({"error_status": [], "document": {"elements": [
        {"type": "figure", "content": "AI generated description not OCR"},
        {"type": "text", "content": "Visible text"},
        {"type": "table", "content": "<tr><td>A</td><td>B</td></tr>"},
    ]}})
    text = ManagedOCR(spark).extract(b"normalized")
    assert "Visible text" in text and "A | B" in text
    assert "AI generated" not in text
    assert spark.calls[0][1] == "content binary"


def test_managed_ocr_classification_and_invalid_output():
    unsupported = {"error_message": "Unsupported file format: unknown"}
    with pytest.raises(ImageFormatRejected):
        ManagedOCR(FakeSpark({"error_status": [unsupported]})).extract(b"png")
    with pytest.raises(OCRServiceError):
        ManagedOCR(FakeSpark({"error_status": [unsupported, {"error_message": "service outage"}]})).extract(b"png")
    with pytest.raises(OCRServiceError):
        ManagedOCR(FakeSpark({"error_status": [], "document": None})).extract(b"png")
    assert ManagedOCR(FakeSpark({"document": {"elements": []}})).extract(b"png") == ""


def test_pdf_native_table_to_structured_and_searchable_text():
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 110), "Pump operating limits")
        for x in (72, 180, 300):
            page.draw_line((x, 140), (x, 200))
        for y in (140, 170, 200):
            page.draw_line((72, y), (300, y))
        page.insert_text((80, 160), "Equipment")
        page.insert_text((190, 160), "Pressure")
        page.insert_text((80, 190), "P101")
        page.insert_text((190, 190), "40 psi")
        raw = doc.tobytes()
    def no_ocr(_):
        pytest.fail("Native PDF table should not need OCR")
    chunks = DocumentReader(no_ocr).read("table.pdf", raw)
    chunk = chunks[0]
    assert chunk["tables"][0]["data"] == [["Equipment", "Pressure"], ["P101", "40 psi"]]
    assert "Equipment: P101 | Pressure: 40 psi" in chunk["content"]
    assert "Pump operating limits" in chunk["content"]
    assert chunk["pages"] == [1]

