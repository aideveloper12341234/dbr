"""Offline reader fixtures; no Databricks services or private documents."""
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ingestion.ocr.managed_ocr import ManagedOCR
from ingestion.ocr.service_error import OCRServiceError
from ingestion.ocr.image_format_rejected import ImageFormatRejected
from ingestion.ocr.image_normalizer import ImageNormalizer
from ingestion.readers.document_reader import DocumentReader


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
    png = ImageNormalizer.normalize(image_bytes("RGBA"))
    with Image.open(BytesIO(png)) as result:
        assert result.mode == "RGB"
        assert result.format == "PNG"
        assert result.getpixel((0, 0)) == (255, 255, 255)
    large = ImageNormalizer.normalize(image_bytes(size=(9000, 20)))
    with Image.open(BytesIO(large)) as result:
        assert max(result.size) <= 8192
    with pytest.raises(ImageFormatRejected):
        ImageNormalizer.normalize(b"corrupt image")
    with pytest.raises(ImageFormatRejected):
        ImageNormalizer.normalize(b"")
    out = BytesIO()
    single = Image.new("RGB", (10, 10), "white")
    single.save(out, "TIFF", save_all=True, append_images=[single.copy()])
    with pytest.raises(ImageFormatRejected, match="multi-frame"):
        ImageNormalizer.normalize(out.getvalue())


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




def test_pdf_tables_include_page_specific_citation():
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        for equipment in ("P101", "P202"):
            page = doc.new_page()
            for x in (72, 180, 300):
                page.draw_line((x, 140), (x, 200))
            for y in (140, 170, 200):
                page.draw_line((72, y), (300, y))
            page.insert_text((80, 160), "Equipment")
            page.insert_text((190, 160), "Pressure")
            page.insert_text((80, 190), equipment)
            page.insert_text((190, 190), "40 psi")
        raw = doc.tobytes()
    chunks = DocumentReader(lambda _: pytest.fail("native table needs no OCR")).read("same-bbox.pdf", raw)
    tables = [table for chunk in chunks for table in chunk["tables"]]
    assert [table["page"] for table in tables] == [1, 2]
    assert tables[0]["bbox"] == tables[1]["bbox"]
    assert [table["data"][1][0] for table in tables] == ["P101", "P202"]


def test_empty_detected_pdf_table_does_not_drop_native_text(monkeypatch):
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((80, 160), "P101 Operating pressure 40 psi")
        raw = doc.tobytes()
    blank_grid = SimpleNamespace(bbox=(70, 140, 350, 200), extract=lambda: [[None, None]])
    monkeypatch.setattr(fitz.Page, "find_tables", lambda self: SimpleNamespace(tables=[blank_grid]))
    rows = DocumentReader(lambda _: pytest.fail("native text needs no OCR")).read("blank-grid.pdf", raw)
    assert rows[0]["content"] == ["P101 Operating pressure 40 psi"]
    assert rows[0]["tables"] == []


def test_pptx_picture_placeholder_is_ocr_processed():
    pptx = pytest.importorskip("pptx")
    p = pptx.Presentation()
    slide = p.slides.add_slide(p.slide_layouts[8])
    pic = slide.placeholders[1].insert_picture(BytesIO(image_bytes()))
    assert str(pic.shape_type).startswith("PLACEHOLDER")
    out = BytesIO()
    p.save(out)
    calls = []
    def recognize(blob):
        calls.append(blob)
        return "P101 trip setting"
    rows = DocumentReader(recognize).read("placeholder.pptx", out.getvalue())
    assert rows[0]["content"] == ["P101 trip setting"]
    assert rows[0]["images"] == [f"placeholder.pptx#slide=1&shape={pic.shape_id}"]
    assert len(calls) == 1


@pytest.mark.parametrize("attribute", ["embed", "link"])
def test_docx_unavailable_image_preserves_text_for_review(attribute):
    etree = pytest.importorskip("lxml.etree")
    original_bytes = docx_bytes()
    altered_bytes = BytesIO()
    with ZipFile(BytesIO(original_bytes)) as original, ZipFile(altered_bytes, "w") as altered:
        for info in original.infolist():
            value = original.read(info.filename)
            if info.filename == "word/document.xml":
                root = etree.fromstring(value)
                blip = root.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
                r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
                blip.attrib.pop(r_ns + "embed")
                blip.set(r_ns + attribute, "rIdUnavailable")
                value = etree.tostring(root, xml_declaration=True, encoding="UTF-8")
            altered.writestr(info, value)
    rows = DocumentReader(lambda _: pytest.fail("unavailable image must not be sent to OCR")).read(
        "bad-relationship.docx", altered_bytes.getvalue())
    assert "Native pump alarm" in rows[0]["content"]
    assert rows[0]["images"] == ["bad-relationship.docx#image_relationship=rIdUnavailable"]
    assert rows[0]["image_format_reviews"][0]["classification"] == "image_format_rejected"


@pytest.mark.parametrize("status", [False, 0, "", {}, "failed"])
def test_managed_ocr_rejects_malformed_error_status_even_if_falsey(status):
    with pytest.raises(OCRServiceError, match="invalid error_status"):
        ManagedOCR(FakeSpark({"error_status": status, "document": {"elements": []}})).extract(b"png")



def test_pdf_header_image_optimization_keeps_source_review_reference():
    fitz = pytest.importorskip("pymupdf")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 160), "P101 alarm manual")
        page.insert_image(fitz.Rect(72, 20, 140, 50), stream=image_bytes())
        raw = doc.tobytes()
    chunk = DocumentReader(lambda _: pytest.fail("header should not need separate OCR")).read(
        "header.pdf", raw)[0]
    assert chunk["content"] == ["P101 alarm manual"]
    assert chunk["images"][0].startswith("header.pdf#page=1&bbox=")
    assert chunk["image_format_reviews"][0]["classification"] == "header_image_skipped"
    assert chunk["image_format_reviews"][0]["reference"] == chunk["images"][0]


def test_managed_ocr_approval_and_bounded_transient_retry():
    class Flaky(FakeSpark):
        def __init__(self, failures):
            super().__init__({"error_status": [], "document": {"elements": [
                {"type": "text", "content": "Verified text"}]}})
            self.failures = failures
            self.attempts = 0

        def first(self):
            self.attempts += 1
            if self.attempts <= self.failures:
                raise TimeoutError("transient")
            return super().first()

    sleeps = []
    spark = Flaky(1)
    assert ManagedOCR(spark, sleep=sleeps.append).extract(b"png") == "Verified text"
    assert spark.attempts == 2 and sleeps == [1]
    spark = Flaky(5)
    with pytest.raises(OCRServiceError):
        ManagedOCR(spark, sleep=lambda _: None).extract(b"png")
    assert spark.attempts == 3
    spark = Flaky(0)
    with pytest.raises(OCRServiceError, match="not been approved"):
        ManagedOCR(spark, enabled=False).extract(b"png")
    assert spark.attempts == 0


def test_xlsx_uncached_formulas_reviewed_and_not_embedded():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.title = "Alarm formulas"
    sheet.append(["Name of alarm", "=1+2", "Condition logic", "Merged"])
    sheet.append(["High pressure", "=2+3", "P > 40", None])
    sheet.append([None, "=3+4", None, None])
    sheet.append([None, None, None, None])
    sheet.append(["Low pressure", None, None, None])
    sheet.merge_cells("D2:E2")
    out = BytesIO()
    wb.save(out)
    rows = DocumentReader(lambda _: pytest.fail("Excel must not call OCR")).read("formulas.xlsx", out.getvalue())
    assert [row["row_number"] for row in rows] == [2, 5]
    assert rows[0]["content"] == ["Sheet: Alarm formulas", "Row: 2", "Name of alarm: High pressure",
                                  "Condition logic: P > 40"]
    assert rows[0]["formula_review_cells"] == [{
        "sheet_name": "Alarm formulas", "row_number": 2, "column_number": 2,
        "cell_ref": "B2", "classification": "excel_formula_uncached",
    }]
    reviews = [review for row in rows for review in row.get("image_format_reviews", [])
               if review["classification"] == "excel_formula_uncached"]
    assert {review["cell_ref"] for review in reviews} == {"B1", "B2", "B3"}
    assert all(review["sheet_name"] == "Alarm formulas" and review["column_number"] == 2 for review in reviews)
    assert "=2+3" not in json.dumps(rows)
    assert "=3+4" not in json.dumps(rows)


@pytest.mark.parametrize("extension", ["xlsx", "xlsm"])
def test_formula_only_workbook_fails_closed(extension):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.append(["Formula"])
    wb.active.append(["=1+2"])
    out = BytesIO()
    wb.save(out)
    with pytest.raises(ValueError, match="No searchable chunks"):
        DocumentReader(lambda _: pytest.fail("Excel must not call OCR")).read(
            f"formula-only.{extension}", out.getvalue())


def test_xlsx_saved_formula_cache_is_preserved_without_recalculation():
    openpyxl = pytest.importorskip("openpyxl")
    etree = pytest.importorskip("lxml.etree")
    wb = openpyxl.Workbook()
    wb.active.append(["Pressure", "Points"])
    wb.active.append(["=100+200", "=1-1"])
    wb.active.append(["=1/0", None])
    native = BytesIO()
    wb.save(native)
    modified = BytesIO()
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(BytesIO(native.getvalue())) as source, ZipFile(modified, "w") as dest:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "xl/worksheets/sheet1.xml":
                root = etree.fromstring(data)
                cells = {cell.get("r"): cell for cell in root.iter(ns + "c")}
                # Deliberately nonmatching saved result to prove no local evaluation.
                cells["A2"].find(ns + "v").text = "42"
                cells["B2"].find(ns + "v").text = "0"
                cells["A3"].set("t", "e")
                cells["A3"].find(ns + "v").text = "#DIV/0!"
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8")
            dest.writestr(info, data)
    rows = DocumentReader(lambda _: pytest.fail("Excel must not call OCR")).read("cached.xlsx", modified.getvalue())
    assert len(rows) == 1
    assert rows[0]["cells"] == [{"header": "Pressure", "value": "42", "formula_cached": True},
                                {"header": "Points", "value": "0", "formula_cached": True}]
    assert rows[0]["content"] == ["Sheet: Sheet", "Row: 2", "Pressure: 42", "Points: 0"]
    assert any(review["classification"] == "excel_formula_error" and review["cell_ref"] == "A3"
               for review in rows[0]["image_format_reviews"])
