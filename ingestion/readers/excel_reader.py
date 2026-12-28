"""Native Excel worksheet row extraction without evaluating formulas."""
from __future__ import annotations

from contextlib import ExitStack
from io import BytesIO
from itertools import zip_longest
from pathlib import PurePosixPath
from typing import Iterable

from ingestion.chunking.chunk import Chunk, words


class ExcelReader:
    def read(self, name: str, blob: bytes) -> Iterable[Chunk]:
        from openpyxl import load_workbook

        document_type = PurePosixPath(name).suffix.lower().lstrip(".")
        with ExitStack() as stack:
            # The cached workbook provides actual saved values; the formula view
            # identifies formulas whose missing result would otherwise look empty.
            cached = load_workbook(BytesIO(blob), read_only=True, data_only=True)
            stack.callback(cached.close)
            formulas = load_workbook(BytesIO(blob), read_only=True, data_only=False)
            stack.callback(formulas.close)
            for sheet in cached.worksheets:
                formula_sheet = formulas[sheet.title]
                yield from self.__read_sheet(name, document_type, sheet, formula_sheet)

    @staticmethod
    def __new_chunk(name, document_type, sheet_name, number):
        return Chunk(name, f"{sheet_name} - Row {number}",
                     metadata={"document_type": document_type},
                     extra=dict(sheet_name=sheet_name, row_number=number, cells=[]))

    @staticmethod
    def __values(cached_row, formula_row, chunk: Chunk):
        from openpyxl.utils import get_column_letter

        for index, (cached_cell, formula_cell) in enumerate(
                zip_longest(cached_row or (), formula_row or ()), 1):
            value = getattr(cached_cell, "value", None)
            is_formula = getattr(formula_cell, "data_type", None) == "f"
            if is_formula and (not words(value) or getattr(cached_cell, "data_type", None) == "e"):
                # Formula expressions are never evaluated, embedded or exposed as
                # result values. Keep only source coordinates for manual review.
                cell_ref = f"{get_column_letter(index)}{chunk.extra['row_number']}"
                classification = ("excel_formula_error"
                                  if getattr(cached_cell, "data_type", None) == "e"
                                  else "excel_formula_uncached")
                detail = {
                    "sheet_name": chunk.extra["sheet_name"],
                    "row_number": chunk.extra["row_number"],
                    "column_number": index,
                    "cell_ref": cell_ref,
                }
                reason = ("Formula has a cached error; result excluded"
                          if classification == "excel_formula_error"
                          else "Formula has no readable cached result; value excluded")
                chunk.review(f"{chunk.name}#sheet={chunk.extra['sheet_name']}&cell={cell_ref}",
                             classification, reason)
                chunk.reviews[-1].update(detail)
                chunk.extra.setdefault("formula_review_cells", []).append(
                    {**detail, "classification": classification})
                value = None
            yield index, value, is_formula

    def __read_sheet(self, name, document_type, cached_sheet, formula_sheet):
        primary = {"name of alarm": "alarm_name", "alarm text/description": "description",
                   "condition logic": "condition_logic"}
        rows = enumerate(zip_longest(cached_sheet.iter_rows(), formula_sheet.iter_rows()), 1)
        headers = {}
        for number, (cached_row, formula_row) in rows:
            chunk = self.__new_chunk(name, document_type, cached_sheet.title, number)
            values = list(self.__values(cached_row, formula_row, chunk))
            if number == 1:
                headers = {index: words(value) for index, value, _ in values}
                if chunk.reviews:
                    # Header-only review must survive in a different valid chunk,
                    # but the header itself is not an alarm data row.
                    yield chunk
                continue
            for index, value, is_formula in values:
                if not words(value):
                    continue
                header = headers.get(index) or f"Column {index}"
                pair = {"header": header, "value": words(value)}
                if is_formula:
                    pair["formula_cached"] = True
                chunk.extra["cells"].append(pair)
            if chunk.extra["cells"]:
                chunk.add(f"Sheet: {cached_sheet.title}")
                chunk.add(f"Row: {number}")
                for pair in chunk.extra["cells"]:
                    header, value = pair["header"], pair["value"]
                    chunk.add(f"{header}: {value}")
                    if header.casefold() in primary:
                        chunk.extra[primary[header.casefold()]] = value
                yield chunk
            elif chunk.reviews:
                # Yield an empty reviewed record solely so DocumentReader can
                # attach its provenance to valid output or reject a wholly empty file.
                yield chunk
