"""Convert HTML tables returned by OCR into readable text."""
from __future__ import annotations

from html.parser import HTMLParser

class TableText(HTMLParser):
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
