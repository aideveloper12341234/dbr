"""Structured chunk record shared by document readers."""
from __future__ import annotations

from dataclasses import dataclass, field

def words(value) -> str:
    return "" if value is None else str(value).strip()


@dataclass
class Chunk:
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
        value = words(value)
        if value:
            self.content.append(value)

    def table(self, rows, **attributes):
        rows = [list(row) for row in rows]
        self.tables.append(dict(data=rows, **attributes))
        if not rows:
            return
        header = [words(v) for v in rows[0]]
        self.add(" | ".join(x for x in header if x))
        for row in rows[1:]:
            self.add(" | ".join(
                f"{header[i] if i < len(header) and header[i] else 'Column '+str(i+1)}: {words(v)}"
                for i, v in enumerate(row) if words(v)))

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
