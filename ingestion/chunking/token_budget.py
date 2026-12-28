"""Conservative offline BGE WordPiece input bound and provenance-preserving splitter.

Azure Databricks documents a 512-token window for BGE:
https://learn.microsoft.com/en-us/azure/databricks/machine-learning/foundation-model-apis/supported-models
Model publisher tokenizer config: https://huggingface.co/BAAI/bge-large-en-v1.5/blob/main/tokenizer_config.json

BGE uses BERT-style WordPiece tokenization. Each ordinary WordPiece consumes at
least one preprocessed character; continuation markers do not add free tokens.
Unknown words consume one token. Whitespace introduced around CJK is a separator,
not a token. We deliberately overestimate the character count using UTF-8 bytes,
including lower/casefold and canonical/compatibility decomposition expansions.
480 is below 512 even with two BERT special tokens and a generous safety margin.
This trades chunk length for conservative coverage, avoids runtime tokenizer
downloads, and does not claim exact token counts for a managed endpoint.
"""
import re
import unicodedata


class TokenBudget:
    LIMIT = 480
    RECIPE = "bge-wordpiece-conservative-v1-native-arrays-v1-access-state-v1"

    @staticmethod
    def __cost(char):
        # NFKD is intentionally more expansive than BERT's ordinary NFD accent
        # removal; per-character max is additive and covers Unicode expansions.
        if ord(char) < 128:
            return 1
        forms = (char, unicodedata.normalize("NFD", char),
                 unicodedata.normalize("NFKD", char))
        variants = [variant for form in forms for variant in (form, form.lower(), form.casefold())]
        # Include original bytes as well: some canonical singleton mappings
        # shrink bytes (for example the Kelvin sign). Keep the larger bound.
        return max(max(len(value.encode("utf-8")) for value in variants),
                   max(len(unicodedata.normalize(normalization, value).encode("utf-8"))
                       for normalization in ("NFC", "NFD", "NFKD") for value in variants))

    @classmethod
    def fits(cls, text):
        if not isinstance(text, str) or not text.strip():
            return False
        try:
            size = 0
            for char in text:
                size += cls.__cost(char)
                if size > cls.LIMIT:
                    return False
            return True
        except UnicodeEncodeError:
            return False

    @classmethod
    def split(cls, original, text, source_ordinal):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot split empty content")
        pieces = []
        offset = 0
        end_text = len(text)
        while offset < end_text:
            while offset < end_text and text[offset].isspace():
                offset += 1
            if offset == end_text:
                break
            end = cls.__max_end(text, offset)
            if end < end_text:
                end = cls.__boundary(text, offset, end)
            content = text[offset:end].rstrip()
            if not cls.fits(content):
                raise ValueError("Token budget could not be satisfied without losing text")
            pieces.append((offset, offset + len(content), content))
            offset = end

        count = len(pieces)
        if not count:
            raise ValueError("No searchable token-bounded chunks")
        # Repeat structured source attributes, not their text, for reliable
        # provenance. Offsets address the original normalized searchable text.
        return [dict(original,
                     content=original["content"] if count == 1 else [content],
                     chunk_segment={"source_chunk": source_ordinal, "segment": index,
                                    "segment_count": count, "start": start, "end": end})
                for index, (start, end, content) in enumerate(pieces)]

    @classmethod
    def __max_end(cls, text, start):
        size, end = 0, start
        while end < len(text):
            cost = cls.__cost(text[end])
            if size + cost > cls.LIMIT:
                break
            size += cost
            end += 1
        if end == start:
            raise ValueError("Single character exceeds conservative token budget")
        return end

    @staticmethod
    def __boundary(text, start, end):
        if text[end].isspace():
            return end
        block = text[start:end]
        midpoint = len(block) // 2
        # Prefer paragraph/line then sentence boundaries if reasonably close
        # to the limit, otherwise split on whitespace to preserve exact codes.
        for pattern in (r"\n\s*", r"[.!?]\s+"):
            positions = [m.end() for m in re.finditer(pattern, block) if m.end() >= midpoint]
            if positions:
                return start + positions[-1]
        spaces = [m.end() for m in re.finditer(r"\s+", block)]
        if spaces:
            return start + spaces[-1]
        # An over-budget unbroken token has no safe word boundary. Split at
        # a Unicode code point (never cut encoded bytes).
        return end
