"""Databricks managed BGE embedding adapter with strict vector validation."""
import math
import struct
import time
from numbers import Real

from ingestion.chunking.token_budget import TokenBudget


class EmbeddingService:
    def __init__(self, client, endpoint: str, dimension: int = 1024, batch_size: int = 100,
                 *, attempts: int = 3, sleep=time.sleep):
        if not endpoint or dimension <= 0 or batch_size <= 0 or attempts <= 0:
            raise ValueError("Invalid embedding configuration")
        self.__client, self.__endpoint = client, endpoint
        self.__dimension, self.__batch_size = dimension, batch_size
        self.__attempts, self.__sleep = attempts, sleep

    @staticmethod
    def __transient(exc: Exception) -> bool:
        return (isinstance(exc, (TimeoutError, ConnectionError))
                or getattr(exc, "status_code", None) in {408, 429, 500, 502, 503, 504}
                or getattr(exc, "error_code", None) in {
                    "REQUEST_LIMIT_EXCEEDED", "TEMPORARILY_UNAVAILABLE",
                    "DEADLINE_EXCEEDED", "INTERNAL_ERROR", "TOO_MANY_REQUESTS"
                })

    def __request(self, batch: list[str]):
        for attempt in range(self.__attempts):
            try:
                return self.__client.serving_endpoints.query(name=self.__endpoint, input=batch)
            except Exception as exc:
                if attempt + 1 == self.__attempts or not self.__transient(exc):
                    raise
                self.__sleep(min(2 ** attempt, 8))
        raise RuntimeError("Unreachable embedding retry state")

    def __validate(self, raw) -> list[float]:
        if (not isinstance(raw, (tuple, list)) or len(raw) != self.__dimension
                or any(isinstance(x, bool) or not isinstance(x, Real) for x in raw)):
            raise ValueError("Unexpected embedding dimension or numeric type")
        vector = [float(x) for x in raw]
        if not all(math.isfinite(x) and abs(x) <= 3.4028234e38 for x in vector):
            raise ValueError("Nonfinite or out-of-range embedding")
        # Gold uses array<float>; persist exactly the same IEEE-754 float32
        # representation in checkpoints to make recovery reproducible.
        vector = [struct.unpack("!f", struct.pack("!f", x))[0] for x in vector]
        if not any(vector):
            raise ValueError("Zero embedding after float32 conversion")
        return vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
            raise ValueError("Embedding input must be nonempty searchable text")
        if any(not TokenBudget.fits(text) for text in texts):
            raise ValueError("Embedding input exceeds BGE token safety bound")
        output = []
        for offset in range(0, len(texts), self.__batch_size):
            batch = texts[offset:offset + self.__batch_size]
            response = self.__request(batch)
            data = getattr(response, "data", None)
            if not isinstance(data, (list, tuple)) or len(data) != len(batch):
                raise ValueError("Embedding response count mismatch")
            indices = [getattr(item, "index", None) for item in data]
            if len(batch) == 1 and indices == [None]:
                indices = [0]
            if any(type(i) is not int for i in indices) or set(indices) != set(range(len(batch))):
                raise ValueError("Embedding response indices missing, duplicated or out of range")
            ordered = sorted(zip(indices, data), key=lambda pair: pair[0])
            output.extend(self.__validate(getattr(item, "embedding", None)) for _, item in ordered)
        return output
