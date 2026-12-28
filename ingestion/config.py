"""Runtime configuration. No remote resources or imports on module load."""
from dataclasses import dataclass
import os
import re
from typing import Mapping
from ingestion.chunking.token_budget import TokenBudget

_TABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*")
_ENDPOINT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_DEFAULT_CODES = r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9]*-\d+[A-Za-z0-9]*(?![A-Za-z0-9_-])"


def _volume(value: str) -> bool:
    parts = value.rstrip("/").split("/")
    return (len(parts) >= 5 and parts[:2] == ["", "Volumes"]
            and all(p not in {"", ".", ".."} and "\\" not in p and all(ord(c) >= 32 for c in p) for p in parts[2:]))


@dataclass(frozen=True)
class Config:
    bronze_root: str
    manifest_table: str
    source_format: str
    restricted_gold_only: bool
    gold_table: str
    state_table: str
    artifact_root: str
    embedding_endpoint: str
    embedding_dimension: int
    embedding_batch_size: int
    recipe_version: str
    index_endpoint: str
    index_name: str
    equipment_code_pattern: str
    allow_managed_ocr: bool
    max_document_bytes: int

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env

        def required(name: str) -> str:
            value = env.get(name, "").strip()
            if not value or value.startswith("<"):
                raise ValueError(f"Configure {name}")
            return value

        def integer(name: str, default: int, low: int, high: int) -> int:
            try:
                value = int(env.get(name, str(default)))
            except ValueError:
                raise ValueError(f"{name} must be an integer") from None
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        cfg = cls(
            bronze_root=required("BRONZE_ROOT").rstrip("/"),
            manifest_table=required("BRONZE_MANIFEST_TABLE"),
            source_format=env.get("BRONZE_SOURCE_FORMAT", "manifest").strip(),
            restricted_gold_only=env.get("RESTRICTED_GOLD_ONLY", "false").strip().lower() == "true",
            gold_table=required("GOLD_TABLE"),
            state_table=required("INGESTION_STATE_TABLE"),
            artifact_root=required("GOLD_ARTIFACT_ROOT").rstrip("/"),
            embedding_endpoint=env.get("EMBEDDING_ENDPOINT", "databricks-bge-large-en").strip(),
            embedding_dimension=integer("EMBEDDING_DIMENSION", 1024, 1, 65536),
            embedding_batch_size=integer("EMBEDDING_BATCH_SIZE", 100, 1, 100),
            recipe_version=required("INGESTION_RECIPE_VERSION") + "|" + TokenBudget.RECIPE,
            index_endpoint=env.get("VECTOR_SEARCH_ENDPOINT", "").strip(),
            index_name=env.get("VECTOR_SEARCH_INDEX", "").strip(),
            equipment_code_pattern=env.get("EQUIPMENT_CODE_PATTERN", _DEFAULT_CODES),
            allow_managed_ocr=env.get("ALLOW_MANAGED_OCR", "false").strip().lower() == "true",
            max_document_bytes=integer("MAX_DOCUMENT_BYTES", 100 * 1024**2, 1, 1024**3),
        )
        cfg.__validate(env)
        return cfg

    def __validate(self, env: Mapping[str, str]) -> None:
        names = [self.manifest_table, self.gold_table, self.state_table]
        if self.index_name:
            names.append(self.index_name)
        if any(not _TABLE.fullmatch(name) for name in names):
            raise ValueError("Table/index names must be exact catalog.schema.name identifiers")
        if len(set(name.lower() for name in names)) != len(names):
            raise ValueError("Source, state, Gold and index names must be distinct")
        if self.source_format not in {"manifest", "sharepoint_file_state"}:
            raise ValueError("BRONZE_SOURCE_FORMAT must be manifest or sharepoint_file_state")
        if self.source_format == "sharepoint_file_state" and not self.restricted_gold_only:
            raise ValueError("Confirm RESTRICTED_GOLD_ONLY=true for unverified-access SharePoint data")
        if self.source_format == "sharepoint_file_state" and (self.index_endpoint or self.index_name):
            raise ValueError("Leave Vector Search endpoint and index empty for unverified-access SharePoint data")
        if bool(self.index_endpoint) != bool(self.index_name):
            raise ValueError("Configure both Vector Search endpoint and index, or leave both empty")
        if not _volume(self.bronze_root) or not _volume(self.artifact_root):
            raise ValueError("Bronze and Gold artifacts must use absolute Unity Catalog Volume paths")
        bronze, artifact = self.bronze_root.casefold(), self.artifact_root.casefold()
        if bronze == artifact or artifact.startswith(bronze + "/") or bronze.startswith(artifact + "/"):
            raise ValueError("Bronze and artifact paths must not overlap")
        if self.embedding_dimension != 1024:
            raise ValueError("The verified BGE contract requires 1024 dimensions")
        if not _ENDPOINT.fullmatch(self.embedding_endpoint) or (self.index_endpoint and not _ENDPOINT.fullmatch(self.index_endpoint)):
            raise ValueError("Endpoint names must be explicit approved resource names")
        if self.embedding_endpoint != "databricks-bge-large-en":
            raise ValueError("Changing the verified BGE endpoint requires an intentional model/index migration")
        if env.get("RESTRICTED_GOLD_ONLY", "false").strip().lower() not in {"true", "false"}:
            raise ValueError("RESTRICTED_GOLD_ONLY must be true or false")
        if env.get("ALLOW_MANAGED_OCR", "false").strip().lower() not in {"true", "false"}:
            raise ValueError("ALLOW_MANAGED_OCR must be true or false")
        try:
            code_pattern = re.compile(self.equipment_code_pattern)
        except re.error:
            raise ValueError("Invalid EQUIPMENT_CODE_PATTERN") from None
        if not self.equipment_code_pattern.strip() or code_pattern.match("") is not None:
            raise ValueError("EQUIPMENT_CODE_PATTERN must match nonempty codes")
