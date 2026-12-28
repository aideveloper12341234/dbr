# Alarm RAG - Ingestion

## 1. Local setup and unit tests (PowerShell, repository root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ingestion/requirements.txt
python -m pytest ingestion/tests -q
```

## 2. Local configuration check (PowerShell, repository root)

```powershell
if (-not (Test-Path ingestion/.env)) { Copy-Item ingestion/.env.example ingestion/.env }
Start-Process notepad -ArgumentList "ingestion/.env" -Wait
Get-Content ingestion/.env | Where-Object { $_ -match '^[A-Z_][A-Z_0-9]*=' } | ForEach-Object {
    $key, $value = $_ -split '=', 2
    Set-Item -LiteralPath "Env:$key" -Value $value
}
python ingestion/run.py --check-config
```

## 3. Databricks notebook test (approved restricted Gold; existing SharePoint Bronze)

```python
%pip install -r /Workspace/<repo-path>/ingestion/requirements.txt
```

```python
import os
import sys

sys.path.insert(0, "/Workspace/<repo-path>")
os.environ.update({
    "BRONZE_ROOT": "/Volumes/wholesale_ingest_dev/bronze_sharepoint_monarchv1/rttrading_operations_files/Gen Dispatch Documents",
    "BRONZE_MANIFEST_TABLE": "wholesale_ingest_dev.bronze_sharepoint_monarchv1.sharepoint_file_state",
    "BRONZE_SOURCE_FORMAT": "sharepoint_file_state",
    "RESTRICTED_GOLD_ONLY": "true",  # Confirm approved restricted Gold; no retrieval ACLs yet
    "GOLD_TABLE": "wholesale_gold_rag_dev.rag_solution.alarm_document_chunks_dev",  # Proposed; confirm
    "INGESTION_STATE_TABLE": "wholesale_gold_rag_dev.rag_solution.alarm_ingestion_state_dev",  # Proposed; confirm
    "GOLD_ARTIFACT_ROOT": "/Volumes/wholesale_gold_rag_dev/rag_solution/chunk_data/output/alarm_document_versions_dev",  # New subdirectory
    "EMBEDDING_ENDPOINT": "databricks-bge-large-en",
    "EMBEDDING_DIMENSION": "1024",
    "EMBEDDING_BATCH_SIZE": "100",
    "INGESTION_RECIPE_VERSION": "v3",
    "VECTOR_SEARCH_ENDPOINT": "",  # Unavailable: skip sync
    "VECTOR_SEARCH_INDEX": "",
    "ALLOW_MANAGED_OCR": "true",  # Pilot setting; confirm target approval
    "MAX_DOCUMENT_BYTES": "104857600",
})

from ingestion.run import main, build_pipeline
from databricks.sdk import WorkspaceClient

def notebook_builder(config, *, initialize_tables=False):
    return build_pipeline(config, spark=spark, client=WorkspaceClient(),
                          initialize_tables=initialize_tables)

assert main(["--check-config"]) == 0
```

### First development ingestion (create missing tables, approved only)

```python
assert main(["--initialize-tables"], builder=notebook_builder) == 0
```

### Incremental ingestion / repeat test (run twice with unchanged input)

```python
assert main([], builder=notebook_builder) == 0
```


## 4. Databricks Job (repository root, same approved environment variables, one concurrent run)

```bash
python -m pip install -r ingestion/requirements.txt
python ingestion/run.py --check-config
```

### First development ingestion (create missing tables, approved only)

```bash
python ingestion/run.py --initialize-tables
```

### Daily run

```bash
python ingestion/run.py
```
