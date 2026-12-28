# Alarm RAG - Ingestion

## 1. Local setup and unit tests (PowerShell, repository root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ingestion/requirements-dev.txt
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

## 3. Databricks notebook test (approved manifest, volumes and index)

```python
%pip install -r /Workspace/<repo-path>/ingestion/requirements.txt
```

```python
import os
import sys

sys.path.insert(0, "/Workspace/<repo-path>")
os.environ.update({
    "BRONZE_ROOT": "/Volumes/wholesale_ingest_dev/bronze_sharepoint_monarchv1/rttrading_operations_files/Gen Dispatch Documents",
    "BRONZE_MANIFEST_TABLE": "wholesale_ingest_dev.bronze_sharepoint_monarchv1.rag_document_manifest",  # Proposed; confirm
    "GOLD_TABLE": "wholesale_gold_rag_dev.rag_solution.alarm_document_chunks",  # Proposed; confirm
    "INGESTION_STATE_TABLE": "wholesale_gold_rag_dev.rag_solution.alarm_ingestion_state",  # Proposed; confirm
    "GOLD_ARTIFACT_ROOT": "/Volumes/wholesale_gold_rag_dev/rag_solution/chunk_data/output/alarm_document_versions",  # New subdirectory
    "EMBEDDING_ENDPOINT": "databricks-bge-large-en",
    "EMBEDDING_DIMENSION": "1024",
    "EMBEDDING_BATCH_SIZE": "100",
    "INGESTION_RECIPE_VERSION": "v2",  # Bounded chunks + native arrays
    "VECTOR_SEARCH_ENDPOINT": "<approved-existing-online-standard-endpoint>",  # Required; not discovered
    "VECTOR_SEARCH_INDEX": "wholesale_gold_rag_dev.rag_solution.alarm_document_chunks_index",  # Proposed; confirm
    "ALLOW_MANAGED_OCR": "true",  # Pilot setting; confirm target approval
    "MAX_DOCUMENT_BYTES": "104857600",
})

from ingestion.run import main
main(["--check-config"])
```

### First ingestion (create missing tables, approved only)

```python
main(["--initialize-tables"])
```

### Incremental ingestion / repeat test (run twice with unchanged input)

```python
main([])
```

### Retry pending Vector Search synchronization only

```python
main(["--sync-only"])
```

## 4. Databricks Job (repository root, same approved environment variables, one concurrent run)

```bash
python -m pip install -r ingestion/requirements.txt
python ingestion/run.py --check-config
```

### First ingestion (create missing tables, approved only)

```bash
python ingestion/run.py --initialize-tables
```

### Daily run

```bash
python ingestion/run.py
```

### Sync-only retry

```bash
python ingestion/run.py --sync-only
```
