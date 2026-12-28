# Alarm RAG — Databricks ingestion

This repository contains the refactored **ingestion** pipeline only. Retrieval will be a separate Databricks Apps component. No infrastructure or SharePoint acquisition is provisioned by this code.

## Install and run

From the repository root (local PowerShell, only for tests):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ingestion/requirements-dev.txt
python -m pytest ingestion/tests
```
Do not commit the virtual environment or populated configuration. Databricks Jobs runs `ingestion/run.py` as a Python file task, with `ingestion/requirements.txt` installed in the job environment and PySpark supplied by the approved runtime. Configure the environment variables in `ingestion/.env.example` using approved workspace names (the sample is illustrative, not auto-loaded). Do not use production credentials locally. The app uses workspace authentication, no credentials in source.

```powershell
python ingestion/run.py --check-config
```

Job command: `python ingestion/run.py` (or Python file task). At initial, explicitly approved setup only, use `--initialize-tables` to create missing Gold/state tables in the named catalog/schema. Otherwise both must already exist and match the contract. The job does not provision endpoints, Jobs, Apps, identities, privileges, upstream acquisition, or the Vector Search index. Set maximum concurrent job runs to **one**; this is required for serialized per-document publication. The upstream must guarantee a landed version/path represents immutable bytes until a new manifest version is published; a check before commit reduces but does not eliminate upstream mutation races.

## Upstream Bronze manifest contract

Upstream SharePoint engineer owns acquisition; our code reads an authoritative Delta table with **one current row per stable document ID**. Agree the exact contract/mapping or create an upstream-owned compatibility view before deployment; the current client's schema has not been verified.

| Field | Contract |
|---|---|
| document_id | stable, scoped SharePoint identity (nonblank string) |
| source_version | immutable version/revision string; if absent, verify SHA-256 of landed bytes |
| path | full path inside approved Bronze Unity Catalog volume |
| acl_json | nonempty JSON array of explicit authorized principal IDs; no wildcards or fabricated permissions |
| arrival_status | landed / pending / deleted |
| confirmed_deleted | boolean; only an explicit confirmed tombstone may remove rows |
| content_sha256 | optional lowercase SHA-256 string of landed bytes |

Do not infer deletion from an omitted file or incomplete inventory. Keep authoritative tombstones long enough to process. A tombstone must carry a version. For versionless files the pipeline hashes bytes; this may require download but not OCR/embedding on unchanged documents. Manifest ACLs must be synchronized by the upstream owner; access policy is deny-by-default. A failed document update preserves last-good content, which can retain stale ACLs until the update succeeds. **The future retrieval service must additionally intersect current authoritative ACLs (including tombstones) at query time or deny access**, not trust stale Gold ACLs alone; do not expose this data to users until that check and index access controls are in place.

## Gold publication and state

A stable Gold Delta table holds one row per deterministic chunk ID (document ID + per-document chunk ordinal). Source/version, distinct searchable `content`, structured `chunk_json`, explicit ACL JSON, searchable alarm/equipment code fields and 1024-dimensional BGE embedding remain available to the index. `chunk_number` is document-relative, not a global primary key. An ingestion-owned state ledger records last committed fingerprint, artifact path, attempts/status and pending index synchronization independently of upstream arrival state.

Per document: identify changed source/version, ACL, path or recipe → extract native text/tables/images/OCR → validate content and vectors → save an immutable, checksummed Gold Volume JSON artifact → recheck authoritative version → one atomic scoped Delta MERGE adds/updates rows and removes obsolete keys → commit state. On a failed document, prior successful rows remain. On rerun, validate and reuse checkpoint. If Gold commit succeeded before state update, reconcile state from Gold and recover a missing artifact from committed rows (without OCR/embedding). JSON and Delta are not a distributed transaction; only published Gold references are authoritative. Confirmed deletion removes only that document. No full refresh or per-run scratch Gold table.

After publication, a durable state ledger keeps changes pending until triggered Vector Search synchronization verifies success. Sync retries separately even if no documents changed; no model rerun. If upstream acquisition is unavailable or a sync needs an isolated retry, execute the same job entrypoint with `--sync-only`. An approved existing ONLINE STANDARD endpoint and matching triggered Delta Sync index, primary key `chunk_id`, source Gold table and embedding field/dimension are required. Gold Change Data Feed must be enabled. Infrastructure owner provisions the approved index and endpoint. Actual live SDK behavior, schema, CDF, filters and readiness must be tested in an approved disposable workspace before production. JSON string ACL/code fields preserve exact values; agree a supported filtering representation with the retrieval/index owner rather than relying on substring matching. Retrieval must use exact caller scope, same BGE query model and hybrid lexical/vector retrieval; this is later work.

## Quality boundaries

Readers preserve validated notebook behavior for PDF, DOCX, XLSX/XLSM and PPTX; native table content searchable plus structured tables; OCR normalizes raster images, logs review cases and fails closed on genuine service errors. Image references alone do not prove text extraction. Managed OCR must be explicitly enabled and approved. Some complex content (floating Word objects, SmartArt/chart/notes, Excel drawings, scanned complex tables or oversized chunks) requires fixture-based review. Validate the BGE input token budget against the actual approved endpoint before production; never silently truncate. Embedding/API/service failures are bounded and surfaced; no partial document publish. Job returns a nonzero exit for any document or synchronization failure while preserving other committed documents.

The reference notebook scratch run demonstrated 6,160 chunks and 1024-dimensional vectors in Gold; no live Vector Search endpoint was visible. Offline test results for this refactor are not a claim of production deployment or live workspace compatibility.
