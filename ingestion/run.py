"""Databricks Jobs Python script entrypoint (also usable as a module)."""
import argparse
import json
import logging
from pathlib import Path
import sys

# A Jobs Python file task executes this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.config import Config
from ingestion.pipeline import IngestionPipeline


def build_pipeline(config, *, spark=None, client=None, initialize_tables=False):
    # Imports are local to ensure --check-config and offline unit tests don't touch Databricks.
    from ingestion.source import BronzeSource
    from ingestion.readers import DocumentReader
    from ingestion.ocr import ManagedOCR, OCRServiceError
    from ingestion.embeddings import EmbeddingService
    from ingestion.artifacts import Artifacts
    from ingestion.storage import GoldStore, StateStore
    from ingestion.indexing import IndexSynchronizer

    if spark is None:
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
    if client is None:
        from databricks.sdk import WorkspaceClient
        client = WorkspaceClient()

    ocr = ManagedOCR(spark)

    def recognize(blob):
        if not config.allow_managed_ocr:
            raise RuntimeError("Managed OCR has not been approved")
        from time import sleep
        for attempt in range(3):
            try:
                return ocr.extract(blob)
            except OCRServiceError as exc:
                cause = exc.__cause__
                transient = isinstance(cause, (TimeoutError, ConnectionError)) or (
                    getattr(cause, "status_code", None) in {408, 429, 500, 502, 503, 504})
                if attempt == 2 or not transient:
                    raise
                sleep(2 ** attempt)

    gold = GoldStore(spark, config.gold_table)
    state = StateStore(spark, config.state_table)
    gold.ensure_schema(create=initialize_tables)
    state.ensure_schema(create=initialize_tables)
    return IngestionPipeline(
        config, BronzeSource(spark, client, config.manifest_table, config.bronze_root,
                             config.max_document_bytes),
        DocumentReader(recognize),
        EmbeddingService(client, config.embedding_endpoint, config.embedding_dimension,
                         config.embedding_batch_size),
        Artifacts(client, config.artifact_root), gold, state,
        IndexSynchronizer(client, spark, config.index_endpoint, config.index_name,
                          config.gold_table, config.embedding_dimension),
    )


def main(argv=None, *, env=None, builder=build_pipeline, output=print):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-config", action="store_true", help="Validate environment only, no cloud calls")
    parser.add_argument("--initialize-tables", action="store_true",
                        help="Explicitly permit creation of missing Gold and state tables; approved resources only")
    parser.add_argument("--sync-only", action="store_true",
                        help="Retry a pending Vector Search sync without reading Bronze or invoking models")
    args = parser.parse_args(argv)
    if args.sync_only and args.initialize_tables:
        parser.error("--sync-only cannot initialize tables")
    try:
        config = Config.from_env(env)
    except ValueError as exc:
        logging.error("configuration_invalid: %s", exc)
        return 1
    try:
        if args.check_config:
            output("Configuration valid (no Databricks calls)")
            return 0
        pipeline = builder(config, initialize_tables=args.initialize_tables)
        report = pipeline.sync_only() if args.sync_only else pipeline.run()
        output(json.dumps(report.as_dict(), sort_keys=True))
        return 0 if report.success else 1
    except Exception as exc:
        logging.error("ingestion_failed error=%s", type(exc).__name__)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
