"""Triggered sync of a preapproved existing Databricks Vector Search index."""
import time
import json


def _enum(value):
    return getattr(value, "value", value)


class IndexSynchronizer:
    def __init__(self, client, spark, endpoint: str, index_name: str, gold_table: str,
                 dimension: int = 1024, *, timeout: float = 600, interval: float = 5,
                 clock=time.monotonic, sleep=time.sleep):
        if not all((endpoint, index_name, gold_table)) or dimension <= 0 or timeout <= 0 or interval <= 0:
            raise ValueError("Invalid index configuration")
        self.__client, self.__spark = client, spark
        self.__endpoint, self.__index_name, self.__gold_table = endpoint, index_name, gold_table
        self.__dimension = dimension
        self.__timeout, self.__interval, self.__clock, self.__sleep = timeout, interval, clock, sleep

    def __index(self):
        idx = self.__client.vector_search_indexes.get_index(self.__index_name)
        spec = idx.delta_sync_index_spec
        vectors = [(v.name, v.embedding_dimension) for v in (getattr(spec, "embedding_vector_columns", None) or [])]
        if (idx.endpoint_name != self.__endpoint or idx.primary_key != "chunk_id"
                or _enum(idx.index_type) != "DELTA_SYNC" or not spec
                or spec.source_table != self.__gold_table or _enum(spec.pipeline_type) != "TRIGGERED"
                or vectors != [("embedding", self.__dimension)]):
            raise ValueError("Existing Vector Search index does not match Gold contract")
        # An omitted columns_to_sync means the full source schema; explicit selections
        # must not silently drop the searchable evidence and authorization metadata.
        synced = getattr(spec, "columns_to_sync", None)
        required = {"document_id", "source_version", "fingerprint", "source_path",
                    "content", "chunk_json", "acl_json", "alarm_code", "equipment_codes"}
        if synced and not required.issubset(set(synced)):
            raise ValueError("Index sync omits searchable evidence or authorization columns")
        indexed = getattr(spec, "columns_to_index", None)
        if indexed and not {"content", "alarm_code", "equipment_codes"}.issubset(set(indexed)):
            raise ValueError("Index omits hybrid-search text or exact-code fields")
        return idx

    def __updates(self, pipeline_id: str):
        response = self.__client.pipelines.list_updates(pipeline_id=pipeline_id)
        return list(response.updates or [])

    def sync(self) -> None:
        matches = [e for e in self.__client.vector_search_endpoints.list_endpoints()
                   if e.name == self.__endpoint]
        if len(matches) != 1:
            raise ValueError("Approved Vector Search endpoint not found")
        endpoint = matches[0]
        if _enum(endpoint.endpoint_type) != "STANDARD" or _enum(endpoint.endpoint_status.state) != "ONLINE":
            raise ValueError("Approved endpoint must be ONLINE STANDARD")
        idx = self.__index()
        pipeline_id = getattr(idx.delta_sync_index_spec, "pipeline_id", None) or getattr(idx.status, "pipeline_id", None)
        if not pipeline_id:
            raise ValueError("Index pipeline ID unavailable; cannot verify triggered sync completion")
        old_updates = {u.update_id for u in self.__updates(pipeline_id)}
        self.__client.vector_search_indexes.sync_index(index_name=self.__index_name)
        deadline = self.__clock() + self.__timeout
        observed_id = None
        while self.__clock() < deadline:
            new = [u for u in self.__updates(pipeline_id) if u.update_id not in old_updates]
            if not observed_id and new:
                if len(new) != 1:
                    raise RuntimeError("Ambiguous concurrent index updates")
                observed_id = new[0].update_id
            if observed_id:
                update = next((u for u in new if u.update_id == observed_id), None)
                if update is None:
                    raise RuntimeError("Triggered index update disappeared")
                state = _enum(update.state)
                if state in {"FAILED", "CANCELED", "CANCELLED"}:
                    raise RuntimeError("Triggered Vector Search sync failed")
                if state == "COMPLETED":
                    current = self.__index()
                    status = current.status
                    if "FAILED" in str(_enum(getattr(status, "detailed_state", ""))).upper():
                        raise RuntimeError("Index reports sync failure")
                    expected_count = self.__spark.table(self.__gold_table).count()
                    if status.ready and status.indexed_row_count == expected_count:
                        if expected_count:
                            sample = self.__spark.table(self.__gold_table).select(
                                "chunk_id", "fingerprint", "embedding").first()
                            response = self.__client.vector_search_indexes.query_index(
                                index_name=self.__index_name, columns=["chunk_id", "fingerprint"],
                                filters_json=json.dumps({"chunk_id": sample["chunk_id"]}),
                                query_vector=list(sample["embedding"]), num_results=1)
                            rows = getattr(getattr(response, "result", None), "data_array", None)
                            if not rows or rows[0][:2] != [sample["chunk_id"], sample["fingerprint"]]:
                                raise RuntimeError("Index smoke query failed to verify current Gold evidence")
                        return
            self.__sleep(self.__interval)
        raise TimeoutError("Triggered sync not verified; retain pending sync for retry")
