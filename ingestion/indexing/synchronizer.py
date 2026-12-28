"""Triggered sync of a preapproved existing Databricks Vector Search index."""
import time
import json


class IndexSynchronizer:
    @staticmethod
    def __enum(value):
        return getattr(value, "value", value)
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
                or self.__enum(idx.index_type) != "DELTA_SYNC" or not spec
                or spec.source_table != self.__gold_table or self.__enum(spec.pipeline_type) != "TRIGGERED"
                or vectors != [("embedding", self.__dimension)]):
            raise ValueError("Existing Vector Search index does not match Gold contract")
        # An omitted columns_to_sync means the full source schema; explicit selections
        # must not silently drop the searchable evidence and authorization metadata.
        synced = getattr(spec, "columns_to_sync", None)
        required = {"document_id", "source_version", "fingerprint", "source_path",
                    "content", "chunk_json", "acl_json", "acl_principals", "alarm_code",
                    "equipment_codes", "equipment_code_values"}
        if synced and not required.issubset(set(synced)):
            raise ValueError("Index sync omits searchable evidence or authorization columns")
        indexed = getattr(spec, "columns_to_index", None)
        if indexed and not {"content", "alarm_code", "equipment_codes"}.issubset(set(indexed)):
            raise ValueError("Index omits hybrid-search text or exact-code fields")
        return idx

    def __updates(self, pipeline_id: str):
        response = self.__client.pipelines.list_updates(pipeline_id=pipeline_id)
        return list(response.updates or [])

    def __wait_for_idle(self, pipeline_id: str, deadline: float):
        terminal = {"COMPLETED", "FAILED", "CANCELED", "CANCELLED"}
        while self.__clock() < deadline:
            updates = self.__updates(pipeline_id)
            if any(not getattr(u, "update_id", None) or not getattr(u, "state", None) for u in updates):
                raise RuntimeError("Index pipeline update metadata incomplete")
            if all(self.__enum(u.state) in terminal for u in updates):
                return updates
            self.__sleep(self.__interval)
        raise TimeoutError("Prior Vector Search sync has not terminated; retain pending work")

    def __query(self, sample, filters: dict):
        # Standard endpoints use exact array membership with a scalar value.
        # Every probe is scoped to one chunk; we never request document content.
        response = self.__client.vector_search_indexes.query_index(
            index_name=self.__index_name, columns=["chunk_id", "fingerprint"],
            filters_json=json.dumps(filters), query_vector=list(sample["embedding"]), num_results=1)
        result = getattr(response, "result", None)
        if result is None or type(getattr(result, "row_count", None)) is not int:
            raise RuntimeError("Index smoke query omitted result count")
        rows = getattr(result, "data_array", None)
        if rows is None and result.row_count == 0:
            rows = []
        if not isinstance(rows, list) or len(rows) != result.row_count:
            raise RuntimeError("Index smoke query returned an inconsistent row count")
        return response, rows

    @staticmethod
    def __nonmember(values: list[str]) -> str:
        value = "__index_membership_test_nonmember__"
        while value.casefold() in {item.casefold() for item in values}:
            value += "_"
        return value

    def __verify_sample(self, gold) -> None:
        sample = gold.select("chunk_id", "fingerprint", "embedding", "acl_principals",
                             "equipment_code_values").first()
        principals, codes = sample["acl_principals"], sample["equipment_code_values"]
        if (not isinstance(principals, list) or not principals
                or not isinstance(codes, list)
                or any(not isinstance(x, str) or not x.strip() for x in principals + codes)):
            raise RuntimeError("Gold sample lacks valid native membership fields")
        filters = {"chunk_id": sample["chunk_id"], "acl_principals": principals[0]}
        if codes:
            filters["equipment_code_values"] = codes[0]
        response, rows = self.__query(sample, filters)
        columns = getattr(getattr(response, "manifest", None), "columns", None)
        positions = {getattr(col, "name", None): i for i, col in enumerate(columns or [])}
        if not {"chunk_id", "fingerprint"}.issubset(positions) or len(positions) != len(columns or []):
            raise RuntimeError("Index smoke query omitted or duplicated verification columns")
        expected = [sample["chunk_id"], sample["fingerprint"]]
        wanted = [positions["chunk_id"], positions["fingerprint"]]
        if len(rows) != 1 or not isinstance(rows[0], list) or len(rows[0]) <= max(wanted) or [rows[0][i] for i in wanted] != expected:
            raise RuntimeError("Index smoke query failed to verify current Gold evidence")
        # The same chunk must disappear when either exact membership predicate is
        # changed to a value known not to be in that sample's authoritative array.
        _, denied = self.__query(sample, {**filters, "acl_principals": self.__nonmember(principals)})
        if denied:
            raise RuntimeError("Index smoke query failed ACL membership exclusion")
        if codes:
            _, denied = self.__query(sample, {**filters, "equipment_code_values": self.__nonmember(codes)})
            if denied:
                raise RuntimeError("Index smoke query failed equipment-code membership exclusion")

    def __ready(self) -> bool:
        status = self.__index().status
        if "FAILED" in str(self.__enum(getattr(status, "detailed_state", ""))).upper():
            raise RuntimeError("Index reports sync failure")
        gold = self.__spark.table(self.__gold_table)
        expected_count = gold.count()
        if not status.ready or status.indexed_row_count != expected_count:
            return False
        if expected_count:
            self.__verify_sample(gold)
        return True

    def __wait_for_update(self, pipeline_id: str, old_updates: set[str], deadline: float) -> None:
        observed_id = None
        while self.__clock() < deadline:
            new = [u for u in self.__updates(pipeline_id) if u.update_id not in old_updates]
            if len(new) > 1:
                raise RuntimeError("Ambiguous concurrent index updates")
            if not new:
                if observed_id is not None:
                    raise RuntimeError("Triggered index update disappeared")
                self.__sleep(self.__interval)
                continue
            update = new[0]
            if observed_id is not None and update.update_id != observed_id:
                raise RuntimeError("Triggered index update disappeared")
            observed_id = update.update_id
            state = self.__enum(update.state)
            if state in {"FAILED", "CANCELED", "CANCELLED"}:
                raise RuntimeError("Triggered Vector Search sync failed")
            if state == "COMPLETED" and self.__ready():
                return
            self.__sleep(self.__interval)
        raise TimeoutError("Triggered sync not verified; retain pending sync for retry")

    def sync(self) -> None:
        matches = [e for e in self.__client.vector_search_endpoints.list_endpoints()
                   if e.name == self.__endpoint]
        if len(matches) != 1:
            raise ValueError("Approved Vector Search endpoint not found")
        endpoint = matches[0]
        if (self.__enum(endpoint.endpoint_type) != "STANDARD"
                or self.__enum(getattr(endpoint.endpoint_status, "state", None)) != "ONLINE"):
            raise ValueError("Approved endpoint must be ONLINE STANDARD")
        idx = self.__index()
        pipeline_id = getattr(idx.delta_sync_index_spec, "pipeline_id", None) or getattr(idx.status, "pipeline_id", None)
        if not pipeline_id:
            raise ValueError("Index pipeline ID unavailable; cannot verify triggered sync completion")
        deadline = self.__clock() + self.__timeout
        # Wait for a timed-out prior run, then trigger a fresh update so it
        # cannot incorrectly acknowledge newly committed Gold content.
        old_updates = {u.update_id for u in self.__wait_for_idle(pipeline_id, deadline)}
        self.__client.vector_search_indexes.sync_index(index_name=self.__index_name)
        self.__wait_for_update(pipeline_id, old_updates, deadline)
