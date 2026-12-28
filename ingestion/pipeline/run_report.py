"""Job output contract."""
from dataclasses import dataclass, asdict


@dataclass
class RunReport:
    planned: int = 0
    published: int = 0
    deleted: int = 0
    unchanged: int = 0
    recovered: int = 0
    failed: int = 0
    synced: bool = False
    sync_failed: bool = False
    sync_skipped: bool = False
    pending_sync_documents: int = 0

    @property
    def success(self):
        return self.failed == 0 and not self.sync_failed

    def as_dict(self):
        return asdict(self) | {"success": self.success}
