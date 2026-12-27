"""
Live proxy worker census, one row per worker process.

Every uvicorn worker upserts its own row on a fixed heartbeat, so counting
rows with a recent heartbeat answers "how many workers share this database?"
without any coordination. The Admin UI's "no Redis" banner uses that count to
hide itself for deployments that are provably a single worker, where per-worker
rate limits, budgets, and router state are already global. All timestamps are
written and compared with the database's own clock, so pods with skewed clocks
still agree.
"""

from __future__ import annotations

import importlib
import socket
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.proxy.db.db_span import db_span
from litellm.repositories import rows as database_rows

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS: Final = 60


_NEWEST_MIGRATION_READER_NAME: Final = "newest_migration_name"
_NEWEST_MIGRATION: Final = TypeAdapter[str | None](str | None)
_NEWEST_MIGRATION_READER: Final = TypeAdapter[Callable[[], object]](Callable[[], object])


def _shipped_newest_migration() -> str | None:
    try:
        newest_migration: Final = importlib.import_module("litellm_proxy_extras.newest_migration")
    except ImportError:
        return None
    newest: Final = _NEWEST_MIGRATION_READER.validate_python(getattr(newest_migration, _NEWEST_MIGRATION_READER_NAME))
    return _NEWEST_MIGRATION.validate_python(newest())


SHIPPED_NEWEST_MIGRATION: Final = _shipped_newest_migration()

PROXY_WORKER_LIVENESS_WINDOW_SECONDS: Final = 3 * PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS
STALE_ROW_RETENTION_SECONDS: Final = 3600


class _LiveWorkerCountRow(TypedDict):
    live_workers: ReadOnly[int]


_COUNT_ROWS_ADAPTER: Final = TypeAdapter(tuple[_LiveWorkerCountRow, ...])


class ProxyWorkerHeartbeat:
    def __init__(self, prisma_client: PrismaClient, worker_id: str | None = None) -> None:
        self.prisma_client: Final = prisma_client
        self.worker_id: Final[str] = worker_id or str(uuid.uuid4())
        self.hostname: Final = socket.gethostname()

    async def beat(self) -> None:
        try:
            async with db_span("proxy_worker_heartbeat", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await database_rows.ProxyWorkerHeartbeatRowsRepository(self.prisma_client).beat(
                    self.worker_id, self.hostname, SHIPPED_NEWEST_MIGRATION, PROXY_WORKER_LIVENESS_WINDOW_SECONDS
                )
            async with db_span("prune_proxy_worker_heartbeats", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await database_rows.ProxyWorkerHeartbeatRowsRepository(self.prisma_client).prune_heartbeats(
                    STALE_ROW_RETENTION_SECONDS
                )
        except Exception as beat_err:  # noqa: BLE001  # a missed heartbeat must never take down the worker
            verbose_proxy_logger.debug("Proxy worker heartbeat write failed: %s", beat_err)

    async def deregister(self) -> None:
        try:
            async with db_span("deregister_proxy_worker", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await database_rows.ProxyWorkerHeartbeatRowsRepository(self.prisma_client).deregister_worker(
                    self.worker_id
                )
        except Exception as deregister_err:  # noqa: BLE001  # best-effort cleanup; the liveness window ages the row out anyway
            verbose_proxy_logger.debug("Proxy worker heartbeat deregister failed: %s", deregister_err)


async def count_live_proxy_workers(prisma_client: PrismaClient) -> int | None:
    """
    The number of workers with a recent heartbeat, or None when the database
    cannot answer. Callers must treat None as "unknown", not as zero. Always
    counts on the primary: a lagging read replica must never undercount.
    """
    try:
        async with db_span("count_live_proxy_workers", "LiteLLM_ProxyWorkerHeartbeat"):
            rows: Final = await database_rows.ProxyWorkerHeartbeatRowsRepository(prisma_client).live_worker_count(
                PROXY_WORKER_LIVENESS_WINDOW_SECONDS
            )
        return _COUNT_ROWS_ADAPTER.validate_python(rows)[0]["live_workers"]
    except Exception as count_err:  # noqa: BLE001  # an unknown count must degrade to "warn", never to a 503
        verbose_proxy_logger.debug("Live proxy worker count unavailable: %s", count_err)
        return None
