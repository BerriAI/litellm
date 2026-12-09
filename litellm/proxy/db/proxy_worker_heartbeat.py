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
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS: Final = 60


_MIGRATION_NUMBER_READER_NAME: Final = "newest_migration_number"
_MIGRATION_NUMBER: Final = TypeAdapter[int | None](int | None)
_MIGRATION_NUMBER_READER: Final = TypeAdapter[Callable[[], object]](Callable[[], object])


def _shipped_migration_number() -> int | None:
    try:
        migration_numbers: Final = importlib.import_module("litellm_proxy_extras.migration_numbers")
    except ImportError:
        return None
    newest: Final = _MIGRATION_NUMBER_READER.validate_python(getattr(migration_numbers, _MIGRATION_NUMBER_READER_NAME))
    return _MIGRATION_NUMBER.validate_python(newest())


SHIPPED_MIGRATION_NUMBER: Final = _shipped_migration_number()

PROXY_WORKER_LIVENESS_WINDOW_SECONDS: Final = 3 * PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS
STALE_ROW_RETENTION_SECONDS: Final = 3600

BEAT_SQL: Final = """
INSERT INTO "LiteLLM_ProxyWorkerHeartbeat" AS mine
    (worker_id, hostname, last_heartbeat_at, migration_number, migration_number_stable_since)
VALUES (
    $1, $2, NOW(), $3::int,
    CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE other.last_heartbeat_at > NOW() - make_interval(secs => $4::int)
            AND other.migration_number IS DISTINCT FROM $3::int
    ) THEN NOW() ELSE COALESCE((
        SELECT MAX(peer.migration_number_stable_since) FROM "LiteLLM_ProxyWorkerHeartbeat" AS peer
        WHERE peer.last_heartbeat_at > NOW() - make_interval(secs => $4::int) AND peer.worker_id <> $1
    ), NOW()) END
)
ON CONFLICT (worker_id) DO UPDATE SET
    last_heartbeat_at = NOW(),
    migration_number = EXCLUDED.migration_number,
    migration_number_stable_since = CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE other.last_heartbeat_at > NOW() - make_interval(secs => $4::int)
            AND other.migration_number IS DISTINCT FROM $3::int
    ) THEN NOW() ELSE COALESCE(mine.migration_number_stable_since, NOW()) END
"""

PRUNE_SQL: Final = """
DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at < NOW() - make_interval(secs => $1)
"""

COUNT_SQL: Final = """
SELECT COUNT(*)::int AS live_workers FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at > NOW() - make_interval(secs => $1)
"""

DEREGISTER_SQL: Final = """
DELETE FROM "LiteLLM_ProxyWorkerHeartbeat" WHERE worker_id = $1
"""


class _LiveWorkerCountRow(TypedDict):
    live_workers: ReadOnly[int]


_COUNT_ROWS_ADAPTER: Final = TypeAdapter(tuple[_LiveWorkerCountRow, ...])
_RAW_QUERY_RESULT: Final = TypeAdapter(object)


class _HeartbeatExecute(Protocol):
    async def __call__(self, query: LiteralString, *args: object) -> int: ...


def _heartbeat_execute(prisma_client: PrismaClient) -> _HeartbeatExecute:
    return prisma_client.db.execute_raw


class ProxyWorkerHeartbeat:
    def __init__(self, prisma_client: PrismaClient, worker_id: str | None = None) -> None:
        self.prisma_client: Final = prisma_client
        self.worker_id: Final[str] = worker_id or str(uuid.uuid4())
        self.hostname: Final = socket.gethostname()

    async def beat(self) -> None:
        try:
            async with db_span("proxy_worker_heartbeat", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await _heartbeat_execute(self.prisma_client)(
                    BEAT_SQL,
                    self.worker_id,
                    self.hostname,
                    SHIPPED_MIGRATION_NUMBER,
                    PROXY_WORKER_LIVENESS_WINDOW_SECONDS,
                )
            async with db_span("prune_proxy_worker_heartbeats", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await _heartbeat_execute(self.prisma_client)(PRUNE_SQL, STALE_ROW_RETENTION_SECONDS)
        except Exception as beat_err:  # noqa: BLE001  # a missed heartbeat must never take down the worker
            verbose_proxy_logger.debug("Proxy worker heartbeat write failed: %s", beat_err)

    async def deregister(self) -> None:
        try:
            async with db_span("deregister_proxy_worker", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await _heartbeat_execute(self.prisma_client)(DEREGISTER_SQL, self.worker_id)
        except Exception as deregister_err:  # noqa: BLE001  # best-effort cleanup; the liveness window ages the row out anyway
            verbose_proxy_logger.debug("Proxy worker heartbeat deregister failed: %s", deregister_err)


async def count_live_proxy_workers(prisma_client: PrismaClient) -> int | None:
    """
    The number of workers with a recent heartbeat, or None when the database
    cannot answer. Callers must treat None as "unknown", not as zero. Always
    counts on the primary: a lagging read replica must never undercount.
    """
    try:
        from litellm.proxy.utils import query_raw_rows

        db: Final = prisma_client.db
        primary_db: Final = db.writer if isinstance(db, RoutingPrismaWrapper) else db
        async with db_span("count_live_proxy_workers", "LiteLLM_ProxyWorkerHeartbeat"):
            rows: Final = _RAW_QUERY_RESULT.validate_python(
                await query_raw_rows(primary_db, COUNT_SQL, PROXY_WORKER_LIVENESS_WINDOW_SECONDS)
            )
        return _COUNT_ROWS_ADAPTER.validate_python(rows)[0]["live_workers"]
    except Exception as count_err:  # noqa: BLE001  # an unknown count must degrade to "warn", never to a 503
        verbose_proxy_logger.debug("Live proxy worker count unavailable: %s", count_err)
        return None
