"""
Live proxy worker census, one row per worker process.

Every uvicorn worker upserts its own row on a configurable heartbeat, so counting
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
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import APSCHEDULER_MISFIRE_GRACE_TIME
from litellm.integrations.otel.runtime import traced_background_job
from litellm.litellm_core_utils.env_utils import get_env_int
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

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

BEAT_SQL: Final = """
INSERT INTO "LiteLLM_ProxyWorkerHeartbeat" AS mine
    (worker_id, hostname, last_heartbeat_at, expires_at, newest_migration, newest_migration_stable_since)
VALUES (
    $1, $2, NOW(), NOW() + make_interval(secs => $3), $4::text,
    CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE COALESCE(other.expires_at, other.last_heartbeat_at + make_interval(secs => $5::int)) > NOW()
            AND other.newest_migration IS DISTINCT FROM $4::text
    ) THEN NOW() ELSE COALESCE((
        SELECT MAX(peer.newest_migration_stable_since) FROM "LiteLLM_ProxyWorkerHeartbeat" AS peer
        WHERE COALESCE(peer.expires_at, peer.last_heartbeat_at + make_interval(secs => $5::int)) > NOW()
            AND peer.worker_id <> $1
    ), NOW()) END
)
ON CONFLICT (worker_id) DO UPDATE SET
    last_heartbeat_at = NOW(),
    expires_at = EXCLUDED.expires_at,
    newest_migration = EXCLUDED.newest_migration,
    newest_migration_stable_since = CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE COALESCE(other.expires_at, other.last_heartbeat_at + make_interval(secs => $5::int)) > NOW()
            AND other.newest_migration IS DISTINCT FROM $4::text
    ) THEN NOW() ELSE COALESCE(mine.newest_migration_stable_since, NOW()) END
"""

PRUNE_SQL: Final = """
DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at < NOW() - make_interval(secs => $1)
AND COALESCE(expires_at, last_heartbeat_at + make_interval(secs => $2)) <= NOW()
"""

COUNT_SQL: Final = """
SELECT COUNT(*)::int AS live_workers FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE COALESCE(expires_at, last_heartbeat_at + make_interval(secs => $1)) > NOW()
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


class HeartbeatScheduler(Protocol):
    def add_job(
        self,
        func: Callable[[], Awaitable[None]],
        trigger: str,
        *,
        seconds: int,
        id: str,
        replace_existing: bool,
        misfire_grace_time: int,
    ) -> object: ...


def heartbeat_interval_seconds() -> int:
    interval: Final = get_env_int("PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS", PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS)
    if interval >= 0:
        return interval
    verbose_proxy_logger.warning("PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS must be non-negative; using 60 seconds")
    return PROXY_WORKER_HEARTBEAT_INTERVAL_SECONDS


class ProxyWorkerHeartbeat:
    def __init__(self, prisma_client: PrismaClient, worker_id: str | None = None) -> None:
        self.prisma_client: Final = prisma_client
        self.worker_id: Final[str] = worker_id or str(uuid.uuid4())
        self.hostname: Final = socket.gethostname()
        self.interval_seconds: Final = heartbeat_interval_seconds()

    async def start(
        self,
        scheduler: HeartbeatScheduler,
        *,
        after_beat: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if self.interval_seconds == 0:
            return

        async def run_tick() -> None:
            await self.beat()
            if after_beat is not None:
                await after_beat()

        await run_tick()
        scheduler.add_job(
            traced_background_job("worker_heartbeat", run_tick),
            "interval",
            seconds=self.interval_seconds,
            id="proxy_worker_heartbeat_job",
            replace_existing=True,
            misfire_grace_time=APSCHEDULER_MISFIRE_GRACE_TIME,
        )

    async def beat(self) -> None:
        if self.interval_seconds == 0:
            return
        try:
            async with db_span("proxy_worker_heartbeat", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await _heartbeat_execute(self.prisma_client)(
                    BEAT_SQL,
                    self.worker_id,
                    self.hostname,
                    3 * self.interval_seconds,
                    SHIPPED_NEWEST_MIGRATION,
                    PROXY_WORKER_LIVENESS_WINDOW_SECONDS,
                )
            async with db_span("prune_proxy_worker_heartbeats", "LiteLLM_ProxyWorkerHeartbeat"):
                _ = await _heartbeat_execute(self.prisma_client)(
                    PRUNE_SQL, STALE_ROW_RETENTION_SECONDS, PROXY_WORKER_LIVENESS_WINDOW_SECONDS
                )
        except Exception as beat_err:  # noqa: BLE001  # a missed heartbeat must never take down the worker
            verbose_proxy_logger.debug("Proxy worker heartbeat write failed: %s", beat_err)

    async def deregister(self) -> None:
        if self.interval_seconds == 0:
            return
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
    interval_seconds: Final = heartbeat_interval_seconds()
    if interval_seconds == 0:
        return None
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
