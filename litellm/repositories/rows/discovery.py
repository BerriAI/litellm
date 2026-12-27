import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from typing import Final, TypeAlias
from uuid import UUID

from pydantic import AwareDatetime, JsonValue, TypeAdapter

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import DatabaseEndpoint, RustDatabase, RustDatabaseFailure, RustDiscoveryRepository
from litellm.rust_bridge.database import NativeClientIdentity

Row: TypeAlias = Mapping[str, object]
_JSON: Final = TypeAdapter(dict[str, JsonValue])
_INSTANT: Final = TypeAdapter[datetime](AwareDatetime)
_TIMES: Final = frozenset(
    ("due", "attempted", "retry_after", "successful_finish", "expires", "first_seen", "last_seen", "missing_since")
)


def _field(key: str, value: JsonValue) -> object:
    if not isinstance(value, str):
        return value
    if key in ("source_id", "scan_id"):
        return UUID(value)
    if key in _TIMES:
        return _INSTANT.validate_python(value).astimezone(timezone.utc)
    return value


def _row(raw: str) -> Row:
    return {k: _field(k, v) for k, v in _JSON.validate_json(raw).items()}


@asynccontextmanager
async def discovery_transaction(
    url: str, identity: NativeClientIdentity | None, *, read: bool, limit: float
) -> AsyncIterator["DiscoveryRowsRepository"]:
    from litellm.proxy.db.db_span import proxy_service_logging
    from litellm.proxy.db.native_database import ServiceLoggingEvents

    endpoint: Final = await DatabaseEndpoint.resolve(url, 1, client_identity=identity)
    connection: Final = await RustDatabase.connect(
        ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=proxy_service_logging), endpoint
    )
    try:
        transaction: Final = await connection.begin_transaction(
            "discovery_snapshot" if read else "discovery_write",
            2000,
            max(1, int(limit * 1000)),
            statement_timeout_ms=max(1, int(min(limit, 10) * 1000)),
            lock_timeout_ms=2000,
        )
        try:
            yield DiscoveryRowsRepository(transaction)
        except BaseException:
            with suppress(RustDatabaseFailure):
                await transaction.finish_transaction(False)
            raise
        else:
            await transaction.finish_transaction(True)
    finally:
        await connection.close()


class DiscoveryRowsRepository:
    def __init__(self, transaction: RustDatabase) -> None:
        self._repository: Final = rust_database.connected_repository(RustDiscoveryRepository, transaction)

    async def load(self, key: str, *, read: bool, setup: bool) -> tuple[str | None, bool, tuple[Row, ...], datetime]:
        setting, initialized, sources, now = await self._repository.load(key, read, setup)
        return setting, initialized, tuple(_row(row) for row in sources), now

    async def inventory(
        self,
        ids: Sequence[UUID],
        missing: bool,
        after_source: UUID | None,
        after_agent: str | None,
    ) -> tuple[tuple[Row, ...], list[tuple[UUID, int]]]:
        agents, counts = await self._repository.inventory(ids, missing, after_source, after_agent)
        return tuple(_row(row) for row in agents), counts

    async def observe(self, agents: Sequence[tuple[str, str, str | None]]) -> None:
        await self._repository.observe(agents)

    async def publish(self, now: datetime, source_id: UUID) -> None:
        await self._repository.publish(now, source_id)

    async def held(self) -> Row | None:
        row: Final = await self._repository.held()
        return _row(row) if row is not None else None

    async def end_scan(
        self,
        source_id: UUID,
        *,
        outcome: str,
        failure: str | None,
        due: datetime,
        failures: int,
        crashes: int,
        retry_after: datetime | None,
        pause: bool,
        succeeded: bool,
    ) -> None:
        await self._repository.end_scan(
            (outcome, failure, due, failures, crashes, retry_after, pause, succeeded, source_id)
        )

    async def claim(self, scan_id: UUID, expires: datetime, attempted: datetime, source_id: UUID) -> Row | None:
        row: Final = await self._repository.claim(scan_id, expires, attempted, source_id)
        return _row(row) if row is not None else None

    async def renew(self, seconds: float, source_id: UUID) -> bool:
        return await self._repository.renew(seconds, source_id)

    async def live(self, source_id: UUID) -> bool:
        return await self._repository.live(source_id)

    async def back_off(self, until: datetime, source_id: UUID) -> None:
        await self._repository.back_off(until, source_id)

    async def purge(self, cutoff: datetime) -> bool:
        return await self._repository.purge(cutoff)

    async def create(
        self,
        source_id: UUID,
        *,
        name: str,
        credential_name: str,
        scope: str,
        provider: str,
        account: str | None,
        project: str | None,
        region: str | None,
        project_number: str | None,
        interval_seconds: int,
        due: datetime,
    ) -> Row | None:
        row: Final = await self._repository.create(
            (
                source_id,
                name,
                credential_name,
                scope,
                provider,
                account,
                project,
                region,
                project_number,
                interval_seconds,
                due,
            )
        )
        return _row(row) if row is not None else None

    async def edit(
        self,
        source_id: UUID,
        *,
        name: str,
        interval_seconds: int,
        credential_name: str,
        state: str,
        moved: bool,
        due: datetime,
    ) -> Row | None:
        row: Final = await self._repository.edit(
            (name, interval_seconds, credential_name, state, moved, due, source_id)
        )
        return _row(row) if row is not None else None

    async def set_switch(self, setting: str, key: str) -> None:
        await self._repository.set_switch(setting, key)

    async def schedule(self, due: datetime, source_id: UUID) -> None:
        await self._repository.schedule(due, source_id)

    async def schedule_all(self, now: datetime) -> None:
        await self._repository.schedule_all(now)

    async def registrations(self) -> Sequence[Row] | None:
        try:
            return rust_database.raw_rows(await self._repository.registrations())
        except RustDatabaseFailure:
            return None
