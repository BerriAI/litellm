import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import Final, Protocol, TypeAlias, TypeVar

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS
from litellm.repositories.table_repositories import BackgroundResponseCreatorRepository


class BackgroundResponseCreateContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    custom_llm_provider: str | None
    litellm_call_id: str
    litellm_trace_id: str
    start_time: datetime
    metadata: Mapping[str, JsonValue]
    unit_rate: float | None = None


class BackgroundResponseCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    response_id: str
    upstream_url: str
    context: BackgroundResponseCreateContext


@dataclass(frozen=True, slots=True)
class CreatorLookupFailed:
    pass


CREATOR_LOOKUP_FAILED: Final = CreatorLookupFailed()


class _CreatorRow(Protocol):
    @property
    def response_id(self) -> str: ...
    @property
    def upstream_url(self) -> str: ...
    @property
    def create_context(self) -> object: ...


class _NewCreatorRow(TypedDict):
    response_id: ReadOnly[str]
    upstream_url: ReadOnly[str]
    create_context: ReadOnly[object]
    poll_lease_expires_at: ReadOnly[datetime]


class _CreatorKey(TypedDict):
    response_id: ReadOnly[str]


class _Later(TypedDict):
    gt: ReadOnly[datetime]


class _Earlier(TypedDict):
    lt: ReadOnly[datetime]


class _LeaseExpiry(TypedDict):
    poll_lease_expires_at: ReadOnly[_Earlier | None]


class _UnleasedCreator(TypedDict):
    response_id: ReadOnly[str]
    OR: ReadOnly[tuple[_LeaseExpiry, ...]]


class _UnleasedSince(TypedDict):
    created_at: ReadOnly[_Later]
    OR: ReadOnly[tuple[_LeaseExpiry, ...]]


class _CreatedBefore(TypedDict):
    created_at: ReadOnly[_Earlier]


class _Lease(TypedDict):
    poll_lease_expires_at: ReadOnly[datetime]


class BackgroundResponseCreatorTable(Protocol):
    def create_many(self, data: Sequence[_NewCreatorRow], *, skip_duplicates: bool) -> Awaitable[int]: ...

    def find_unique(self, *, where: _CreatorKey) -> Awaitable[_CreatorRow | None]: ...

    def find_many(self, *, where: _UnleasedSince) -> Awaitable[Sequence[_CreatorRow]]: ...

    def update_many(self, *, data: _Lease, where: _CreatorKey | _UnleasedCreator) -> Awaitable[int]: ...

    def delete_many(self, *, where: _CreatorKey | _CreatedBefore) -> Awaitable[int]: ...


@dataclass(frozen=True, slots=True)
class LeaseRenewed:
    pass


@dataclass(frozen=True, slots=True)
class CreatorGone:
    pass


@dataclass(frozen=True, slots=True)
class LeaseUnrecorded:
    pass


LeaseRenewal: TypeAlias = LeaseRenewed | CreatorGone | LeaseUnrecorded

LEASE_RENEWED: Final = LeaseRenewed()
CREATOR_GONE: Final = CreatorGone()
LEASE_UNRECORDED: Final = LeaseUnrecorded()


class BackgroundResponseCreatorStore(Protocol):
    async def register(self, creator: BackgroundResponseCreator, poll_lease_expires_at: datetime) -> int | None: ...

    async def creator(self, response_id: str) -> BackgroundResponseCreator | CreatorLookupFailed | None: ...

    async def forget(self, response_id: str) -> None: ...

    async def unleased(self, created_after: datetime, now: datetime) -> Sequence[BackgroundResponseCreator]: ...

    async def take_lease(self, response_id: str, now: datetime, until: datetime) -> bool: ...

    async def renew_lease(self, response_id: str, until: datetime) -> LeaseRenewal: ...

    async def prune(self, created_before: datetime) -> None: ...


def _proxy_creator_table() -> BackgroundResponseCreatorTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return BackgroundResponseCreatorRepository(prisma_client, use_writer=True).table


def _json(data: Mapping[str, object]) -> object:
    from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

    return Json(dict(data))


def _creators(row: _CreatorRow) -> tuple[BackgroundResponseCreator, ...]:
    try:
        context: Final = BackgroundResponseCreateContext.model_validate(row.create_context)
    except ValidationError:
        verbose_proxy_logger.warning(
            "Background response %s has a creator row this version cannot read",
            row.response_id,
        )
        return ()
    return (BackgroundResponseCreator(response_id=row.response_id, upstream_url=row.upstream_url, context=context),)


def _lease_expired_by(now: datetime) -> tuple[_LeaseExpiry, ...]:
    return (_LeaseExpiry(poll_lease_expires_at=None), _LeaseExpiry(poll_lease_expires_at=_Earlier(lt=now)))


_Result: Final = TypeVar("_Result")


@dataclass(frozen=True, slots=True)
class PrismaBackgroundResponseCreatorStore:
    table: Callable[[], BackgroundResponseCreatorTable | None] = _proxy_creator_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def register(self, creator: BackgroundResponseCreator, poll_lease_expires_at: datetime) -> int | None:
        new_row: Final = _NewCreatorRow(
            response_id=creator.response_id,
            upstream_url=creator.upstream_url,
            create_context=_json(creator.context.model_dump(mode="json")),
            poll_lease_expires_at=poll_lease_expires_at,
        )
        return await self._query(
            lambda table: table.create_many((new_row,), skip_duplicates=True),
            None,
            f"record the creator of background response {creator.response_id}",
        )

    async def creator(self, response_id: str) -> BackgroundResponseCreator | CreatorLookupFailed | None:
        from prisma.errors import TableNotFoundError  # noqa: PLC0415  # local import: prisma may be ungenerated at load

        try:
            table: Final = self.table()
            if table is None:
                return CREATOR_LOOKUP_FAILED
            row: Final = await asyncio.wait_for(
                table.find_unique(where=_CreatorKey(response_id=response_id)), timeout=self.timeout_seconds
            )
        except TableNotFoundError:
            return CREATOR_LOOKUP_FAILED
        except Exception as e:  # noqa: BLE001  # an unknown creator defers the bill instead of billing the reader
            verbose_proxy_logger.warning("Could not look up the creator of background response %s: %s", response_id, e)
            return CREATOR_LOOKUP_FAILED
        return None if row is None else next(iter(_creators(row)), None)

    async def forget(self, response_id: str) -> None:
        await self._query(
            lambda table: table.delete_many(where=_CreatorKey(response_id=response_id)),
            0,
            f"forget the creator of settled background response {response_id}",
        )

    async def unleased(self, created_after: datetime, now: datetime) -> Sequence[BackgroundResponseCreator]:
        rows: Final = await self._query(
            lambda table: table.find_many(
                where=_UnleasedSince(created_at=_Later(gt=created_after), OR=_lease_expired_by(now))
            ),
            (),
            "list the unleased background responses to resume polling",
        )
        return tuple(chain.from_iterable(_creators(row) for row in rows))

    async def take_lease(self, response_id: str, now: datetime, until: datetime) -> bool:
        taken: Final = await self._query(
            lambda table: table.update_many(
                data=_Lease(poll_lease_expires_at=until),
                where=_UnleasedCreator(response_id=response_id, OR=_lease_expired_by(now)),
            ),
            0,
            f"take the poll lease of background response {response_id}",
        )
        return taken > 0

    async def renew_lease(self, response_id: str, until: datetime) -> LeaseRenewal:
        renewed: Final = await self._query(
            lambda table: table.update_many(
                data=_Lease(poll_lease_expires_at=until), where=_CreatorKey(response_id=response_id)
            ),
            None,
            f"renew the poll lease of background response {response_id}",
        )
        if renewed is None:
            return LEASE_UNRECORDED
        return LEASE_RENEWED if renewed > 0 else CREATOR_GONE

    async def prune(self, created_before: datetime) -> None:
        await self._query(
            lambda table: table.delete_many(where=_CreatedBefore(created_at=_Earlier(lt=created_before))),
            0,
            "delete the creators of background responses past their retention",
        )

    async def _query(
        self,
        query: Callable[[BackgroundResponseCreatorTable], Awaitable[_Result]],
        when_unavailable: _Result,
        action: str,
    ) -> _Result:
        try:
            table: Final = self.table()
            if table is None:
                return when_unavailable
            return await asyncio.wait_for(query(table), timeout=self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # callers handle an unavailable creator store
            verbose_proxy_logger.warning("Could not %s: %s", action, e)
            return when_unavailable
