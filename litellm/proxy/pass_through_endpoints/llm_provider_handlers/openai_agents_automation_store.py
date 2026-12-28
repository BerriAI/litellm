import asyncio
import itertools
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS
from litellm.repositories.table_repositories import (
    AgentsAutomationCreatorRepository,
    AgentsAutomationRunRepository,
    DeprecatedVerificationTokenRepository,
)
from litellm.repositories.verification_token_repository import VerificationTokenRepository

from ..background_response_creator import BackgroundResponseCreateContext
from ..background_response_settlement import CLAIM_UNRECORDED, CLAIMED, CLAIMED_BEFORE, ClaimOutcome

_MAX_KEY_ROTATION_HOPS: Final = 16
_PENDING_RUNS_READ: Final = 20


class _StoredCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext
    key_id: str | None = None


class AgentsAutomationCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    automation_id: str
    upstream_url: str
    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext
    key_id: str | None = None


@dataclass(frozen=True, slots=True)
class LeasedAgentsAutomation:
    creator: AgentsAutomationCreator
    last_invocation_id: str | None


class _CreatorRow(Protocol):
    @property
    def automation_id(self) -> str: ...
    @property
    def upstream_url(self) -> str: ...
    @property
    def create_context(self) -> object: ...
    @property
    def last_invocation_id(self) -> str | None: ...


class _NewCreatorRow(TypedDict):
    automation_id: ReadOnly[str]
    upstream_url: ReadOnly[str]
    create_context: ReadOnly[object]


class _CreatorKey(TypedDict):
    automation_id: ReadOnly[str]


class _NotAfter(TypedDict):
    lte: ReadOnly[datetime]


class _LeaseLapsed(TypedDict):
    poll_lease_expires_at: ReadOnly[_NotAfter]


class _UnleasedCreator(TypedDict):
    automation_id: ReadOnly[str]
    poll_lease_expires_at: ReadOnly[_NotAfter]


class _LeaseOrder(TypedDict):
    poll_lease_expires_at: ReadOnly[Literal["asc"]]


class _Lease(TypedDict):
    poll_lease_expires_at: ReadOnly[datetime]


class _Cursor(TypedDict):
    last_invocation_id: ReadOnly[str]


class AgentsAutomationCreatorTable(Protocol):
    def create_many(self, data: Sequence[_NewCreatorRow], *, skip_duplicates: bool) -> Awaitable[int]: ...

    def find_unique(self, *, where: _CreatorKey) -> Awaitable[_CreatorRow | None]: ...

    def find_many(self, *, where: _LeaseLapsed, take: int, order: _LeaseOrder) -> Awaitable[Sequence[_CreatorRow]]: ...

    def update_many(self, *, data: _Lease | _Cursor, where: _CreatorKey | _UnleasedCreator) -> Awaitable[int]: ...

    def delete_many(self, *, where: _CreatorKey) -> Awaitable[int]: ...


class AgentsAutomationCreatorStore(Protocol):
    async def register(self, creator: AgentsAutomationCreator) -> None: ...

    async def find(self, automation_id: str) -> LeasedAgentsAutomation | None: ...

    async def due(self, now: datetime, limit: int) -> Sequence[LeasedAgentsAutomation]: ...

    async def take_lease(self, automation_id: str, now: datetime, until: datetime) -> bool: ...

    async def advance(self, automation_id: str, last_invocation_id: str) -> None: ...

    async def retire(self, automation_id: str) -> None: ...


def _proxy_creator_table() -> AgentsAutomationCreatorTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return AgentsAutomationCreatorRepository(prisma_client).table


def _json(data: Mapping[str, object]) -> object:
    from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

    return Json(dict(data))


def _leased(row: _CreatorRow) -> tuple[LeasedAgentsAutomation, ...]:
    try:
        stored: Final = _StoredCreator.model_validate(row.create_context)
    except ValidationError:
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: automation %s has a creator row this version cannot read, so its runs stay "
            "unbilled",
            row.automation_id,
        )
        return ()
    return (
        LeasedAgentsAutomation(
            creator=AgentsAutomationCreator(
                automation_id=row.automation_id,
                upstream_url=row.upstream_url,
                scope_headers=stored.scope_headers,
                context=stored.context,
                key_id=stored.key_id,
            ),
            last_invocation_id=row.last_invocation_id,
        ),
    )


_Result = TypeVar("_Result")


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationCreatorStore:
    table: Callable[[], AgentsAutomationCreatorTable | None] = _proxy_creator_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def register(self, creator: AgentsAutomationCreator) -> None:
        stored: Final = _StoredCreator(
            scope_headers=creator.scope_headers, context=creator.context, key_id=creator.key_id
        )
        new_row: Final = _NewCreatorRow(
            automation_id=creator.automation_id,
            upstream_url=creator.upstream_url,
            create_context=_json(stored.model_dump(mode="json")),
        )
        await self._query(
            lambda table: table.create_many([new_row], skip_duplicates=True),
            0,
            f"record the creator of automation {creator.automation_id}, so its runs stay unbilled",
        )

    async def find(self, automation_id: str) -> LeasedAgentsAutomation | None:
        row: Final = await self._query(
            lambda table: table.find_unique(where=_CreatorKey(automation_id=automation_id)),
            None,
            f"look up the creator of automation {automation_id}",
        )
        return None if row is None else next(iter(_leased(row)), None)

    async def due(self, now: datetime, limit: int) -> Sequence[LeasedAgentsAutomation]:
        rows: Final = await self._query(
            lambda table: table.find_many(
                where=_LeaseLapsed(poll_lease_expires_at=_NotAfter(lte=now)),
                take=limit,
                order=_LeaseOrder(poll_lease_expires_at="asc"),
            ),
            (),
            "list the automations whose runs are due a billing sweep",
        )
        return tuple(itertools.chain.from_iterable(_leased(row) for row in rows))

    async def take_lease(self, automation_id: str, now: datetime, until: datetime) -> bool:
        taken: Final = await self._query(
            lambda table: table.update_many(
                data=_Lease(poll_lease_expires_at=until),
                where=_UnleasedCreator(automation_id=automation_id, poll_lease_expires_at=_NotAfter(lte=now)),
            ),
            0,
            f"take the sweep lease of automation {automation_id}",
        )
        return taken > 0

    async def advance(self, automation_id: str, last_invocation_id: str) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_Cursor(last_invocation_id=last_invocation_id), where=_CreatorKey(automation_id=automation_id)
            ),
            0,
            f"record the runs of automation {automation_id} billed through {last_invocation_id}",
        )

    async def retire(self, automation_id: str) -> None:
        await self._query(
            lambda table: table.delete_many(where=_CreatorKey(automation_id=automation_id)),
            0,
            f"forget the creator of deleted automation {automation_id}",
        )

    async def _query(
        self,
        query: Callable[[AgentsAutomationCreatorTable], Awaitable[_Result]],
        when_unavailable: _Result,
        action: str,
    ) -> _Result:
        try:
            table: Final = self.table()
            if table is None:
                return when_unavailable
            return await asyncio.wait_for(query(table), timeout=self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # a creator store failure leaves the sweep for a later pass
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return when_unavailable


class _RunRow(Protocol):
    @property
    def invocation_id(self) -> str: ...


class _NewRunRow(TypedDict):
    invocation_id: ReadOnly[str]
    automation_id: ReadOnly[str]


class _ClaimedRunRow(TypedDict):
    invocation_id: ReadOnly[str]
    automation_id: ReadOnly[str]
    claimed_at: ReadOnly[datetime]


class _RunKey(TypedDict):
    invocation_id: ReadOnly[str]


class _UnclaimedRun(TypedDict):
    invocation_id: ReadOnly[str]
    claimed_at: ReadOnly[None]


class _PendingRuns(TypedDict):
    automation_id: ReadOnly[str]
    claimed_at: ReadOnly[None]


class _Earlier(TypedDict):
    lt: ReadOnly[datetime]


class _CreatedBefore(TypedDict):
    created_at: ReadOnly[_Earlier]


class _ClaimedAt(TypedDict):
    claimed_at: ReadOnly[datetime | None]


class AgentsAutomationRunTable(Protocol):
    def create_many(self, data: Sequence[_NewRunRow | _ClaimedRunRow], *, skip_duplicates: bool) -> Awaitable[int]: ...

    def update_many(self, *, data: _ClaimedAt, where: _UnclaimedRun | _RunKey) -> Awaitable[int]: ...

    def find_many(self, *, where: _PendingRuns, take: int) -> Awaitable[Sequence[_RunRow]]: ...

    def delete_many(self, *, where: _CreatedBefore) -> Awaitable[int]: ...


class AgentsAutomationRunStore(Protocol):
    async def track(self, automation_id: str, invocation_id: str) -> None: ...

    async def claim(self, automation_id: str, invocation_id: str) -> ClaimOutcome: ...

    async def release(self, invocation_id: str) -> None: ...

    async def pending(self, automation_id: str) -> tuple[str, ...]: ...

    async def prune(self, created_before: datetime) -> None: ...


def _proxy_run_table() -> AgentsAutomationRunTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return AgentsAutomationRunRepository(prisma_client).table


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class _RunTableUnavailable:
    pass


_RUN_TABLE_UNAVAILABLE: Final = _RunTableUnavailable()


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationRunStore:
    table: Callable[[], AgentsAutomationRunTable | None] = _proxy_run_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS
    now: Callable[[], datetime] = _now

    async def track(self, automation_id: str, invocation_id: str) -> None:
        _ = await self._query(
            lambda table: table.create_many(
                [_NewRunRow(invocation_id=invocation_id, automation_id=automation_id)], skip_duplicates=True
            ),
            f"record run {invocation_id} of automation {automation_id}, so a delete right after it may miss it",
        )

    async def claim(self, automation_id: str, invocation_id: str) -> ClaimOutcome:
        claimed_at: Final = self.now()
        inserted: Final = await self._query(
            lambda table: table.create_many(
                [_ClaimedRunRow(invocation_id=invocation_id, automation_id=automation_id, claimed_at=claimed_at)],
                skip_duplicates=True,
            ),
            f"claim run {invocation_id} of automation {automation_id}",
        )
        if isinstance(inserted, _RunTableUnavailable):
            return CLAIM_UNRECORDED
        if inserted > 0:
            return CLAIMED
        taken: Final = await self._query(
            lambda table: table.update_many(
                data=_ClaimedAt(claimed_at=claimed_at),
                where=_UnclaimedRun(invocation_id=invocation_id, claimed_at=None),
            ),
            f"claim tracked run {invocation_id} of automation {automation_id}",
        )
        if isinstance(taken, _RunTableUnavailable):
            return CLAIM_UNRECORDED
        return CLAIMED if taken > 0 else CLAIMED_BEFORE

    async def release(self, invocation_id: str) -> None:
        _ = await self._query(
            lambda table: table.update_many(
                data=_ClaimedAt(claimed_at=None), where=_RunKey(invocation_id=invocation_id)
            ),
            f"release run {invocation_id}, so it stays unbilled",
        )

    async def pending(self, automation_id: str) -> tuple[str, ...]:
        rows: Final = await self._query(
            lambda table: table.find_many(
                where=_PendingRuns(automation_id=automation_id, claimed_at=None), take=_PENDING_RUNS_READ
            ),
            f"list the unbilled runs of automation {automation_id} started through the proxy",
        )
        return () if isinstance(rows, _RunTableUnavailable) else tuple(row.invocation_id for row in rows)

    async def prune(self, created_before: datetime) -> None:
        _ = await self._query(
            lambda table: table.delete_many(where=_CreatedBefore(created_at=_Earlier(lt=created_before))),
            "delete automation run records past their retention",
        )

    async def _query(
        self, query: Callable[[AgentsAutomationRunTable], Awaitable[_Result]], action: str
    ) -> _Result | _RunTableUnavailable:
        try:
            table: Final = self.table()
            if table is None:
                return _RUN_TABLE_UNAVAILABLE
            return await asyncio.wait_for(query(table), timeout=self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # a failed claim comes back as a value so the sweep retries the run
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return _RUN_TABLE_UNAVAILABLE


class _KeyRotation(Protocol):
    @property
    def active_token_id(self) -> str: ...


class _RotatedKey(TypedDict):
    token: ReadOnly[str]


class KeyRotationTable(Protocol):
    def find_unique(self, *, where: _RotatedKey) -> Awaitable[_KeyRotation | None]: ...


class _KeyRow(Protocol):
    @property
    def token(self) -> str: ...
    @property
    def key_id(self) -> str | None: ...


class _KeyByToken(TypedDict):
    token: ReadOnly[str]


class _KeyById(TypedDict):
    key_id: ReadOnly[str]


class KeyTable(Protocol):
    def find_unique(self, *, where: _KeyByToken | _KeyById) -> Awaitable[_KeyRow | None]: ...


def _proxy_key_rotation_table() -> KeyRotationTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return DeprecatedVerificationTokenRepository(prisma_client).table


def _proxy_key_table() -> KeyTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return VerificationTokenRepository(prisma_client).table


@dataclass(frozen=True, slots=True)
class KeyLookup:
    keys: Callable[[], KeyTable | None] = _proxy_key_table
    rotations: Callable[[], KeyRotationTable | None] = _proxy_key_rotation_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def key_id(self, key_hash: str) -> str | None:
        keys: Final = self.keys()
        if keys is None:
            return None
        try:
            row: Final = await asyncio.wait_for(
                keys.find_unique(where=_KeyByToken(token=key_hash)), timeout=self.timeout_seconds
            )
        except Exception as e:  # noqa: BLE001  # without the id a regenerated key is followed by its rotation record
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not read the id of a creating key: %s", e)
            return None
        return None if row is None else row.key_id

    async def current_hash(self, key_hash: str, key_id: str | None) -> str:
        try:
            by_id: Final = await self._hash_by_id(key_id)
            return by_id if by_id is not None else await self._rotated(key_hash, _MAX_KEY_ROTATION_HOPS)
        except Exception as e:  # noqa: BLE001  # an unreadable key table bills the hash the automation was created with
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not read a creating key's hash: %s", e)
            return key_hash

    async def _hash_by_id(self, key_id: str | None) -> str | None:
        keys: Final = self.keys()
        if key_id is None or keys is None:
            return None
        row: Final = await asyncio.wait_for(
            keys.find_unique(where=_KeyById(key_id=key_id)), timeout=self.timeout_seconds
        )
        return None if row is None else row.token

    async def _rotated(self, key_hash: str, hops_left: int) -> str:
        rotations: Final = self.rotations()
        if rotations is None or hops_left == 0:
            return key_hash
        rotation: Final = await asyncio.wait_for(
            rotations.find_unique(where=_RotatedKey(token=key_hash)), timeout=self.timeout_seconds
        )
        if rotation is None:
            return key_hash
        return await self._rotated(rotation.active_token_id, hops_left - 1)
