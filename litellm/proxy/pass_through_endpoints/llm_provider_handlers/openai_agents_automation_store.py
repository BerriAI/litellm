import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS,
    OPENAI_AGENTS_AUTOMATION_RUN_RETENTION_SECONDS,
    OPENAI_AGENTS_AUTOMATION_UNRECORDED_CREATOR_WAIT_SECONDS,
)
from litellm.repositories.table_repositories import (
    AgentsAutomationCreatorRepository,
    AgentsAutomationRunRepository,
    AgentsAutomationWatchRepository,
    DeprecatedVerificationTokenRepository,
)
from litellm.repositories.verification_token_repository import VerificationTokenRepository

from ..background_response_creator import BackgroundResponseCreateContext
from ..background_response_settlement import CLAIM_UNRECORDED, CLAIMED, CLAIMED_BEFORE, ClaimOutcome

_MAX_KEY_ROTATION_HOPS: Final = 16
_PENDING_RUNS_READ: Final = 20
_REASSIGN_ATTEMPTS: Final = 3
_DEFAULT_PORTS: Final = MappingProxyType({"https": 443, "http": 80})
_DUE_NOW: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
_WRITE_FAILED: Final = -1


def upstream_origin(url: str) -> str:
    parsed: Final = httpx.URL(url)
    return f"{parsed.scheme}://{parsed.host}:{parsed.port or _DEFAULT_PORTS.get(parsed.scheme, 0)}"


@dataclass(frozen=True, slots=True)
class UnreadableRow:
    key: str


class AgentsAutomationPayer(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext
    key_id: str | None = None


class EarlierPayer(BaseModel):
    model_config = ConfigDict(frozen=True)

    until: int
    payer: AgentsAutomationPayer


_EARLIER_PAYERS: Final = TypeAdapter(tuple[EarlierPayer, ...])


class AgentsAutomationCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    automation_id: str
    upstream_url: str
    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext
    key_id: str | None = None
    earlier_payers: tuple[EarlierPayer, ...] = ()

    @property
    def payer(self) -> AgentsAutomationPayer:
        return AgentsAutomationPayer(scope_headers=self.scope_headers, context=self.context, key_id=self.key_id)

    def payer_at(self, created_at: int) -> "AgentsAutomationCreator":
        earlier: Final = next(
            (
                earlier.payer
                for earlier in sorted(self.earlier_payers, key=lambda earlier: earlier.until)
                if created_at < earlier.until
            ),
            None,
        )
        return self if earlier is None else self.billed_to(earlier)

    def billed_to(self, payer: AgentsAutomationPayer) -> "AgentsAutomationCreator":
        return self.model_copy(
            update={"context": payer.context.model_copy(update={"model": self.context.model}), "key_id": payer.key_id}
        )


@dataclass(frozen=True, slots=True)
class LeasedAgentsAutomation:
    creator: AgentsAutomationCreator
    last_invocation_id: str | None
    scheduled_runs_done: bool = False
    payer_version: int = 0
    missing_since: datetime | None = None
    creator_unknown_before: int | None = None


class _CreatorRow(Protocol):
    @property
    def automation_id(self) -> str: ...
    @property
    def upstream_url(self) -> str: ...
    @property
    def create_context(self) -> object: ...
    @property
    def last_invocation_id(self) -> str | None: ...
    @property
    def scheduled_runs_done(self) -> bool: ...
    @property
    def earlier_payers(self) -> object: ...
    @property
    def payer_version(self) -> int: ...
    @property
    def missing_since(self) -> datetime | None: ...
    @property
    def creator_unknown_before(self) -> int | None: ...


class _NewCreatorRow(TypedDict):
    automation_id: ReadOnly[str]
    upstream_url: ReadOnly[str]
    upstream_origin: ReadOnly[str]
    create_context: ReadOnly[object]
    poll_lease_expires_at: ReadOnly[datetime]


class _ChangedBeforeCreatorRow(TypedDict):
    automation_id: ReadOnly[str]
    upstream_url: ReadOnly[str]
    upstream_origin: ReadOnly[str]
    create_context: ReadOnly[object]
    creator_unknown_before: ReadOnly[int]
    poll_lease_expires_at: ReadOnly[datetime]


class _CreatorFilledIn(TypedDict):
    earlier_payers: ReadOnly[object]
    payer_version: ReadOnly[int]
    creator_unknown_before: ReadOnly[None]
    poll_lease_expires_at: ReadOnly[datetime]


class _RecordedCreator(TypedDict):
    automation_id: ReadOnly[str]
    creator_unknown_before: ReadOnly[None]


class _CreatorKey(TypedDict):
    automation_id: ReadOnly[str]


class _NotAfter(TypedDict):
    lte: ReadOnly[datetime]


class _DueCreators(TypedDict):
    upstream_origin: ReadOnly[str]
    poll_lease_expires_at: ReadOnly[_NotAfter]


class _CreatorAtVersion(TypedDict):
    automation_id: ReadOnly[str]
    payer_version: ReadOnly[int]


class _HeldLease(TypedDict):
    automation_id: ReadOnly[str]
    poll_lease_expires_at: ReadOnly[datetime]


class _UnleasedCreator(TypedDict):
    automation_id: ReadOnly[str]
    poll_lease_expires_at: ReadOnly[_NotAfter]


class _LeaseOrder(TypedDict):
    poll_lease_expires_at: ReadOnly[Literal["asc"]]


class _Lease(TypedDict):
    poll_lease_expires_at: ReadOnly[datetime]


class _Cursor(TypedDict):
    last_invocation_id: ReadOnly[str]


class _MissingSince(TypedDict):
    missing_since: ReadOnly[datetime | None]


class _ScheduledRunsDone(TypedDict):
    scheduled_runs_done: ReadOnly[bool]


class _Reassigned(TypedDict):
    create_context: ReadOnly[object]
    earlier_payers: ReadOnly[object]
    payer_version: ReadOnly[int]
    scheduled_runs_done: ReadOnly[bool]
    poll_lease_expires_at: ReadOnly[datetime]


class AgentsAutomationCreatorTable(Protocol):
    def create(self, *, data: _NewCreatorRow | _ChangedBeforeCreatorRow) -> Awaitable[object]: ...

    def find_unique(self, *, where: _CreatorKey) -> Awaitable[_CreatorRow | None]: ...

    def find_many(self, *, where: _DueCreators, take: int, order: _LeaseOrder) -> Awaitable[Sequence[_CreatorRow]]: ...

    def update_many(
        self,
        *,
        data: _Lease | _Cursor | _ScheduledRunsDone | _Reassigned | _MissingSince | _CreatorFilledIn,
        where: _CreatorKey | _UnleasedCreator | _CreatorAtVersion | _HeldLease | _RecordedCreator,
    ) -> Awaitable[int]: ...

    def delete_many(self, *, where: _CreatorKey) -> Awaitable[int]: ...


class AgentsAutomationCreatorStore(Protocol):
    async def register(self, creator: AgentsAutomationCreator, first_due: int | None = None) -> bool: ...

    async def find(self, automation_id: str) -> LeasedAgentsAutomation | None: ...

    async def due(self, origin: str, now: datetime, limit: int) -> Sequence[LeasedAgentsAutomation | UnreadableRow]: ...

    async def take_lease(self, automation_id: str, now: datetime, until: datetime) -> bool: ...

    async def advance(self, automation_id: str, last_invocation_id: str) -> None: ...

    async def next_sweep_at(self, automation_id: str, at: datetime) -> None: ...

    async def reschedule(self, automation_id: str, held_until: datetime, at: datetime) -> None: ...

    async def mark_scheduled_runs_done(self, automation_id: str, payer_version: int) -> None: ...

    async def set_missing_since(self, automation_id: str, since: datetime | None) -> None: ...

    async def reassign(
        self, automation_id: str, upstream_url: str, payer: AgentsAutomationPayer, changed_at: int, at: datetime
    ) -> bool: ...

    async def retire(self, automation_id: str) -> None: ...


def _proxy_creator_table() -> AgentsAutomationCreatorTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return AgentsAutomationCreatorRepository(prisma_client, use_writer=True).table


def _json(data: Mapping[str, object]) -> object:
    from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

    return Json(dict(data))


def _same_key(earlier: AgentsAutomationPayer, later: AgentsAutomationPayer) -> bool:
    if earlier.key_id is not None and later.key_id is not None:
        return earlier.key_id == later.key_id
    return earlier.context.metadata.get("user_api_key") == later.context.metadata.get("user_api_key")


def _json_list(data: Sequence[object]) -> object:
    from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

    return Json(list(data))


def _stored_payer(payer: AgentsAutomationPayer) -> object:
    return _json(payer.model_dump(mode="json"))


def _leased(row: _CreatorRow) -> LeasedAgentsAutomation | UnreadableRow:
    try:
        stored: Final = AgentsAutomationPayer.model_validate(row.create_context)
        earlier_payers: Final = _EARLIER_PAYERS.validate_python(row.earlier_payers)
    except ValidationError:
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: automation %s has a creator row this version cannot read, so a later sweep "
            "retries it",
            row.automation_id,
        )
        return UnreadableRow(key=row.automation_id)
    return LeasedAgentsAutomation(
        creator=AgentsAutomationCreator(
            automation_id=row.automation_id,
            upstream_url=row.upstream_url,
            scope_headers=stored.scope_headers,
            context=stored.context,
            key_id=stored.key_id,
            earlier_payers=earlier_payers,
        ),
        last_invocation_id=row.last_invocation_id,
        scheduled_runs_done=row.scheduled_runs_done,
        payer_version=row.payer_version,
        missing_since=row.missing_since,
        creator_unknown_before=row.creator_unknown_before,
    )


def _waiting_for_creator_until(changed_at: int) -> datetime:
    return datetime.fromtimestamp(
        changed_at + OPENAI_AGENTS_AUTOMATION_UNRECORDED_CREATOR_WAIT_SECONDS, tz=timezone.utc
    )


def _payers_json(earlier_payers: Sequence[EarlierPayer]) -> object:
    return _json_list(tuple(earlier.model_dump(mode="json") for earlier in earlier_payers))


_Result = TypeVar("_Result")
_STILL_RUNNING: Final[set[object]] = set()  # mutable-ok: asyncio holds tasks weakly, and a query outlives its wait


def _settled(running: "asyncio.Future[_Result]") -> None:
    _STILL_RUNNING.discard(running)
    if not running.cancelled():
        _ = running.exception()


def _running(query: Awaitable[_Result]) -> "asyncio.Future[_Result]":
    running: Final = asyncio.ensure_future(query)
    _STILL_RUNNING.add(running)
    running.add_done_callback(_settled)
    return running


async def _insert_once(insert: Awaitable[object]) -> int:
    from prisma.errors import UniqueViolationError  # noqa: PLC0415  # prisma loads with the database client

    try:
        _ = await insert
    except UniqueViolationError:
        return 0
    return 1


async def _bounded(query: Awaitable[_Result], timeout_seconds: float) -> _Result:
    running: Final = _running(query)
    finished, _ = await asyncio.wait((running,), timeout=timeout_seconds)
    if not finished:
        raise TimeoutError(f"the database did not answer within {timeout_seconds}s, so the query finishes unwatched")
    return running.result()


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationCreatorStore:
    table: Callable[[], AgentsAutomationCreatorTable | None] = _proxy_creator_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def register(self, creator: AgentsAutomationCreator, first_due: int | None = None) -> bool:
        if self.table() is None:
            return True
        new_row: Final = _NewCreatorRow(
            automation_id=creator.automation_id,
            upstream_url=creator.upstream_url,
            upstream_origin=upstream_origin(creator.upstream_url),
            create_context=_stored_payer(creator.payer),
            poll_lease_expires_at=datetime.fromtimestamp(first_due or 0, tz=timezone.utc),
        )
        inserted: Final = await self._query(
            lambda table: _insert_once(table.create(data=new_row)),
            None,
            f"record the creator of automation {creator.automation_id}, so its runs stay unbilled until a retry",
        )
        if inserted is None:
            return False
        return inserted > 0 or await self._fill_in_creator(creator, _REASSIGN_ATTEMPTS)

    async def _fill_in_creator(self, creator: AgentsAutomationCreator, attempts_left: int) -> bool:
        current: Final = await self.find(creator.automation_id)
        if current is None or attempts_left == 0:
            return False
        unknown_before: Final = current.creator_unknown_before
        if unknown_before is None:
            return True
        filled: Final = await self._query(
            lambda table: table.update_many(
                data=_CreatorFilledIn(
                    earlier_payers=_payers_json(
                        (*current.creator.earlier_payers, EarlierPayer(until=unknown_before, payer=creator.payer))
                    ),
                    payer_version=current.payer_version + 1,
                    creator_unknown_before=None,
                    poll_lease_expires_at=_DUE_NOW,
                ),
                where=_CreatorAtVersion(automation_id=creator.automation_id, payer_version=current.payer_version),
            ),
            _WRITE_FAILED,
            f"record the creator of automation {creator.automation_id} under the key that changed it first",
        )
        if filled == _WRITE_FAILED:
            return False
        return filled > 0 or await self._fill_in_creator(creator, attempts_left - 1)

    async def find(self, automation_id: str) -> LeasedAgentsAutomation | None:
        row: Final = await self._query(
            lambda table: table.find_unique(where=_CreatorKey(automation_id=automation_id)),
            None,
            f"look up the creator of automation {automation_id}",
        )
        leased: Final = None if row is None else _leased(row)
        return leased if isinstance(leased, LeasedAgentsAutomation) else None

    async def due(self, origin: str, now: datetime, limit: int) -> Sequence[LeasedAgentsAutomation | UnreadableRow]:
        rows: Final = await self._query(
            lambda table: table.find_many(
                where=_DueCreators(upstream_origin=origin, poll_lease_expires_at=_NotAfter(lte=now)),
                take=limit,
                order=_LeaseOrder(poll_lease_expires_at="asc"),
            ),
            (),
            "list the automations whose runs are due a billing sweep",
        )
        return tuple(_leased(row) for row in rows)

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

    async def next_sweep_at(self, automation_id: str, at: datetime) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_Lease(poll_lease_expires_at=at),
                where=_RecordedCreator(automation_id=automation_id, creator_unknown_before=None),
            ),
            0,
            f"set when automation {automation_id} is next swept",
        )

    async def reschedule(self, automation_id: str, held_until: datetime, at: datetime) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_Lease(poll_lease_expires_at=at),
                where=_HeldLease(automation_id=automation_id, poll_lease_expires_at=held_until),
            ),
            0,
            f"set when automation {automation_id} is next swept, unless a change woke it meanwhile",
        )

    async def mark_scheduled_runs_done(self, automation_id: str, payer_version: int) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_ScheduledRunsDone(scheduled_runs_done=True),
                where=_CreatorAtVersion(automation_id=automation_id, payer_version=payer_version),
            ),
            0,
            f"record that automation {automation_id} has no scheduled run left",
        )

    async def set_missing_since(self, automation_id: str, since: datetime | None) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_MissingSince(missing_since=since), where=_CreatorKey(automation_id=automation_id)
            ),
            0,
            f"record when OpenAI last stopped finding automation {automation_id}",
        )

    async def reassign(
        self, automation_id: str, upstream_url: str, payer: AgentsAutomationPayer, changed_at: int, at: datetime
    ) -> bool:
        if self.table() is None:
            return True
        return await self._reassign(automation_id, upstream_url, payer, changed_at, at, _REASSIGN_ATTEMPTS)

    async def _reassign(
        self,
        automation_id: str,
        upstream_url: str,
        payer: AgentsAutomationPayer,
        changed_at: int,
        at: datetime,
        attempts_left: int,
    ) -> bool:
        if attempts_left == 0:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: automation %s kept changing while its payer was recorded, so its later runs "
                "stay with the earlier key",
                automation_id,
            )
            return True
        current: Final = await self.find(automation_id)
        if current is None:
            return await self._record_change_first(automation_id, upstream_url, payer, changed_at, at, attempts_left)
        kept: Final = tuple(
            earlier
            for earlier in current.creator.earlier_payers
            if earlier.until > changed_at - OPENAI_AGENTS_AUTOMATION_RUN_RETENTION_SECONDS
        )
        earlier_payers: Final = (
            kept
            if _same_key(current.creator.payer, payer)
            else (*kept, EarlierPayer(until=changed_at, payer=current.creator.payer))
        )
        unknown_before: Final = current.creator_unknown_before
        updated: Final = await self._query(
            lambda table: table.update_many(
                data=_Reassigned(
                    create_context=_stored_payer(payer),
                    earlier_payers=_payers_json(earlier_payers),
                    payer_version=current.payer_version + 1,
                    scheduled_runs_done=False,
                    poll_lease_expires_at=at if unknown_before is None else _waiting_for_creator_until(unknown_before),
                ),
                where=_CreatorAtVersion(automation_id=automation_id, payer_version=current.payer_version),
            ),
            _WRITE_FAILED,
            f"bill the later runs of automation {automation_id} to the key that changed it, so they stay with the "
            "earlier key until a retry",
        )
        if updated == _WRITE_FAILED:
            return False
        return updated > 0 or await self._reassign(
            automation_id, upstream_url, payer, changed_at, at, attempts_left - 1
        )

    async def _record_change_first(
        self,
        automation_id: str,
        upstream_url: str,
        payer: AgentsAutomationPayer,
        changed_at: int,
        at: datetime,
        attempts_left: int,
    ) -> bool:
        inserted: Final = await self._query(
            lambda table: _insert_once(
                table.create(
                    data=_ChangedBeforeCreatorRow(
                        automation_id=automation_id,
                        upstream_url=upstream_url,
                        upstream_origin=upstream_origin(upstream_url),
                        create_context=_stored_payer(payer),
                        creator_unknown_before=changed_at,
                        poll_lease_expires_at=_waiting_for_creator_until(changed_at),
                    )
                )
            ),
            None,
            f"record the key that changed automation {automation_id} before its creator was recorded",
        )
        if inserted is None:
            return False
        return inserted > 0 or await self._reassign(
            automation_id, upstream_url, payer, changed_at, at, attempts_left - 1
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
            return await _bounded(query(table), self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # a creator store failure leaves the sweep for a later pass
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return when_unavailable


class _RunRow(Protocol):
    @property
    def invocation_id(self) -> str: ...
    @property
    def invoked_by(self) -> object: ...


class _NewRunRow(TypedDict):
    invocation_id: ReadOnly[str]
    automation_id: ReadOnly[str]
    invoked_by: ReadOnly[object]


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
    def create(self, *, data: _NewRunRow | _ClaimedRunRow) -> Awaitable[object]: ...

    def update_many(self, *, data: _ClaimedAt, where: _UnclaimedRun | _RunKey) -> Awaitable[int]: ...

    def find_unique(self, *, where: _RunKey) -> Awaitable[_RunRow | None]: ...

    def find_many(self, *, where: _PendingRuns, take: int) -> Awaitable[Sequence[_RunRow]]: ...

    def delete_many(self, *, where: _CreatedBefore) -> Awaitable[int]: ...


@dataclass(frozen=True, slots=True)
class _RunTableUnavailable:
    pass


@dataclass(frozen=True, slots=True)
class InvokerUnread:
    pass


_RUN_TABLE_UNAVAILABLE: Final = _RunTableUnavailable()
INVOKER_UNREAD: Final = InvokerUnread()


class AgentsAutomationRunStore(Protocol):
    async def track(self, automation_id: str, invocation_id: str, invoker: AgentsAutomationPayer) -> bool: ...

    async def invoker(self, invocation_id: str) -> AgentsAutomationPayer | None | InvokerUnread: ...

    async def claim(self, automation_id: str, invocation_id: str) -> ClaimOutcome: ...

    async def release(self, invocation_id: str) -> None: ...

    async def pending(self, automation_id: str) -> tuple[str, ...]: ...

    async def prune(self, created_before: datetime) -> None: ...


def _proxy_run_table() -> AgentsAutomationRunTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return AgentsAutomationRunRepository(prisma_client, use_writer=True).table


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationRunStore:
    table: Callable[[], AgentsAutomationRunTable | None] = _proxy_run_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS
    now: Callable[[], datetime] = _now

    async def track(self, automation_id: str, invocation_id: str, invoker: AgentsAutomationPayer) -> bool:
        if self.table() is None:
            return True
        recorded: Final = await self._query(
            lambda table: _insert_once(
                table.create(
                    data=_NewRunRow(
                        invocation_id=invocation_id, automation_id=automation_id, invoked_by=_stored_payer(invoker)
                    )
                )
            ),
            f"record run {invocation_id} of automation {automation_id}, so it bills the automation's creator unless "
            "a retry records it first",
        )
        return not isinstance(recorded, _RunTableUnavailable)

    async def invoker(self, invocation_id: str) -> AgentsAutomationPayer | None | InvokerUnread:
        row: Final = await self._query(
            lambda table: table.find_unique(where=_RunKey(invocation_id=invocation_id)),
            f"look up the key that started run {invocation_id}",
        )
        if isinstance(row, _RunTableUnavailable):
            return INVOKER_UNREAD
        if row is None or row.invoked_by is None:
            return None
        try:
            return AgentsAutomationPayer.model_validate(row.invoked_by)
        except ValidationError:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: run %s has an invoker this version cannot read, so it bills the "
                "automation's creator",
                invocation_id,
            )
            return None

    async def claim(self, automation_id: str, invocation_id: str) -> ClaimOutcome:
        claimed_at: Final = self.now()
        inserted: Final = await self._claiming(
            lambda table: _insert_once(
                table.create(
                    data=_ClaimedRunRow(invocation_id=invocation_id, automation_id=automation_id, claimed_at=claimed_at)
                )
            ),
            invocation_id,
            f"claim run {invocation_id} of automation {automation_id}",
        )
        if isinstance(inserted, _RunTableUnavailable):
            return CLAIM_UNRECORDED
        if inserted > 0:
            return CLAIMED
        taken: Final = await self._claiming(
            lambda table: table.update_many(
                data=_ClaimedAt(claimed_at=claimed_at),
                where=_UnclaimedRun(invocation_id=invocation_id, claimed_at=None),
            ),
            invocation_id,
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

    async def _claiming(
        self, claim: Callable[[AgentsAutomationRunTable], Awaitable[int]], invocation_id: str, action: str
    ) -> int | _RunTableUnavailable:
        table: Final = self.table()
        if table is None:
            return _RUN_TABLE_UNAVAILABLE
        running: Final = _running(claim(table))
        try:
            finished, _ = await asyncio.wait((running,), timeout=self.timeout_seconds)
        except asyncio.CancelledError:
            running.add_done_callback(self._release_if_claimed(invocation_id))
            raise
        if not finished:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not %s within %ss, so it is released if it lands later",
                action,
                self.timeout_seconds,
            )
            running.add_done_callback(self._release_if_claimed(invocation_id))
            return _RUN_TABLE_UNAVAILABLE
        try:
            return running.result()
        except Exception as e:  # noqa: BLE001  # a failed claim comes back as a value so the sweep retries the run
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return _RUN_TABLE_UNAVAILABLE

    def _release_if_claimed(self, invocation_id: str) -> Callable[["asyncio.Future[int]"], None]:
        def release_late_claim(landed: "asyncio.Future[int]") -> None:
            if not landed.cancelled() and landed.exception() is None and landed.result() > 0:
                _ = _running(self.release(invocation_id))

        return release_late_claim

    async def _query(
        self, query: Callable[[AgentsAutomationRunTable], Awaitable[_Result]], action: str
    ) -> _Result | _RunTableUnavailable:
        try:
            table: Final = self.table()
            if table is None:
                return _RUN_TABLE_UNAVAILABLE
            return await _bounded(query(table), self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # a failed claim comes back as a value so the sweep retries the run
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return _RUN_TABLE_UNAVAILABLE


class AgentsAutomationWatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    watch_id: str
    session_id: str
    upstream_url: str
    payer: AgentsAutomationPayer
    created_from: int
    created_before: int


class _WatchRow(Protocol):
    @property
    def watch_id(self) -> str: ...
    @property
    def session_id(self) -> str: ...
    @property
    def upstream_url(self) -> str: ...
    @property
    def create_context(self) -> object: ...
    @property
    def created_from(self) -> int: ...
    @property
    def created_before(self) -> int: ...


class _NewWatchRow(TypedDict):
    watch_id: ReadOnly[str]
    session_id: ReadOnly[str]
    upstream_url: ReadOnly[str]
    upstream_origin: ReadOnly[str]
    create_context: ReadOnly[object]
    created_from: ReadOnly[int]
    created_before: ReadOnly[int]
    sweep_lease_expires_at: ReadOnly[datetime]


class _WatchKey(TypedDict):
    watch_id: ReadOnly[str]


class _DueWatches(TypedDict):
    upstream_origin: ReadOnly[str]
    sweep_lease_expires_at: ReadOnly[_NotAfter]


class _UnleasedWatch(TypedDict):
    watch_id: ReadOnly[str]
    sweep_lease_expires_at: ReadOnly[_NotAfter]


class _WatchLeaseOrder(TypedDict):
    sweep_lease_expires_at: ReadOnly[Literal["asc"]]


class _WatchLease(TypedDict):
    sweep_lease_expires_at: ReadOnly[datetime]


class _WatchRecheck(TypedDict):
    created_from: ReadOnly[int]
    created_before: ReadOnly[int]
    sweep_lease_expires_at: ReadOnly[datetime]


class AgentsAutomationWatchTable(Protocol):
    def create(self, *, data: _NewWatchRow) -> Awaitable[object]: ...

    def find_many(
        self, *, where: _DueWatches, take: int, order: _WatchLeaseOrder
    ) -> Awaitable[Sequence[_WatchRow]]: ...

    def update_many(
        self, *, data: _WatchLease | _WatchRecheck, where: _UnleasedWatch | _WatchKey
    ) -> Awaitable[int]: ...

    def delete_many(self, *, where: _WatchKey) -> Awaitable[int]: ...


class AgentsAutomationWatchStore(Protocol):
    async def watch(self, watch: AgentsAutomationWatch, sweep_after: datetime) -> None: ...

    async def due(self, origin: str, now: datetime, limit: int) -> Sequence[AgentsAutomationWatch | UnreadableRow]: ...

    async def take_lease(self, watch_id: str, now: datetime, until: datetime) -> bool: ...

    async def recheck(self, watch_id: str, created_from: int, created_before: int, at: datetime) -> None: ...

    async def forget(self, watch_id: str) -> None: ...


def _proxy_watch_table() -> AgentsAutomationWatchTable | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    if prisma_client is None:
        return None
    return AgentsAutomationWatchRepository(prisma_client, use_writer=True).table


def _watch(row: _WatchRow) -> AgentsAutomationWatch | UnreadableRow:
    try:
        payer: Final = AgentsAutomationPayer.model_validate(row.create_context)
    except ValidationError:
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: session %s has an automation watch this version cannot read, so a later "
            "sweep retries it",
            row.session_id,
        )
        return UnreadableRow(key=row.watch_id)
    return AgentsAutomationWatch(
        watch_id=row.watch_id,
        session_id=row.session_id,
        upstream_url=row.upstream_url,
        payer=payer,
        created_from=row.created_from,
        created_before=row.created_before,
    )


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationWatchStore:
    table: Callable[[], AgentsAutomationWatchTable | None] = _proxy_watch_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def watch(self, watch: AgentsAutomationWatch, sweep_after: datetime) -> None:
        new_row: Final = _NewWatchRow(
            watch_id=watch.watch_id,
            session_id=watch.session_id,
            upstream_url=watch.upstream_url,
            upstream_origin=upstream_origin(watch.upstream_url),
            create_context=_stored_payer(watch.payer),
            created_from=watch.created_from,
            created_before=watch.created_before,
            sweep_lease_expires_at=sweep_after,
        )
        await self._query(
            lambda table: _insert_once(table.create(data=new_row)),
            0,
            f"record the turn on session {watch.session_id} that can create automations, so a restart during it "
            "leaves them unbilled",
        )

    async def due(self, origin: str, now: datetime, limit: int) -> Sequence[AgentsAutomationWatch | UnreadableRow]:
        rows: Final = await self._query(
            lambda table: table.find_many(
                where=_DueWatches(upstream_origin=origin, sweep_lease_expires_at=_NotAfter(lte=now)),
                take=limit,
                order=_WatchLeaseOrder(sweep_lease_expires_at="asc"),
            ),
            (),
            "list the turns whose automations no worker recorded",
        )
        return tuple(_watch(row) for row in rows)

    async def take_lease(self, watch_id: str, now: datetime, until: datetime) -> bool:
        taken: Final = await self._query(
            lambda table: table.update_many(
                data=_WatchLease(sweep_lease_expires_at=until),
                where=_UnleasedWatch(watch_id=watch_id, sweep_lease_expires_at=_NotAfter(lte=now)),
            ),
            0,
            f"take the sweep lease of automation watch {watch_id}",
        )
        return taken > 0

    async def recheck(self, watch_id: str, created_from: int, created_before: int, at: datetime) -> None:
        await self._query(
            lambda table: table.update_many(
                data=_WatchRecheck(created_from=created_from, created_before=created_before, sweep_lease_expires_at=at),
                where=_WatchKey(watch_id=watch_id),
            ),
            0,
            f"set automation watch {watch_id} to list its turn's automations again once OpenAI's list catches up",
        )

    async def forget(self, watch_id: str) -> None:
        await self._query(
            lambda table: table.delete_many(where=_WatchKey(watch_id=watch_id)),
            0,
            f"forget automation watch {watch_id}",
        )

    async def _query(
        self,
        query: Callable[[AgentsAutomationWatchTable], Awaitable[_Result]],
        when_unavailable: _Result,
        action: str,
    ) -> _Result:
        try:
            table: Final = self.table()
            if table is None:
                return when_unavailable
            return await _bounded(query(table), self.timeout_seconds)
        except Exception as e:  # noqa: BLE001  # a watch store failure leaves the turn for the in-memory record
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not %s: %s", action, e)
            return when_unavailable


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
            row: Final = await _bounded(keys.find_unique(where=_KeyByToken(token=key_hash)), self.timeout_seconds)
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
        row: Final = await _bounded(keys.find_unique(where=_KeyById(key_id=key_id)), self.timeout_seconds)
        return None if row is None else row.token

    async def _rotated(self, key_hash: str, hops_left: int) -> str:
        rotations: Final = self.rotations()
        if rotations is None or hops_left == 0:
            return key_hash
        rotation: Final = await _bounded(rotations.find_unique(where=_RotatedKey(token=key_hash)), self.timeout_seconds)
        if rotation is None:
            return key_hash
        return await self._rotated(rotation.active_token_id, hops_left - 1)
