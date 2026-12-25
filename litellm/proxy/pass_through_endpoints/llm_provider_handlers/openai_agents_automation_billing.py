import asyncio
import itertools
import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, TypeVar
from urllib.parse import quote, urlparse

import httpx
import openai
from pydantic import BaseModel, ConfigDict, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS,
    OPENAI_AGENTS_AUTOMATION_DELETE_WAITS_SECONDS,
    OPENAI_AGENTS_AUTOMATION_LEASE_SECONDS,
    OPENAI_AGENTS_AUTOMATION_LIST_SETTLE_SECONDS,
    OPENAI_AGENTS_AUTOMATIONS_PER_SWEEP,
    OPENAI_AGENTS_LIST_PAGE_LIMIT,
)
from litellm.integrations.otel.runtime import background_job_span
from litellm.llms.openai.common_utils import OpenAIError as LiteLLMOpenAIError
from litellm.repositories.table_repositories import AgentsAutomationCreatorRepository

from ..background_response_creator import BackgroundResponseCreateContext
from ..background_response_settlement import (
    BackgroundResponseSettlementStore,
    Claimed,
    ClaimedBefore,
    ClaimUnrecorded,
)
from .openai_agents_turn_billing import AgentsApiGet, AgentsTurnStart

_URL_SAFE_ID: Final = re.compile(r"[A-Za-z0-9_-]+")
_AUTOMATION_OBJECT: Final = "agent.automation"
_AGENT_CREATOR: Final = "agent"
_NEW_SESSION_TARGET: Final = "new_session"
_SCHEDULED_RUN_SOURCE: Final = "automation"
_QUEUED: Final = "queued"
_UNDELIVERED_STATUSES: Final = frozenset({"failed", "skipped"})
_GONE_STATUS_CODE: Final = 404
_FETCH_ERRORS: Final = (httpx.HTTPError, openai.OpenAIError, LiteLLMOpenAIError)


class _ContentPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str | None = None


class _TargetMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: tuple[_ContentPart, ...] | str = ()

    @property
    def texts(self) -> tuple[str, ...]:
        if isinstance(self.content, str):
            return (self.content,) if self.content else ()
        return tuple(part.text for part in self.content if part.text)


class _TargetAgent(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str | None = None


class _Target(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    input: tuple[_TargetMessage, ...] = ()
    agent: _TargetAgent | None = None

    @property
    def input_texts(self) -> frozenset[str]:
        return frozenset(itertools.chain.from_iterable(message.texts for message in self.input))


class _Automation(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: _Target


class _CreatedAutomation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: str
    target: _Target | None = None


class _InvocationSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    automation: _Automation | None = None


class _Invocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    created_at: int
    status: str
    session_id: str | None = None
    source: _InvocationSource


class _InvocationsPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_Invocation, ...]
    has_more: bool = False
    last_id: str | None = None


class _CreatedBy(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    session_id: str | None = None


class _ListedAutomation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    created_at: int
    created_by: _CreatedBy

    def created_in(self, session_id: str, created_from: int, created_before: float) -> bool:
        return (
            self.created_by.type == _AGENT_CREATOR
            and self.created_by.session_id == session_id
            and created_from <= self.created_at < created_before
            and _URL_SAFE_ID.fullmatch(self.id) is not None
        )


class _AutomationsPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_ListedAutomation, ...]
    has_more: bool = False
    last_id: str | None = None


class _StoredCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext


class AgentsAutomationCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    automation_id: str
    upstream_url: str
    scope_headers: Mapping[str, str]
    context: BackgroundResponseCreateContext


@dataclass(frozen=True, slots=True)
class CreatedAgentsAutomation:
    automation_id: str
    upstream_url: str
    model: str


@dataclass(frozen=True, slots=True)
class LeasedAgentsAutomation:
    creator: AgentsAutomationCreator
    last_invocation_id: str | None


@dataclass(frozen=True, slots=True)
class AgentsAutomationRun:
    automation_id: str
    invocation_id: str
    created_at: int


AgentsAutomationRunBiller: TypeAlias = Callable[
    [AgentsAutomationCreator, AgentsTurnStart, AgentsAutomationRun], Awaitable[object]
]


def _automations_prefix(url_route: str) -> tuple[str, ...] | None:
    match tuple(segment for segment in posixpath.normpath(httpx.URL(url_route).path).split("/") if segment):
        case (*prefix, "agents", "automations"):
            return tuple(prefix)
        case _:
            return None


def _created_automation(response_body: object) -> _CreatedAutomation | None:
    try:
        created: Final = _CreatedAutomation.model_validate(response_body)
    except ValidationError:
        return None
    if created.object != _AUTOMATION_OBJECT or _URL_SAFE_ID.fullmatch(created.id) is None:
        return None
    return created


def deleted_agents_automation(method: str, target_url: str) -> str | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if method != "DELETE" or not is_openai_compatible_url(target_url):
        return None
    match tuple(segment for segment in posixpath.normpath(httpx.URL(target_url).path).split("/") if segment):
        case (*_, "agents", "automations", automation_id) if _URL_SAFE_ID.fullmatch(automation_id) is not None:
            return automation_id
        case _:
            return None


def created_agents_automation(
    url_route: str, custom_llm_provider: object, httpx_response: httpx.Response, response_body: object
) -> CreatedAgentsAutomation | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if custom_llm_provider != "openai" or not is_openai_compatible_url(url_route):
        return None
    if not httpx_response.is_success or httpx_response.request.method != "POST":
        return None
    prefix: Final = _automations_prefix(url_route)
    created: Final = None if prefix is None else _created_automation(response_body)
    if prefix is None or created is None:
        return None
    parsed_url: Final = urlparse(url_route)
    agent: Final = None if created.target is None else created.target.agent
    return CreatedAgentsAutomation(
        automation_id=created.id,
        upstream_url="/".join((f"{parsed_url.scheme}://{parsed_url.netloc}", *prefix)),
        model=agent.model if agent is not None and agent.model else "unknown",
    )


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
            ),
            last_invocation_id=row.last_invocation_id,
        ),
    )


_Result = TypeVar("_Result")
_BodyT = TypeVar("_BodyT", _InvocationsPage, _Automation, _AutomationsPage)


@dataclass(frozen=True, slots=True)
class PrismaAgentsAutomationCreatorStore:
    table: Callable[[], AgentsAutomationCreatorTable | None] = _proxy_creator_table
    timeout_seconds: float = BACKGROUND_RESPONSE_SETTLEMENT_TIMEOUT_SECONDS

    async def register(self, creator: AgentsAutomationCreator) -> None:
        stored: Final = _StoredCreator(scope_headers=creator.scope_headers, context=creator.context)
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


@dataclass(frozen=True, slots=True)
class _AutomationGone:
    pass


@dataclass(frozen=True, slots=True)
class _ReadFailed:
    reason: str


@dataclass(frozen=True, slots=True)
class _WalkedTo:
    last_invocation_id: str | None
    waiting: bool = False


_AUTOMATION_GONE: Final = _AutomationGone()

_InvocationsRead: TypeAlias = _InvocationsPage | _AutomationGone | _ReadFailed
_Walk: TypeAlias = _WalkedTo | _AutomationGone


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed: Final = httpx.URL(url)
    return (parsed.scheme, parsed.host, parsed.port)


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def _read_json(
    get: AgentsApiGet, upstream_url: str, scope_headers: Mapping[str, str], path: str, body_type: type[_BodyT]
) -> _BodyT | _AutomationGone | _ReadFailed:
    try:
        response: Final = await get(upstream_url, path, scope_headers)
    except _FETCH_ERRORS as e:
        return _ReadFailed(reason=f"GET {path} failed: {e}")
    if response.status_code == _GONE_STATUS_CODE:
        return _AUTOMATION_GONE
    if not response.is_success:
        return _ReadFailed(reason=f"GET {path} returned {response.status_code}")
    try:
        return body_type.model_validate_json(response.content)
    except ValidationError:
        return _ReadFailed(reason=f"GET {path} returned an unreadable body")


async def agent_created_automations(
    get: AgentsApiGet,
    turn_start: AgentsTurnStart,
    created_from: int,
    created_before: float,
    after: str | None = None,
) -> tuple[str, ...]:
    cursor: Final = "" if after is None else f"&after={quote(after, safe='')}"
    page: Final = await _read_json(
        get,
        turn_start.base_url,
        turn_start.scope_headers,
        f"agents/automations?order=desc&limit={OPENAI_AGENTS_LIST_PAGE_LIMIT}{cursor}",
        _AutomationsPage,
    )
    if not isinstance(page, _AutomationsPage):
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: could not list the automations session %s created, so their runs stay "
            "unbilled: %s",
            turn_start.session_id,
            "the list is gone" if isinstance(page, _AutomationGone) else page.reason,
        )
        return ()
    created: Final = tuple(
        automation.id
        for automation in page.data
        if automation.created_in(turn_start.session_id, created_from, created_before)
    )
    older_than_window: Final = any(automation.created_at < created_from for automation in page.data)
    if older_than_window or not page.has_more or page.last_id is None:
        return created
    return (*created, *await agent_created_automations(get, turn_start, created_from, created_before, page.last_id))


def _run_turn_start(
    creator: AgentsAutomationCreator, session_id: str, created_at: int, target: _Target
) -> AgentsTurnStart:
    starts_new_session: Final = target.type == _NEW_SESSION_TARGET
    return AgentsTurnStart(
        base_url=creator.upstream_url,
        session_id=session_id,
        started_at=created_at,
        agent=None,
        scope_headers=MappingProxyType(dict(creator.scope_headers)),
        input_texts=target.input_texts if starts_new_session else frozenset(),
        started_by_notification=not starts_new_session,
    )


@dataclass(frozen=True, slots=True)
class OpenAIAgentsAutomationSweep:
    creators: AgentsAutomationCreatorStore
    settlements: BackgroundResponseSettlementStore
    get: AgentsApiGet
    bill: AgentsAutomationRunBiller
    api_base: str
    now: Callable[[], datetime] = _now
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    lease_seconds: float = OPENAI_AGENTS_AUTOMATION_LEASE_SECONDS
    automations_per_sweep: int = OPENAI_AGENTS_AUTOMATIONS_PER_SWEEP
    delete_waits_seconds: tuple[float, ...] = OPENAI_AGENTS_AUTOMATION_DELETE_WAITS_SECONDS
    list_settle_seconds: float = OPENAI_AGENTS_AUTOMATION_LIST_SETTLE_SECONDS

    async def sweep(self) -> None:
        try:
            with background_job_span("sweep_openai_agents_automation_runs"):
                await self._sweep()
        except Exception as e:  # noqa: BLE001  # a failed pass must not end the sweeps; its rows wait for the next
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not sweep automation runs: %s", e)

    async def bill_before_delete(self, automation_id: str) -> None:
        leased: Final = await self.creators.find(automation_id)
        if leased is None or _origin(leased.creator.upstream_url) != _origin(self.api_base):
            return
        listed_so_far: Final = await self._bill_delivered_runs(leased, self.delete_waits_seconds)
        await self.sleep(self.list_settle_seconds)
        _ = await self._bill_delivered_runs(listed_so_far, self.delete_waits_seconds)

    async def _bill_delivered_runs(
        self, leased: LeasedAgentsAutomation, waits: Sequence[float]
    ) -> LeasedAgentsAutomation:
        walked: Final = await self._walk(leased.creator, leased.last_invocation_id)
        if isinstance(walked, _AutomationGone):
            return leased
        await self._advance(leased, walked)
        walked_to: Final = replace(leased, last_invocation_id=walked.last_invocation_id)
        if not walked.waiting or not waits:
            return walked_to
        await self.sleep(waits[0])
        return await self._bill_delivered_runs(walked_to, waits[1:])

    async def _sweep(self) -> None:
        now: Final = self.now()
        api_origin: Final = _origin(self.api_base)
        due: Final = await self.creators.due(now, self.automations_per_sweep)
        here: Final = tuple(leased for leased in due if _origin(leased.creator.upstream_url) == api_origin)
        until: Final = now + timedelta(seconds=self.lease_seconds)
        taken: Final = await asyncio.gather(
            *(self.creators.take_lease(leased.creator.automation_id, now, until) for leased in here)
        )
        _ = await asyncio.gather(
            *(self._sweep_automation(leased) for leased, took in zip(here, taken, strict=True) if took)
        )

    async def _sweep_automation(self, leased: LeasedAgentsAutomation) -> None:
        try:
            await self._sweep_runs(leased)
        except Exception as e:  # noqa: BLE001  # one automation's failure must not stop the others' sweep
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not sweep the runs of automation %s: %s",
                leased.creator.automation_id,
                e,
            )

    async def _sweep_runs(self, leased: LeasedAgentsAutomation) -> None:
        automation_id: Final = leased.creator.automation_id
        match await self._walk(leased.creator, leased.last_invocation_id):
            case _AutomationGone():
                verbose_proxy_logger.info(
                    "OpenAI Agents passthrough: automation %s is gone, so its runs are no longer swept", automation_id
                )
                await self.creators.retire(automation_id)
            case _WalkedTo() as walked:
                await self._advance(leased, walked)

    async def _advance(self, leased: LeasedAgentsAutomation, walked: _WalkedTo) -> None:
        last: Final = walked.last_invocation_id
        if last is not None and last != leased.last_invocation_id:
            await self.creators.advance(leased.creator.automation_id, last)

    async def _walk(self, creator: AgentsAutomationCreator, after: str | None) -> _Walk:
        match await self._invocations(creator, after):
            case _AutomationGone():
                return _AUTOMATION_GONE
            case _ReadFailed(reason=reason):
                verbose_proxy_logger.warning(
                    "OpenAI Agents passthrough: could not list the runs of automation %s, %s",
                    creator.automation_id,
                    reason,
                )
                return _WalkedTo(last_invocation_id=after, waiting=True)
            case _InvocationsPage(data=invocations, has_more=has_more, last_id=last_id):
                resolved_through, stopped = await self._resolve(creator, invocations, after)
                if stopped or not has_more or last_id is None:
                    return _WalkedTo(last_invocation_id=resolved_through, waiting=stopped)
                return await self._walk(creator, resolved_through)

    async def _resolve(
        self, creator: AgentsAutomationCreator, invocations: Sequence[_Invocation], resolved_through: str | None
    ) -> tuple[str | None, bool]:
        if not invocations:
            return resolved_through, False
        invocation: Final = invocations[0]
        if not await self._resolves(creator, invocation):
            return resolved_through, True
        return await self._resolve(creator, invocations[1:], invocation.id)

    async def _resolves(self, creator: AgentsAutomationCreator, invocation: _Invocation) -> bool:
        if invocation.status == _QUEUED:
            return False
        session_id: Final = invocation.session_id
        if invocation.status in _UNDELIVERED_STATUSES or session_id is None:
            return True
        if _URL_SAFE_ID.fullmatch(session_id) is None:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: not billing run %s, its session id cannot be part of a URL path",
                invocation.id,
            )
            return True
        target: Final = await self._target(creator, invocation)
        if target is None:
            return False
        match await self.settlements.claim_outcome(invocation.id):
            case Claimed():
                return await self._bill_claimed(
                    creator, _run_turn_start(creator, session_id, invocation.created_at, target), invocation
                )
            case ClaimedBefore():
                return True
            case ClaimUnrecorded():
                return False

    async def _bill_claimed(
        self, creator: AgentsAutomationCreator, turn_start: AgentsTurnStart, invocation: _Invocation
    ) -> bool:
        try:
            _ = await self.bill(
                creator,
                turn_start,
                AgentsAutomationRun(
                    automation_id=creator.automation_id, invocation_id=invocation.id, created_at=invocation.created_at
                ),
            )
        except Exception as e:  # noqa: BLE001  # a run whose row could not start billing is released for a later pass
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not start billing run %s of automation %s, a later sweep retries: %s",
                invocation.id,
                creator.automation_id,
                e,
            )
            await self.settlements.release(invocation.id)
            return False
        return True

    async def _target(self, creator: AgentsAutomationCreator, invocation: _Invocation) -> _Target | None:
        scheduled: Final = invocation.source.automation
        if invocation.source.type == _SCHEDULED_RUN_SOURCE and scheduled is not None:
            return scheduled.target
        read: Final = await self._read(creator, f"agents/automations/{creator.automation_id}", _Automation)
        if isinstance(read, _Automation):
            return read.target
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: could not read the target of automation %s for run %s, a later sweep "
            "retries: %s",
            creator.automation_id,
            invocation.id,
            "the automation is gone" if isinstance(read, _AutomationGone) else read.reason,
        )
        return None

    async def _invocations(self, creator: AgentsAutomationCreator, after: str | None) -> _InvocationsRead:
        cursor: Final = "" if after is None else f"&after={quote(after, safe='')}"
        return await self._read(
            creator,
            f"agents/automations/{creator.automation_id}/invocations?order=asc"
            f"&limit={OPENAI_AGENTS_LIST_PAGE_LIMIT}{cursor}",
            _InvocationsPage,
        )

    async def _read(
        self, creator: AgentsAutomationCreator, path: str, body_type: type[_BodyT]
    ) -> _BodyT | _AutomationGone | _ReadFailed:
        return await _read_json(self.get, creator.upstream_url, creator.scope_headers, path, body_type)
