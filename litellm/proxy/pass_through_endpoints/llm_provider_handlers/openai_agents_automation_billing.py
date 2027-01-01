import asyncio
import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, TypeAlias, TypeVar
from urllib.parse import quote, urlparse

import httpx
import openai
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    OPENAI_AGENTS_AUTOMATION_DELETE_WAITS_SECONDS,
    OPENAI_AGENTS_AUTOMATION_FINISHED_SWEEP_INTERVAL_SECONDS,
    OPENAI_AGENTS_AUTOMATION_LEASE_SECONDS,
    OPENAI_AGENTS_AUTOMATION_MISSING_RECHECK_SECONDS,
    OPENAI_AGENTS_AUTOMATION_MISSING_RETIRE_SECONDS,
    OPENAI_AGENTS_AUTOMATION_RUN_RETENTION_SECONDS,
    OPENAI_AGENTS_AUTOMATION_RUN_TRACK_GRACE_SECONDS,
    OPENAI_AGENTS_AUTOMATION_SWEEP_BATCHES,
    OPENAI_AGENTS_AUTOMATION_UNREADABLE_RETRY_SECONDS,
    OPENAI_AGENTS_AUTOMATIONS_PER_SWEEP,
    OPENAI_AGENTS_LIST_PAGE_LIMIT,
    OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS,
)
from litellm.integrations.otel.runtime import background_job_span
from litellm.llms.openai.common_utils import OpenAIError as LiteLLMOpenAIError

from ..background_response_settlement import Claimed, ClaimedBefore, ClaimUnrecorded
from .openai_agents_automation_store import (
    AgentsAutomationCreator,
    AgentsAutomationCreatorStore,
    AgentsAutomationRunStore,
    AgentsAutomationWatch,
    AgentsAutomationWatchStore,
    InvokerUnread,
    LeasedAgentsAutomation,
    UnreadableRow,
    upstream_origin,
)
from .openai_agents_turn_billing import AgentsApiGet, AgentsTurnStart

_URL_SAFE_ID: Final = re.compile(r"[A-Za-z0-9_-]+")
_AUTOMATION_OBJECT: Final = "agent.automation"
_INVOCATION_OBJECT: Final = "agent.automation.invocation"
_AGENT_CREATOR: Final = "agent"
_NEW_SESSION_TARGET: Final = "new_session"
_SCHEDULED_RUN_SOURCE: Final = "automation"
_QUEUED: Final = "queued"
_SKIPPED: Final = "skipped"
_ONE_TIME_AUTOMATION: Final = "once"
_GONE_STATUS_CODE: Final = 404
_FETCH_ERRORS: Final = (httpx.HTTPError, openai.OpenAIError, LiteLLMOpenAIError)


class _TargetAgent(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str | None = None


class _Target(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    agent: _TargetAgent | None = None


class _SessionStart(BaseModel):
    model_config = ConfigDict(frozen=True)

    created_at: int


class _Automation(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: _Target
    type: str | None = None


def _first_due(automation_type: str | None, run_at: int | None) -> int | None:
    return run_at if automation_type == _ONE_TIME_AUTOMATION else None


class _CreatedAutomation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: str
    target: _Target | None = None
    type: str | None = None
    run_at: int | None = None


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
    type: str | None = None
    run_at: int | None = None

    def created_in(self, session_id: str, created_from: int, created_before: float) -> bool:
        return (
            self.created_by.type == _AGENT_CREATOR
            and self.created_by.session_id == session_id
            and created_from <= self.created_at < created_before
            and _URL_SAFE_ID.fullmatch(self.id) is not None
        )


class _TurnRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    created_at: int
    subagent_id: str | None = None


class _TurnsPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_TurnRef, ...]
    has_more: bool = False
    last_id: str | None = None


class _AutomationsPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_ListedAutomation, ...]
    has_more: bool = False
    last_id: str | None = None


@dataclass(frozen=True, slots=True)
class CreatedAgentsAutomation:
    automation_id: str
    upstream_url: str
    model: str
    first_due: int | None = None


@dataclass(frozen=True, slots=True)
class AgentCreatedAutomation:
    automation_id: str
    first_due: int | None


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


def _succeeded(httpx_response: httpx.Response, method: str) -> bool:
    return httpx_response.is_success and httpx_response.request.method == method


def deleted_agents_automation_call(
    url_route: str, custom_llm_provider: object, httpx_response: httpx.Response
) -> str | None:
    if custom_llm_provider != "openai":
        return None
    automation_id: Final = deleted_agents_automation("DELETE", url_route)
    return automation_id if automation_id is not None and _succeeded(httpx_response, "DELETE") else None


def deleted_agents_automation(method: str, target_url: str) -> str | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if method != "DELETE" or not is_openai_compatible_url(target_url):
        return None
    match tuple(segment for segment in posixpath.normpath(httpx.URL(target_url).path).split("/") if segment):
        case (*_, "agents", "automations", automation_id) if _URL_SAFE_ID.fullmatch(automation_id) is not None:
            return automation_id
        case _:
            return None


@dataclass(frozen=True, slots=True)
class InvokedAgentsAutomation:
    automation_id: str
    invocation_id: str


class _StartedInvocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: str


def invoked_agents_automation(
    url_route: str, custom_llm_provider: object, httpx_response: httpx.Response, response_body: object
) -> InvokedAgentsAutomation | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if custom_llm_provider != "openai" or not is_openai_compatible_url(url_route):
        return None
    match tuple(segment for segment in posixpath.normpath(httpx.URL(url_route).path).split("/") if segment):
        case (*_, "agents", "automations", automation_id, "invocations") if _URL_SAFE_ID.fullmatch(automation_id):
            return _started_run(automation_id, response_body) if _succeeded(httpx_response, "POST") else None
        case _:
            return None


def _started_run(automation_id: str, response_body: object) -> InvokedAgentsAutomation | None:
    try:
        started: Final = _StartedInvocation.model_validate(response_body)
    except ValidationError:
        return None
    if started.object != _INVOCATION_OBJECT or _URL_SAFE_ID.fullmatch(started.id) is None:
        return None
    return InvokedAgentsAutomation(automation_id=automation_id, invocation_id=started.id)


def created_agents_automation(
    url_route: str, custom_llm_provider: object, httpx_response: httpx.Response, response_body: object
) -> CreatedAgentsAutomation | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if custom_llm_provider != "openai" or not is_openai_compatible_url(url_route):
        return None
    prefix: Final = _automations_prefix(url_route)
    if prefix is None or not _succeeded(httpx_response, "POST"):
        return None
    created: Final = _created_automation(response_body)
    if created is None:
        return None
    parsed_url: Final = urlparse(url_route)
    agent: Final = None if created.target is None else created.target.agent
    return CreatedAgentsAutomation(
        automation_id=created.id,
        upstream_url="/".join((f"{parsed_url.scheme}://{parsed_url.netloc}", *prefix)),
        model=agent.model if agent is not None and agent.model else "unknown",
        first_due=_first_due(created.type, created.run_at),
    )


def changed_agents_automation(
    url_route: str, custom_llm_provider: object, httpx_response: httpx.Response, response_body: object
) -> CreatedAgentsAutomation | None:
    from .openai_passthrough_logging_handler import is_openai_compatible_url

    if custom_llm_provider != "openai" or not is_openai_compatible_url(url_route):
        return None
    match tuple(segment for segment in posixpath.normpath(httpx.URL(url_route).path).split("/") if segment):
        case (*prefix, "agents", "automations", automation_id) | (
            *prefix,
            "agents",
            "automations",
            automation_id,
            "resume",
        ):
            changed: Final = _created_automation(response_body) if _succeeded(httpx_response, "POST") else None
        case _:
            return None
    if changed is None or changed.id != automation_id:
        return None
    parsed_url: Final = urlparse(url_route)
    agent: Final = None if changed.target is None else changed.target.agent
    return CreatedAgentsAutomation(
        automation_id=changed.id,
        upstream_url="/".join((f"{parsed_url.scheme}://{parsed_url.netloc}", *prefix)),
        model=agent.model if agent is not None and agent.model else "unknown",
    )


_BodyT = TypeVar("_BodyT", _InvocationsPage, _Invocation, _AutomationsPage, _SessionStart, _TurnsPage)


@dataclass(frozen=True, slots=True)
class _AutomationGone:
    pass


@dataclass(frozen=True, slots=True)
class _ReadFailed:
    reason: str


@dataclass(frozen=True, slots=True)
class _WalkedTo:
    last_invocation_id: str | None
    stopped: bool = False
    scheduled_runs_done: bool = False


@dataclass(frozen=True, slots=True)
class _Resolved:
    through: str | None
    stopped: bool
    scheduled_runs_done: bool


_AUTOMATION_GONE: Final = _AutomationGone()

_InvocationsRead: TypeAlias = _InvocationsPage | _AutomationGone | _ReadFailed
_Walk: TypeAlias = _WalkedTo | _AutomationGone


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
) -> tuple[AgentCreatedAutomation, ...] | None:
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
            "OpenAI Agents passthrough: could not list the automations session %s created, a later sweep retries: %s",
            turn_start.session_id,
            "the list is gone" if isinstance(page, _AutomationGone) else page.reason,
        )
        return None
    created: Final = tuple(
        AgentCreatedAutomation(automation_id=automation.id, first_due=_first_due(automation.type, automation.run_at))
        for automation in page.data
        if automation.created_in(turn_start.session_id, created_from, created_before)
    )
    older_than_window: Final = any(automation.created_at < created_from for automation in page.data)
    if older_than_window or not page.has_more or page.last_id is None:
        return created
    rest: Final = await agent_created_automations(get, turn_start, created_from, created_before, page.last_id)
    return None if rest is None else (*created, *rest)


def _watched_turn_start(watch: AgentsAutomationWatch) -> AgentsTurnStart:
    return AgentsTurnStart(
        base_url=watch.upstream_url,
        session_id=watch.session_id,
        started_at=watch.created_from,
        agent=None,
        scope_headers=MappingProxyType(dict(watch.payer.scope_headers)),
    )


def _scheduled_one_time_run(invocation: _Invocation) -> bool:
    scheduled: Final = invocation.source.automation
    return (
        invocation.source.type == _SCHEDULED_RUN_SOURCE
        and scheduled is not None
        and scheduled.type == _ONE_TIME_AUTOMATION
    )


def _run_turn_start(
    creator: AgentsAutomationCreator, session_id: str, created_at: int, starts_new_session: bool
) -> AgentsTurnStart:
    return AgentsTurnStart(
        base_url=creator.upstream_url,
        session_id=session_id,
        started_at=created_at,
        agent=None,
        scope_headers=MappingProxyType(dict(creator.scope_headers)),
        started_by_notification=not starts_new_session,
    )


@dataclass(frozen=True, slots=True)
class OpenAIAgentsAutomationSweep:
    creators: AgentsAutomationCreatorStore
    runs: AgentsAutomationRunStore
    watches: AgentsAutomationWatchStore
    get: AgentsApiGet
    bill: AgentsAutomationRunBiller
    api_base: str
    now: Callable[[], datetime] = _now
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    lease_seconds: float = OPENAI_AGENTS_AUTOMATION_LEASE_SECONDS
    automations_per_sweep: int = OPENAI_AGENTS_AUTOMATIONS_PER_SWEEP
    delete_waits_seconds: tuple[float, ...] = OPENAI_AGENTS_AUTOMATION_DELETE_WAITS_SECONDS
    run_retention_seconds: float = OPENAI_AGENTS_AUTOMATION_RUN_RETENTION_SECONDS
    finished_sweep_interval_seconds: float = OPENAI_AGENTS_AUTOMATION_FINISHED_SWEEP_INTERVAL_SECONDS
    unreadable_retry_seconds: float = OPENAI_AGENTS_AUTOMATION_UNREADABLE_RETRY_SECONDS
    sweep_batches: int = OPENAI_AGENTS_AUTOMATION_SWEEP_BATCHES
    run_track_grace_seconds: float = OPENAI_AGENTS_AUTOMATION_RUN_TRACK_GRACE_SECONDS
    missing_recheck_seconds: float = OPENAI_AGENTS_AUTOMATION_MISSING_RECHECK_SECONDS
    missing_retire_seconds: float = OPENAI_AGENTS_AUTOMATION_MISSING_RETIRE_SECONDS
    queued_give_up_seconds: float = OPENAI_AGENTS_TURN_POLL_TIMEOUT_SECONDS

    async def sweep(self) -> None:
        try:
            with background_job_span("sweep_openai_agents_automation_runs"):
                await self._sweep()
        except Exception as e:  # noqa: BLE001  # a failed pass must not end the sweeps; its rows wait for the next
            verbose_proxy_logger.warning("OpenAI Agents passthrough: could not sweep automation runs: %s", e)

    async def bill_before_delete(self, automation_id: str) -> None:
        leased: Final = await self.creators.find(automation_id)
        if (
            leased is None
            or leased.creator_unknown_before is not None
            or upstream_origin(leased.creator.upstream_url) != upstream_origin(self.api_base)
        ):
            return
        creator: Final = leased.creator
        listed: Final = await self._invocations_after(creator, leased.last_invocation_id)
        listed_ids: Final = frozenset(invocation.id for invocation in listed)
        tracked: Final = tuple(
            invocation_id for invocation_id in await self.runs.pending(automation_id) if invocation_id not in listed_ids
        )
        _ = await asyncio.gather(
            *(self._bill_when_delivered(creator, invocation, self.delete_waits_seconds) for invocation in listed),
            *(self._bill_tracked_run(creator, invocation_id) for invocation_id in tracked),
        )

    async def _invocations_after(self, creator: AgentsAutomationCreator, after: str | None) -> tuple[_Invocation, ...]:
        page: Final = await self._invocations(creator, after)
        if not isinstance(page, _InvocationsPage):
            return ()
        if not page.has_more or page.last_id is None:
            return page.data
        return (*page.data, *await self._invocations_after(creator, page.last_id))

    async def _bill_tracked_run(self, creator: AgentsAutomationCreator, invocation_id: str) -> None:
        invocation: Final = await self._invocation(creator, invocation_id)
        if invocation is not None:
            await self._bill_when_delivered(creator, invocation, self.delete_waits_seconds)

    async def _bill_when_delivered(
        self, creator: AgentsAutomationCreator, invocation: _Invocation, waits: Sequence[float]
    ) -> None:
        if invocation.status != _QUEUED or not waits:
            _ = await self._resolves(creator, invocation, before_delete=True)
            return
        await self.sleep(waits[0])
        delivered: Final = await self._invocation(creator, invocation.id)
        if delivered is not None:
            await self._bill_when_delivered(creator, delivered, waits[1:])

    async def _invocation(self, creator: AgentsAutomationCreator, invocation_id: str) -> _Invocation | None:
        read: Final = await self._read(
            creator,
            f"agents/automations/{creator.automation_id}/invocations/{quote(invocation_id, safe='')}",
            _Invocation,
        )
        if isinstance(read, _Invocation):
            return read
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: could not read run %s of automation %s before its delete: %s",
            invocation_id,
            creator.automation_id,
            "the automation is gone" if isinstance(read, _AutomationGone) else read.reason,
        )
        return None

    async def _sweep(self) -> None:
        now: Final = self.now()
        await self.runs.prune(now - timedelta(seconds=self.run_retention_seconds))
        origin: Final = upstream_origin(self.api_base)
        await self._sweep_automations(origin, self.sweep_batches)
        await self._sweep_watches(origin, now)

    async def _sweep_automations(self, origin: str, batches_left: int) -> None:
        now: Final = self.now()
        due: Final = await self.creators.due(origin, now, self.automations_per_sweep)
        leases: Final = tuple(self._lease(row, now) for row in due)
        taken: Final = await asyncio.gather(*(self.creators.take_lease(key, now, until) for key, until in leases))
        _ = await asyncio.gather(
            *(
                self._sweep_automation(row, until)
                for row, (_, until), took in zip(due, leases, taken, strict=True)
                if took and isinstance(row, LeasedAgentsAutomation)
            )
        )
        if len(due) == self.automations_per_sweep and batches_left > 1:
            await self._sweep_automations(origin, batches_left - 1)

    async def _sweep_watches(self, origin: str, now: datetime) -> None:
        due: Final = await self.watches.due(origin, now, self.automations_per_sweep)
        leases: Final = tuple(self._lease(row, now) for row in due)
        taken: Final = await asyncio.gather(*(self.watches.take_lease(key, now, until) for key, until in leases))
        _ = await asyncio.gather(
            *(
                self._record_watched(row)
                for row, took in zip(due, taken, strict=True)
                if took and isinstance(row, AgentsAutomationWatch)
            )
        )

    def _lease(
        self, row: LeasedAgentsAutomation | AgentsAutomationWatch | UnreadableRow, now: datetime
    ) -> tuple[str, datetime]:
        match row:
            case LeasedAgentsAutomation(creator=creator):
                return creator.automation_id, now + timedelta(seconds=self.lease_seconds)
            case AgentsAutomationWatch(watch_id=watch_id):
                return watch_id, now + timedelta(seconds=self.lease_seconds)
            case UnreadableRow(key=key):
                return key, now + timedelta(seconds=self.unreadable_retry_seconds)

    async def _record_watched(self, watch: AgentsAutomationWatch) -> None:
        turn_starts: Final = await self._root_turn_starts(watch)
        if isinstance(turn_starts, _ReadFailed):
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not read the turns of session %s, a later sweep retries: %s",
                watch.session_id,
                turn_starts.reason,
            )
            return
        next_turn_starts: Final = sorted(turn_starts)[1:] if isinstance(turn_starts, tuple) else []
        created: Final = await agent_created_automations(
            self.get,
            _watched_turn_start(watch),
            watch.created_from,
            min((watch.created_before, *next_turn_starts[:1])),
        )
        if created is None:
            return
        recorded: Final = await asyncio.gather(
            *(
                self.creators.register(
                    AgentsAutomationCreator(
                        automation_id=automation.automation_id,
                        upstream_url=watch.upstream_url,
                        scope_headers=watch.payer.scope_headers,
                        context=watch.payer.context,
                        key_id=watch.payer.key_id,
                    ),
                    automation.first_due,
                )
                for automation in created
            )
        )
        if all(recorded):
            await self.watches.forget(watch.watch_id)

    async def _root_turn_starts(
        self, watch: AgentsAutomationWatch, after: str | None = None
    ) -> tuple[int, ...] | _AutomationGone | _ReadFailed:
        cursor: Final = "" if after is None else f"&after={quote(after, safe='')}"
        page: Final = await _read_json(
            self.get,
            watch.upstream_url,
            watch.payer.scope_headers,
            f"agents/sessions/{quote(watch.session_id, safe='')}/turns?order=desc"
            f"&limit={OPENAI_AGENTS_LIST_PAGE_LIMIT}{cursor}",
            _TurnsPage,
        )
        if not isinstance(page, _TurnsPage):
            return page
        since: Final = tuple(
            turn.created_at for turn in page.data if turn.subagent_id is None and turn.created_at >= watch.created_from
        )
        older_than_window: Final = any(turn.created_at < watch.created_from for turn in page.data)
        if older_than_window or not page.has_more or page.last_id is None:
            return since
        rest: Final = await self._root_turn_starts(watch, page.last_id)
        return (*since, *rest) if isinstance(rest, tuple) else rest

    async def _sweep_automation(self, leased: LeasedAgentsAutomation, held_until: datetime) -> None:
        if leased.creator_unknown_before is not None:
            verbose_proxy_logger.info(
                "OpenAI Agents passthrough: automation %s was changed through the proxy but its creator was never "
                "recorded, so its runs are not billed",
                leased.creator.automation_id,
            )
            await self.creators.retire(leased.creator.automation_id)
            return
        try:
            await self._sweep_runs(leased, held_until)
        except Exception as e:  # noqa: BLE001  # one automation's failure must not stop the others' sweep
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not sweep the runs of automation %s: %s",
                leased.creator.automation_id,
                e,
            )

    async def _sweep_runs(self, leased: LeasedAgentsAutomation, held_until: datetime) -> None:
        automation_id: Final = leased.creator.automation_id
        match await self._walk(leased.creator, leased.last_invocation_id):
            case _AutomationGone():
                await self._recheck_or_retire(leased, held_until)
            case _WalkedTo() as walked:
                if leased.missing_since is not None:
                    await self.creators.set_missing_since(automation_id, None)
                await self._advance(leased, walked)
                await self._rest_when_finished(leased, walked, held_until)

    async def _recheck_or_retire(self, leased: LeasedAgentsAutomation, held_until: datetime) -> None:
        automation_id: Final = leased.creator.automation_id
        now: Final = self.now()
        missing_since: Final = leased.missing_since or now
        if (now - missing_since).total_seconds() >= self.missing_retire_seconds:
            verbose_proxy_logger.info(
                "OpenAI Agents passthrough: automation %s has been missing at OpenAI since %s, so its runs are no "
                "longer swept",
                automation_id,
                missing_since.isoformat(),
            )
            await self.creators.retire(automation_id)
            return
        if leased.missing_since is None:
            await self.creators.set_missing_since(automation_id, now)
        await self.creators.reschedule(automation_id, held_until, now + timedelta(seconds=self.missing_recheck_seconds))

    async def _advance(self, leased: LeasedAgentsAutomation, walked: _WalkedTo) -> None:
        last: Final = walked.last_invocation_id
        if last is not None and last != leased.last_invocation_id:
            await self.creators.advance(leased.creator.automation_id, last)

    async def _rest_when_finished(
        self, leased: LeasedAgentsAutomation, walked: _WalkedTo, held_until: datetime
    ) -> None:
        automation_id: Final = leased.creator.automation_id
        if walked.scheduled_runs_done and not leased.scheduled_runs_done:
            await self.creators.mark_scheduled_runs_done(automation_id, leased.payer_version)
        if (leased.scheduled_runs_done or walked.scheduled_runs_done) and not walked.stopped:
            await self.creators.reschedule(
                automation_id, held_until, self.now() + timedelta(seconds=self.finished_sweep_interval_seconds)
            )

    async def _walk(
        self, creator: AgentsAutomationCreator, after: str | None, scheduled_runs_done: bool = False
    ) -> _Walk:
        match await self._invocations(creator, after):
            case _AutomationGone():
                return _AUTOMATION_GONE
            case _ReadFailed(reason=reason):
                verbose_proxy_logger.warning(
                    "OpenAI Agents passthrough: could not list the runs of automation %s, %s",
                    creator.automation_id,
                    reason,
                )
                return _WalkedTo(last_invocation_id=after, stopped=True, scheduled_runs_done=scheduled_runs_done)
            case _InvocationsPage(data=invocations, has_more=has_more, last_id=last_id):
                resolved: Final = await self._resolve(
                    creator, invocations, _Resolved(through=after, stopped=False, scheduled_runs_done=False)
                )
                done: Final = scheduled_runs_done or resolved.scheduled_runs_done
                if resolved.stopped or not has_more or last_id is None:
                    return _WalkedTo(
                        last_invocation_id=resolved.through, stopped=resolved.stopped, scheduled_runs_done=done
                    )
                return await self._walk(creator, resolved.through, done)

    async def _resolve(
        self, creator: AgentsAutomationCreator, invocations: Sequence[_Invocation], resolved: _Resolved
    ) -> _Resolved:
        if not invocations:
            return resolved
        invocation: Final = invocations[0]
        if not await self._resolves(creator, invocation):
            return _Resolved(through=resolved.through, stopped=True, scheduled_runs_done=resolved.scheduled_runs_done)
        return await self._resolve(
            creator,
            invocations[1:],
            _Resolved(
                through=invocation.id,
                stopped=False,
                scheduled_runs_done=resolved.scheduled_runs_done or _scheduled_one_time_run(invocation),
            ),
        )

    async def _resolves(
        self, creator: AgentsAutomationCreator, invocation: _Invocation, before_delete: bool = False
    ) -> bool:
        if invocation.status == _QUEUED:
            return self._gives_up_on(invocation)
        session_id: Final = invocation.session_id
        if invocation.status == _SKIPPED or session_id is None:
            return True
        if _URL_SAFE_ID.fullmatch(session_id) is None:
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: not billing run %s, its session id cannot be part of a URL path",
                invocation.id,
            )
            return True
        match await self._starts_new_session(creator, invocation, session_id):
            case None:
                return False
            case _AutomationGone():
                return True
            case bool() as starts_new_session:
                pass
        payer: Final = await self._payer(creator, invocation, before_delete)
        if payer is None:
            return False
        match await self.runs.claim(creator.automation_id, invocation.id):
            case Claimed():
                return await self._bill_claimed(
                    payer, _run_turn_start(payer, session_id, invocation.created_at, starts_new_session), invocation
                )
            case ClaimedBefore():
                return True
            case ClaimUnrecorded():
                return False

    def _gives_up_on(self, invocation: _Invocation) -> bool:
        if self.now().timestamp() - invocation.created_at < self.queued_give_up_seconds:
            return False
        verbose_proxy_logger.warning(
            "OpenAI Agents passthrough: run %s is still queued at OpenAI after %ss, so it is left unbilled and later "
            "runs are billed past it",
            invocation.id,
            self.queued_give_up_seconds,
        )
        return True

    async def _payer(
        self, creator: AgentsAutomationCreator, invocation: _Invocation, before_delete: bool
    ) -> AgentsAutomationCreator | None:
        if invocation.source.type == _SCHEDULED_RUN_SOURCE:
            return creator.payer_at(invocation.created_at)
        invoker: Final = await self.runs.invoker(invocation.id)
        if isinstance(invoker, InvokerUnread):
            return None
        if invoker is not None:
            return creator.billed_to(invoker)
        if not before_delete and self.now().timestamp() - invocation.created_at < self.run_track_grace_seconds:
            return None
        return creator.payer_at(invocation.created_at)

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
        except asyncio.CancelledError:
            await self.runs.release(invocation.id)
            raise
        except Exception as e:  # noqa: BLE001  # a run whose row could not start billing is released for a later pass
            verbose_proxy_logger.warning(
                "OpenAI Agents passthrough: could not start billing run %s of automation %s, a later sweep retries: %s",
                invocation.id,
                creator.automation_id,
                e,
            )
            await self.runs.release(invocation.id)
            return False
        return True

    async def _starts_new_session(
        self, creator: AgentsAutomationCreator, invocation: _Invocation, session_id: str
    ) -> bool | _AutomationGone | None:
        scheduled: Final = invocation.source.automation
        if invocation.source.type == _SCHEDULED_RUN_SOURCE and scheduled is not None:
            return scheduled.target.type == _NEW_SESSION_TARGET
        match await self._read(creator, f"agents/sessions/{session_id}", _SessionStart):
            case _SessionStart(created_at=created_at):
                return created_at >= invocation.created_at
            case _AutomationGone() as gone:
                return gone
            case _ReadFailed(reason=reason):
                verbose_proxy_logger.warning(
                    "OpenAI Agents passthrough: could not read session %s of run %s, a later sweep retries: %s",
                    session_id,
                    invocation.id,
                    reason,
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
