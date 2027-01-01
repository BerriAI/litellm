import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Final, TypeAlias, cast

import httpx
import pytest

import litellm
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import SpendLogsPayload, UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_agents_automation_billing import (
    AgentsAutomationRun,
    OpenAIAgentsAutomationSweep,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_agents_automation_store import (
    AgentsAutomationCreator,
    AgentsAutomationPayer,
    AgentsAutomationWatch,
    KeyLookup,
    PrismaAgentsAutomationCreatorStore,
    PrismaAgentsAutomationRunStore,
    PrismaAgentsAutomationWatchStore,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_agents_turn_billing import (
    AgentsTurnStart,
    OpenAIAgentsTurnBiller,
    TurnClaims,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import InternalUsageCache, hash_token
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload

API_BASE: Final = "https://api.openai.com/"
UPSTREAM: Final = "https://api.openai.com/v1"
AUTOMATIONS_URL: Final = f"{UPSTREAM}/agents/automations"
AUTOMATION_ID: Final = "auto_6b2e5dd9aaac8191"
INVOCATIONS_URL: Final = f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations?order=asc&limit=100"
NEW_SESSION_ID: Final = "sess_0436722a831865a6"
EXISTING_SESSION_ID: Final = "sess_0e3f90d03a78f4c7"
MANUAL_SESSION_ID: Final = "sess_0b7d1e4f6a2c8e90"
AGENT_MODEL: Final = "gpt-5.4-mini"
AUTOMATION_TEXT: Final = "Reply with the number 3."
CREATE_TIME: Final = datetime(2026, 12, 25, 12, 44, 1)
CREATE_CALL_ID: Final = "c9a0e6b2-4d1f-4a8e-9b3c-2f7d5e1a6c40"
SWEEP_TIME: Final = datetime(2026, 12, 25, 12, 46, 0, tzinfo=timezone.utc)
SWEEP_NOW_LEASE: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
RUN_CREATED_AT: Final = 1798202730
AGENT_AUTOMATION_ID: Final = "auto_e35ca419cd680da0"
SESSIONS_URL: Final = f"{UPSTREAM}/agents/sessions"
CREATOR_KEY_HASH: Final = hash_token("automation-creator-key")
CREATOR_TEAM_ID: Final = "team-agents-automation"
CREATOR_PROJECT: Final = "proj_agents_automation"
OTHER_KEY_HASH: Final = hash_token("another-teams-key")
OTHER_TEAM_ID: Final = "team-another"
TURN_USAGE: Final = {
    "input_tokens": 7026,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 5,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 7031,
}
NOTICE_TURN_USAGE: Final = {
    "input_tokens": 7128,
    "input_tokens_details": {"cached_tokens": 7023},
    "output_tokens": 25,
    "output_tokens_details": {"reasoning_tokens": 18},
    "total_tokens": 7153,
}
USER_TURN_USAGE: Final = {
    "input_tokens": 9100,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 60,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 9160,
}
NEW_SESSION_TARGET: Final = {
    "type": "new_session",
    "environment": {"type": "none"},
    "agent": {"model": AGENT_MODEL},
    "input": [{"role": "user", "type": "message", "content": [{"type": "input_text", "text": AUTOMATION_TEXT}]}],
}
EXISTING_SESSION_TARGET: Final = {
    "type": "existing_session",
    "session_id": EXISTING_SESSION_ID,
    "instructions": "Reply with the number 4.",
}


def _automation(target: Mapping[str, object]) -> dict[str, object]:
    return {
        "id": AUTOMATION_ID,
        "object": "agent.automation",
        "created_at": RUN_CREATED_AT - 89,
        "created_by": {"type": "developer"},
        "name": "qa-agents-automation",
        "status": "active",
        "type": "once",
        "run_at": RUN_CREATED_AT,
        "target": dict(target),
    }


def _invocation(
    invocation_id: str,
    session_id: str | None,
    status: str = "completed",
    target: Mapping[str, object] = NEW_SESSION_TARGET,
    manual: bool = False,
    created_at: int = RUN_CREATED_AT,
) -> dict[str, object]:
    return {
        "id": invocation_id,
        "object": "agent.automation.invocation",
        "automation_id": AUTOMATION_ID,
        "created_at": created_at,
        "scheduled_at": None if manual else created_at,
        "session_id": session_id,
        "status": status,
        "skip_reason": None,
        "error": None,
        "source": {"type": "manual"} if manual else {"type": "automation", "automation": _automation(target)},
    }


def _page(*data: Mapping[str, object]) -> dict[str, object]:
    return {"object": "list", "data": list(data), "has_more": False, "last_id": data[-1].get("id") if data else None}


def _turn(turn_id: str, session_id: str, created_at: int, usage: Mapping[str, object] | None) -> dict[str, object]:
    return {
        "id": turn_id,
        "object": "agent.session.turn",
        "session_id": session_id,
        "subagent_id": None,
        "created_at": created_at,
        "status": "completed" if usage is not None else "in_progress",
        "usage": None if usage is None else dict(usage),
    }


def _session(session_id: str, created_at: int = RUN_CREATED_AT + 1) -> dict[str, object]:
    return {
        "id": session_id,
        "object": "agent.session",
        "created_at": created_at,
        "agent": {"id": "agent_550c4b49", "model": AGENT_MODEL, "service_tier": "auto", "tools": []},
    }


def _user_message(text: str) -> dict[str, object]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


REASONING_ITEM: Final = {"type": "reasoning", "summary": []}


def _expected_cost(usage: Mapping[str, object]) -> float:
    rates: Final = litellm.model_cost[AGENT_MODEL]
    details: Final = usage["input_tokens_details"]
    assert isinstance(details, dict)
    cached: Final = details["cached_tokens"]
    return (
        (usage["input_tokens"] - cached) * rates["input_cost_per_token"]
        + cached * rates["cache_read_input_token_cost"]
        + usage["output_tokens"] * rates["output_cost_per_token"]
    )


_Reply: TypeAlias = Mapping[str, object] | int


class _AgentsApi:
    def __init__(self, replies: Mapping[str, Sequence[_Reply]]) -> None:
        self.replies: Final = dict(replies)
        self.urls: Final[list[str]] = []
        self.scopes: Final[list[Mapping[str, str]]] = []

    async def get(self, base_url: str, path: str, scope_headers: Mapping[str, str]) -> httpx.Response:
        url: Final = f"{base_url}/{path}"
        self.urls.append(url)
        self.scopes.append(scope_headers)
        request: Final = httpx.Request("GET", url)
        answers: Final = self.replies.get(url)
        if answers is None:
            return (
                httpx.Response(200, json=_page(), request=request)
                if "/items?" in url or "/subagents?" in url
                else (httpx.Response(404, json={"error": {"message": "not found"}}, request=request))
            )
        answer: Final = answers[min(self.urls.count(url), len(answers)) - 1]
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "upstream"}}, request=request)
        return httpx.Response(200, json=dict(answer), request=request)


def _turns_url(session_id: str) -> str:
    return f"{UPSTREAM}/agents/sessions/{session_id}/turns?order=desc&limit=100"


def _first_item_url(session_id: str, turn_id: str) -> str:
    return f"{UPSTREAM}/agents/sessions/{session_id}/turns/{turn_id}/items?order=asc&limit=1"


def _user_items_url(session_id: str, turn_id: str) -> str:
    return f"{UPSTREAM}/agents/sessions/{session_id}/turns/{turn_id}/items?order=asc&limit=100"


def _new_session_run_replies(invocations: Sequence[Mapping[str, object]]) -> dict[str, Sequence[_Reply]]:
    return {
        INVOCATIONS_URL: (_page(*invocations),),
        _turns_url(NEW_SESSION_ID): (_page(_turn("turn_new", NEW_SESSION_ID, RUN_CREATED_AT + 2, TURN_USAGE)),),
        _user_items_url(NEW_SESSION_ID, "turn_new"): (_page(_user_message(AUTOMATION_TEXT)),),
        f"{UPSTREAM}/agents/sessions/{NEW_SESSION_ID}": (_session(NEW_SESSION_ID),),
    }


@dataclass(frozen=True, slots=True)
class _CreatorRow:
    automation_id: str
    upstream_url: str
    upstream_origin: str
    create_context: object
    last_invocation_id: str | None
    poll_lease_expires_at: datetime
    scheduled_runs_done: bool = False
    earlier_payers: object = ()
    payer_version: int = 0
    missing_since: datetime | None = None
    creator_unknown_before: int | None = None


def _stored_row(data: Mapping[str, object]) -> _CreatorRow:
    unknown_before: Final = data.get("creator_unknown_before")
    return _CreatorRow(
        automation_id=str(data["automation_id"]),
        upstream_url=str(data["upstream_url"]),
        upstream_origin=str(data["upstream_origin"]),
        create_context=getattr(data["create_context"], "data"),
        last_invocation_id=None,
        poll_lease_expires_at=data["poll_lease_expires_at"],
        creator_unknown_before=unknown_before if isinstance(unknown_before, int) else None,
    )


def _duplicate_row() -> Exception:
    from prisma.errors import UniqueViolationError  # noqa: PLC0415  # prisma loads with the database client

    return UniqueViolationError({})


class _CreatorTable:
    def __init__(self) -> None:
        self.rows: Final[dict[str, _CreatorRow]] = {}

    async def create(self, *, data: Mapping[str, object]) -> _CreatorRow:
        created: Final = _stored_row(data)
        if created.automation_id in self.rows:
            raise _duplicate_row()
        self.rows[created.automation_id] = created
        return created

    async def find_unique(self, *, where: Mapping[str, str]) -> _CreatorRow | None:
        await asyncio.sleep(0)
        return self.rows.get(where["automation_id"])

    async def find_many(
        self, *, where: Mapping[str, object], take: int, order: Mapping[str, str]
    ) -> Sequence[_CreatorRow]:
        lapsed_by: Final = where["poll_lease_expires_at"]
        assert isinstance(lapsed_by, Mapping)
        due: Final = (
            row
            for row in self.rows.values()
            if row.upstream_origin == where["upstream_origin"] and row.poll_lease_expires_at <= lapsed_by["lte"]
        )
        return sorted(due, key=lambda row: row.poll_lease_expires_at)[:take]

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, object]) -> int:
        row: Final = self.rows.get(str(where["automation_id"]))
        lapsed_by: Final = where.get("poll_lease_expires_at")
        if row is None or (isinstance(lapsed_by, Mapping) and row.poll_lease_expires_at > lapsed_by["lte"]):
            return 0
        if "payer_version" in where and row.payer_version != where["payer_version"]:
            return 0
        if "creator_unknown_before" in where and row.creator_unknown_before != where["creator_unknown_before"]:
            return 0
        if isinstance(lapsed_by, datetime) and row.poll_lease_expires_at != lapsed_by:
            return 0
        unwrapped: Final = {
            field: getattr(value, "data")
            for field, value in data.items()
            if field in ("create_context", "earlier_payers")
        }
        self.rows[row.automation_id] = replace(row, **{**data, **unwrapped})
        return 1

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        return 0 if self.rows.pop(where["automation_id"], None) is None else 1


@dataclass(frozen=True, slots=True)
class _RunRow:
    invocation_id: str
    automation_id: str
    claimed_at: datetime | None
    created_at: datetime
    invoked_by: object = None


class _RunTable:
    def __init__(self) -> None:
        self.rows: Final[dict[str, _RunRow]] = {}

    async def create(self, *, data: Mapping[str, object]) -> _RunRow:
        created: Final = _run_row(data)
        if created.invocation_id in self.rows:
            raise _duplicate_row()
        self.rows[created.invocation_id] = created
        return created

    async def update_many(self, *, data: Mapping[str, datetime | None], where: Mapping[str, object]) -> int:
        row: Final = self.rows.get(str(where["invocation_id"]))
        if row is None or ("claimed_at" in where and row.claimed_at is not None):
            return 0
        self.rows[row.invocation_id] = replace(row, claimed_at=data["claimed_at"])
        return 1

    async def find_unique(self, *, where: Mapping[str, str]) -> _RunRow | None:
        return self.rows.get(where["invocation_id"])

    async def find_many(self, *, where: Mapping[str, object], take: int) -> Sequence[_RunRow]:
        pending: Final = (
            row for row in self.rows.values() if row.automation_id == where["automation_id"] and row.claimed_at is None
        )
        return tuple(pending)[:take]

    async def delete_many(self, *, where: Mapping[str, Mapping[str, datetime]]) -> int:
        expired: Final = tuple(
            row.invocation_id for row in self.rows.values() if row.created_at < where["created_at"]["lt"]
        )
        for invocation_id in expired:
            del self.rows[invocation_id]
        return len(expired)


def _run_row(data: Mapping[str, object]) -> _RunRow:
    claimed_at: Final = data.get("claimed_at")
    return _RunRow(
        invocation_id=str(data["invocation_id"]),
        automation_id=str(data["automation_id"]),
        claimed_at=claimed_at if isinstance(claimed_at, datetime) else None,
        created_at=SWEEP_TIME,
        invoked_by=getattr(data.get("invoked_by"), "data", None),
    )


@dataclass(frozen=True, slots=True)
class _WatchRow:
    watch_id: str
    session_id: str
    upstream_url: str
    upstream_origin: str
    create_context: object
    created_from: int
    created_before: int
    sweep_lease_expires_at: datetime


class _WatchTable:
    def __init__(self) -> None:
        self.rows: Final[dict[str, _WatchRow]] = {}

    async def create(self, *, data: Mapping[str, object]) -> _WatchRow:
        if data["watch_id"] in self.rows:
            raise _duplicate_row()
        created: Final = _WatchRow(**{**data, "create_context": getattr(data["create_context"], "data")})
        self.rows[str(data["watch_id"])] = created
        return created

    async def find_many(
        self, *, where: Mapping[str, object], take: int, order: Mapping[str, str]
    ) -> Sequence[_WatchRow]:
        lapsed_by: Final = where["sweep_lease_expires_at"]
        assert isinstance(lapsed_by, Mapping)
        due: Final = (
            row
            for row in self.rows.values()
            if row.upstream_origin == where["upstream_origin"] and row.sweep_lease_expires_at <= lapsed_by["lte"]
        )
        return sorted(due, key=lambda row: row.sweep_lease_expires_at)[:take]

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, object]) -> int:
        row: Final = self.rows.get(str(where["watch_id"]))
        lapsed_by: Final = where.get("sweep_lease_expires_at")
        if row is None or (isinstance(lapsed_by, Mapping) and row.sweep_lease_expires_at > lapsed_by["lte"]):
            return 0
        self.rows[row.watch_id] = replace(row, **data)
        return 1

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        return 0 if self.rows.pop(where["watch_id"], None) is None else 1


class _LoggedRows:
    def __init__(self) -> None:
        self.rows: Final[dict[str, SpendLogsPayload]] = {}
        self.callback_kwargs: Final[dict[str, Mapping[str, object]]] = {}

    async def log(
        self,
        *,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: object,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        **kwargs: object,
    ) -> None:
        self.callback_kwargs[logging_obj.litellm_call_id] = {**logging_obj.model_call_details, **kwargs}
        self.rows[logging_obj.litellm_call_id] = get_logging_payload(
            kwargs=kwargs, response_obj=standard_logging_response_object, start_time=start_time, end_time=end_time
        )


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


@dataclass(frozen=True, slots=True)
class _Proxy:
    api: _AgentsApi
    creators: _CreatorTable
    runs: _RunTable
    watches: _WatchTable
    rows: _LoggedRows
    biller: OpenAIAgentsTurnBiller
    logging: PassThroughEndpointLogging
    released_slots: list[str]
    billing_tasks: list["asyncio.Task[None]"]
    sleeps: list[float]

    def sweep(self, at: datetime = SWEEP_TIME, api_base: str = API_BASE) -> OpenAIAgentsAutomationSweep:
        return OpenAIAgentsAutomationSweep(
            creators=self.logging.agents_automation_creators,
            runs=self.logging.agents_automation_runs,
            watches=self.logging.agents_automation_watches,
            get=self.api.get,
            bill=self._bill,
            api_base=api_base,
            now=lambda: at,
            sleep=self._sleep,
        )

    async def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        await asyncio.sleep(0)

    async def _bill(
        self, creator: AgentsAutomationCreator, turn_start: AgentsTurnStart, run: AgentsAutomationRun
    ) -> None:
        self.billing_tasks.append(await self.logging.bill_agents_automation_run(creator, turn_start, run))

    async def billed(self) -> Mapping[str, SpendLogsPayload]:
        _ = await asyncio.wait_for(asyncio.gather(*self.billing_tasks), timeout=60)
        return {call_id: row for call_id, row in self.rows.rows.items() if call_id.startswith("ainv_")}

    async def row(self, call_id: str) -> SpendLogsPayload:
        for _ in range(6000):
            if call_id in self.rows.rows:
                return self.rows.rows[call_id]
            await asyncio.sleep(0.01)
        raise AssertionError(f"no row was logged for {call_id}, only for {sorted(self.rows.rows)}")

    async def creator_recorded(self, automation_id: str) -> bool:
        for _ in range(6000):
            if automation_id in self.creators.rows:
                return True
            await asyncio.sleep(0.01)
        return False


@dataclass(frozen=True, slots=True)
class _KeyRow:
    token: str
    key_id: str | None


class _KeyTable:
    def __init__(self, *rows: _KeyRow) -> None:
        self.rows: Final[list[_KeyRow]] = list(rows)

    async def find_unique(self, *, where: Mapping[str, str]) -> _KeyRow | None:
        field, value = next(iter(where.items()))
        return next((row for row in self.rows if getattr(row, field) == value), None)

    def regenerate(self, key_id: str, new_token: str) -> None:
        self.rows[:] = [replace(row, token=new_token) if row.key_id == key_id else row for row in self.rows]


@dataclass(frozen=True, slots=True)
class _Rotation:
    active_token_id: str


class _RotationTable:
    def __init__(self, rotations: Mapping[str, str]) -> None:
        self.rotations: Final = rotations

    async def find_unique(self, *, where: Mapping[str, str]) -> _Rotation | None:
        active: Final = self.rotations.get(where["token"])
        return None if active is None else _Rotation(active_token_id=active)


NO_KEY_TABLES: Final = KeyLookup(keys=lambda: None, rotations=lambda: None)


async def _no_wait(_: float) -> None:
    await asyncio.sleep(0)


def _proxy(
    api: _AgentsApi,
    creators: _CreatorTable | None = None,
    runs: _RunTable | None = None,
    key_lookup: KeyLookup = NO_KEY_TABLES,
    watches: _WatchTable | None = None,
    sleep: Callable[[float], Awaitable[None]] = _no_wait,
    database: bool = True,
    delete_billing_timeout_seconds: float = 30,
    record_wait_seconds: float = 30,
    store_timeout_seconds: float = 5,
) -> _Proxy:
    clock: Final = _Clock()
    released_slots: Final[list[str]] = []

    async def release_slot(logging_obj: LiteLLMLoggingObj) -> None:
        released_slots.append(logging_obj.litellm_call_id)

    biller: Final = OpenAIAgentsTurnBiller(
        get=api.get,
        sleep=clock.sleep,
        clock=clock,
        claims=TurnClaims(shared_store=lambda: None),
        release_request_slot=release_slot,
    )
    creator_table: Final = creators if creators is not None else _CreatorTable()
    run_table: Final = runs if runs is not None else _RunTable()
    watch_table: Final = watches if watches is not None else _WatchTable()
    rows: Final = _LoggedRows()
    return _Proxy(
        api=api,
        creators=creator_table,
        runs=run_table,
        watches=watch_table,
        rows=rows,
        biller=biller,
        logging=PassThroughEndpointLogging(
            log_dispatch=rows.log,
            agents_turn_biller=biller,
            agents_automation_creators=PrismaAgentsAutomationCreatorStore(
                table=lambda: creator_table if database else None, timeout_seconds=store_timeout_seconds
            ),
            agents_automation_runs=PrismaAgentsAutomationRunStore(
                table=lambda: run_table, timeout_seconds=store_timeout_seconds, now=lambda: SWEEP_TIME
            ),
            agents_automation_watches=PrismaAgentsAutomationWatchStore(table=lambda: watch_table, timeout_seconds=5),
            agents_api_get=api.get,
            key_lookup=key_lookup,
            clock=lambda: SWEEP_TIME,
            sleep=sleep,
            delete_billing_timeout_seconds=delete_billing_timeout_seconds,
            record_wait_seconds=record_wait_seconds,
        ),
        released_slots=released_slots,
        billing_tasks=[],
        sleeps=[],
    )


def _create_logging_obj(
    litellm_params: dict[str, object], litellm_call_id: str, start_time: datetime
) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start_time,
        litellm_call_id=litellm_call_id,
        function_id="1234",
    )
    logging_obj.update_environment_variables(
        model="unknown",
        user="unknown",
        optional_params={},
        litellm_params=litellm_params,
        call_type="pass_through_endpoint",
    )
    logging_obj.pre_call(input=[], api_key="", additional_args={"api_base": AUTOMATIONS_URL})
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    return logging_obj


async def _create_automation(
    proxy: _Proxy,
    target: Mapping[str, object] = NEW_SESSION_TARGET,
    url_route: str = AUTOMATIONS_URL,
    status_code: int = 200,
    response_body: Mapping[str, object] | None = None,
) -> None:
    await _relay(
        proxy,
        url_route,
        {"type": "once", "name": "qa-agents-automation", "target": dict(target)},
        dict(response_body) if response_body is not None else _automation(target),
        status_code=status_code,
    )


async def _relay(
    proxy: _Proxy,
    url_route: str,
    request_body: dict[str, object],
    body: dict[str, object],
    status_code: int = 200,
    litellm_call_id: str = CREATE_CALL_ID,
    start_time: datetime = CREATE_TIME,
    key_hash: str = CREATOR_KEY_HASH,
    team_id: str = CREATOR_TEAM_ID,
    method: str = "POST",
) -> None:
    litellm_params: Final[dict[str, object]] = {
        "metadata": {
            "user_api_key": key_hash,
            "user_api_key_hash": key_hash,
            "user_api_key_team_id": team_id,
        },
        "proxy_server_request": {"headers": {"x-pass-openai-project": CREATOR_PROJECT}},
    }
    await proxy.logging.pass_through_async_success_handler(
        httpx_response=httpx.Response(status_code, json=body, request=httpx.Request(method, url_route)),
        response_body=body,
        logging_obj=_create_logging_obj(litellm_params, litellm_call_id, start_time),
        url_route=url_route,
        result="",
        start_time=start_time,
        end_time=start_time,
        cache_hit=False,
        request_body=request_body,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url=url_route, request_body=request_body, request_method=method
        ),
        custom_llm_provider="openai",
        litellm_params=litellm_params,
    )


@pytest.mark.asyncio
async def test_a_scheduled_new_session_run_bills_its_turn_to_the_key_that_created_the_automation(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert list(billed) == ["ainv_new_1"]
    row: Final = billed["ainv_new_1"]
    assert row["api_key"] == CREATOR_KEY_HASH
    assert row["team_id"] == CREATOR_TEAM_ID
    assert row["model"] == AGENT_MODEL
    assert row["prompt_tokens"] == TURN_USAGE["input_tokens"]
    assert row["completion_tokens"] == TURN_USAGE["output_tokens"]
    assert row["spend"] == pytest.approx(_expected_cost(TURN_USAGE))
    assert row["spend"] > 0
    assert row["api_base"] == f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations/ainv_new_1"
    assert proxy.released_slots == [], "a run has no request whose parallel slot it could free"
    assert all(scope == {"openai-project": CREATOR_PROJECT} for scope in proxy.api.scopes), proxy.api.scopes
    assert proxy.creators.rows[AUTOMATION_ID].last_invocation_id == "ainv_new_1"


@pytest.mark.asyncio
async def test_an_existing_session_run_bills_its_own_turn_and_never_a_turn_a_user_message_started(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(
        _AgentsApi(
            {
                INVOCATIONS_URL: (
                    _page(_invocation("ainv_existing_1", EXISTING_SESSION_ID, target=EXISTING_SESSION_TARGET)),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 3, NOTICE_TURN_USAGE),
                        _turn("turn_user", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, USER_TURN_USAGE),
                        _turn("turn_before", EXISTING_SESSION_ID, RUN_CREATED_AT - 30, USER_TURN_USAGE),
                    ),
                ),
                _first_item_url(EXISTING_SESSION_ID, "turn_user"): (_page(_user_message("What changed?")),),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(REASONING_ITEM),),
                f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}": (_session(EXISTING_SESSION_ID),),
            }
        )
    )
    await _create_automation(proxy, target=EXISTING_SESSION_TARGET)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert list(billed) == ["ainv_existing_1"]
    assert billed["ainv_existing_1"]["total_tokens"] == NOTICE_TURN_USAGE["total_tokens"]
    assert billed["ainv_existing_1"]["spend"] == pytest.approx(_expected_cost(NOTICE_TURN_USAGE))
    assert _first_item_url(EXISTING_SESSION_ID, "turn_before") not in proxy.api.urls


@pytest.mark.asyncio
async def test_an_existing_session_run_waits_for_its_turns_first_item_instead_of_taking_a_later_turn(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(
        _AgentsApi(
            {
                INVOCATIONS_URL: (
                    _page(_invocation("ainv_existing_2", EXISTING_SESSION_ID, target=EXISTING_SESSION_TARGET)),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_later", EXISTING_SESSION_ID, RUN_CREATED_AT + 40, USER_TURN_USAGE),
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, NOTICE_TURN_USAGE),
                    ),
                ),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(), _page(REASONING_ITEM)),
                _first_item_url(EXISTING_SESSION_ID, "turn_later"): (_page(REASONING_ITEM),),
                f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}": (_session(EXISTING_SESSION_ID),),
            }
        )
    )
    await _create_automation(proxy, target=EXISTING_SESSION_TARGET)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_existing_2"]["total_tokens"] == NOTICE_TURN_USAGE["total_tokens"]
    assert _first_item_url(EXISTING_SESSION_ID, "turn_later") not in proxy.api.urls


@pytest.mark.asyncio
async def test_a_run_one_worker_billed_is_never_billed_again_by_another_worker(local_model_cost_map: None):
    replies: Final = _new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))
    first: Final = _proxy(_AgentsApi(replies))
    await _create_automation(first)
    stale_cursor: Final = first.creators.rows[AUTOMATION_ID]
    await first.sweep().sweep()
    _ = await first.billed()
    first.creators.rows[AUTOMATION_ID] = stale_cursor
    second: Final = _proxy(_AgentsApi(replies), creators=first.creators, runs=first.runs)

    await second.sweep(at=SWEEP_TIME + timedelta(minutes=10)).sweep()

    assert list(await first.billed()) == ["ainv_new_1"]
    assert await second.billed() == {}
    assert _turns_url(NEW_SESSION_ID) not in second.api.urls


@pytest.mark.asyncio
async def test_a_queued_run_holds_the_cursor_and_is_billed_once_delivered(local_model_cost_map: None):
    queued_page: Final = _page(
        _invocation("ainv_1", NEW_SESSION_ID), _invocation("ainv_2", None, status="queued"), _invocation("ainv_3", None)
    )
    delivered_page: Final = _page(_invocation("ainv_2", NEW_SESSION_ID), _invocation("ainv_3", NEW_SESSION_ID))
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies(()),
                INVOCATIONS_URL: (queued_page,),
                f"{INVOCATIONS_URL}&after=ainv_1": (delivered_page,),
                _turns_url(NEW_SESSION_ID): (
                    _page(
                        _turn("turn_new_3", NEW_SESSION_ID, RUN_CREATED_AT + 4, NOTICE_TURN_USAGE),
                        _turn("turn_new_2", NEW_SESSION_ID, RUN_CREATED_AT + 3, USER_TURN_USAGE),
                        _turn("turn_new", NEW_SESSION_ID, RUN_CREATED_AT + 2, TURN_USAGE),
                    ),
                ),
                _user_items_url(NEW_SESSION_ID, "turn_new_2"): (_page(_user_message(AUTOMATION_TEXT)),),
                _user_items_url(NEW_SESSION_ID, "turn_new_3"): (_page(_user_message(AUTOMATION_TEXT)),),
            }
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    after_first_sweep: Final = dict(await proxy.billed())
    cursor_after_first_sweep: Final = proxy.creators.rows[AUTOMATION_ID].last_invocation_id
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=5)).sweep()

    assert list(after_first_sweep) == ["ainv_1"]
    assert cursor_after_first_sweep == "ainv_1"
    assert sorted(await proxy.billed()) == ["ainv_1", "ainv_2", "ainv_3"]
    assert proxy.creators.rows[AUTOMATION_ID].last_invocation_id == "ainv_3"


@pytest.mark.asyncio
async def test_an_automation_deleted_through_the_proxy_stops_being_swept_at_once(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi({}))
    await _create_automation(proxy)

    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {},
        {"id": AUTOMATION_ID, "object": "agent.automation.deleted", "deleted": True},
        method="DELETE",
    )
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=2)).sweep()

    assert not [url for url in proxy.api.urls if "/invocations" in url]
    assert proxy.creators.rows == {}


@pytest.mark.asyncio
async def test_an_automation_openai_stops_finding_is_rechecked_hourly_and_retired_after_a_day(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi({INVOCATIONS_URL: (404, 404, _page(), 404, 404)}))
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    assert proxy.creators.rows[AUTOMATION_ID].missing_since == SWEEP_TIME
    assert proxy.creators.rows[AUTOMATION_ID].poll_lease_expires_at == SWEEP_TIME + timedelta(hours=1)

    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=30)).sweep()
    assert proxy.api.urls.count(INVOCATIONS_URL) == 1, "nothing is read again before the hourly recheck"

    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=1)).sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=2)).sweep()
    assert proxy.creators.rows[AUTOMATION_ID].missing_since is None, "a read that works again clears the mark"

    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=3)).sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=28)).sweep()
    assert proxy.creators.rows == {}


@pytest.mark.asyncio
async def test_an_automation_recorded_on_another_upstream_is_never_polled_with_the_proxys_key(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.sweep(api_base="https://openai-relay.example.com/").sweep()

    assert proxy.api.urls == []
    assert await proxy.billed() == {}


@pytest.mark.asyncio
async def test_a_run_whose_turn_never_shows_up_logs_no_row(local_model_cost_map: None):
    proxy: Final = _proxy(
        _AgentsApi(
            {
                INVOCATIONS_URL: (_page(_invocation("ainv_new_1", NEW_SESSION_ID)),),
                _turns_url(NEW_SESSION_ID): (_page(),),
                f"{UPSTREAM}/agents/sessions/{NEW_SESSION_ID}": (_session(NEW_SESSION_ID),),
            }
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert await proxy.billed() == {}
    assert proxy.api.urls.count(_turns_url(NEW_SESSION_ID)) > 1


@pytest.mark.asyncio
async def test_a_manual_run_is_billed_though_its_automation_was_changed_to_other_instructions_since(
    local_model_cost_map: None,
):
    changed_target: Final = {**NEW_SESSION_TARGET, "input": [_user_message("Reply with the number 9.")]}
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies((_invocation("ainv_manual_1", NEW_SESSION_ID, manual=True),)),
                f"{AUTOMATIONS_URL}/{AUTOMATION_ID}": (_automation(changed_target),),
            }
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["spend"] == pytest.approx(_expected_cost(TURN_USAGE))


@pytest.mark.asyncio
async def test_a_manual_run_on_an_existing_session_bills_its_own_turn_and_never_the_users(local_model_cost_map: None):
    proxy: Final = _proxy(
        _AgentsApi(
            {
                INVOCATIONS_URL: (
                    _page(_invocation("ainv_manual_1", EXISTING_SESSION_ID, manual=True, created_at=RUN_CREATED_AT)),
                ),
                f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}": (
                    _session(EXISTING_SESSION_ID, created_at=RUN_CREATED_AT - 600),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 3, NOTICE_TURN_USAGE),
                        _turn("turn_user", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, USER_TURN_USAGE),
                    ),
                ),
                _first_item_url(EXISTING_SESSION_ID, "turn_user"): (_page(_user_message("What is 2 + 2?")),),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(REASONING_ITEM),),
            }
        )
    )
    await _create_automation(proxy, target=EXISTING_SESSION_TARGET)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["spend"] == pytest.approx(_expected_cost(NOTICE_TURN_USAGE))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url_route", "status_code", "response_body"),
    [
        pytest.param(AUTOMATIONS_URL, 400, {"error": {"message": "invalid cron"}}, id="refused_create"),
        pytest.param(
            f"{UPSTREAM}/agents/sessions",
            200,
            {"id": "sess_0436722a831865a6", "object": "agent.session"},
            id="session_create",
        ),
        pytest.param(
            f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/pause", 200, _automation(NEW_SESSION_TARGET), id="pause_automation"
        ),
    ],
)
async def test_only_a_successful_automation_create_records_its_creator(
    local_model_cost_map: None, url_route: str, status_code: int, response_body: Mapping[str, object]
):
    proxy: Final = _proxy(_AgentsApi({}))

    await _create_automation(proxy, url_route=url_route, status_code=status_code, response_body=response_body)

    assert proxy.creators.rows == {}


@pytest.mark.asyncio
async def test_an_automation_run_row_never_frees_the_parallel_slot_a_live_request_of_its_creator_holds(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)
    await proxy.sweep().sweep()
    _ = await proxy.billed()
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: SWEEP_TIME
    )
    creator_key: Final = UserAPIKeyAuth(api_key=CREATOR_KEY_HASH, max_parallel_requests=1)
    await limiter.async_pre_call_hook(
        user_api_key_dict=creator_key, cache=DualCache(), data={"model": AGENT_MODEL}, call_type="pass_through_endpoint"
    )

    await limiter.async_log_success_event(dict(proxy.rows.callback_kwargs["ainv_new_1"]), None, SWEEP_TIME, SWEEP_TIME)

    with pytest.raises(ProxyRateLimitError):
        await limiter.async_pre_call_hook(
            user_api_key_dict=creator_key,
            cache=DualCache(),
            data={"model": AGENT_MODEL},
            call_type="pass_through_endpoint",
        )


@pytest.mark.asyncio
async def test_a_run_that_finished_just_before_its_automation_is_deleted_is_billed_before_the_delete_goes_out(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.logging.settle_before_delete("DELETE", f"{AUTOMATIONS_URL}/{AUTOMATION_ID}", {})
    row: Final = await proxy.row("ainv_new_1")

    assert row["api_key"] == CREATOR_KEY_HASH
    assert row["spend"] == pytest.approx(_expected_cost(TURN_USAGE))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "target_url"),
    [
        pytest.param("GET", f"{AUTOMATIONS_URL}/{AUTOMATION_ID}", id="read_automation"),
        pytest.param("DELETE", f"{SESSIONS_URL}/{NEW_SESSION_ID}", id="delete_session"),
        pytest.param("DELETE", f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations", id="delete_invocations"),
    ],
)
async def test_only_deleting_an_automation_bills_its_runs_first(
    local_model_cost_map: None, method: str, target_url: str
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.logging.settle_before_delete(method, target_url, {})

    assert proxy.api.urls == []


@pytest.mark.asyncio
async def test_a_run_still_queued_when_its_automation_is_deleted_is_waited_for_and_billed(local_model_cost_map: None):
    single_run_url: Final = f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations/ainv_new_1"
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies(()),
                INVOCATIONS_URL: (_page(_invocation("ainv_new_1", None, status="queued")),),
                single_run_url: (
                    _invocation("ainv_new_1", None, status="queued"),
                    _invocation("ainv_new_1", NEW_SESSION_ID),
                ),
            }
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().bill_before_delete(AUTOMATION_ID)
    billed: Final = await proxy.billed()

    assert list(billed) == ["ainv_new_1"]
    assert proxy.sleeps == [0.5, 1.0], "it waits only until the queued run is delivered"


@pytest.mark.asyncio
async def test_a_run_started_through_the_proxy_just_before_a_delete_is_billed_though_the_list_has_not_shown_it(
    local_model_cost_map: None,
):
    single_run_url: Final = f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations/ainv_manual_1"
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies(()),
                f"{AUTOMATIONS_URL}/{AUTOMATION_ID}": (_automation(NEW_SESSION_TARGET),),
                INVOCATIONS_URL: (_page(),),
                single_run_url: (
                    _invocation("ainv_manual_1", None, status="queued", manual=True),
                    _invocation("ainv_manual_1", NEW_SESSION_ID, manual=True),
                ),
            }
        )
    )
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
    )

    await proxy.sweep().bill_before_delete(AUTOMATION_ID)
    billed: Final = await proxy.billed()

    assert list(billed) == ["ainv_manual_1"]
    assert billed["ainv_manual_1"]["spend"] == pytest.approx(_expected_cost(TURN_USAGE))


@pytest.mark.asyncio
async def test_a_delete_with_no_run_in_flight_goes_out_without_waiting(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.sweep().bill_before_delete(AUTOMATION_ID)

    assert proxy.sleeps == []
    assert list(await proxy.billed()) == ["ainv_new_1"]


@pytest.mark.asyncio
async def test_a_run_of_a_key_regenerated_after_it_created_the_automation_bills_the_regenerated_key(
    local_model_cost_map: None,
):
    regenerated_key_hash: Final = hash_token("automation-creator-key-regenerated")
    keys: Final = _KeyTable(_KeyRow(token=CREATOR_KEY_HASH, key_id="key-automation-creator"))
    proxy: Final = _proxy(
        _AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))),
        key_lookup=KeyLookup(keys=lambda: keys, rotations=lambda: _RotationTable({})),
    )
    await _create_automation(proxy)
    keys.regenerate("key-automation-creator", regenerated_key_hash)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == regenerated_key_hash
    assert billed["ainv_new_1"]["team_id"] == CREATOR_TEAM_ID


@pytest.mark.asyncio
async def test_run_records_past_their_retention_are_dropped_by_the_sweep(local_model_cost_map: None):
    runs: Final = _RunTable()
    runs.rows["ainv_old"] = _RunRow(
        "ainv_old", AUTOMATION_ID, SWEEP_TIME - timedelta(days=9), SWEEP_TIME - timedelta(days=9)
    )
    runs.rows["ainv_recent"] = _RunRow("ainv_recent", AUTOMATION_ID, SWEEP_TIME, SWEEP_TIME - timedelta(days=1))
    proxy: Final = _proxy(_AgentsApi({}), runs=runs)

    await proxy.sweep().sweep()

    assert sorted(runs.rows) == ["ainv_recent"]


@pytest.mark.asyncio
async def test_an_automation_an_agent_creates_during_a_proxy_call_bills_its_runs_to_the_calling_key(
    local_model_cost_map: None,
):
    agent_with_automations_tool: Final = {
        "model": AGENT_MODEL,
        "service_tier": "auto",
        "tools": [{"type": "automations"}],
    }
    session: Final = {"id": EXISTING_SESSION_ID, "object": "agent.session", "agent": agent_with_automations_tool}
    call_text: Final = "Create a one-time automation on this session that replies tock in a minute."
    created_by_agent: Final = {
        **_automation(EXISTING_SESSION_TARGET),
        "id": AGENT_AUTOMATION_ID,
        "created_at": RUN_CREATED_AT - 55,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-336003ac"},
    }
    created_by_developer: Final = {**_automation(NEW_SESSION_TARGET), "created_at": RUN_CREATED_AT - 50}
    created_by_another_sessions_agent: Final = {
        **created_by_agent,
        "id": "auto_7a01c2d4e6f8a0b2",
        "created_by": {"type": "agent", "session_id": NEW_SESSION_ID, "tool_call_id": "exec-9b2d4f60"},
    }
    proxy: Final = _proxy(
        _AgentsApi(
            {
                f"{UPSTREAM}/agents/automations?order=desc&limit=100": (
                    _page(created_by_developer, created_by_another_sessions_agent, created_by_agent),
                ),
                f"{AUTOMATIONS_URL}/{AGENT_AUTOMATION_ID}/invocations?order=asc&limit=100": (
                    _page(_invocation("ainv_agent_1", EXISTING_SESSION_ID, target=EXISTING_SESSION_TARGET)),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, NOTICE_TURN_USAGE),
                        _turn("turn_call", EXISTING_SESSION_ID, RUN_CREATED_AT - 60, TURN_USAGE),
                    ),
                ),
                _user_items_url(EXISTING_SESSION_ID, "turn_call"): (_page(_user_message(call_text)),),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(REASONING_ITEM),),
                f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}": (session,),
            }
        )
    )

    await _relay(
        proxy,
        SESSIONS_URL,
        {"agent": agent_with_automations_tool, "environment": {"type": "none"}, "input": call_text},
        session,
        litellm_call_id="5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20",
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 62, tz=timezone.utc),
    )
    call_row: Final = await proxy.row("5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20")
    assert await proxy.creator_recorded(AGENT_AUTOMATION_ID), proxy.creators.rows
    assert sorted(proxy.creators.rows) == [AGENT_AUTOMATION_ID], "only the automation this call's agent created"
    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert call_row["total_tokens"] == TURN_USAGE["total_tokens"]
    assert list(billed) == ["ainv_agent_1"]
    assert billed["ainv_agent_1"]["api_key"] == CREATOR_KEY_HASH
    assert billed["ainv_agent_1"]["team_id"] == CREATOR_TEAM_ID
    assert billed["ainv_agent_1"]["spend"] == pytest.approx(_expected_cost(NOTICE_TURN_USAGE))
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=2)).sweep()
    assert proxy.watches.rows == {}, "a turn's automations are listed once more after OpenAI's list catches up"


@pytest.mark.asyncio
async def test_an_automation_runs_tokens_count_toward_its_creators_tpm_limit(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)
    await proxy.sweep().sweep()
    _ = await proxy.billed()
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: SWEEP_TIME
    )
    creator_key: Final = UserAPIKeyAuth(api_key=CREATOR_KEY_HASH, tpm_limit=TURN_USAGE["total_tokens"])

    await limiter.async_log_success_event(dict(proxy.rows.callback_kwargs["ainv_new_1"]), None, SWEEP_TIME, SWEEP_TIME)

    with pytest.raises(ProxyRateLimitError):
        await limiter.async_pre_call_hook(
            user_api_key_dict=creator_key,
            cache=DualCache(),
            data={"model": AGENT_MODEL},
            call_type="pass_through_endpoint",
        )


@pytest.mark.asyncio
async def test_a_key_regenerated_twice_resolves_to_its_newest_hash_and_a_rotation_loop_stops():
    first, second, third = (hash_token(f"rotated-key-{n}") for n in range(3))
    chain: Final = _RotationTable({first: second, second: third})
    loop: Final = _RotationTable({first: second, second: first})

    no_key_rows: Final = _KeyTable()

    assert await KeyLookup(keys=lambda: no_key_rows, rotations=lambda: chain).current_hash(first, None) == third
    assert await KeyLookup(keys=lambda: no_key_rows, rotations=lambda: chain).current_hash(third, None) == third
    assert await KeyLookup(keys=lambda: no_key_rows, rotations=lambda: loop).current_hash(first, None) in (
        first,
        second,
    )


def _manual_run_replies(invocation_id: str) -> dict[str, Sequence[_Reply]]:
    return {
        **_new_session_run_replies((_invocation(invocation_id, NEW_SESSION_ID, manual=True),)),
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}": (_automation(NEW_SESSION_TARGET),),
    }


@pytest.mark.asyncio
async def test_a_run_another_key_starts_through_the_proxy_bills_that_key_and_never_the_creator(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_manual_run_replies("ainv_manual_1")))
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert list(billed) == ["ainv_manual_1"]
    assert billed["ainv_manual_1"]["api_key"] == OTHER_KEY_HASH
    assert billed["ainv_manual_1"]["team_id"] == OTHER_TEAM_ID
    assert billed["ainv_manual_1"]["spend"] == pytest.approx(_expected_cost(TURN_USAGE))


@pytest.mark.asyncio
async def test_a_manual_run_started_outside_the_proxy_bills_the_creator(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi(_manual_run_replies("ainv_manual_1")))
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["api_key"] == CREATOR_KEY_HASH


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change_path", "pays"),
    [
        pytest.param("", OTHER_KEY_HASH, id="update"),
        pytest.param("/resume", OTHER_KEY_HASH, id="resume"),
        pytest.param("/pause", CREATOR_KEY_HASH, id="pause"),
    ],
)
async def test_a_key_that_updates_or_resumes_an_automation_pays_for_its_later_scheduled_runs(
    local_model_cost_map: None, change_path: str, pays: str
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}{change_path}",
        {"expression": "* * * * *"},
        _automation(NEW_SESSION_TARGET),
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 30, tz=timezone.utc),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == pays


@pytest.mark.asyncio
async def test_a_run_whose_billing_is_cancelled_after_its_claim_is_billed_by_the_next_sweep(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    async def cancelled(
        creator: AgentsAutomationCreator, turn_start: AgentsTurnStart, run: AgentsAutomationRun
    ) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await replace(proxy.sweep(), bill=cancelled).sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=5)).sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]


@pytest.mark.asyncio
async def test_a_failed_run_that_reached_its_session_bills_the_turn_it_used(local_model_cost_map: None):
    proxy: Final = _proxy(
        _AgentsApi(_new_session_run_replies((_invocation("ainv_failed_1", NEW_SESSION_ID, status="failed"),)))
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_failed_1"]["spend"] == pytest.approx(_expected_cost(TURN_USAGE))


@pytest.mark.asyncio
@pytest.mark.parametrize(("automation_type", "rests"), [("once", True), ("periodic", False)])
async def test_only_a_one_time_automation_whose_scheduled_run_is_billed_is_swept_once_a_day(
    local_model_cost_map: None, automation_type: str, rests: bool
):
    run: Final = _invocation("ainv_new_1", NEW_SESSION_ID)
    source: Final = run["source"]
    assert isinstance(source, dict)
    proxy: Final = _proxy(
        _AgentsApi(
            _new_session_run_replies(
                ({**run, "source": {**source, "automation": {**source["automation"], "type": automation_type}}},)
            )
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert proxy.creators.rows[AUTOMATION_ID].poll_lease_expires_at == (
        SWEEP_TIME + timedelta(days=1) if rests else SWEEP_TIME + timedelta(seconds=50)
    )


@pytest.mark.asyncio
async def test_a_finished_one_time_automation_keeps_resting_until_a_run_now_through_the_proxy_wakes_it(
    local_model_cost_map: None,
):
    after_first_run: Final = f"{INVOCATIONS_URL}&after=ainv_new_1"
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),)),
                f"{AUTOMATIONS_URL}/{AUTOMATION_ID}": (_automation(NEW_SESSION_TARGET),),
                _turns_url(MANUAL_SESSION_ID): (
                    _page(_turn("turn_manual", MANUAL_SESSION_ID, RUN_CREATED_AT + 90_002, NOTICE_TURN_USAGE)),
                ),
                f"{UPSTREAM}/agents/sessions/{MANUAL_SESSION_ID}": (
                    _session(MANUAL_SESSION_ID, created_at=RUN_CREATED_AT + 90_001),
                ),
                after_first_run: (
                    _page(),
                    _page(
                        _invocation("ainv_manual_1", MANUAL_SESSION_ID, manual=True, created_at=RUN_CREATED_AT + 90_000)
                    ),
                ),
            }
        )
    )
    await _create_automation(proxy)
    await proxy.sweep().sweep()
    _ = await proxy.billed()
    list_reads_after_first_sweep: Final = proxy.api.urls.count(after_first_run)

    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=2)).sweep()
    assert proxy.api.urls.count(after_first_run) == list_reads_after_first_sweep == 0

    day_later: Final = SWEEP_TIME + timedelta(hours=25)
    await proxy.sweep(at=day_later).sweep()
    assert proxy.api.urls.count(after_first_run) == 1
    assert proxy.creators.rows[AUTOMATION_ID].poll_lease_expires_at == day_later + timedelta(days=1)

    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
    )
    await proxy.sweep(at=day_later + timedelta(minutes=1)).sweep()

    assert sorted(await proxy.billed()) == ["ainv_manual_1", "ainv_new_1"]


@pytest.mark.asyncio
async def test_an_automation_an_agent_creates_while_the_proxy_restarts_mid_turn_is_billed_after_the_restart(
    local_model_cost_map: None,
):
    agent_with_automations_tool: Final = {
        "model": AGENT_MODEL,
        "service_tier": "auto",
        "tools": [{"type": "automations"}],
    }
    session: Final = {"id": EXISTING_SESSION_ID, "object": "agent.session", "agent": agent_with_automations_tool}
    call_text: Final = "Write a long story, then create an automation on this session that replies tock every minute."
    created_by_agent: Final = {
        **_automation(EXISTING_SESSION_TARGET),
        "id": AGENT_AUTOMATION_ID,
        "created_at": RUN_CREATED_AT - 55,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-336003ac"},
    }
    session_url: Final = f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}"
    before_restart: Final = _proxy(
        _AgentsApi(
            {
                session_url: (session,),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(_turn("turn_call", EXISTING_SESSION_ID, RUN_CREATED_AT - 60, None)),
                ),
            }
        )
    )
    await _relay(
        before_restart,
        SESSIONS_URL,
        {"agent": agent_with_automations_tool, "environment": {"type": "none"}, "input": call_text},
        session,
        litellm_call_id="5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20",
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 62, tz=timezone.utc),
    )
    for _ in range(6000):
        if before_restart.watches.rows:
            break
        await asyncio.sleep(0.01)
    await before_restart.biller.drain(0)
    assert before_restart.creators.rows == {}

    after_restart: Final = _proxy(
        _AgentsApi(
            {
                f"{UPSTREAM}/agents/automations?order=desc&limit=100": (_page(created_by_agent),),
                f"{AUTOMATIONS_URL}/{AGENT_AUTOMATION_ID}/invocations?order=asc&limit=100": (
                    _page(_invocation("ainv_agent_1", EXISTING_SESSION_ID, target=EXISTING_SESSION_TARGET)),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, NOTICE_TURN_USAGE),
                        _turn("turn_call", EXISTING_SESSION_ID, RUN_CREATED_AT - 60, TURN_USAGE),
                    ),
                ),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(REASONING_ITEM),),
                session_url: (session,),
            }
        ),
        creators=before_restart.creators,
        runs=before_restart.runs,
        watches=before_restart.watches,
    )
    turn_poll_over: Final = datetime.fromtimestamp(RUN_CREATED_AT + 3600, tz=timezone.utc)
    await after_restart.sweep(at=turn_poll_over).sweep()
    await after_restart.sweep(at=turn_poll_over + timedelta(minutes=1)).sweep()
    billed: Final = await after_restart.billed()

    assert sorted(after_restart.creators.rows) == [AGENT_AUTOMATION_ID]
    assert f"{EXISTING_SESSION_ID}:5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20" not in after_restart.watches.rows
    assert list(billed) == ["ainv_agent_1"]
    assert billed["ainv_agent_1"]["api_key"] == CREATOR_KEY_HASH
    assert billed["ainv_agent_1"]["team_id"] == CREATOR_TEAM_ID


QUEUE_FRONT: Final = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
UNREADABLE_CONTEXT: Final = {"written_by": "a newer proxy version"}


@pytest.mark.asyncio
async def test_rows_the_sweep_cannot_use_never_keep_a_due_automation_from_being_billed(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)
    readable_context: Final = proxy.creators.rows[AUTOMATION_ID].create_context
    proxy.creators.rows.update(
        {
            f"auto_unreadable_{n}": _CreatorRow(
                automation_id=f"auto_unreadable_{n}",
                upstream_url=UPSTREAM,
                upstream_origin="https://api.openai.com:443",
                create_context=UNREADABLE_CONTEXT,
                last_invocation_id=None,
                poll_lease_expires_at=QUEUE_FRONT,
            )
            for n in range(100)
        }
    )
    proxy.creators.rows.update(
        {
            f"auto_eu_{n}": _CreatorRow(
                automation_id=f"auto_eu_{n}",
                upstream_url="https://eu.api.openai.com/v1",
                upstream_origin="https://eu.api.openai.com:443",
                create_context=readable_context,
                last_invocation_id=None,
                poll_lease_expires_at=QUEUE_FRONT,
            )
            for n in range(100)
        }
    )

    await proxy.sweep().sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]
    assert {proxy.creators.rows[f"auto_unreadable_{n}"].poll_lease_expires_at for n in range(100)} == {
        SWEEP_TIME + timedelta(hours=1)
    }
    assert {proxy.creators.rows[f"auto_eu_{n}"].poll_lease_expires_at for n in range(100)} == {QUEUE_FRONT}
    assert not any("eu.api.openai.com" in url for url in proxy.api.urls)


@pytest.mark.asyncio
async def test_unreadable_watches_never_keep_a_restarted_turns_automations_from_being_recorded(
    local_model_cost_map: None,
):
    created_by_agent: Final = {
        **_automation(EXISTING_SESSION_TARGET),
        "id": AGENT_AUTOMATION_ID,
        "created_at": RUN_CREATED_AT - 55,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-336003ac"},
    }
    proxy: Final = _proxy(
        _AgentsApi({f"{UPSTREAM}/agents/automations?order=desc&limit=100": (_page(created_by_agent),)})
    )
    await _create_automation(proxy)
    payer: Final = AgentsAutomationPayer.model_validate(proxy.creators.rows[AUTOMATION_ID].create_context)
    proxy.watches.rows.update(
        {
            f"sess_unreadable_{n}:call": _WatchRow(
                watch_id=f"sess_unreadable_{n}:call",
                session_id=f"sess_unreadable_{n}",
                upstream_url=UPSTREAM,
                upstream_origin="https://api.openai.com:443",
                create_context=UNREADABLE_CONTEXT,
                created_from=RUN_CREATED_AT - 62,
                created_before=RUN_CREATED_AT + 3538,
                sweep_lease_expires_at=QUEUE_FRONT,
            )
            for n in range(100)
        }
    )
    await proxy.logging.agents_automation_watches.watch(
        AgentsAutomationWatch(
            watch_id=f"{EXISTING_SESSION_ID}:call",
            session_id=EXISTING_SESSION_ID,
            upstream_url=UPSTREAM,
            payer=payer,
            created_from=RUN_CREATED_AT - 62,
            created_before=RUN_CREATED_AT + 3538,
        ),
        sweep_after=QUEUE_FRONT + timedelta(minutes=1),
    )

    await proxy.sweep().sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=1)).sweep()

    assert AGENT_AUTOMATION_ID in proxy.creators.rows
    assert sorted(proxy.watches.rows) == sorted(f"sess_unreadable_{n}:call" for n in range(100))
    assert {row.sweep_lease_expires_at for row in proxy.watches.rows.values()} == {SWEEP_TIME + timedelta(hours=1)}


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True], ids=["scheduled_run", "run_started_outside_the_proxy"])
async def test_a_run_that_happened_before_another_key_updated_the_automation_bills_the_key_that_held_it(
    local_model_cost_map: None, manual: bool
):
    replies: Final = (
        _manual_run_replies("ainv_new_1")
        if manual
        else _new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))
    )
    proxy: Final = _proxy(_AgentsApi(replies))
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {"name": "renamed"},
        _automation(NEW_SESSION_TARGET),
        start_time=datetime.fromtimestamp(RUN_CREATED_AT + 5, tz=timezone.utc),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == CREATOR_KEY_HASH
    assert billed["ainv_new_1"]["team_id"] == CREATOR_TEAM_ID


@pytest.mark.asyncio
async def test_an_automation_missing_from_openais_list_when_its_turn_settles_is_recorded_once_the_list_catches_up(
    local_model_cost_map: None,
):
    agent_with_automations_tool: Final = {
        "model": AGENT_MODEL,
        "service_tier": "auto",
        "tools": [{"type": "automations"}],
    }
    session: Final = {"id": EXISTING_SESSION_ID, "object": "agent.session", "agent": agent_with_automations_tool}
    call_text: Final = "Create an automation on this session that replies tock every minute."
    automations_list: Final = f"{UPSTREAM}/agents/automations?order=desc&limit=100"
    created_by_agent: Final = {
        **_automation(EXISTING_SESSION_TARGET),
        "id": AGENT_AUTOMATION_ID,
        "created_at": RUN_CREATED_AT - 55,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-336003ac"},
    }
    proxy: Final = _proxy(
        _AgentsApi(
            {
                automations_list: (_page(), _page(created_by_agent)),
                f"{AUTOMATIONS_URL}/{AGENT_AUTOMATION_ID}/invocations?order=asc&limit=100": (
                    _page(_invocation("ainv_agent_1", EXISTING_SESSION_ID, target=EXISTING_SESSION_TARGET)),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_notice", EXISTING_SESSION_ID, RUN_CREATED_AT + 1, NOTICE_TURN_USAGE),
                        _turn("turn_call", EXISTING_SESSION_ID, RUN_CREATED_AT - 60, TURN_USAGE),
                    ),
                ),
                _user_items_url(EXISTING_SESSION_ID, "turn_call"): (_page(_user_message(call_text)),),
                _first_item_url(EXISTING_SESSION_ID, "turn_notice"): (_page(REASONING_ITEM),),
                f"{UPSTREAM}/agents/sessions/{EXISTING_SESSION_ID}": (session,),
            }
        )
    )
    await _relay(
        proxy,
        SESSIONS_URL,
        {"agent": agent_with_automations_tool, "environment": {"type": "none"}, "input": call_text},
        session,
        litellm_call_id="5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20",
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 62, tz=timezone.utc),
    )
    _ = await proxy.row("5f1c3a7e-2b4d-4c6e-8a0f-1d3b5c7e9a20")
    recheck_at: Final = SWEEP_TIME + timedelta(seconds=60)
    for _ in range(6000):
        if any(watch.sweep_lease_expires_at == recheck_at for watch in proxy.watches.rows.values()):
            break
        await asyncio.sleep(0.01)
    assert automations_list in proxy.api.urls
    assert proxy.creators.rows == {}

    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=2)).sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=3)).sweep()
    billed: Final = await proxy.billed()

    assert sorted(proxy.creators.rows) == [AGENT_AUTOMATION_ID]
    assert billed["ainv_agent_1"]["api_key"] == CREATOR_KEY_HASH


@pytest.mark.asyncio
async def test_an_automation_recorded_on_another_upstream_is_never_read_with_the_proxys_key_before_a_delete(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)

    await proxy.sweep(api_base="https://openai-relay.example.com/").bill_before_delete(AUTOMATION_ID)

    assert proxy.api.urls == []


@pytest.mark.asyncio
async def test_a_manual_run_whose_session_is_gone_bills_nothing_and_never_holds_up_later_runs(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(
        _AgentsApi({INVOCATIONS_URL: (_page(_invocation("ainv_manual_1", "sess_0d1e2f3a4b5c6d7e", manual=True)),)})
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert await proxy.billed() == {}
    assert proxy.creators.rows[AUTOMATION_ID].last_invocation_id == "ainv_manual_1"


@pytest.mark.asyncio
async def test_a_key_that_keeps_updating_its_own_automation_keeps_paying_and_adds_no_payer_history(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _create_automation(proxy)
    for minute in range(3):
        await _relay(
            proxy,
            f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
            {"name": f"renamed {minute}"},
            _automation(NEW_SESSION_TARGET),
            start_time=datetime.fromtimestamp(RUN_CREATED_AT - 300 + minute * 60, tz=timezone.utc),
        )

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == CREATOR_KEY_HASH
    assert proxy.creators.rows[AUTOMATION_ID].earlier_payers == []


@pytest.mark.asyncio
async def test_a_one_time_automation_is_not_polled_before_its_run_time_unless_a_run_now_wakes_it(
    local_model_cost_map: None,
):
    run_at: Final = RUN_CREATED_AT + 2 * 24 * 60 * 60
    proxy: Final = _proxy(
        _AgentsApi(
            {
                **_new_session_run_replies((_invocation("ainv_manual_1", NEW_SESSION_ID, manual=True),)),
                f"{AUTOMATIONS_URL}/{AUTOMATION_ID}": (_automation(NEW_SESSION_TARGET),),
            }
        )
    )
    await _create_automation(proxy, response_body={**_automation(NEW_SESSION_TARGET), "run_at": run_at})

    await proxy.sweep().sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=1)).sweep()
    assert INVOCATIONS_URL not in proxy.api.urls
    assert proxy.creators.rows[AUTOMATION_ID].poll_lease_expires_at == datetime.fromtimestamp(run_at, tz=timezone.utc)

    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
    )
    await proxy.sweep(at=SWEEP_TIME + timedelta(hours=1, minutes=1)).sweep()

    assert list(await proxy.billed()) == ["ainv_manual_1"]


@pytest.mark.asyncio
async def test_a_manual_run_with_no_record_of_who_started_it_waits_one_sweep_before_billing_the_holder(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_manual_run_replies("ainv_manual_1")))
    await _create_automation(proxy)

    await proxy.sweep(at=datetime.fromtimestamp(RUN_CREATED_AT + 10, tz=timezone.utc)).sweep()
    assert proxy.runs.rows == {}, "a run now through the proxy records its key within milliseconds, so wait for it"

    await proxy.sweep(at=datetime.fromtimestamp(RUN_CREATED_AT + 90, tz=timezone.utc)).sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["api_key"] == CREATOR_KEY_HASH


class _BothReadFirstCreatorTable(_CreatorTable):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0
        self.both_read: Final = asyncio.Event()

    async def find_unique(self, *, where: Mapping[str, str]) -> _CreatorRow | None:
        row: Final = self.rows.get(where["automation_id"])
        self.reads += 1
        if self.reads >= 2:
            self.both_read.set()
        await self.both_read.wait()
        return row


@pytest.mark.asyncio
async def test_two_keys_updating_an_automation_at_once_both_stay_in_its_payer_history(local_model_cost_map: None):
    third_key_hash: Final = hash_token("a-third-teams-key")
    creators: Final = _BothReadFirstCreatorTable()
    proxy: Final = _proxy(_AgentsApi({}), creators=creators)
    await _create_automation(proxy)
    creators.reads = 0
    payer: Final = AgentsAutomationPayer.model_validate(creators.rows[AUTOMATION_ID].create_context)
    store: Final = proxy.logging.agents_automation_creators

    def keyed(key_hash: str) -> AgentsAutomationPayer:
        metadata: Final = {**payer.context.metadata, "user_api_key": key_hash, "user_api_key_hash": key_hash}
        return payer.model_copy(update={"context": payer.context.model_copy(update={"metadata": metadata})})

    await asyncio.gather(
        store.reassign(AUTOMATION_ID, UPSTREAM, keyed(OTHER_KEY_HASH), RUN_CREATED_AT + 60, SWEEP_TIME),
        store.reassign(AUTOMATION_ID, UPSTREAM, keyed(third_key_hash), RUN_CREATED_AT + 61, SWEEP_TIME),
    )

    automation: Final = await store.find(AUTOMATION_ID)
    assert automation is not None
    earlier_keys: Final = [
        earlier.payer.context.metadata["user_api_key"] for earlier in automation.creator.earlier_payers
    ]
    assert len(earlier_keys) == 2
    assert {*earlier_keys, automation.creator.context.metadata["user_api_key"]} == {
        CREATOR_KEY_HASH,
        OTHER_KEY_HASH,
        third_key_hash,
    }


class _FailingFirstCreatorTable(_CreatorTable):
    def __init__(self) -> None:
        super().__init__()
        self.failures_left = 1

    async def create(self, *, data: Mapping[str, object]) -> _CreatorRow:
        if self.failures_left > 0:
            self.failures_left -= 1
            raise ConnectionError("database unavailable")
        return await super().create(data=data)


class _HeldSleeps:
    def __init__(self) -> None:
        self.held: Final[list[asyncio.Event]] = []

    async def sleep(self, _: float) -> None:
        released: Final = asyncio.Event()
        self.held.append(released)
        await released.wait()


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the condition never held")


ONE_TIME_RUN_AT: Final = RUN_CREATED_AT + 2 * 24 * 60 * 60


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_now_meanwhile", "first_sweep_at"),
    [
        pytest.param(False, datetime.fromtimestamp(ONE_TIME_RUN_AT, tz=timezone.utc), id="no_run_now"),
        pytest.param(True, SWEEP_NOW_LEASE, id="run_now_through_the_proxy"),
    ],
)
async def test_an_automation_whose_creator_could_not_be_recorded_at_create_is_recorded_by_a_retry(
    local_model_cost_map: None, run_now_meanwhile: bool, first_sweep_at: datetime
):
    creators: Final = _FailingFirstCreatorTable()
    sleeps: Final = _HeldSleeps()
    proxy: Final = _proxy(_AgentsApi({}), creators=creators, sleep=sleeps.sleep)

    await _create_automation(proxy, response_body={**_automation(NEW_SESSION_TARGET), "run_at": ONE_TIME_RUN_AT})
    if run_now_meanwhile:
        await _relay(
            proxy,
            f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
            {},
            _invocation("ainv_manual_1", None, status="queued", manual=True),
        )
    assert creators.rows == {}
    await _until(lambda: len(sleeps.held) == 1)
    sleeps.held[0].set()
    await _until(lambda: AUTOMATION_ID in creators.rows)

    assert creators.rows[AUTOMATION_ID].poll_lease_expires_at == first_sweep_at


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changed_at", "pays"),
    [
        pytest.param(RUN_CREATED_AT - 30, OTHER_KEY_HASH, id="run_after_the_change"),
        pytest.param(RUN_CREATED_AT + 5, CREATOR_KEY_HASH, id="run_before_the_change"),
    ],
)
async def test_a_change_made_before_the_creator_is_recorded_bills_each_run_to_the_key_that_held_it_then(
    local_model_cost_map: None, changed_at: int, pays: str
):
    creators: Final = _FailingFirstCreatorTable()
    sleeps: Final = _HeldSleeps()
    proxy: Final = _proxy(
        _AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))),
        creators=creators,
        sleep=sleeps.sleep,
    )
    await _create_automation(proxy)
    for changed_again_after in (0, 10):
        await _relay(
            proxy,
            f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
            {"expression": "* * * * *"},
            _automation(NEW_SESSION_TARGET),
            start_time=datetime.fromtimestamp(changed_at + changed_again_after, tz=timezone.utc),
            key_hash=OTHER_KEY_HASH,
            team_id=OTHER_TEAM_ID,
        )
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
    )

    await proxy.sweep().sweep()
    assert await proxy.billed() == {}, "no run is billed while the key that held the automation first is unknown"

    await _until(lambda: len(sleeps.held) == 1)
    sleeps.held[0].set()
    await _until(lambda: creators.rows[AUTOMATION_ID].creator_unknown_before is None)
    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == pays


@pytest.mark.asyncio
async def test_an_automation_changed_through_the_proxy_whose_creator_is_never_recorded_is_forgotten_unbilled(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {"expression": "* * * * *"},
        _automation(NEW_SESSION_TARGET),
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 30, tz=timezone.utc),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )

    await proxy.sweep().sweep()
    await proxy.sweep(at=SWEEP_TIME + timedelta(days=1)).sweep()

    assert await proxy.billed() == {}
    assert AUTOMATION_ID not in proxy.creators.rows


@pytest.mark.asyncio
async def test_no_run_is_billed_while_the_key_that_first_held_an_automation_is_unknown(local_model_cost_map: None):
    proxy: Final = _proxy(_AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))))
    for changed_at in (RUN_CREATED_AT - 30, RUN_CREATED_AT - 20):
        await _relay(
            proxy,
            f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
            {"expression": "* * * * *"},
            _automation(NEW_SESSION_TARGET),
            start_time=datetime.fromtimestamp(changed_at, tz=timezone.utc),
            key_hash=OTHER_KEY_HASH,
            team_id=OTHER_TEAM_ID,
        )
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
    )

    await proxy.sweep().sweep()
    await proxy.logging.settle_before_delete("DELETE", f"{AUTOMATIONS_URL}/{AUTOMATION_ID}", {})

    assert await proxy.billed() == {}
    assert all(run.claimed_at is None for run in proxy.runs.rows.values())


@pytest.mark.asyncio
async def test_a_proxy_with_no_database_schedules_no_retry_for_automations_it_cannot_record(
    local_model_cost_map: None,
):
    sleeps: Final = _HeldSleeps()
    proxy: Final = _proxy(_AgentsApi({}), sleep=sleeps.sleep, database=False)

    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {"expression": "* * * * *"},
        _automation(NEW_SESSION_TARGET),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )
    await asyncio.sleep(0.05)

    assert sleeps.held == []


class _HangingRunListApi(_AgentsApi):
    async def get(self, base_url: str, path: str, scope_headers: Mapping[str, str]) -> httpx.Response:
        if "/invocations" in path:
            await asyncio.Event().wait()
        return await super().get(base_url, path, scope_headers)


@pytest.mark.asyncio
async def test_a_delete_goes_out_within_its_billing_cap_when_openai_never_lists_the_runs(local_model_cost_map: None):
    proxy: Final = _proxy(
        _HangingRunListApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))),
        delete_billing_timeout_seconds=0.05,
    )
    await _create_automation(proxy)

    await asyncio.wait_for(
        proxy.logging.settle_before_delete("DELETE", f"{AUTOMATIONS_URL}/{AUTOMATION_ID}", {}), timeout=5
    )

    assert all(run.claimed_at is None for run in proxy.runs.rows.values())


class _HangingCreatorTable(_CreatorTable):
    def __init__(self) -> None:
        super().__init__()
        self.answer: Final = asyncio.Event()

    async def create(self, *, data: Mapping[str, object]) -> _CreatorRow:
        await self.answer.wait()
        return await super().create(data=data)


@pytest.mark.asyncio
async def test_a_hanging_database_holds_an_automation_create_only_up_to_its_cap_and_the_record_still_lands(
    local_model_cost_map: None,
):
    creators: Final = _HangingCreatorTable()
    proxy: Final = _proxy(_AgentsApi({}), creators=creators, record_wait_seconds=0.05)

    await asyncio.wait_for(_create_automation(proxy), timeout=5)
    assert creators.rows == {}
    creators.answer.set()

    await _until(lambda: AUTOMATION_ID in creators.rows)


class _SlowRunTable(_RunTable):
    def __init__(self, slow_field: str) -> None:
        super().__init__()
        self.slow_field: Final = slow_field
        self.answer: Final = asyncio.Event()

    async def create(self, *, data: Mapping[str, object]) -> _RunRow:
        if not self.answer.is_set() and data.get(self.slow_field) is not None:
            await self.answer.wait()
        return await super().create(data=data)


@pytest.mark.asyncio
async def test_a_run_now_whose_record_answers_after_the_database_limit_still_bills_the_key_that_sent_it(
    local_model_cost_map: None,
):
    runs: Final = _SlowRunTable("invoked_by")
    proxy: Final = _proxy(_AgentsApi(_manual_run_replies("ainv_manual_1")), runs=runs, store_timeout_seconds=0.05)
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )
    runs.answer.set()
    await _until(lambda: "ainv_manual_1" in runs.rows)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["api_key"] == OTHER_KEY_HASH


@pytest.mark.asyncio
async def test_a_run_claim_that_lands_after_the_database_limit_is_released_and_billed_once_by_the_next_sweep(
    local_model_cost_map: None,
):
    runs: Final = _SlowRunTable("claimed_at")
    proxy: Final = _proxy(
        _AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))),
        runs=runs,
        store_timeout_seconds=0.05,
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()
    assert await proxy.billed() == {}
    runs.answer.set()
    await _until(lambda: "ainv_new_1" in runs.rows and runs.rows["ainv_new_1"].claimed_at is None)
    await proxy.sweep(at=SWEEP_TIME + timedelta(minutes=2)).sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]


class _SlowDeleteCreatorTable(_CreatorTable):
    def __init__(self) -> None:
        super().__init__()
        self.answer: Final = asyncio.Event()

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        await self.answer.wait()
        return await super().delete_many(where=where)


@pytest.mark.asyncio
async def test_a_delete_answers_without_waiting_for_its_creator_record_to_be_forgotten(local_model_cost_map: None):
    creators: Final = _SlowDeleteCreatorTable()
    proxy: Final = _proxy(_AgentsApi({}), creators=creators, record_wait_seconds=5)
    await _create_automation(proxy)

    started: Final = time.monotonic()
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {},
        {"id": AUTOMATION_ID, "object": "agent.automation.deleted", "deleted": True},
        method="DELETE",
    )
    answered_after: Final = time.monotonic() - started
    creators.answer.set()
    await _until(lambda: AUTOMATION_ID not in creators.rows)

    assert answered_after < 1, "the delete waited on removing the creator row"


class _FailingFirstRunRecordTable(_RunTable):
    def __init__(self) -> None:
        super().__init__()
        self.failures_left = 1

    async def create(self, *, data: Mapping[str, object]) -> _RunRow:
        if self.failures_left > 0 and data.get("invoked_by") is not None:
            self.failures_left -= 1
            raise ConnectionError("database unavailable")
        return await super().create(data=data)


@pytest.mark.asyncio
async def test_a_run_now_whose_record_fails_once_is_retried_and_bills_the_key_that_sent_it(
    local_model_cost_map: None,
):
    runs: Final = _FailingFirstRunRecordTable()
    proxy: Final = _proxy(_AgentsApi(_manual_run_replies("ainv_manual_1")), runs=runs)
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}/invocations",
        {},
        _invocation("ainv_manual_1", None, status="queued", manual=True),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )
    await _until(lambda: "ainv_manual_1" in runs.rows)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_manual_1"]["api_key"] == OTHER_KEY_HASH


class _FailingFirstUpdateCreatorTable(_CreatorTable):
    def __init__(self) -> None:
        super().__init__()
        self.failures_left = 1

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, object]) -> int:
        if "create_context" in data and self.failures_left > 0:
            self.failures_left -= 1
            raise ConnectionError("database unavailable")
        return await super().update_many(data=data, where=where)


@pytest.mark.asyncio
async def test_a_payer_change_whose_write_fails_once_is_retried(local_model_cost_map: None):
    creators: Final = _FailingFirstUpdateCreatorTable()
    proxy: Final = _proxy(
        _AgentsApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),))), creators=creators
    )
    await _create_automation(proxy)
    await _relay(
        proxy,
        f"{AUTOMATIONS_URL}/{AUTOMATION_ID}",
        {"expression": "* * * * *"},
        _automation(NEW_SESSION_TARGET),
        start_time=datetime.fromtimestamp(RUN_CREATED_AT - 30, tz=timezone.utc),
        key_hash=OTHER_KEY_HASH,
        team_id=OTHER_TEAM_ID,
    )
    await _until(lambda: creators.rows[AUTOMATION_ID].payer_version > 0)

    await proxy.sweep().sweep()
    billed: Final = await proxy.billed()

    assert billed["ainv_new_1"]["api_key"] == OTHER_KEY_HASH


@pytest.mark.asyncio
async def test_a_run_queued_at_openai_for_over_an_hour_stops_holding_back_the_runs_after_it(
    local_model_cost_map: None,
):
    proxy: Final = _proxy(
        _AgentsApi(
            _new_session_run_replies(
                (
                    _invocation("ainv_stuck", None, status="queued", created_at=RUN_CREATED_AT - 2 * 60 * 60),
                    _invocation("ainv_new_1", NEW_SESSION_ID),
                )
            )
        )
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]
    assert proxy.creators.rows[AUTOMATION_ID].last_invocation_id == "ainv_new_1"


@pytest.mark.asyncio
async def test_a_watched_turns_automations_stop_at_the_next_turn_so_a_later_keys_automation_is_not_its(
    local_model_cost_map: None,
):
    created_in_watched_turn: Final = {
        **_automation(EXISTING_SESSION_TARGET),
        "id": AGENT_AUTOMATION_ID,
        "created_at": RUN_CREATED_AT - 55,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-336003ac"},
    }
    created_in_later_turn: Final = {
        **created_in_watched_turn,
        "id": "auto_7c41e2a9b0d3f5e8",
        "created_at": RUN_CREATED_AT + 620,
        "created_by": {"type": "agent", "session_id": EXISTING_SESSION_ID, "tool_call_id": "exec-7a2c9e14"},
    }
    proxy: Final = _proxy(
        _AgentsApi(
            {
                f"{UPSTREAM}/agents/automations?order=desc&limit=100": (
                    _page(created_in_later_turn, created_in_watched_turn),
                ),
                _turns_url(EXISTING_SESSION_ID): (
                    _page(
                        _turn("turn_later", EXISTING_SESSION_ID, RUN_CREATED_AT + 600, USER_TURN_USAGE),
                        _turn("turn_watched", EXISTING_SESSION_ID, RUN_CREATED_AT - 60, TURN_USAGE),
                    ),
                ),
            }
        )
    )
    await _create_automation(proxy)
    payer: Final = AgentsAutomationPayer.model_validate(proxy.creators.rows[AUTOMATION_ID].create_context)
    await proxy.logging.agents_automation_watches.watch(
        AgentsAutomationWatch(
            watch_id=f"{EXISTING_SESSION_ID}:call",
            session_id=EXISTING_SESSION_ID,
            upstream_url=UPSTREAM,
            payer=payer,
            created_from=RUN_CREATED_AT - 62,
            created_before=RUN_CREATED_AT + 3538,
        ),
        sweep_after=SWEEP_TIME - timedelta(minutes=1),
    )

    await proxy.sweep().sweep()

    assert AGENT_AUTOMATION_ID in proxy.creators.rows
    assert "auto_7c41e2a9b0d3f5e8" not in proxy.creators.rows


class _WakeDuringSweepApi(_AgentsApi):
    def __init__(self, replies: Mapping[str, Sequence[_Reply]], creators: _CreatorTable) -> None:
        super().__init__(replies)
        self.creators: Final = creators

    async def get(self, base_url: str, path: str, scope_headers: Mapping[str, str]) -> httpx.Response:
        if path.startswith(f"agents/automations/{AUTOMATION_ID}/invocations?"):
            woken: Final = replace(self.creators.rows[AUTOMATION_ID], poll_lease_expires_at=SWEEP_NOW_LEASE)
            self.creators.rows[AUTOMATION_ID] = woken
        return await super().get(base_url, path, scope_headers)


@pytest.mark.asyncio
async def test_a_run_now_during_a_sweep_keeps_the_automation_due_though_the_sweep_finished_its_scheduled_run(
    local_model_cost_map: None,
):
    creators: Final = _CreatorTable()
    proxy: Final = _proxy(
        _WakeDuringSweepApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),)), creators),
        creators=creators,
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]
    assert creators.rows[AUTOMATION_ID].poll_lease_expires_at == SWEEP_NOW_LEASE


class _WebSocketResult:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url_route", "custom_llm_provider"),
    [
        pytest.param(f"{UPSTREAM}/realtime", "openai", id="openai_realtime"),
        pytest.param("wss://us-central1-aiplatform.googleapis.com/ws/live", "vertex_ai", id="vertex_live"),
    ],
)
async def test_a_websocket_pass_through_result_is_never_read_as_an_automation_call(
    local_model_cost_map: None, url_route: str, custom_llm_provider: str
):
    proxy: Final = _proxy(_AgentsApi({}))

    await proxy.logging.record_agents_automation_call(
        httpx_response=cast(httpx.Response, _WebSocketResult()),
        response_body={},
        logging_obj=_create_logging_obj({}, CREATE_CALL_ID, CREATE_TIME),
        url_route=url_route,
        start_time=CREATE_TIME,
        custom_llm_provider=custom_llm_provider,
    )

    assert proxy.creators.rows == {}
    assert proxy.runs.rows == {}


class _ReassignDuringSweepApi(_AgentsApi):
    def __init__(self, replies: Mapping[str, Sequence[_Reply]], creators: _CreatorTable) -> None:
        super().__init__(replies)
        self.creators: Final = creators

    async def get(self, base_url: str, path: str, scope_headers: Mapping[str, str]) -> httpx.Response:
        if path.startswith(f"agents/automations/{AUTOMATION_ID}/invocations?"):
            row: Final = self.creators.rows[AUTOMATION_ID]
            self.creators.rows[AUTOMATION_ID] = replace(
                row, payer_version=row.payer_version + 1, scheduled_runs_done=False
            )
        return await super().get(base_url, path, scope_headers)


@pytest.mark.asyncio
async def test_an_update_during_a_sweep_keeps_a_one_time_automations_later_runs_swept(local_model_cost_map: None):
    creators: Final = _CreatorTable()
    proxy: Final = _proxy(
        _ReassignDuringSweepApi(_new_session_run_replies((_invocation("ainv_new_1", NEW_SESSION_ID),)), creators),
        creators=creators,
    )
    await _create_automation(proxy)

    await proxy.sweep().sweep()

    assert list(await proxy.billed()) == ["ainv_new_1"]
    assert creators.rows[AUTOMATION_ID].scheduled_runs_done is False
