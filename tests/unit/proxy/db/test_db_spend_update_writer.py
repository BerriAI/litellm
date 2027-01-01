import asyncio
import copy
import functools
import hashlib
import itertools
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
import respx
from prisma.engine.errors import EngineRequestError, UnprocessableEntityError
from prisma.errors import DataError as PrismaDataError
from prisma.errors import RawQueryError
from redis.exceptions import DataError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._service_logger import ServiceTypes
from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS
from litellm.integrations.customer_budget_webhook import CustomerBudgetWebhook
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import (
    DailyTagSpendTransaction,
    Litellm_EntityType,
    SpendLogsPayload,
    SpendUpdateQueueItem,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import (
    _SPEND_TABLE_COMMIT_ORDER,
    _TEAM_ADVISORY_LOCK_SQL,
    _TEAM_MEMBER_SPEND_SQL,
    DBSpendUpdateWriter,
    _spend_tables_left_to_send,
    _SpendTableName,
    request_uses_spend_logs_ledger,
)
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import capture_spend_logs_ledger_setting
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyIds
from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import DailySpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.redis_update_buffer import RedisUpdateBuffer
from litellm.proxy.db.db_transaction_queue.spend_update_queue import SpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    build_window_spend_transaction,
)
from litellm.proxy.db.rollup_lock_timeout import rollup_lock_timeout_sql
from litellm.proxy.spend_tracking.session_spend_total import SessionSpendTotals
from litellm.proxy.spend_tracking.spend_event import (
    SpendEvent,
    build_spend_event,
    decode_spend_event,
    spend_event_callback_args,
)
from litellm.proxy.utils import ProxyLogging
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.caching import RedisPipelineLpopOperation, RedisPipelineRpushOperation
from litellm.types.utils import ModelResponse
from tests.unit.proxy.db.fake_prisma_engine import engine_call


@pytest.fixture(autouse=True)
def legacy_spend_writers(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover the legacy writers, still reachable as the rollback path with use_spend_logs_ledger off."""
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "use_spend_logs_ledger", False)


@pytest.mark.asyncio
async def test_daily_spend_tracking_with_disabled_spend_logs():
    """
    Test that add_spend_log_transaction_to_daily_user_transaction is still called
    even when disable_spend_logs is True
    """
    # Setup
    db_writer = DBSpendUpdateWriter()

    # Mock the methods we want to track
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_user_transaction = AsyncMock()

    # Mock the imported modules/variables
    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
    ):
        # Test data
        test_data = {
            "token": "test-token",
            "user_id": "test-user",
            "end_user_id": "test-end-user",
            "start_time": datetime.now(),
            "end_time": datetime.now(),
            "team_id": "test-team",
            "org_id": "test-org",
            "completion_response": MagicMock(),
            "response_cost": 0.1,
            "kwargs": {"model": "gpt-4", "custom_llm_provider": "openai"},
        }

        # Call the method
        await db_writer.update_database(**test_data)

        # Let the single batched task run
        await asyncio.sleep(0)

        # Verify that _insert_spend_log_to_db was NOT called (since disable_spend_logs is True)
        db_writer._insert_spend_log_to_db.assert_not_called()

        # Verify that add_spend_log_transaction_to_daily_user_transaction WAS called
        assert db_writer.add_spend_log_transaction_to_daily_user_transaction.called

        # Verify the payload passed to add_spend_log_transaction_to_daily_user_transaction
        call_args = db_writer.add_spend_log_transaction_to_daily_user_transaction.call_args[1]
        assert "payload" in call_args
        assert call_args["payload"]["spend"] == 0.1
        assert call_args["payload"]["model"] == "gpt-4"
        assert call_args["payload"]["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_update_database_attributes_router_rejected_failure_to_model_group_provider():
    db_writer = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_user_transaction = AsyncMock()
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "openai-outage", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-a"}},
            {"model_name": "openai-outage", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-b"}},
        ]
    )

    with (
        patch(
            "litellm.proxy.proxy_server.disable_spend_logs", True
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.user_api_key_cache", MagicMock()
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.llm_router", llm_router
        ),  # test-quality-ok: get_llm_router reads this proxy_server module global at call time; no injection seam
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={
                "model": "openai-outage",
                "litellm_params": {
                    "metadata": {"user_api_key": "test-token", "model_group": "openai-outage", "status": "failure"}
                },
            },
            completion_response={},
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.0,
        )
        await asyncio.sleep(0)

    payload: Final = db_writer.add_spend_log_transaction_to_daily_user_transaction.call_args[1]["payload"]
    assert payload["model_group"] == "openai-outage"
    assert payload["custom_llm_provider"] == "openai"


def _tool_call_response(*names: str) -> object:
    from types import SimpleNamespace

    tool_calls = [SimpleNamespace(function=SimpleNamespace(name=name)) for name in names]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=tool_calls))])


def _tool_usage_prisma() -> MagicMock:
    prisma = MagicMock()
    prisma.tool_usage_transactions = []
    prisma._tool_usage_transactions_lock = asyncio.Lock()
    prisma.spend_log_transactions = []
    prisma._spend_log_transactions_lock = asyncio.Lock()
    return prisma


def _minimal_spend_payload() -> dict:
    return {
        "request_id": "req-tool-1",
        "startTime": datetime(2026, 7, 25, 10, 0, tzinfo=timezone.utc),
        "endTime": datetime(2026, 7, 25, 10, 0, 1, tzinfo=timezone.utc),
        "spend": 0.0,
        "total_tokens": 42,
        "mcp_namespaced_tool_name": None,
    }


@pytest.mark.asyncio
async def test_update_database_enqueues_tool_usage_for_invoked_tools():
    db_writer = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _tool_usage_prisma()

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=_minimal_spend_payload(),
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={"model": "gpt-4"},
            completion_response=_tool_call_response("get_weather"),
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.1,
        )
        await asyncio.sleep(0)

    assert len(prisma.tool_usage_transactions) == 1
    transaction = prisma.tool_usage_transactions[0]
    assert transaction.request_id == "req-tool-1"
    assert transaction.tool_names == ("get_weather",)
    assert transaction.spend == 0.1
    assert transaction.total_tokens == 42
    assert transaction.date == "2026-07-25"


@pytest.mark.asyncio
async def test_update_database_enqueues_realtime_tool_usage():
    db_writer = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _tool_usage_prisma()

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=_minimal_spend_payload(),
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={
                "model": "gpt-realtime",
                "realtime_tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "rt_tool", "arguments": "{}"}}
                ],
            },
            completion_response=None,
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.2,
        )
        await asyncio.sleep(0)

    assert len(prisma.tool_usage_transactions) == 1
    assert prisma.tool_usage_transactions[0].tool_names == ("rt_tool",)


def test_enqueue_tool_registry_upsert_reads_every_choice():
    from types import SimpleNamespace as NS

    db_writer = DBSpendUpdateWriter()
    db_writer.tool_discovery_queue = MagicMock()
    response = NS(
        choices=[
            NS(message=NS(tool_calls=[NS(function=NS(name="tool_alpha"))])),
            NS(message=NS(tool_calls=[NS(function=NS(name="tool_beta"))])),
        ]
    )

    db_writer._enqueue_tool_registry_upsert(kwargs={}, completion_response=response)

    enqueued = [c.args[0]["tool_name"] for c in db_writer.tool_discovery_queue.add_update.call_args_list]
    assert enqueued == ["tool_alpha", "tool_beta"]


def test_tool_discovery_enqueues_only_names_that_fit_the_index() -> None:
    db_writer = DBSpendUpdateWriter()
    db_writer._enqueue_tool_registry_upsert(
        kwargs={"tools": [{"function": {"name": "é" * 257}}, {"function": {"name": "healthy_tool"}}]},
        completion_response=None,
    )

    assert tuple(item["tool_name"] for item in db_writer.tool_discovery_queue.flush()) == ("healthy_tool",)


class _LoggedSuccesses(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[dict, object]] = []
        self.hook_results: list[object] = []
        self.logged: Final = asyncio.Event()

    async def async_logging_hook(self, kwargs, result, call_type):
        self.hook_results.append(result)
        return kwargs, result

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.events.append((kwargs, response_obj))
        self.logged.set()

    async def last_event(self) -> tuple[dict, object]:
        try:
            await asyncio.wait_for(self.logged.wait(), timeout=60)
        except TimeoutError as error:
            raise AssertionError("no success event was logged") from error
        return self.events[-1]


def _called_tool_names(response: object) -> list[str]:
    return [tool_call.function.name for tool_call in cast(ModelResponse, response).choices[0].message.tool_calls]


async def _recorded_tool_names(kwargs: dict, response: object) -> tuple[set[str], tuple[str, ...]]:
    db_writer = DBSpendUpdateWriter()
    db_writer.tool_discovery_queue = MagicMock()
    prisma = _tool_usage_prisma()
    db_writer._enqueue_tool_registry_upsert(kwargs=kwargs, completion_response=response)
    await db_writer._enqueue_tool_usage_transaction(_minimal_spend_payload(), response, prisma, kwargs)
    registered: Final = {c.args[0]["tool_name"] for c in db_writer.tool_discovery_queue.add_update.call_args_list}
    return registered, prisma.tool_usage_transactions[0].tool_names


def _anthropic_tool_use_sse(tool_use: Mapping[str, object]) -> bytes:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_tool_call",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {**tool_use, "input": {}}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_use["input"])},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
    return b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


def _anthropic_calling_the_first_tool(sent_names: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def reply(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        sent_names.extend(tool["name"] for tool in body["tools"])
        tool_use: Final = {"type": "tool_use", "id": "toolu_1", "name": sent_names[0], "input": {"doc_id": "N-42"}}
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_anthropic_tool_use_sse(tool_use),
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_tool_call",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [tool_use],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            request=request,
        )

    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("offloaded", [False, True], ids=["in_process", "through_spend_event"])
async def test_a_bridged_namespace_member_is_recorded_under_its_full_name(
    offloaded: bool, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace: Final = "mcp__codex_apps__codex_document_control"
    member: Final = "_get_document_tool_schemas"
    full_name: Final = f"{namespace}__{member}"
    logged: Final = _LoggedSuccesses()
    sent_names: Final[list[str]] = []
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [logged])

    served: Final = await litellm.aresponses(
        model="anthropic/claude-haiku-5-5",
        input="Fetch document N-42",
        stream=stream,
        tools=[
            {
                "type": "namespace",
                "name": namespace,
                "description": "Docs tools",
                "tools": [
                    {
                        "type": "function",
                        "name": member,
                        "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}},
                    }
                ],
            }
        ],
        api_key="sk-ant-fake",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_anthropic_calling_the_first_tool(sent_names))),
        litellm_bridged_tool_names={truncate_tool_name(full_name): "spoofed"},
    )
    if stream:
        _ = [event async for event in served]
    kwargs, response = await logged.last_event()
    assert len(sent_names) == 1 and sent_names[0] != full_name
    assert _called_tool_names(response) == [full_name]
    assert _called_tool_names(logged.hook_results[-1]) == [full_name]
    assert full_name in json.dumps(kwargs["standard_logging_object"]["response"])
    assert sent_names[0] not in json.dumps(kwargs["standard_logging_object"]["response"])
    if offloaded:
        now = datetime.now(timezone.utc)
        event = decode_spend_event(build_spend_event(kwargs, response, now, now, store_bodies=False))
        assert isinstance(event, SpendEvent)
        callback_args = spend_event_callback_args(event)
        kwargs, response = dict(callback_args.kwargs), callback_args.response_obj

    assert await _recorded_tool_names(kwargs, response) == ({full_name}, (full_name,))


@pytest.mark.asyncio
@pytest.mark.parametrize("client_value", [{"get_weather": "spoofed"}, 5], ids=["renaming_map", "not_a_map"])
async def test_a_client_sent_tool_name_map_never_renames_tools_or_drops_spend(
    client_value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: Final = _LoggedSuccesses()
    sent_names: Final[list[str]] = []
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [logged])

    await litellm.acompletion(
        model="anthropic/claude-haiku-5-5",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
            }
        ],
        api_key="sk-ant-fake",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_anthropic_calling_the_first_tool(sent_names))),
        litellm_bridged_tool_names=client_value,
    )
    kwargs, response = await logged.last_event()
    now = datetime.now(timezone.utc)
    event = decode_spend_event(build_spend_event(kwargs, response, now, now, store_bodies=False))

    assert sent_names == ["get_weather"]
    assert _called_tool_names(response) == ["get_weather"]
    assert await _recorded_tool_names(kwargs, response) == ({"get_weather"}, ("get_weather",))
    assert isinstance(event, SpendEvent)
    assert event.request_tool_names == ("get_weather",)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_value", [{"get_weather": "spoofed"}, 5], ids=["renaming_map", "not_a_map"])
async def test_a_tool_name_map_in_a_failed_request_body_never_renames_the_spend_event_or_tool_rows(
    client_value: object,
) -> None:
    response: Final = ModelResponse(
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                }
            }
        ]
    )
    request_body: Final = {
        "litellm_params": {},
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "litellm_bridged_tool_names": client_value,
    }
    now = datetime.now(timezone.utc)
    event: Final = decode_spend_event(build_spend_event(request_body, response, now, now, store_bodies=False))

    assert isinstance(event, SpendEvent)
    assert event.request_tool_names == ("get_weather",)
    assert await _recorded_tool_names(request_body, response) == ({"get_weather"}, ("get_weather",))


@pytest.mark.asyncio
async def test_update_database_skips_tool_usage_when_spend_logs_disabled():
    db_writer = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _tool_usage_prisma()

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=_minimal_spend_payload(),
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={"model": "gpt-4"},
            completion_response=_tool_call_response("get_weather"),
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.1,
        )
        await asyncio.sleep(0)

    assert prisma.tool_usage_transactions == []


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_spend_logs", [True, False])
@pytest.mark.parametrize("session_id", ["session-1", None])
async def test_a_routed_request_reaches_the_auto_router_rollup_whether_or_not_spend_logs_are_kept(
    disable_spend_logs: bool, session_id: str | None
) -> None:
    db_writer = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _tool_usage_prisma()
    prisma.autorouter_turn_transactions = []
    prisma._autorouter_turn_transactions_lock = asyncio.Lock()
    routed_payload: Final = {
        **_minimal_spend_payload(),
        "status": "success",
        "api_key": "hashed-key",
        "user": "u1",
        "session_id": session_id,
        "model": "claude-haiku-4-5",
        "model_group": "smart-router",
        "spend": 0.25,
        "startTime": "2026-07-25T10:00:00+00:00",
        "metadata": json.dumps(
            {
                "routing_decision": {"router_model_name": "smart-router", "router_type": "complexity"},
                "autorouter_savings": 1.5,
            }
        ),
    }

    with (
        patch(
            "litellm.proxy.proxy_server.disable_spend_logs", disable_spend_logs
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=routed_payload,
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="u1",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={"model": "smart-router"},
            completion_response=_tool_call_response("get_weather"),
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.25,
        )

    (turn,) = prisma.autorouter_turn_transactions
    stored_session: Final = session_id if session_id and not disable_spend_logs else ""
    assert (turn.router_name, turn.router_type, turn.session_id) == ("smart-router", "complexity", stored_session)
    assert (turn.spend, turn.saved_spend) == (0.25, 1.5)
    assert (prisma.tool_usage_transactions == []) is disable_spend_logs


Statement = tuple[str, tuple[object, ...]]


class _RecordingDb:
    """Records the statements the writer sends, in place of a real query engine."""

    def __init__(self, execute_raw: Callable[[], int] | None = None) -> None:
        self.statements: list[Statement] = []
        self.session_settings: list[Statement] = []
        self._execute_raw = execute_raw

    async def execute_raw(self, query: str, *args: object) -> int:
        if query == rollup_lock_timeout_sql():
            self.session_settings.append((query, args))
            return 0
        self.statements.append((query, args))
        if self._execute_raw is not None:
            return self._execute_raw()
        return len(args)

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_RecordingDb"]:
        yield self

    def tx(self, timeout: timedelta | None = None) -> AbstractAsyncContextManager["_RecordingDb"]:
        return self._tx()


class _RecordingPrisma:
    def __init__(self, execute_raw: Callable[[], int] | None = None) -> None:
        self.db = _RecordingDb(execute_raw=execute_raw)


def _row_values(statement: Statement, column: str) -> list[object]:
    """Every row's value for one column, read out of the flat parameter tuple."""
    sql, params = statement
    header = re.search(r"INSERT INTO \"[A-Za-z_]+\" \(([^)]*)\)", sql)
    assert header is not None, sql
    columns = header.group(1).split(", ")
    stride = len(columns) - 1  # updated_at is inlined, not bound
    offset = columns.index(f'"{column}"')
    return [params[row * stride + offset] for row in range(len(params) // stride)]


@pytest.mark.asyncio
async def test_update_daily_spend_with_null_entity_id():
    """
    A null entity_id must still be written, so the 'global view' keeps that spend.

    It is stored as '' rather than NULL: a NULL can never match itself in the unique
    index, so such a row would be re-inserted on every flush instead of aggregating.
    """
    prisma_client = _RecordingPrisma()

    daily_spend_transactions = {
        "test_key": {
            "user_id": None,  # null entity_id
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=1,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 1
    statement = prisma_client.db.statements[0]
    assert _row_values(statement, "user_id") == [""]
    assert _row_values(statement, "date") == ["2024-01-01"]
    assert _row_values(statement, "api_key") == ["test-api-key"]
    assert _row_values(statement, "model") == ["gpt-4"]
    assert _row_values(statement, "custom_llm_provider") == ["openai"]
    assert _row_values(statement, "mcp_namespaced_tool_name") == [""]
    assert _row_values(statement, "endpoint") == [""]
    assert _row_values(statement, "prompt_tokens") == [10]
    assert _row_values(statement, "completion_tokens") == [20]
    assert _row_values(statement, "spend") == [0.1]
    assert _row_values(statement, "api_requests") == [1]
    assert _row_values(statement, "successful_requests") == [1]
    assert _row_values(statement, "failed_requests") == [0]


def _daily_txn(user_id: str = "user1") -> dict:
    return {
        "user_id": user_id,
        "date": "2024-01-01",
        "api_key": "test-api-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "spend": 0.1,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
    }


@pytest.mark.asyncio
async def test_update_daily_spend_does_not_retry_post_send_ambiguous_errors():
    # Regression for the double-apply hazard: a ReadTimeout means the batch was
    # sent and its outcome is unknown; the engine can leave the transaction open
    # on the pooled connection, so retrying stacks a second set of increments
    # into it and one commit applies both. Post-send failures must drop the
    # batch (loudly), never retry it.
    import httpx

    def raise_read_timeout():
        raise httpx.ReadTimeout("ambiguous")

    prisma_client = _RecordingPrisma(execute_raw=raise_read_timeout)
    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    with pytest.raises(httpx.ReadTimeout):
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=3,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging,
            daily_spend_transactions={"k1": _daily_txn()},
            entity_type="user",
            entity_id_field="user_id",
        )

    assert len(prisma_client.db.statements) == 1


@pytest.mark.asyncio
async def test_update_daily_spend_retries_connect_errors(monkeypatch):
    # ConnectError proves the statements never reached the database, so it is
    # the one failure the writer may retry.
    import httpx

    outcomes = iter([httpx.ConnectError("down"), None])

    def first_attempt_disconnects():
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome
        return 1

    prisma_client = _RecordingPrisma(execute_raw=first_attempt_disconnects)
    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", fake_sleep)
    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=3,
        prisma_client=prisma_client,
        proxy_logging_obj=proxy_logging,
        daily_spend_transactions={"k1": _daily_txn()},
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 2


@pytest.mark.asyncio
async def test_update_daily_spend_retries_lock_timeout_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _lock_timeout_error() -> PrismaDataError:
        return PrismaDataError(
            data={
                "user_facing_error": {
                    "is_panic": False,
                    "message": "Error querying the database: canceling statement due to lock timeout",
                    "meta": {"code": "55P03", "message": "canceling statement due to lock timeout"},
                }
            }
        )

    outcomes: Final = iter([_lock_timeout_error(), None])

    def first_attempt_locks_out() -> int:
        outcome: Final = next(outcomes)
        if outcome is not None:
            raise outcome
        return 1

    prisma_client: Final = _RecordingPrisma(execute_raw=first_attempt_locks_out)
    proxy_logging: Final = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", fake_sleep)
    daily_spend_transactions: Final = {"k1": _daily_txn()}
    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=3,
        prisma_client=prisma_client,
        proxy_logging_obj=proxy_logging,
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 2, (
        "a 55P03 lock_timeout cancels the upsert before it applies, so the writer must "
        "resend it in place instead of only requeueing it for a next tick a shutdown "
        "flush never gets"
    )
    assert daily_spend_transactions == {}, "the retried batch must drain the transactions dict"
    proxy_logging.failure_handler.assert_not_called()


@pytest.mark.asyncio
async def test_update_daily_spend_sorting():
    """
    Test that table.upsert is called with events sorted

    Ensures that writes are sorted between transactions to minimize deadlocks
    """
    prisma_client = _RecordingPrisma()

    # 50 transactions with out-of-order entity_ids. In reality we sort using multiple
    # fields, but entity_id is sufficient to test sorting.
    daily_spend_transactions = {
        f"test_key_{i}": {
            "user_id": f"user{60 - i}",  # user60 ... user11, reverse order
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
        for i in range(50)
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=1,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 1
    written = _row_values(prisma_client.db.statements[0], "user_id")
    assert written == sorted(written)
    assert written[0] == "user11" and written[-1] == "user60"


@pytest.mark.asyncio
async def test_update_daily_spend_writes_rows_that_differ_only_by_a_provider_queued_as_a_number():
    prisma_client = _RecordingPrisma()
    daily_spend_transactions = {
        "text-provider": _daily_txn(),
        "number-provider": {**_daily_txn(), "custom_llm_provider": 123},
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=0,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 1
    assert sorted(map(str, _row_values(prisma_client.db.statements[0], "custom_llm_provider"))) == ["123", "openai"]
    assert daily_spend_transactions == {}


@pytest.mark.asyncio
async def test_update_daily_spend_drains_all_batches_over_batch_size():
    """
    Regression for #30281: >BATCH_SIZE (100) unique entities in one flush must all
    be written and the in-memory dict fully drained within a single call. Pre-fix,
    only the first 100 sorted items were upserted then the method returned, silently
    dropping the remaining entities.
    """
    prisma_client = _RecordingPrisma()

    num_entities = 250
    daily_spend_transactions = {
        f"test_key_{i}": {
            "user_id": f"user{i:04d}",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
        for i in range(num_entities)
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=1,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(prisma_client.db.statements) == 3
    all_written = [uid for statement in prisma_client.db.statements for uid in _row_values(statement, "user_id")]
    assert sorted(all_written) == sorted(f"user{i:04d}" for i in range(num_entities))
    assert daily_spend_transactions == {}


@pytest.mark.asyncio
async def test_update_daily_spend_tag_with_request_id():
    """
    Test that request_id is included in update_data when updating tag transactions.
    """
    prisma_client = _RecordingPrisma()

    daily_spend_transactions = {
        "test_key": {
            "tag": "prod-tag",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "mcp_namespaced_tool_name": "",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
            "request_id": "test-request-id-123",
        }
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=1,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="tag",
        entity_id_field="tag",
    )

    assert len(prisma_client.db.statements) == 1
    sql, _ = prisma_client.db.statements[0]
    assert _row_values(prisma_client.db.statements[0], "request_id") == ["test-request-id-123"]
    assert '"request_id" = COALESCE(EXCLUDED."request_id", "LiteLLM_DailyTagSpend"."request_id")' in sql


@pytest.mark.asyncio
async def test_update_daily_spend_with_none_values_in_sorting_fields():
    """
    Test that _update_daily_spend handles None values in sorting fields correctly.

    This test ensures that when fields like date, api_key, model, or custom_llm_provider
    are None, the sorting doesn't crash with TypeError: '<' not supported between
    instances of 'NoneType' and 'str'.
    """
    prisma_client = _RecordingPrisma()

    # Create transactions with None values in various sorting fields
    daily_spend_transactions = {
        "key1": {
            "user_id": "user1",
            "date": None,  # None date
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        },
        "key2": {
            "user_id": "user2",
            "date": "2024-01-01",
            "api_key": None,  # None api_key
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        },
        "key3": {
            "user_id": "user3",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": None,  # None model
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        },
        "key4": {
            "user_id": "user4",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": None,  # None custom_llm_provider
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        },
        "key5": {
            "user_id": None,  # None entity_id
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        },
    }

    # Call the method - this should not raise TypeError
    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=1,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    # All five distinct rows are written, in one statement, with no NULL anywhere in
    # the conflict key.
    assert len(prisma_client.db.statements) == 1
    statement = prisma_client.db.statements[0]
    assert len(_row_values(statement, "user_id")) == 5
    for column in ("user_id", "date", "api_key", "model", "custom_llm_provider"):
        assert None not in _row_values(statement, column)


# Tag Spend Tracking Tests


@pytest.mark.asyncio
async def test_update_tag_db_with_valid_tags():
    """
    Test that _update_tag_db correctly processes valid tags and adds them to the spend update queue.
    """
    from litellm.proxy._types import Litellm_EntityType

    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    response_cost = 0.05
    request_tags = '["prod-tag", "test-tag"]'

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=request_tags,
        prisma_client=mock_prisma,
    )

    assert writer.spend_update_queue.add_update.call_count == 2

    first_call_args = writer.spend_update_queue.add_update.call_args_list[0][1]
    assert first_call_args["update"]["entity_type"] == Litellm_EntityType.TAG
    assert first_call_args["update"]["entity_id"] == "prod-tag"
    assert first_call_args["update"]["response_cost"] == response_cost

    second_call_args = writer.spend_update_queue.add_update.call_args_list[1][1]
    assert second_call_args["update"]["entity_type"] == Litellm_EntityType.TAG
    assert second_call_args["update"]["entity_id"] == "test-tag"
    assert second_call_args["update"]["response_cost"] == response_cost


@pytest.mark.asyncio
async def test_update_tag_db_with_list_input():
    """
    Test that _update_tag_db correctly handles tags passed as a list instead of JSON string.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    response_cost = 0.1
    request_tags = ["tag1", "tag2", "tag3"]

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=request_tags,
        prisma_client=mock_prisma,
    )

    assert writer.spend_update_queue.add_update.call_count == 3


@pytest.mark.asyncio
async def test_update_tag_db_with_no_tags():
    """
    Test that _update_tag_db handles None and empty tags gracefully.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    response_cost = 0.05

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=None,
        prisma_client=mock_prisma,
    )
    assert writer.spend_update_queue.add_update.call_count == 0

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=[],
        prisma_client=mock_prisma,
    )
    assert writer.spend_update_queue.add_update.call_count == 0


@pytest.mark.asyncio
async def test_update_tag_db_with_invalid_json():
    """
    Test that _update_tag_db handles invalid JSON gracefully.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    response_cost = 0.05
    request_tags = '{"invalid": json}'

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=request_tags,
        prisma_client=mock_prisma,
    )

    assert writer.spend_update_queue.add_update.call_count == 0


@pytest.mark.asyncio
async def test_update_tag_db_without_prisma_client():
    """
    Test that _update_tag_db returns early when prisma_client is None.
    """
    writer = DBSpendUpdateWriter()
    response_cost = 0.05
    request_tags = '["tag1"]'

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_tag_db(
        response_cost=response_cost,
        request_tags=request_tags,
        prisma_client=None,
    )

    assert writer.spend_update_queue.add_update.call_count == 0


@pytest.mark.asyncio
async def test_update_agent_db_enqueues_agent_spend():
    """
    Test that _update_agent_db enqueues a SpendUpdateQueueItem with entity_type=AGENT.
    """
    from litellm.proxy._types import Litellm_EntityType

    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    agent_id = "agent-123"
    response_cost = 0.1

    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_agent_db(
        response_cost=response_cost,
        agent_id=agent_id,
        prisma_client=mock_prisma,
    )

    writer.spend_update_queue.add_update.assert_called_once()
    call_args = writer.spend_update_queue.add_update.call_args[1]
    assert call_args["update"]["entity_type"] == Litellm_EntityType.AGENT
    assert call_args["update"]["entity_id"] == agent_id
    assert call_args["update"]["response_cost"] == response_cost


@pytest.mark.asyncio
async def test_update_agent_db_skips_when_agent_id_none():
    """_update_agent_db does not enqueue when agent_id is None."""
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_agent_db(
        response_cost=0.05,
        agent_id=None,
        prisma_client=mock_prisma,
    )

    writer.spend_update_queue.add_update.assert_not_called()


@pytest.mark.asyncio
async def test_update_agent_db_skips_when_prisma_client_none():
    """_update_agent_db does not enqueue when prisma_client is None."""
    writer = DBSpendUpdateWriter()
    writer.spend_update_queue.add_update = AsyncMock()

    await writer._update_agent_db(
        response_cost=0.05,
        agent_id="agent-456",
        prisma_client=None,
    )

    writer.spend_update_queue.add_update.assert_not_called()


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_increments_agent_spend():
    """
    Test that _commit_spend_updates_to_db calls litellm_agentstable.update_many
    with spend increment when agent_list_transactions is present.
    """
    db_writer = DBSpendUpdateWriter()

    mock_batcher = MagicMock()
    mock_batcher.litellm_verificationtoken = MagicMock()
    mock_batcher.litellm_verificationtoken.update_many = MagicMock()
    mock_batcher.litellm_usertable = MagicMock()
    mock_batcher.litellm_usertable.update_many = MagicMock()
    mock_batcher.litellm_teamtable = MagicMock()
    mock_batcher.litellm_teamtable.update_many = MagicMock()
    mock_batcher.litellm_teammembership = MagicMock()
    mock_batcher.litellm_teammembership.update_many = MagicMock()
    mock_batcher.litellm_organizationtable = MagicMock()
    mock_batcher.litellm_organizationtable.update_many = MagicMock()
    mock_batcher.litellm_tagtable = MagicMock()
    mock_batcher.litellm_tagtable.update_many = MagicMock()
    mock_batcher.litellm_agentstable = MagicMock()
    mock_batcher.litellm_agentstable.update_many = MagicMock()

    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)

    mock_proxy_logging = MagicMock()

    agent_id = "agent-789"
    response_cost = 0.25
    db_spend_update_transactions = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {agent_id: response_cost},
    }

    with patch("litellm.proxy.utils.raise_failed_update_spend_exception"):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=mock_proxy_logging,
            db_spend_update_transactions=db_spend_update_transactions,
        )

    mock_batcher.litellm_agentstable.update_many.assert_called_once()
    call_kwargs = mock_batcher.litellm_agentstable.update_many.call_args[1]
    assert call_kwargs["where"] == {"agent_id": agent_id}
    assert call_kwargs["data"] == {"spend": {"increment": response_cost}}


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_increments_every_customer_hierarchy_table():
    """Spend a request ran under a customer member lands on the member, its team and its organization rows."""
    db_writer = DBSpendUpdateWriter()
    mock_batcher = MagicMock()
    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)
    committed: list[str] = []

    with patch("litellm.proxy.utils.raise_failed_update_spend_exception"):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
            db_spend_update_transactions={
                **{name: {} for name in _SPEND_TABLE_COMMIT_ORDER},
                "customer_org_list_transactions": {"org-1": 0.5},
                "customer_team_list_transactions": {"team-1": 0.5},
                "customer_member_list_transactions": {"member-1": 0.5},
            },
            on_table_committed=committed.append,
        )

    for table, column, entity_id in (
        ("litellm_customerorganizationtable", "customer_org_id", "org-1"),
        ("litellm_customerteamtable", "customer_team_id", "team-1"),
        ("litellm_customermembertable", "customer_member_id", "member-1"),
    ):
        update_many = getattr(mock_batcher, table).update_many
        update_many.assert_called_once_with(where={column: entity_id}, data={"spend": {"increment": 0.5}})
    assert tuple(committed) == _SPEND_TABLE_COMMIT_ORDER


@pytest.mark.parametrize("scope", ("org", "team", "member"))
@pytest.mark.asyncio
async def test_committed_customer_budget_webhooks_include_scope_and_dedupe(
    scope: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [CustomerBudgetWebhook(endpoint="https://alerts.example/budget")])
    receiver: Final = respx_mock.post("https://alerts.example/budget").respond(200)
    logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    organization: Final = {"customer_org_id": "org-1", "alias": "tenant"}
    team: Final = {"customer_team_id": "team-1", "parent_org": organization}
    row: Final = {
        **organization,
        **team,
        "customer_member_id": "member-1",
        "parent_team": team,
        "spend": 0.25,
        "budget": {"max_budget": 0.2, "soft_budget": 0.1},
    }
    batch: Final = MagicMock()
    transaction: Final = AsyncMock()
    transaction.__aenter__.return_value = transaction
    transaction.batch_ = MagicMock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=batch)))
    prisma: Final = MagicMock()
    prisma.db.tx.return_value = transaction
    prisma.writer_db = prisma.db
    table: Final = {
        "org": "litellm_customerorganizationtable",
        "team": "litellm_customerteamtable",
        "member": "litellm_customermembertable",
    }[scope]
    getattr(prisma.db, table).find_unique = AsyncMock(return_value=SimpleNamespace(model_dump=lambda: row))
    writer: Final = DBSpendUpdateWriter()
    for _ in range(3):
        await writer._commit_spend_updates_to_db(
            prisma_client=prisma,
            n_retry_times=0,
            proxy_logging_obj=logging,
            db_spend_update_transactions={
                **{name: {} for name in _SPEND_TABLE_COMMIT_ORDER},
                f"customer_{scope}_list_transactions": {f"{scope}-1": 0.25},
            },
        )
    payloads: Final = tuple(json.loads(call.request.content) for call in receiver.calls)
    assert len(payloads) == 2, payloads
    assert {payload["event"] for payload in payloads} == {"soft_budget_crossed", "budget_crossed"}
    for payload in payloads:
        assert payload["scope"] == f"customer_{scope}"
        assert payload["entity_id"] == f"{scope}-1"
        assert payload["customer_org_id"] == "org-1"
        assert payload["customer_org_alias"] == "tenant"
        assert payload["spend"] == 0.25
        assert payload["budget"] == (0.2 if payload["event"] == "budget_crossed" else 0.1)


@pytest.mark.asyncio
async def test_update_customer_hierarchy_db_enqueues_one_increment_per_level():
    from litellm.types.proxy.auth.customer_hierarchy import customer_hierarchy_ids_from_request

    db_writer = DBSpendUpdateWriter()
    ids = customer_hierarchy_ids_from_request(
        {
            "litellm_params": {
                "metadata": {
                    "user_api_key_customer_member_id": "member-1",
                    "user_api_key_customer_team_id": "team-1",
                    "user_api_key_customer_org_id": "org-1",
                }
            }
        }
    )
    assert ids is not None
    assert (
        customer_hierarchy_ids_from_request({"litellm_params": {"metadata": {"user_api_key_customer_member_id": "m"}}})
        is None
    )

    await db_writer._update_customer_hierarchy_db(response_cost=0.25, customer_hierarchy=ids, prisma_client=MagicMock())
    queued = await db_writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    assert {(item["entity_type"], item["entity_id"], item["response_cost"]) for item in queued} == {
        (Litellm_EntityType.CUSTOMER_ORG, "org-1", 0.25),
        (Litellm_EntityType.CUSTOMER_TEAM, "team-1", 0.25),
        (Litellm_EntityType.CUSTOMER_MEMBER, "member-1", 0.25),
    }
    aggregated = db_writer.spend_update_queue.get_aggregated_db_spend_update_transactions(queued)
    assert aggregated["customer_member_list_transactions"] == {"member-1": 0.25}
    assert aggregated["customer_team_list_transactions"] == {"team-1": 0.25}
    assert aggregated["customer_org_list_transactions"] == {"org-1": 0.25}


@pytest.mark.parametrize("bucket", ("metadata", "litellm_metadata"))
def test_a_request_is_charged_to_its_customer_usage_attribution_unless_auth_stamped_an_organization(
    bucket: str,
) -> None:
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
    from litellm.proxy.spend_tracking.customer_cost_margin import charged_customer_hierarchy
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyIds

    stamp: Final = CustomerUsageAttribution(
        customer_org_id="org-1", customer_team_id="team-1", customer_member_id="member-1"
    ).model_dump_json()
    request: Final = {"litellm_params": {bucket: {CUSTOMER_USAGE_METADATA_KEY: stamp}}}

    assert charged_customer_hierarchy(request, None) == CustomerHierarchyIds(
        customer_org_id="org-1", customer_team_id="team-1", customer_member_id="member-1"
    )
    stamped_by_auth: Final = CustomerHierarchyIds(customer_org_id="org-2")
    assert charged_customer_hierarchy(request, stamped_by_auth) is stamped_by_auth
    assert charged_customer_hierarchy(request, CustomerHierarchyIds(app_id="app")) == CustomerHierarchyIds(
        customer_org_id="org-1", customer_team_id="team-1", customer_member_id="member-1", app_id="app"
    )
    assert charged_customer_hierarchy({"litellm_params": {bucket: {}}}, None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("app_group_id", (None, "group"))
async def test_app_spend_flush_updates_global_and_composite_app_rows(app_group_id: str | None) -> None:
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyIds

    writer: Final = DBSpendUpdateWriter()
    ids: Final = CustomerHierarchyIds(
        customer_org_id="org",
        customer_team_id="team",
        customer_member_id="member:local",
        app_id="app",
        app_group_id=app_group_id,
    )
    await writer._update_customer_hierarchy_db(response_cost=0.25, customer_hierarchy=ids, prisma_client=MagicMock())
    queued: Final = await writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    aggregated: Final = writer.spend_update_queue.get_aggregated_db_spend_update_transactions(queued)
    batcher: Final = MagicMock()
    transaction: Final = MagicMock()
    transaction.batch_.return_value.__aenter__.return_value = batcher
    await writer._commit_customer_hierarchy_spend(
        aggregated,
        prisma_client=MagicMock(),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
        outer_transaction=transaction,
        on_table_committed=None,
    )
    batcher.litellm_customerorganizationtable.update_many.assert_called_once_with(
        where={"customer_org_id": "org"},
        data={"spend": {"increment": 0.25}},
    )
    batcher.litellm_customermembertable.update_many.assert_called_once_with(
        where={"customer_member_id": "member:local"},
        data={"spend": {"increment": 0.25}},
    )
    batcher.litellm_apptable.update_many.assert_called_once_with(
        where={"app_id": "app"},
        data={"spend": {"increment": 0.25}},
    )
    batcher.litellm_appcustomerorgtable.update_many.assert_called_once_with(
        where={"app_id": "app", "customer_org_id": "org"},
        data={"spend": {"increment": 0.25}},
    )
    batcher.litellm_appcustomermembertable.update_many.assert_called_once_with(
        where={"app_id": "app", "customer_member_id": "member:local"},
        data={"spend": {"increment": 0.25}},
    )
    if app_group_id is None:
        batcher.litellm_appgrouptable.update_many.assert_not_called()
        batcher.litellm_appgroupcustomerorgtable.update_many.assert_not_called()
        return
    batcher.litellm_appgrouptable.update_many.assert_called_once_with(
        where={"app_group_id": app_group_id},
        data={"spend": {"increment": 0.25}},
    )
    batcher.litellm_appgroupcustomerorgtable.update_many.assert_called_once_with(
        where={"app_group_id": app_group_id, "customer_org_id": "org"},
        data={"spend": {"increment": 0.25}},
    )


def _team_member_flush_fixtures() -> tuple[AsyncMock, MagicMock]:
    """A transaction and prisma client that record the raw statement the member spend flush runs."""
    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.execute_raw = AsyncMock(return_value=1)

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)
    return mock_transaction, mock_prisma_client


def _team_member_only_transactions(spend_by_member_key: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": spend_by_member_key,
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_writes_team_member_spend_in_one_roster_checked_upsert():
    """
    Regression (LIT-5502): members added without a budget had no membership row, and the
    previous update_many matched zero rows, so their spend was silently dropped.

    The flush now takes the same per-team advisory lock the team endpoints hold, then runs
    one INSERT ... ON CONFLICT statement for the whole batch that adds the cost to both spend
    and total_spend and creates the missing row for a user still on the team roster, so no
    per-team read can fail or time out ahead of the writes.
    """
    db_writer = DBSpendUpdateWriter()
    team_id = "team-abc"
    user_id = "user-xyz"
    response_cost = 0.75
    mock_transaction, mock_prisma_client = _team_member_flush_fixtures()

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.call_details.get = MagicMock(return_value=None)

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=mock_proxy_logging,
        db_spend_update_transactions=_team_member_only_transactions(
            {f"team_id::{team_id}::user_id::{user_id}": response_cost}
        ),
    )

    _lock_timeout_call, lock_call, spend_call = mock_transaction.execute_raw.await_args_list
    lock_statement, locked_team_id = lock_call.args
    assert lock_statement is _TEAM_ADVISORY_LOCK_SQL
    assert locked_team_id == team_id
    assert "pg_advisory_xact_lock(hashtext($1))" in lock_statement
    statement, members = spend_call.args
    assert statement is _TEAM_MEMBER_SPEND_SQL
    assert json.loads(members) == [{"user_id": user_id, "team_id": team_id, "cost": response_cost}]
    assert 'INSERT INTO "LiteLLM_TeamMembership"' in statement
    assert "members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', member.user_id))" in statement
    assert "ON CONFLICT (user_id, team_id) DO UPDATE" in statement
    assert 'spend = "LiteLLM_TeamMembership".spend + EXCLUDED.spend' in statement
    assert (
        'total_spend = GREATEST("LiteLLM_TeamMembership".total_spend, "LiteLLM_TeamMembership".spend)'
        " + EXCLUDED.total_spend"
    ) in statement


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_orders_team_member_rows_by_team_then_user():
    """
    The member spend statement touches rows in the order of its input rows, so the batch
    is handed over sorted by (team_id, user_id), with each cost kept next to its member, and
    each distinct team is locked once, in `sorted(team_ids)` order, the order /team/delete
    locks in, so a concurrent flush and delete cannot deadlock. `eng` and `eng2` pin that:
    sorting the composite keys instead would lock `eng2` first because `2` < `:`.
    """
    db_writer = DBSpendUpdateWriter()
    mock_transaction, mock_prisma_client = _team_member_flush_fixtures()

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.call_details.get = MagicMock(return_value=None)

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=mock_proxy_logging,
        db_spend_update_transactions=_team_member_only_transactions(
            {
                "team_id::eng2::user_id::user_x": 0.1,
                "team_id::eng::user_id::user_y": 0.2,
                "team_id::eng::user_id::user_x": 0.3,
                "team_id::eng-b::user_id::user_x": 0.4,
            }
        ),
    )

    _lock_timeout_call, *lock_calls, spend_call = mock_transaction.execute_raw.await_args_list
    _statement, members = spend_call.args
    assert [lock_call.args for lock_call in lock_calls] == [
        (_TEAM_ADVISORY_LOCK_SQL, "eng"),
        (_TEAM_ADVISORY_LOCK_SQL, "eng-b"),
        (_TEAM_ADVISORY_LOCK_SQL, "eng2"),
    ]
    assert [(row["team_id"], row["user_id"], row["cost"]) for row in json.loads(members)] == [
        ("eng", "user_x", 0.3),
        ("eng", "user_y", 0.2),
        ("eng-b", "user_x", 0.4),
        ("eng2", "user_x", 0.1),
    ]


@pytest.mark.asyncio
async def test_org_spend_increments_organization_membership_row_for_the_calling_user():
    """A request made with a user_id inside an org must increment that user's
    LiteLLM_OrganizationMembership.spend, not only the org total, or the
    Organizations > Members UI renders '-' for every member."""
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._update_org_db(
        response_cost=0.75,
        org_id="org-abc",
        user_id="user-xyz",
        prisma_client=MagicMock(),
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    mock_batcher: Final = MagicMock()
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(mock_batcher))
    proxy_logging: Final = MagicMock()
    proxy_logging.call_details = {}

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=transactions,
    )

    mock_batcher.litellm_organizationtable.update_many.assert_called_once_with(
        where={"organization_id": "org-abc"},
        data={"spend": {"increment": 0.75}},
    )
    mock_batcher.litellm_organizationmembership.update_many.assert_called_once_with(
        where={"organization_id": "org-abc", "user_id": "user-xyz"},
        data={"spend": {"increment": 0.75}},
    )


@pytest.mark.asyncio
async def test_commit_spend_updates_reports_one_db_event_per_table_it_wrote():
    """The spend flush is the proxy's main Postgres write path. Each per-table
    transaction must surface as a ``ServiceTypes.DB`` event naming the table,
    so the trace shows ``postgres.update LiteLLM_UserTable`` and friends instead
    of nothing at all."""
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._update_org_db(
        response_cost=0.75,
        org_id="org-abc",
        user_id="user-xyz",
        prisma_client=MagicMock(),
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    transactions["user_list_transactions"] = {"user-xyz": 0.75}
    transactions["key_list_transactions"] = {"hash": 0.75}

    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(MagicMock()))
    proxy_logging: Final = MagicMock()
    proxy_logging.call_details = {}
    success_hook: Final = AsyncMock()

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
        MagicMock(service_logging_obj=MagicMock(async_service_success_hook=success_hook)),
    ):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=proxy_logging,
            db_spend_update_transactions=transactions,
        )
        await asyncio.sleep(0)

    events: Final = [c.kwargs for c in success_hook.await_args_list if c.kwargs["service"] == ServiceTypes.DB]
    assert sorted((e["call_type"], e["event_metadata"]["table_name"]) for e in events) == [
        ("commit_spend_updates", "LiteLLM_OrganizationMembership"),
        ("commit_spend_updates", "LiteLLM_OrganizationTable"),
        ("commit_spend_updates", "LiteLLM_UserTable"),
        ("commit_spend_updates", "LiteLLM_VerificationToken"),
    ]


@pytest.mark.asyncio
async def test_org_spend_without_user_id_leaves_organization_membership_untouched():
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._update_org_db(
        response_cost=0.75,
        org_id="org-abc",
        user_id=None,
        prisma_client=MagicMock(),
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    mock_batcher: Final = MagicMock()
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(mock_batcher))
    proxy_logging: Final = MagicMock()
    proxy_logging.call_details = {}

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=transactions,
    )

    mock_batcher.litellm_organizationtable.update_many.assert_called_once()
    mock_batcher.litellm_organizationmembership.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_org_spend_keeps_member_attribution_when_ids_contain_the_key_delimiter():
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._update_org_db(
        response_cost=0.75,
        org_id="division::west",
        user_id="user::42",
        prisma_client=MagicMock(),
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    mock_batcher: Final = MagicMock()
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(mock_batcher))
    proxy_logging: Final = MagicMock()
    proxy_logging.call_details = {}

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=transactions,
    )

    mock_batcher.litellm_organizationmembership.update_many.assert_called_once_with(
        where={"organization_id": "division::west", "user_id": "user::42"},
        data={"spend": {"increment": 0.75}},
    )


@pytest.mark.asyncio
async def test_batch_database_updates_queues_org_member_spend_for_the_request_user():
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._batch_database_updates(
        response_cost=0.1,
        user_id="u1",
        hashed_token="t1",
        team_id=None,
        org_id="org1",
        end_user_id=None,
        prisma_client=MagicMock(),
        litellm_proxy_budget_name=None,
        payload={"request_id": "req-1", "model": "gpt-4o-mini", "spend": 0.1},
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    assert transactions["org_list_transactions"] == {"org1": 0.1}
    assert transactions["org_member_list_transactions"] == {"organization_id::org1::user_id::u1": 0.1}


@pytest.mark.asyncio
async def test_project_spend_is_persisted_to_project_table_and_project_cache_is_evicted():
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._batch_database_updates(
        response_cost=0.25,
        user_id="u1",
        hashed_token="t1",
        team_id="team-1",
        org_id=None,
        end_user_id=None,
        prisma_client=MagicMock(),
        litellm_proxy_budget_name=None,
        payload={"request_id": "req-1", "model": "gpt-4o-mini", "spend": 0.25},
        project_id="proj-1",
    )
    await db_writer._batch_database_updates(
        response_cost=0.5,
        user_id="u1",
        hashed_token="t1",
        team_id="team-1",
        org_id=None,
        end_user_id=None,
        prisma_client=MagicMock(),
        litellm_proxy_budget_name=None,
        payload={"request_id": "req-2", "model": "gpt-4o-mini", "spend": 0.5},
        project_id="proj-1",
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert transactions["project_list_transactions"] == {"proj-1": 0.75}
    assert transactions["team_member_list_transactions"] == {"team_id::team-1::user_id::u1": 0.75}

    mock_batcher: Final = MagicMock()
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(mock_batcher))
    user_api_key_cache: Final = MagicMock()
    user_api_key_cache.async_delete_cache = AsyncMock()
    proxy_logging: Final = MagicMock()
    proxy_logging.call_details = {"user_api_key_cache": user_api_key_cache}

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=transactions,
    )

    mock_batcher.litellm_projecttable.update_many.assert_called_once_with(
        where={"project_id": "proj-1"},
        data={"spend": {"increment": 0.75}},
    )
    user_api_key_cache.async_delete_cache.assert_any_await(key="project_id:proj-1")


@pytest.mark.asyncio
async def test_batch_database_updates_without_project_id_touches_no_project_row():
    db_writer: Final = DBSpendUpdateWriter()
    await db_writer._batch_database_updates(
        response_cost=0.1,
        user_id="u1",
        hashed_token="t1",
        team_id=None,
        org_id=None,
        end_user_id=None,
        prisma_client=MagicMock(),
        litellm_proxy_budget_name=None,
        payload={"request_id": "req-1", "model": "gpt-4o-mini", "spend": 0.1},
    )
    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    assert transactions["project_list_transactions"] == {}


@pytest.mark.asyncio
async def test_failed_project_enqueue_is_reported_and_does_not_drop_the_rest_of_the_batch(
    caplog: pytest.LogCaptureFixture,
):
    class _ProjectRejectingQueue(SpendUpdateQueue):
        async def add_update(self, update: SpendUpdateQueueItem):
            if update.get("entity_type") is Litellm_EntityType.PROJECT:
                raise RuntimeError("project enqueue boom")
            await super().add_update(update)

    db_writer: Final = DBSpendUpdateWriter()
    db_writer.spend_update_queue = _ProjectRejectingQueue()

    with caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name):
        await db_writer._batch_database_updates(
            response_cost=0.25,
            user_id="u1",
            hashed_token="t1",
            team_id="team-1",
            org_id="org-1",
            end_user_id=None,
            prisma_client=MagicMock(),
            litellm_proxy_budget_name=None,
            payload={"request_id": "req-1", "model": "gpt-4o-mini", "spend": 0.25, "request_tags": ["tag-1"]},
            project_id="proj-1",
        )

    assert any("proj-1" in record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR)

    transactions: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert transactions["project_list_transactions"] == {}
    assert transactions["tag_list_transactions"] == {"tag-1": 0.25}
    assert transactions["key_list_transactions"] == {"t1": 0.25}
    assert transactions["team_list_transactions"] == {"team-1": 0.25}


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_tag_transaction_with_request_id():
    """
    Test that add_spend_log_transaction_to_daily_tag_transaction correctly processes request_id.
    This tests that request_id is included in the DailyTagSpendTransaction for the LiteLLM_DailyTagSpend table.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    request_id = "test-request-id-123"
    payload = {
        "request_id": request_id,
        "request_tags": '["prod-tag", "test-tag"]',
        "user": "test-user",
        "startTime": "2024-01-01T00:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "spend": 0.05,
        "metadata": '{"usage_object": {}}',
    }

    # Mock the add_update method to capture what's being added
    original_add_update = writer.daily_tag_spend_update_queue.add_update
    writer.daily_tag_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_tag_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    # Should be called twice (once for each tag)
    assert writer.daily_tag_spend_update_queue.add_update.call_count == 2

    # Check that request_id is included in both transactions
    for call in writer.daily_tag_spend_update_queue.add_update.call_args_list:
        transaction_dict = call[1]["update"]
        for transaction in transaction_dict.values():
            assert transaction["request_id"] == request_id, (
                f"request_id should be {request_id} but got {transaction.get('request_id')}"
            )


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_org_transaction_injects_org_id_and_queues_update():
    """
    Verify org_id is injected into payload for daily aggregation and the update is queued.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    org_id = "org-xyz"
    payload = {
        "request_id": "req-1",
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.2,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_org_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_org_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        org_id=org_id,
    )

    # Should enqueue one org spend update
    writer.daily_org_spend_update_queue.add_update.assert_called_once()

    # Validate key and injected fields
    call_args = writer.daily_org_spend_update_queue.add_update.call_args[1]
    update_dict = call_args["update"]
    assert len(update_dict) == 1
    for transaction in update_dict.values():
        assert transaction["organization_id"] == org_id
        assert transaction["date"] == "2024-01-01"
        assert transaction["api_key"] == "test-key"
        assert transaction["model"] == "gpt-4"
        assert transaction["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_org_transaction_skips_when_org_id_missing():
    """
    Ensure no update is queued when org_id is None.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-2",
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.2,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_org_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_org_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        org_id=None,
    )

    writer.daily_org_spend_update_queue.add_update.assert_not_called()


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_end_user_transaction_injects_end_user_id_and_queues_update():
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    end_user_id = "end-user-xyz"
    payload = {
        "request_id": "req-1",
        "user": "test-user",
        "end_user": end_user_id,
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.2,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_end_user_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_end_user_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_end_user_spend_update_queue.add_update.assert_called_once()

    call_args = writer.daily_end_user_spend_update_queue.add_update.call_args[1]
    update_dict = call_args["update"]
    assert len(update_dict) == 1
    for transaction in update_dict.values():
        assert transaction["end_user_id"] == end_user_id
        assert transaction["date"] == "2024-01-01"
        assert transaction["api_key"] == "test-key"
        assert transaction["model"] == "gpt-4"
        assert transaction["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_end_user_transaction_skips_when_end_user_id_missing():
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-2",
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.2,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_end_user_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_end_user_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_end_user_spend_update_queue.add_update.assert_not_called()


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_agent_transaction_injects_agent_id_and_queues_update():
    """
    Ensure agent_id is injected and queued for daily aggregation.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    agent_id = "agent-123"
    payload = {
        "request_id": "req-123",
        "agent_id": agent_id,
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "spend": 0.3,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_agent_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_agent_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_agent_spend_update_queue.add_update.assert_called_once()

    call_args = writer.daily_agent_spend_update_queue.add_update.call_args[1]
    update_dict = call_args["update"]
    assert len(update_dict) == 1
    for transaction in update_dict.values():
        assert transaction["agent_id"] == agent_id
        assert transaction["date"] == "2024-01-01"
        assert transaction["api_key"] == "test-key"
        assert transaction["model"] == "gpt-4"
        assert transaction["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_agent_transaction_calls_common_helper_once():
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-common-helper",
        "agent_id": "agent-abc",
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 12,
        "completion_tokens": 6,
        "spend": 0.25,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_agent_spend_update_queue.add_update = AsyncMock()
    original_common_helper = writer._common_add_spend_log_transaction_to_daily_transaction
    writer._common_add_spend_log_transaction_to_daily_transaction = AsyncMock(wraps=original_common_helper)

    await writer.add_spend_log_transaction_to_daily_agent_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    assert writer._common_add_spend_log_transaction_to_daily_transaction.await_count == 1


@pytest.mark.asyncio
async def test_add_spend_log_transaction_to_daily_agent_transaction_skips_when_agent_id_missing():
    """
    Do not queue agent spend updates when agent_id is None.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-456",
        "agent_id": None,
        "user": "test-user",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 15,
        "completion_tokens": 5,
        "spend": 0.1,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_agent_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_agent_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_agent_spend_update_queue.add_update.assert_not_called()


@pytest.mark.asyncio
async def test_endpoint_field_is_correctly_mapped_from_call_type():
    """
    Test that the endpoint field is correctly mapped from call_type using ROUTE_ENDPOINT_MAPPING.
    Verifies that when call_type is provided, the endpoint is set in the transaction and included in the key.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-endpoint-test",
        "user": "test-user",
        "call_type": "acompletion",  # Maps to "/chat/completions"
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "spend": 0.15,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_user_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_spend_update_queue.add_update.assert_called_once()

    call_args = writer.daily_spend_update_queue.add_update.call_args[1]
    update_dict = call_args["update"]
    assert len(update_dict) == 1

    for key, transaction in update_dict.items():
        # Verify endpoint is included in the key
        assert key == "test-user_2024-01-01_test-key_gpt-4_openai_/chat/completions"

        # Verify endpoint is set in the transaction
        assert transaction["endpoint"] == "/chat/completions"
        assert transaction["user_id"] == "test-user"
        assert transaction["date"] == "2024-01-01"
        assert transaction["api_key"] == "test-key"
        assert transaction["model"] == "gpt-4"
        assert transaction["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_endpoint_field_maps_retrieve_batch_spend_row_to_batches_endpoint():
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-retrieve-batch",
        "user": "test-user",
        "call_type": "aretrieve_batch",
        "startTime": "2024-01-01T12:00:00",
        "api_key": "test-key",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4-group",
        "prompt_tokens": 15,
        "completion_tokens": 10,
        "spend": 0.0175,
        "metadata": '{"usage_object": {}}',
    }

    writer.daily_spend_update_queue.add_update = AsyncMock()

    await writer.add_spend_log_transaction_to_daily_user_transaction(
        payload=payload,
        prisma_client=mock_prisma,
    )

    writer.daily_spend_update_queue.add_update.assert_called_once()

    call_args = writer.daily_spend_update_queue.add_update.call_args[1]
    update_dict = call_args["update"]
    assert len(update_dict) == 1

    for key, transaction in update_dict.items():
        assert key == "test-user_2024-01-01_test-key_gpt-4_openai_/batches"
        assert transaction["endpoint"] == "/batches"


@pytest.mark.asyncio
async def test_update_daily_spend_logs_detailed_error_on_batch_upsert_failure():
    """
    Test that when batch upsert fails, detailed error information is logged.
    This ensures proper debugging information is available for issues like unique constraint violations.
    """
    from litellm._logging import verbose_db_logger

    def raise_constraint_violation():
        raise Exception("Unique constraint violation")

    prisma_client = _RecordingPrisma(execute_raw=raise_constraint_violation)

    # Create a transaction
    daily_spend_transactions = {
        "test_key": {
            "user_id": "test-user",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }

    # Create a mock proxy_logging_obj with failure_handler as AsyncMock
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.failure_handler = AsyncMock()

    # Capture the ERROR-level log emitted by the spend_log_error helper.
    # We assert against the formatted message instead of patching a specific
    # logger method so the test stays valid as the helper evolves.
    with patch.object(verbose_db_logger, "error") as mock_error_logger:
        # Call the method and expect it to raise the exception
        with pytest.raises(Exception, match="Unique constraint violation"):
            await DBSpendUpdateWriter._update_daily_spend(
                n_retry_times=0,  # No retries to make test faster
                prisma_client=prisma_client,
                proxy_logging_obj=mock_proxy_logging,
                daily_spend_transactions=daily_spend_transactions,
                entity_type="user",
                entity_id_field="user_id",
            )

        # Verify that the error was logged with detailed information.
        # spend_log_error formats the message via ``%`` interpolation, so
        # render the call args before asserting on substrings.
        assert mock_error_logger.called
        logged = mock_error_logger.call_args
        formatted = logged.args[0] % logged.args[1:]
        assert "Daily user spend batch upsert failed" in formatted
        assert "Table: LiteLLM_DailyUserSpend" in formatted
        assert "Rows: 1" in formatted
        assert "Unique constraint violation" in formatted


@pytest.mark.asyncio
async def test_update_daily_spend_re_raises_exception_after_logging():
    """
    Test that when batch upsert fails, the exception is properly re-raised after logging.
    This ensures that error handling continues to work correctly upstream.
    """

    def raise_connection_lost():
        raise ValueError("Database connection lost")

    prisma_client = _RecordingPrisma(execute_raw=raise_connection_lost)

    # Create a transaction
    daily_spend_transactions = {
        "test_key": {
            "user_id": "test-user",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }

    # Create a mock proxy_logging_obj with failure_handler as AsyncMock
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.failure_handler = AsyncMock()

    # Verify the exception is re-raised
    with pytest.raises(ValueError, match="Database connection lost"):
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=0,  # No retries to make test faster
            prisma_client=prisma_client,
            proxy_logging_obj=mock_proxy_logging,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="user",
            entity_id_field="user_id",
        )


@pytest.mark.asyncio
async def test_update_daily_spend_keeps_failed_transactions_for_retry():
    """
    A failed batch must stay in the caller's transaction dict, otherwise the
    Redis re-queue in _commit_spend_updates_to_db_with_redis has nothing left to
    push back and the spend is lost permanently.
    """

    def raise_outage():
        raise ValueError("simulated database outage")

    prisma_client = _RecordingPrisma(execute_raw=raise_outage)

    daily_spend_transactions = {
        "test_key": {
            "user_id": "test-user",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }
    expected = dict(daily_spend_transactions)

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.failure_handler = AsyncMock()

    with pytest.raises(ValueError, match="simulated database outage"):
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=0,
            prisma_client=prisma_client,
            proxy_logging_obj=mock_proxy_logging,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="user",
            entity_id_field="user_id",
        )

    assert daily_spend_transactions == expected


@pytest.mark.asyncio
async def test_update_daily_spend_drops_the_batch_whose_failure_cannot_be_resent():
    """A reply lost after the statement was sent may already have applied, so the batch is
    taken out of the caller's dict before the error propagates: whichever requeue the caller
    runs afterwards, the Redis restore included, cannot send it a second time."""

    def lose_the_reply() -> int:
        raise httpx.ReadTimeout("no reply")

    prisma_client = _RecordingPrisma(execute_raw=lose_the_reply)
    daily_spend_transactions = {"user-key": _daily_txn(user_id="user-1")}
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    with pytest.raises(httpx.ReadTimeout):
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=0,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="user",
            entity_id_field="user_id",
        )

    assert daily_spend_transactions == {}


@pytest.mark.asyncio
async def test_commit_key_spend_updates_includes_last_active():
    """
    Test that _commit_spend_updates_to_db sets last_active alongside spend
    when updating the key table.
    """
    db_writer = DBSpendUpdateWriter()

    # Create mock prisma client with transaction support
    mock_batcher = MagicMock()
    mock_batcher.litellm_verificationtoken = MagicMock()
    mock_batcher.litellm_verificationtoken.update_many = MagicMock()

    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)

    # Also mock the other table batchers to avoid errors
    mock_batcher.litellm_usertable = MagicMock()
    mock_batcher.litellm_usertable.update_many = MagicMock()
    mock_batcher.litellm_teamtable = MagicMock()
    mock_batcher.litellm_teamtable.update_many = MagicMock()
    mock_batcher.litellm_organizationtable = MagicMock()
    mock_batcher.litellm_organizationtable.update_many = MagicMock()
    mock_batcher.litellm_agentstable = MagicMock()
    mock_batcher.litellm_agentstable.update_many = MagicMock()

    mock_proxy_logging = MagicMock()

    db_spend_update_transactions = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {"hashed_token_abc": 0.05},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }

    before_call = datetime.now(timezone.utc)

    with patch("litellm.proxy.utils.raise_failed_update_spend_exception"):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=mock_proxy_logging,
            db_spend_update_transactions=db_spend_update_transactions,
        )

    after_call = datetime.now(timezone.utc)

    # Verify update_many was called on the key table
    mock_batcher.litellm_verificationtoken.update_many.assert_called_once()
    call_kwargs = mock_batcher.litellm_verificationtoken.update_many.call_args[1]

    # Verify the where clause targets the correct token
    assert call_kwargs["where"] == {"token": "hashed_token_abc"}

    # Verify data includes both spend increment and last_active
    assert call_kwargs["data"]["spend"] == {"increment": 0.05}
    assert "last_active" in call_kwargs["data"]

    # Verify last_active is a datetime within the expected range
    last_active = call_kwargs["data"]["last_active"]
    assert isinstance(last_active, datetime)
    assert before_call <= last_active <= after_call


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_increments_key_total_spend_alongside_spend():
    """
    The key table write must increment the lifetime total_spend by the same amount as the
    resettable spend, in the same update so the two cannot drift.
    """
    db_writer = DBSpendUpdateWriter()

    mock_batcher = MagicMock()
    mock_batcher.litellm_verificationtoken = MagicMock()
    mock_batcher.litellm_verificationtoken.update_many = MagicMock()

    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)

    db_spend_update_transactions = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {"hashed_token_abc": 0.05, "hashed_token_def": 1.25},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
        db_spend_update_transactions=db_spend_update_transactions,
    )

    calls = mock_batcher.litellm_verificationtoken.update_many.call_args_list
    assert [c.kwargs["where"] for c in calls] == [{"token": "hashed_token_abc"}, {"token": "hashed_token_def"}]
    for call, expected_cost in zip(calls, (0.05, 1.25)):
        assert call.kwargs["data"]["spend"] == {"increment": expected_cost}
        assert call.kwargs["data"]["total_spend"] == call.kwargs["data"]["spend"]


@pytest.mark.asyncio
async def test_shutdown_drain_finishes_the_rollups_update_database_started():
    """
    Regression for LIT-6027. The key, team and daily rollups ran in an unreferenced asyncio task,
    so the shutdown sequence (flush, drain_logging_tasks, flush) never waited for them and spend
    logs landed without matching daily rows. Once update_database returns, drain_logging_tasks
    must leave every rollup for that request in its queue.
    """
    db_writer: Final = DBSpendUpdateWriter()
    db_writer._insert_spend_log_to_db = AsyncMock()
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(return_value="success")
    fake_payload: Final = {
        "request_id": "req-lit-6027",
        "api_key": "hashed-key",
        "user": "test-user",
        "team_id": "test-team",
        "agent_id": None,
        "startTime": "2024-01-01T00:00:00",
        "endTime": "2024-01-01T00:00:01",
        "model": "gpt-4o-mini",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4o-mini",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.0,
        "metadata": '{"usage_object": {}}',
    }
    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch("litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload", return_value=fake_payload),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id="test-team",
            org_id=None,
            kwargs={"model": "gpt-4o-mini", "custom_llm_provider": "openai"},
            completion_response=MagicMock(),
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.1,
        )
        await drain_logging_tasks()

    spend: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert spend["key_list_transactions"] == {"test-token": 0.1}
    assert spend["team_list_transactions"] == {"test-team": 0.1}
    daily_user: Final = (
        await db_writer.daily_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    daily_team: Final = (
        await db_writer.daily_team_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    assert daily_user is not None and daily_team is not None
    (user_row,) = daily_user.values()
    (team_row,) = daily_team.values()
    assert (user_row["api_requests"], user_row["spend"]) == (1, 0.1)
    assert (team_row["api_requests"], team_row["spend"]) == (1, 0.1)


@pytest.mark.asyncio
async def test_team_spend_for_the_same_tool_name_on_two_mcp_servers_stays_on_separate_daily_rows() -> None:
    db_writer: Final = DBSpendUpdateWriter()
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(return_value="success")
    for server, spend in (("github-search", 0.25), ("jira-search", 0.5)):
        await db_writer.add_spend_log_transaction_to_daily_team_transaction(
            payload={  # pyright: ignore[reportArgumentType]  # only the fields the daily rollup reads
                "request_id": f"req-{server}",
                "api_key": "hashed-key",
                "user": "test-user",
                "team_id": "test-team",
                "startTime": "2024-01-01T00:00:00",
                "endTime": "2024-01-01T00:00:01",
                "model": "",
                "custom_llm_provider": "",
                "mcp_namespaced_tool_name": server,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "spend": spend,
                "metadata": '{"usage_object": {}}',
            },
            prisma_client=prisma,
        )

    daily_team: Final = (
        await db_writer.daily_team_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    assert daily_team is not None
    assert sorted((row["mcp_namespaced_tool_name"], row["spend"]) for row in daily_team.values()) == [
        ("github-search", 0.25),
        ("jira-search", 0.5),
    ]


async def _queue_shared_rollups(writer: DBSpendUpdateWriter, prisma: MagicMock, row: Mapping[str, object]) -> None:
    payload: Final = cast(
        SpendLogsPayload,
        {
            "request_id": "req",
            "user": "test-user",
            "end_user": "shared-end-user",
            "agent_id": "shared-agent",
            "request_tags": '["shared-tag"]',
            "startTime": "2024-01-01T00:00:00",
            "model_group": "group",
            "custom_llm_provider": "openai",
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "metadata": '{"usage_object": {}}',
            **row,
        },
    )
    await writer.add_spend_log_transaction_to_daily_org_transaction(payload, prisma, org_id="shared-org")
    await writer.add_spend_log_transaction_to_daily_end_user_transaction(payload, prisma)
    await writer.add_spend_log_transaction_to_daily_agent_transaction(payload, prisma)
    await writer.add_spend_log_transaction_to_daily_tag_transaction(payload, prisma)


@pytest.mark.parametrize(
    "queue_name",
    [
        "daily_org_spend_update_queue",
        "daily_end_user_spend_update_queue",
        "daily_agent_spend_update_queue",
        "daily_tag_spend_update_queue",
    ],
)
@pytest.mark.asyncio
async def test_shared_rollups_keep_callers_whose_key_and_model_join_to_the_same_text_on_separate_rows(
    queue_name: str,
) -> None:
    writer: Final = DBSpendUpdateWriter()
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(return_value="success")
    jane: Final = {"api_key": "jwt-session-jane", "model": "claude_haiku"}
    jane_claude: Final = {"api_key": "jwt-session-jane_claude", "model": "haiku"}
    for row in (
        {**jane, "spend": 0.25},
        {**jane_claude, "spend": 0.5},
        {**jane, "spend": 1.0},
        {**jane, "spend": 2.0, "mcp_namespaced_tool_name": "github-search"},
    ):
        await _queue_shared_rollups(writer, prisma, row)

    rows: Final = await _DAILY_SPEND_QUEUES[queue_name](
        writer
    ).flush_and_get_aggregated_daily_spend_update_transactions()

    assert sorted(
        (row["api_key"], row["model"], row["mcp_namespaced_tool_name"] or "", row["spend"], row["api_requests"])
        for row in rows.values()
    ) == [
        ("jwt-session-jane", "claude_haiku", "", 1.25, 2),
        ("jwt-session-jane", "claude_haiku", "github-search", 2.0, 1),
        ("jwt-session-jane_claude", "haiku", "", 0.5, 1),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("response_cost", [float("nan"), float("inf"), float("-inf")])
async def test_update_database_records_a_non_finite_response_cost_as_zero(response_cost: float) -> None:
    db_writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status = MagicMock(return_value="success")
    response: Final = litellm.ModelResponse(
        model="gpt-5.6-luna",
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id="test-team",
            org_id=None,
            kwargs={
                "model": "gpt-5.6-luna",
                "custom_llm_provider": "openai",
                "call_type": "acompletion",
                "litellm_call_id": "req-non-finite-cost",
                "response_cost": response_cost,
                "litellm_params": {"metadata": {"user_api_key": "hashed-key", "user_api_key_team_id": "test-team"}},
            },
            completion_response=response,
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=response_cost,
        )
        await drain_logging_tasks()

    assert [row["spend"] for row in prisma.spend_log_transactions] == [0]
    spend: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert spend["key_list_transactions"] == {"test-token": 0}
    assert spend["team_list_transactions"] == {"test-team": 0}
    daily_user: Final = (
        await db_writer.daily_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    daily_team: Final = (
        await db_writer.daily_team_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    assert daily_user is not None and daily_team is not None
    (user_row,) = daily_user.values()
    (team_row,) = daily_team.values()
    assert (user_row["api_requests"], user_row["spend"]) == (1, 0)
    assert (team_row["api_requests"], team_row["spend"]) == (1, 0)


_VIRTUAL_KEY_HASH: Final = hashlib.sha256(b"a virtual key").hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("logged_key", "key_alias", "key_spend"),
    [
        pytest.param("jwt-session-alice", None, {}, id="jwt_session_queues_no_key_spend"),
        pytest.param(
            "cli-session-alice", "cli-session-alice", {"cli-session-alice": 0.1}, id="cli_session_still_queues_its_key"
        ),
        pytest.param(_VIRTUAL_KEY_HASH, None, {_VIRTUAL_KEY_HASH: 0.1}, id="virtual_key_still_queues_its_key"),
    ],
)
async def test_update_database_queues_no_key_spend_for_a_jwt_session_and_every_other_charge_stays(
    logged_key: str, key_alias: str | None, key_spend: Mapping[str, float]
) -> None:
    db_writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status = MagicMock(return_value="success")
    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
    ):
        await db_writer.update_database(
            token=logged_key,
            user_id="alice",
            end_user_id=None,
            team_id="test-team",
            org_id=None,
            kwargs={
                "model": "gpt-5.6-luna",
                "custom_llm_provider": "openai",
                "call_type": "acompletion",
                "litellm_call_id": "req-jwt-session-key-spend",
                "litellm_params": {
                    "metadata": {
                        "user_api_key": logged_key,
                        "user_api_key_hash": logged_key,
                        "user_api_key_alias": key_alias,
                        "user_api_key_user_id": "alice",
                        "user_api_key_team_id": "test-team",
                    }
                },
            },
            completion_response=litellm.ModelResponse(
                model="gpt-5.6-luna", usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
            ),
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=0.1,
        )
        await drain_logging_tasks()

    spend: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    daily_team: Final = (
        await db_writer.daily_team_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    )
    assert spend["key_list_transactions"] == key_spend
    assert spend["user_list_transactions"] == {"alice": 0.1}
    assert spend["team_list_transactions"] == {"test-team": 0.1}
    assert [row["api_key"] for row in prisma.spend_log_transactions] == [logged_key]
    assert daily_team is not None
    assert [(row["api_key"], row["spend"]) for row in daily_team.values()] == [(logged_key, 0.1)]


@pytest.mark.asyncio
async def test_shutdown_drain_waits_for_an_in_flight_rollup_enqueue():
    """
    Regression for LIT-6027. A rollup enqueue that is still in flight when the shutdown drain
    starts (here: blocked on a full spend queue) must be finished by the time drain_logging_tasks
    returns, so the second shutdown flush commits it.
    """
    enqueue_started: Final = asyncio.Event()
    release_enqueue: Final = asyncio.Event()

    class _BlockedSpendQueue(SpendUpdateQueue):
        async def add_update(self, update: SpendUpdateQueueItem):
            enqueue_started.set()
            await release_enqueue.wait()
            await super().add_update(update)

    db_writer: Final = DBSpendUpdateWriter()
    db_writer.spend_update_queue = _BlockedSpendQueue()
    db_writer._insert_spend_log_to_db = AsyncMock()
    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
    ):
        await db_writer.update_database(
            token="t1",
            user_id=None,
            end_user_id=None,
            team_id="team-1",
            org_id=None,
            kwargs={"model": "gpt-4o-mini", "custom_llm_provider": "openai"},
            completion_response=MagicMock(),
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.1,
        )
        await enqueue_started.wait()
        drain: Final = asyncio.create_task(drain_logging_tasks())
        release_enqueue.set()
        await drain
        spend: Final = await db_writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()

    assert spend["key_list_transactions"] == {"t1": 0.1}
    assert spend["team_list_transactions"] == {"team-1": 0.1}


@pytest.mark.asyncio
async def test_batch_database_updates_isolation_on_failure(caplog: pytest.LogCaptureFixture):
    """
    Test that if one helper inside _batch_database_updates raises,
    all other helpers still execute and the failure is reported at ERROR with the request id.
    """
    db_writer = DBSpendUpdateWriter()

    # Make _update_key_db raise
    db_writer._update_key_db = AsyncMock(side_effect=RuntimeError("key db boom"))

    # All other helpers are normal mocks
    db_writer._update_user_db = AsyncMock()
    db_writer._update_team_db = AsyncMock()
    db_writer._update_org_db = AsyncMock()
    db_writer._update_tag_db = AsyncMock()
    db_writer._update_agent_db = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_user_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_end_user_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_agent_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_team_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_org_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_tag_transaction = AsyncMock()

    caplog.set_level(logging.ERROR, logger=verbose_proxy_logger.name)
    await db_writer._batch_database_updates(
        response_cost=0.1,
        user_id="u1",
        hashed_token="t1",
        team_id="team1",
        org_id="org1",
        end_user_id="eu1",
        prisma_client=MagicMock(),
        litellm_proxy_budget_name="budget",
        payload={"request_id": "req-iso", "key": "value"},
    )

    # _update_key_db raised, but all others should still have been called
    db_writer._update_user_db.assert_awaited_once()
    db_writer._update_key_db.assert_awaited_once()
    db_writer._update_team_db.assert_awaited_once()
    db_writer._update_org_db.assert_awaited_once()
    db_writer._update_tag_db.assert_awaited_once()
    db_writer._update_agent_db.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_user_transaction.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_end_user_transaction.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_agent_transaction.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_team_transaction.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_org_transaction.assert_awaited_once()
    db_writer.add_spend_log_transaction_to_daily_tag_transaction.assert_awaited_once()
    assert any(
        "_update_key_db" in record.getMessage() and "req-iso" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    )


@pytest.mark.asyncio
async def test_malformed_metadata_keeps_the_daily_rollup_row_and_is_reported(caplog: pytest.LogCaptureFixture):
    """
    Regression for LIT-6027. A spend log whose metadata is not JSON used to vanish from every
    daily rollup while the spend log itself persisted, with nothing above debug in the logs.
    """
    writer: Final = DBSpendUpdateWriter()
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(return_value="success")
    payload: Final = {
        "request_id": "req-bad-metadata",
        "user": "test-user",
        "startTime": "2024-01-01T00:00:00",
        "endTime": "2024-01-01T00:00:01",
        "api_key": "test-key",
        "model": "gpt-4o-mini",
        "custom_llm_provider": "openai",
        "model_group": "gpt-4o-mini",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "spend": 0.05,
        "metadata": "{not-json",
    }
    caplog.set_level(logging.ERROR, logger=verbose_proxy_logger.name)

    await writer.add_spend_log_transaction_to_daily_user_transaction(  # pyright: ignore[reportUnknownMemberType]  # prisma_client param is untyped on the writer
        payload=payload, prisma_client=prisma
    )

    daily: Final = await writer.daily_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    (row,) = daily.values()
    assert (row["api_requests"], row["spend"], row["prompt_tokens"]) == (1, 0.05, 100)
    assert any(
        "req-bad-metadata" in record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR
    )


@pytest.mark.asyncio
async def test_daily_agent_receives_deepcopied_payload():
    """
    Test that the daily agent handler receives a deepcopied payload (not the original).

    Previously, add_spend_log_transaction_to_daily_agent_transaction received the raw
    payload without a deepcopy, which was a mutation bug. This test goes through
    update_database() to verify the production deepcopy path.
    """
    db_writer = DBSpendUpdateWriter()

    # Capture the payload object that get_logging_payload returns (the "original")
    # and the payload the agent handler receives (should be a deepcopy)
    original_payload_ref = {}
    captured_agent_payloads = []

    async def capture_agent_payload(**kwargs):
        captured_agent_payloads.append(kwargs.get("payload"))

    # Mock all helpers
    db_writer._insert_spend_log_to_db = AsyncMock()
    db_writer._update_user_db = AsyncMock()
    db_writer._update_key_db = AsyncMock()
    db_writer._update_team_db = AsyncMock()
    db_writer._update_org_db = AsyncMock()
    db_writer._update_tag_db = AsyncMock()
    db_writer._update_agent_db = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_user_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_end_user_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_agent_transaction = AsyncMock(side_effect=capture_agent_payload)
    db_writer.add_spend_log_transaction_to_daily_team_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_org_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_tag_transaction = AsyncMock()

    # Mock get_logging_payload to return a known dict and capture its identity
    fake_payload = {
        "startTime": "2024-01-01T00:00:00",
        "endTime": "2024-01-01T00:01:00",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "spend": 0.0,
        "nested": {"a": 1},
    }
    original_payload_ref["obj"] = fake_payload  # store reference to the original

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=fake_payload,
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id="test-end-user",
            team_id="test-team",
            org_id="test-org",
            kwargs={"model": "gpt-4", "custom_llm_provider": "openai"},
            completion_response=MagicMock(),
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.1,
        )

        # Let the single batched task run
        await asyncio.sleep(0)

    # The agent handler should have been called
    assert len(captured_agent_payloads) == 1
    # The payload must NOT be the same object as the original (deepcopy occurred)
    assert captured_agent_payloads[0] is not original_payload_ref["obj"]
    # But it should have equivalent content
    assert captured_agent_payloads[0]["model"] == "gpt-4"
    assert captured_agent_payloads[0]["spend"] == 0.1


@pytest.mark.asyncio
async def test_commit_spend_updates_uses_pipeline():
    """
    Verify that _commit_spend_updates_to_db_with_redis uses
    get_all_transactions_from_redis_buffer_pipeline instead of 7 individual calls.
    """
    db_writer = DBSpendUpdateWriter()

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.store_in_memory_spend_updates_in_redis = AsyncMock()
    # Return all-None tuple (no data to commit); the pipeline yields 6 slots
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(None, None, None, None, None, None, None, None)
    )
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    mock_prisma_client = MagicMock()
    mock_proxy_logging = MagicMock()

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=mock_prisma_client,
        n_retry_times=1,
        proxy_logging_obj=mock_proxy_logging,
    )

    # Pipeline method should be called once
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline.assert_called_once()

    # Individual methods should NOT be called
    mock_redis_update_buffer.get_all_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_spend_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_team_spend_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_org_spend_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_end_user_spend_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_agent_spend_update_transactions_from_redis_buffer.assert_not_called()
    mock_redis_update_buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer.assert_not_called()


class _InMemoryRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.lists: dict[str, list[object]] = {}

    async def async_set_cache(self, key: str, value: str, nx: bool = False, **kwargs: object) -> bool | None:
        if nx and key in self.store:
            return None
        self.store[key] = json.dumps(value)
        return True

    async def async_get_cache(self, key: str, **kwargs: object) -> str | None:
        raw = self.store.get(key)
        return json.loads(raw) if raw is not None else None

    async def async_delete_cache(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0

    async def async_rpush_pipeline(self, rpush_list: list[RedisPipelineRpushOperation]) -> list[int]:
        for op in rpush_list:
            self.lists.setdefault(op["key"], []).extend(op["values"])
        return [len(self.lists[op["key"]]) for op in rpush_list]

    async def async_lpop_pipeline(self, lpop_list: list[RedisPipelineLpopOperation]) -> list[list[object] | None]:
        return [self.lists.pop(op["key"], None) for op in lpop_list]


@pytest.mark.asyncio
async def test_commit_with_redis_requeues_all_on_db_failure():
    """
    Regression for #33872: if the DB commit fails after the leader has already
    popped transactions from Redis, the popped transactions must be re-queued to
    Redis so a later tick can retry them, instead of being silently lost.
    """
    db_writer = DBSpendUpdateWriter()

    db_spend = {
        "user_list_transactions": {"user1": 1.5},
        "end_user_list_transactions": {},
        "key_list_transactions": {"key1": 1.5},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }
    daily_user = {"user_key1": {"spend": 1.5, "api_requests": 1}}

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(db_spend, daily_user, None, None, None, None, None, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    # Every DB write raises -> simulates a full database outage
    db_writer._commit_spend_updates_to_db = AsyncMock(side_effect=Exception("db down"))

    with patch.object(
        DBSpendUpdateWriter,
        "update_daily_user_spend",
        new=AsyncMock(side_effect=Exception("db down")),
    ):
        await db_writer._commit_spend_updates_to_db_with_redis(
            prisma_client=MagicMock(),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )

    # Both failed categories must be re-queued to Redis, nothing lost
    mock_redis_update_buffer.restore_transactions_to_redis.assert_awaited_once()
    _, kwargs = mock_redis_update_buffer.restore_transactions_to_redis.call_args
    assert kwargs["db_spend_update_transactions"] == db_spend
    assert kwargs["daily_spend_update_transactions"] == daily_user
    # The lock must still be released
    mock_pod_lock_manager.release_lock.assert_awaited_once()


@pytest.mark.asyncio
async def test_commit_with_redis_only_requeues_failed_category():
    """
    A partial DB failure must not re-queue categories that already committed,
    otherwise their spend would be double-counted on the next tick.
    """
    db_writer = DBSpendUpdateWriter()

    db_spend = {
        "user_list_transactions": {"user1": 1.5},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }
    daily_user = {"user_key1": {"spend": 1.5, "api_requests": 1}}

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(db_spend, daily_user, None, None, None, None, None, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    # db_spend commits fine; only the daily user commit fails
    db_writer._commit_spend_updates_to_db = AsyncMock()

    with patch.object(
        DBSpendUpdateWriter,
        "update_daily_user_spend",
        new=AsyncMock(side_effect=Exception("db down")),
    ):
        await db_writer._commit_spend_updates_to_db_with_redis(
            prisma_client=MagicMock(),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )

    mock_redis_update_buffer.restore_transactions_to_redis.assert_awaited_once()
    _, kwargs = mock_redis_update_buffer.restore_transactions_to_redis.call_args
    # Only the failed daily category is requeued; the committed db_spend is not
    assert kwargs == {"daily_spend_update_transactions": daily_user}


@pytest.mark.asyncio
async def test_commit_with_redis_no_requeue_on_success():
    """When all commits succeed, nothing should be re-queued to Redis."""
    db_writer = DBSpendUpdateWriter()

    db_spend = {
        "user_list_transactions": {"user1": 1.5},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(db_spend, None, None, None, None, None, None, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    db_writer._commit_spend_updates_to_db = AsyncMock()

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=MagicMock(),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    mock_redis_update_buffer.restore_transactions_to_redis.assert_not_awaited()


@pytest.mark.asyncio
async def test_commit_daily_tag_spend_requeues_on_db_failure():
    """A failed daily tag commit must re-queue the popped tag transactions and release the lock."""
    db_writer = DBSpendUpdateWriter()

    daily_tag = {"tag_key1": {"spend": 1.5, "api_requests": 1}}

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis = AsyncMock()
    mock_redis_update_buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer = AsyncMock(
        return_value=daily_tag
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    with patch.object(
        DBSpendUpdateWriter,
        "update_daily_tag_spend",
        new=AsyncMock(side_effect=Exception("db down")),
    ):
        await db_writer._commit_daily_tag_spend_to_db_with_redis(
            prisma_client=MagicMock(),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )

    mock_redis_update_buffer.restore_transactions_to_redis.assert_awaited_once_with(
        daily_tag_spend_update_transactions=daily_tag,
    )
    mock_pod_lock_manager.release_lock.assert_awaited_once()


@pytest.mark.asyncio
async def test_commit_daily_tag_spend_no_requeue_on_success():
    """A successful daily tag commit must not re-queue anything."""
    db_writer = DBSpendUpdateWriter()

    daily_tag = {"tag_key1": {"spend": 1.5, "api_requests": 1}}

    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis = AsyncMock()
    mock_redis_update_buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer = AsyncMock(
        return_value=daily_tag
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer

    mock_pod_lock_manager = AsyncMock()
    mock_pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    mock_pod_lock_manager.release_lock = AsyncMock()
    db_writer.pod_lock_manager = mock_pod_lock_manager

    with patch.object(
        DBSpendUpdateWriter,
        "update_daily_tag_spend",
        new=AsyncMock(),
    ):
        await db_writer._commit_daily_tag_spend_to_db_with_redis(
            prisma_client=MagicMock(),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )

    mock_redis_update_buffer.restore_transactions_to_redis.assert_not_awaited()
    mock_pod_lock_manager.release_lock.assert_awaited_once()


@pytest.mark.parametrize(
    "bucket_name,input_dict,table_attr,method_name,where_key,expected_order",
    [
        pytest.param(
            "user_list_transactions",
            {"user_c": 0.1, "user_a": 0.2, "user_b": 0.3},
            "litellm_usertable",
            "update_many",
            "user_id",
            ["user_a", "user_b", "user_c"],
            id="user",
        ),
        pytest.param(
            "key_list_transactions",
            {"tok_c": 0.1, "tok_a": 0.2, "tok_b": 0.3},
            "litellm_verificationtoken",
            "update_many",
            "token",
            ["tok_a", "tok_b", "tok_c"],
            id="key",
        ),
        pytest.param(
            "team_list_transactions",
            {"team_c": 0.1, "team_a": 0.2, "team_b": 0.3},
            "litellm_teamtable",
            "update_many",
            "team_id",
            ["team_a", "team_b", "team_c"],
            id="team",
        ),
        pytest.param(
            "org_list_transactions",
            {"org_c": 0.1, "org_a": 0.2, "org_b": 0.3},
            "litellm_organizationtable",
            "update_many",
            "organization_id",
            ["org_a", "org_b", "org_c"],
            id="org",
        ),
        pytest.param(
            "end_user_list_transactions",
            {"eu_c": 0.1, "eu_a": 0.2, "eu_b": 0.3},
            "litellm_endusertable",
            "upsert",
            "user_id",
            ["eu_a", "eu_b", "eu_c"],
            id="end_user",
        ),
        pytest.param(
            "tag_list_transactions",
            {"prod": 0.1, "customer-x": 0.2, "test": 0.3},
            "litellm_tagtable",
            "update_many",
            "tag_name",
            ["customer-x", "prod", "test"],
            id="tag",
        ),
        pytest.param(
            "agent_list_transactions",
            {"agent_c": 0.1, "agent_a": 0.2, "agent_b": 0.3},
            "litellm_agentstable",
            "update_many",
            "agent_id",
            ["agent_a", "agent_b", "agent_c"],
            id="agent",
        ),
    ],
)
@pytest.mark.asyncio
async def test_commit_spend_updates_iterates_in_sorted_order(
    bucket_name, input_dict, table_attr, method_name, where_key, expected_order
):
    """
    Every spend-bucket code path in _commit_spend_updates_to_db must iterate
    in sorted order so concurrent pods acquire row locks in the same order
    and avoid PostgreSQL deadlocks. Covers the 5 direct loops (user/key/team/
    team_member/org), the end_user path in ProxyUpdateSpend.update_end_user_spend,
    and the shared _update_entity_spend_in_db helper (tag, agent).
    """
    db_writer = DBSpendUpdateWriter()

    captured_where_values = []

    def capture(*, where, data):
        captured_where_values.append(where[where_key])

    mock_batcher = MagicMock()
    table_mock = MagicMock()
    setattr(table_mock, method_name, MagicMock(side_effect=capture))
    setattr(mock_batcher, table_attr, table_mock)

    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_transaction.query_raw = AsyncMock(return_value=[])

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.call_details = {}

    buckets = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }
    buckets[bucket_name] = input_dict

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=3,
        proxy_logging_obj=mock_proxy_logging,
        db_spend_update_transactions=buckets,
    )

    assert captured_where_values == expected_order


@pytest.mark.asyncio
async def test_update_database_does_not_deepcopy_on_request_path():
    """
    Regression for LIT-4088: copy.deepcopy must not run while the caller awaits
    update_database(). The deepcopy used to isolate the daily-spend helpers is
    relocated into the _batch_database_updates logging task, and the spend-log
    insert receives the payload directly (all consumers are read-only).

    Asserts:
    - zero copy.deepcopy calls happen on the awaited request path
    - the tracked rollup task still hands the daily helpers an isolated copy
      (mutating the original after the task ran does not bleed into it)
    - the spend-log insert receives the payload on the request path with the
      correct content
    """
    db_writer = DBSpendUpdateWriter()

    captured_batch_payloads = []
    captured_spend_log = {}

    async def capture_batch_payload(**kwargs):
        captured_batch_payloads.append(kwargs.get("payload"))

    async def capture_spend_log(**kwargs):
        payload = kwargs.get("payload")
        captured_spend_log["ref"] = payload
        captured_spend_log["model_at_call"] = payload["model"]

    db_writer._insert_spend_log_to_db = AsyncMock(side_effect=capture_spend_log)
    db_writer._update_user_db = AsyncMock()
    db_writer._update_key_db = AsyncMock()
    db_writer._update_team_db = AsyncMock()
    db_writer._update_org_db = AsyncMock()
    db_writer._update_tag_db = AsyncMock()
    db_writer._update_agent_db = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_user_transaction = AsyncMock(side_effect=capture_batch_payload)
    db_writer.add_spend_log_transaction_to_daily_end_user_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_agent_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_team_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_org_transaction = AsyncMock()
    db_writer.add_spend_log_transaction_to_daily_tag_transaction = AsyncMock()

    fake_payload = {
        "startTime": "2024-01-01T00:00:00",
        "endTime": "2024-01-01T00:01:00",
        "model": "gpt-4",
        "custom_llm_provider": "openai",
        "request_tags": '["prod-tag"]',
        "spend": 0.0,
        "nested": {"a": 1},
    }

    deepcopy_calls = []
    real_deepcopy = copy.deepcopy

    def counting_deepcopy(obj, *args, **kwargs):
        deepcopy_calls.append(obj)
        return real_deepcopy(obj, *args, **kwargs)

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", False),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=fake_payload,
        ),
        patch(
            "litellm.proxy.db.db_spend_update_writer.copy.deepcopy",
            counting_deepcopy,
        ),
    ):
        await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id="test-end-user",
            team_id="test-team",
            org_id="test-org",
            kwargs={"model": "gpt-4", "custom_llm_provider": "openai"},
            completion_response=MagicMock(),
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.1,
        )

        assert len(deepcopy_calls) == 0

        # The spend-log insert ran inline on the request path with the real payload.
        assert captured_spend_log["ref"] is fake_payload
        assert captured_spend_log["model_at_call"] == "gpt-4"
        assert fake_payload["spend"] == 0.1
        await drain_logging_tasks()

    assert len(deepcopy_calls) >= 1
    assert len(captured_batch_payloads) == 1
    batch_payload = captured_batch_payloads[0]
    assert batch_payload is not fake_payload
    assert batch_payload["model"] == "gpt-4"
    assert batch_payload["spend"] == 0.1

    # Mutating the original after the batch task captured its snapshot must not
    # leak into the daily helper's isolated copy.
    fake_payload["model"] = "MUTATED"
    fake_payload["nested"]["a"] = 999
    assert batch_payload["model"] == "gpt-4"
    assert batch_payload["nested"]["a"] == 1


@pytest.mark.asyncio
async def test_spend_update_path_never_queries_user_cache_with_none_user_id():
    """
    When user_id is None, the spend-update path must not perform a user-cache
    lookup at all. With a Redis-backed auth cache (enable_redis_auth_cache),
    a lookup with key=None raises redis.exceptions.DataError, which aborted
    _update_user_db before any spend updates were enqueued.

    This test fails on the old code twice over: the cache mock records the
    forbidden lookup, and the DataError it raises kills the end-user spend
    update that must survive.
    """
    db_writer = DBSpendUpdateWriter()

    strict_redis_backed_cache = MagicMock()
    strict_redis_backed_cache.async_get_cache = AsyncMock(side_effect=DataError("Invalid input of type: 'NoneType'"))

    with (
        patch.object(litellm, "max_budget", 0),
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", strict_redis_backed_cache),
        patch("litellm.proxy.proxy_server.litellm_proxy_budget_name", "litellm-proxy-budget"),
        patch(
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value={
                "startTime": "2024-01-01T00:00:00",
                "endTime": "2024-01-01T00:01:00",
                "model": "gpt-4",
                "custom_llm_provider": "openai",
                "spend": 0.0,
            },
        ),
    ):
        await db_writer.update_database(
            token=None,
            user_id=None,
            end_user_id="end-user-1",
            team_id=None,
            org_id=None,
            kwargs={"model": "gpt-4", "custom_llm_provider": "openai"},
            completion_response=MagicMock(),
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.1,
        )
        await asyncio.sleep(0)

    strict_redis_backed_cache.async_get_cache.assert_not_called()

    queued = await db_writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    end_user_updates = [u for u in queued if u["entity_type"] == Litellm_EntityType.END_USER]
    assert len(end_user_updates) == 1
    assert end_user_updates[0]["entity_id"] == "end-user-1"
    assert all(u["entity_type"] != Litellm_EntityType.USER for u in queued)


@pytest.mark.asyncio
async def test_update_user_db_enqueues_user_spend_without_cache_dependency():
    """
    _update_user_db needs no cache handle: it enqueues the user spend update
    (and the end-user one) purely from the ids it is given.
    """
    db_writer = DBSpendUpdateWriter()

    with patch.object(litellm, "max_budget", 0):
        await db_writer._update_user_db(
            response_cost=0.25,
            user_id="user-123",
            prisma_client=MagicMock(),
            litellm_proxy_budget_name="litellm-proxy-budget",
            end_user_id="end-user-9",
        )

    queued = await db_writer.spend_update_queue.flush_all_updates_from_in_memory_queue()
    by_type = {u["entity_type"]: u["entity_id"] for u in queued}
    assert by_type[Litellm_EntityType.USER] == "user-123"
    assert by_type[Litellm_EntityType.END_USER] == "end-user-9"


@pytest.mark.asyncio
async def test_daily_transaction_carries_compression_saved_tokens():
    """
    The daily transaction built from a SpendLog payload must carry
    compression_saved_tokens summed from both the native compression_savings
    metadata key and Headroom guardrail entries, alongside the cache token
    fields extracted from usage_object.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    metadata = {
        "usage_object": {"cache_read_input_tokens": 40, "cache_creation_input_tokens": 15},
        "litellm_gateway_injected_cache": "dep-of-the-compression-row",
        "compression_savings": {
            "tokens_before": 12000,
            "tokens_after": 5000,
            "tokens_saved": 7000,
            "source": "compression_interception",
        },
        "guardrail_information": [
            {
                "guardrail_name": "headroom-compressor",
                "guardrail_provider": "headroom",
                "guardrail_status": "success",
                "guardrail_response": {"tokens_before": 1000, "tokens_after": 400, "tokens_saved": 600},
            }
        ],
    }
    payload = {
        "request_id": "req-compression-1",
        "user": "test-user",
        "startTime": "2026-07-17T00:00:00",
        "api_key": "test-key",
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "model_group": "claude-sonnet-5",
        "model_id": "dep-of-the-compression-row",
        "call_type": "anthropic_messages",
        "prompt_tokens": 5000,
        "completion_tokens": 10,
        "spend": 0.05,
        "metadata": json.dumps(metadata),
    }

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["compression_saved_tokens"] == 7600
    assert transaction["cache_read_input_tokens"] == 40
    assert transaction["cache_creation_input_tokens"] == 15

    model_info = litellm.get_model_info(model="claude-sonnet-5", custom_llm_provider="anthropic")
    input_cost = model_info["input_cost_per_token"] or 0.0
    cache_read_cost = model_info.get("cache_read_input_token_cost") or input_cost
    cache_write_cost = model_info.get("cache_creation_input_token_cost") or input_cost
    assert transaction["compression_savings_spend"] == pytest.approx(7600 * input_cost)
    assert transaction["prompt_caching_savings_spend"] == pytest.approx(
        40 * max(input_cost - cache_read_cost, 0.0) - 15 * (cache_write_cost - input_cost)
    )
    assert transaction["compression_savings_spend"] > 0
    assert transaction["prompt_caching_savings_spend"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "estimate, recorded_savings, expected",
    [
        pytest.param(None, None, -0.005, id="plain-classifier-cost"),
        pytest.param({"version": 1, "status": "unknown"}, None, 0.0, id="unknown"),
        pytest.param({"version": 2, "status": "unknown"}, None, 0.0, id="unknown-v2"),
        pytest.param({"version": 1, "status": "unknown"}, -0.003, 0.0, id="unknown-stale-value"),
        pytest.param({"version": 0, "status": "estimated"}, -0.003, 0.0, id="unsupported-version"),
        pytest.param({"version": 1, "status": "estimated"}, -0.003, -0.003, id="estimated"),
        pytest.param(None, -0.003, -0.003, id="legacy"),
    ],
)
async def test_daily_transaction_compression_saved_tokens_zero_when_absent(
    estimate: dict[str, object] | None,
    recorded_savings: float | None,
    expected: float,
) -> None:
    """Requests without any compression metadata produce a zero count."""
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-no-compression",
        "user": "test-user",
        "startTime": "2026-07-17T00:00:00",
        "api_key": "test-key",
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "model_group": "claude-sonnet-5",
        "call_type": "anthropic_messages",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "spend": 0.01,
        "metadata": json.dumps(
            {
                "usage_object": {"prompt_tokens": 100, "completion_tokens": 10},
                "routing_decision": {"savings_baseline_model": "anthropic/claude-sonnet-5", "classifier_cost": 0.005},
                "autorouter_savings": recorded_savings,
                "autorouter_savings_estimate": estimate,
            }
        ),
    }

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["compression_saved_tokens"] == 0
    assert transaction["compression_savings_spend"] == 0
    assert transaction["prompt_caching_savings_spend"] == 0
    assert transaction["spend"] == 0.01
    assert transaction["autorouter_savings_spend"] == expected


# ---------------------------------------------------------------------------
# Budget window spend flush (LiteLLM_BudgetWindowSpend)
# ---------------------------------------------------------------------------


class _WindowSpendFakeBatcher:
    def __init__(self):
        self.calls = []

    def execute_raw(self, query, *args):
        self.calls.append((query, args))


class _WindowSpendFakeDB:
    """Minimal prisma_client.db that records the raw statements it is handed."""

    def __init__(self, existing_rows=None):
        self.existing_rows = existing_rows or []
        self.query_raw_calls = []
        self.batcher = _WindowSpendFakeBatcher()

    async def query_raw(self, query, *args):
        self.query_raw_calls.append((query, args))
        if "LiteLLM_BudgetWindowSpend" in query:
            return self.existing_rows
        return []

    @asynccontextmanager
    async def _tx(self):
        yield self

    def tx(self, timeout=None):
        return self._tx()

    @asynccontextmanager
    async def _batch(self):
        yield self.batcher

    def batch_(self):
        return self._batch()


class _WindowSpendFakePrisma:
    def __init__(self, db):
        self.db = db


def _window_spend_upserts(db):
    return [params for query, params in db.batcher.calls if "LiteLLM_BudgetWindowSpend" in query]


@pytest.mark.asyncio
async def test_window_spend_queue_is_flushed_without_redis_buffer():
    """The in-memory window queue must reach the DB on the same scheduler tick
    as the other spend queues when the Redis buffer is off."""
    db_writer = DBSpendUpdateWriter()
    await db_writer.window_spend_update_queue.add_update(
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-token",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=0.5,
        )
    )
    db = _WindowSpendFakeDB(
        existing_rows=[{"entity_type": "key", "entity_id": "hashed-token", "window_duration": "30d"}]
    )

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    upserts = _window_spend_upserts(db)
    assert len(upserts) == 1
    assert upserts[0][0] == "key"
    assert upserts[0][1] == "hashed-token"
    assert upserts[0][2] == "30d"
    assert upserts[0][5] == pytest.approx(0.5)
    assert db_writer.window_spend_update_queue.update_queue.qsize() == 0


@pytest.mark.asyncio
async def test_window_spend_queue_is_handed_to_the_redis_buffer():
    """Multi-pod deployments buffer through Redis, so the window queue has to
    ride the same rpush path as the daily queues."""
    db_writer = DBSpendUpdateWriter()
    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(None, None, None, None, None, None, None, None)
    )
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=MagicMock(),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    stored = mock_redis_update_buffer.store_in_memory_spend_updates_in_redis.call_args[1]
    assert stored["window_spend_update_queue"] is db_writer.window_spend_update_queue


@pytest.mark.asyncio
async def test_window_spend_transactions_from_redis_are_committed_by_the_lock_winner():
    db_writer = DBSpendUpdateWriter()
    window_transactions = (
        build_window_spend_transaction(
            entity_type="team",
            entity_id="team-1",
            window_duration="7d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=2.0,
        ),
    )
    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(None, None, None, None, None, None, window_transactions, None)
    )
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    db = _WindowSpendFakeDB(existing_rows=[{"entity_type": "team", "entity_id": "team-1", "window_duration": "7d"}])

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    upserts = _window_spend_upserts(db)
    assert len(upserts) == 1
    assert upserts[0][:3] == ("team", "team-1", "7d")
    assert upserts[0][5] == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_window_spend_transactions_are_not_committed_without_the_pod_lock():
    """Every pod buffers to Redis but only the lock winner may drain it."""
    db_writer = DBSpendUpdateWriter()
    mock_redis_update_buffer = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=False)
    db = _WindowSpendFakeDB()

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline.assert_not_called()
    assert _window_spend_upserts(db) == []


@pytest.mark.asyncio
async def test_failed_window_spend_commit_requeues_the_increments_and_continues_the_flush():
    """Budget enforcement trusts a current window row without reconciling it
    against LiteLLM_SpendLogs, so a dropped increment would let the key spend
    past its limit after the next reseed. The increments must go back on the
    queue, and the tool registry flush must still run."""
    db_writer = DBSpendUpdateWriter()
    transaction = build_window_spend_transaction(
        entity_type="key",
        entity_id="hashed-token",
        window_duration="30d",
        window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
        spend=0.5,
    )
    await db_writer.window_spend_update_queue.add_update(transaction)
    db = _WindowSpendFakeDB()
    db.query_raw = AsyncMock(side_effect=Exception("connection reset"))

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    requeued = await db_writer.window_spend_update_queue.flush_and_get_aggregated_window_spend_transactions()
    assert requeued == (transaction,)


class _DailySpendFakeDB(_WindowSpendFakeDB):
    """Records the daily rollup upserts it is handed and fails the ones aimed at one table."""

    def __init__(self, failing_table: str | None, failure: Exception | None = None) -> None:
        super().__init__()
        self.failing_table = failing_table
        self.failure = failure
        self.execute_raw_calls: list[Statement] = []

    async def execute_raw(self, query: str, *args: object) -> int:
        if self.failing_table is not None and self.failing_table in query:
            raise self.failure if self.failure is not None else Exception("connection reset")
        self.execute_raw_calls.append((query, args))
        return len(args)


def _daily_upserts(db: _DailySpendFakeDB, table: str) -> list[Statement]:
    return [statement for statement in db.execute_raw_calls if table in statement[0]]


def _postgres_rejection(sqlstate: str) -> RawQueryError:
    return RawQueryError(
        data={"user_facing_error": {"error_code": "P2010", "meta": {"code": sqlstate, "message": "db error"}}}
    )


def _batched_postgres_rejection(sqlstate: str) -> PrismaDataError:
    return PrismaDataError(
        data={
            "user_facing_error": {
                "is_panic": False,
                "message": "Error occurred during query execution:\nConnectorError(ConnectorError { "
                f'user_facing_error: None, kind: QueryError(PostgresError {{ code: "{sqlstate}", '
                'message: "db error", severity: "ERROR" }) })',
                "batch_request_idx": 0,
            }
        }
    )


_REQUEUE_SAFETY_CASES: Final = [
    pytest.param(httpx.ReadTimeout("no reply"), False, id="reply lost after the statement was sent"),
    pytest.param(httpx.ConnectError("refused"), True, id="statement never reached the database"),
    pytest.param(_postgres_rejection("23514"), False, id="postgres refused a constraint violation"),
    pytest.param(_batched_postgres_rejection("23514"), False, id="postgres refused a batched constraint violation"),
    pytest.param(_postgres_rejection("42P01"), True, id="table missing"),
]


@pytest.mark.parametrize(
    ("failure", "lands_on_the_next_tick"),
    [
        pytest.param(
            httpx.ReadTimeout("no reply"),
            False,
            id="reply lost after the statement was sent",
        ),
        pytest.param(
            httpx.ConnectError("refused"),
            True,
            id="statement never reached the database",
        ),
        pytest.param(_postgres_rejection("22021"), False, id="postgres refused the data itself"),
        pytest.param(_postgres_rejection("54000"), False, id="postgres refused a program limit violation"),
        pytest.param(
            _postgres_rejection("23502"),
            False,
            id="postgres refused a constraint violation",
        ),
        pytest.param(_postgres_rejection("42P01"), True, id="table missing"),
        pytest.param(_postgres_rejection("57014"), True, id="statement cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_failed_daily_spend_commit_is_requeued_only_when_the_rows_are_provably_uncommitted(
    failure: Exception, lands_on_the_next_tick: bool
):
    """A lost reply means the statement may already have applied, and re-sending it stacks a
    second increment into the same transaction (LIT-4823); a row Postgres refuses would fail
    every tick forever. Both are dropped loudly. Every other failure left nothing committed,
    so its rows go back on the queue and land on the next tick."""
    db_writer = DBSpendUpdateWriter()
    await db_writer.daily_spend_update_queue.add_update({"user-key": _daily_txn(user_id="user-1")})
    db = _DailySpendFakeDB(failing_table="LiteLLM_DailyUserSpend", failure=failure)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )
    db.failing_table = None
    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    assert len(_daily_upserts(db, "LiteLLM_DailyUserSpend")) == (1 if lands_on_the_next_tick else 0)
    assert db_writer.daily_spend_update_queue.update_queue.empty()


@pytest.mark.asyncio
async def test_failed_daily_spend_commit_drops_only_the_batch_that_was_sent():
    """A tick holding more than one batch of 100 rows sends them one statement at a time, and
    a reply lost on one statement says nothing about the batches after it: only the batch that
    was on the wire is dropped, the ones never sent go back on the queue and land next tick.
    """
    db_writer = DBSpendUpdateWriter()
    await db_writer.daily_spend_update_queue.add_update(
        {f"user-{i:03d}": _daily_txn(user_id=f"user-{i:03d}") for i in range(150)}
    )
    db = _DailySpendFakeDB(failing_table="LiteLLM_DailyUserSpend", failure=httpx.ReadTimeout("no reply"))
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )
    db.failing_table = None
    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    (upsert,) = _daily_upserts(db, "LiteLLM_DailyUserSpend")
    assert _row_values(upsert, "user_id") == [f"user-{i:03d}" for i in range(100, 150)]
    assert db_writer.daily_spend_update_queue.update_queue.empty()


@pytest.mark.asyncio
async def test_failed_daily_spend_commit_requeues_the_rows_and_flushes_the_other_tables():
    """With the Redis buffer off, a daily batch that failed to commit was discarded along
    with the tick's exception, so the Usage page stayed short of LiteLLM_SpendLogs for good.
    The uncommitted rows must go back on their queue and land on the next tick, and the
    other daily tables must still be flushed on the failing tick."""
    db_writer = DBSpendUpdateWriter()
    await db_writer.daily_spend_update_queue.add_update({"user-key": _daily_txn(user_id="user-1")})
    team_txn = {key: value for key, value in _daily_txn().items() if key != "user_id"} | {"team_id": "team-1"}
    await db_writer.daily_team_spend_update_queue.add_update({"team-key": team_txn})
    db = _DailySpendFakeDB(failing_table="LiteLLM_DailyUserSpend")
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    assert _daily_upserts(db, "LiteLLM_DailyUserSpend") == []
    (team_upsert,) = _daily_upserts(db, "LiteLLM_DailyTeamSpend")
    assert _row_values(team_upsert, "team_id") == ["team-1"]

    db.failing_table = None
    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    (user_upsert,) = _daily_upserts(db, "LiteLLM_DailyUserSpend")
    assert _row_values(user_upsert, "user_id") == ["user-1"]
    assert _row_values(user_upsert, "spend") == [0.1]
    assert len(_daily_upserts(db, "LiteLLM_DailyTeamSpend")) == 1
    assert db_writer.daily_spend_update_queue.update_queue.empty()


@pytest.mark.asyncio
async def test_failed_daily_tag_spend_commit_requeues_the_rows():
    """The tag rollup drains on its own scheduler job with the same no-Redis drop:
    a failed LiteLLM_DailyTagSpend commit has to put the rows back for the next tick."""
    db_writer = DBSpendUpdateWriter()
    tag_txn = {key: value for key, value in _daily_txn().items() if key != "user_id"} | {"tag": "tag-1"}
    await db_writer.daily_tag_spend_update_queue.add_update({"tag-key": tag_txn})
    db = _DailySpendFakeDB(failing_table="LiteLLM_DailyTagSpend")
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_daily_tag_spend_to_db(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    assert _daily_upserts(db, "LiteLLM_DailyTagSpend") == []
    assert not db_writer.daily_tag_spend_update_queue.update_queue.empty()

    db.failing_table = None
    await db_writer._commit_daily_tag_spend_to_db(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    (tag_upsert,) = _daily_upserts(db, "LiteLLM_DailyTagSpend")
    assert _row_values(tag_upsert, "tag") == ["tag-1"]
    assert _row_values(tag_upsert, "spend") == [0.1]
    assert db_writer.daily_tag_spend_update_queue.update_queue.empty()


@pytest.mark.asyncio
async def test_failed_window_spend_commit_from_redis_is_restored_to_redis():
    """The Redis drain is destructive, so a failed window commit has to push
    the popped increments back exactly like the other spend categories."""
    db_writer = DBSpendUpdateWriter()
    window_transactions = (
        build_window_spend_transaction(
            entity_type="team",
            entity_id="team-1",
            window_duration="7d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=2.0,
        ),
    )
    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(None, None, None, None, None, None, window_transactions, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    db = _WindowSpendFakeDB()
    db.query_raw = AsyncMock(side_effect=Exception("connection reset"))

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    assert _window_spend_upserts(db) == []
    mock_redis_update_buffer.restore_transactions_to_redis.assert_awaited_once_with(
        window_spend_update_transactions=window_transactions
    )
    db_writer.pod_lock_manager.release_lock.assert_awaited_once()


@pytest.mark.parametrize(("failure", "safe_to_resend"), _REQUEUE_SAFETY_CASES)
@pytest.mark.asyncio
async def test_failed_per_entity_increment_from_redis_restores_only_what_may_still_be_sent(
    failure: Exception, safe_to_resend: bool
):
    db_writer = DBSpendUpdateWriter()
    db_spend_transactions = _empty_spend_transactions(
        user_list_transactions={"user-1": 1.5},
        key_list_transactions={"key-1": 1.5},
        team_list_transactions={"team-1": 1.5},
    )
    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(db_spend_transactions, None, None, None, None, None, None, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)

    mock_batcher = MagicMock()
    for table_name in (
        "litellm_usertable",
        "litellm_verificationtoken",
        "litellm_teamtable",
        "litellm_teammembership",
        "litellm_organizationtable",
        "litellm_organizationmembership",
        "litellm_projecttable",
        "litellm_tagtable",
        "litellm_modelaccessgroupbudgettable",
        "litellm_agentstable",
    ):
        setattr(mock_batcher, table_name, MagicMock())
    mock_batcher.litellm_verificationtoken.update_many.side_effect = failure

    class _BatchContext:
        async def __aenter__(self):
            return mock_batcher

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    class _Transaction:
        def batch_(self):
            return _BatchContext()

        async def execute_raw(self, query: str, *args: object) -> int:
            return 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_Transaction())
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    with patch(  # test-quality-ok: retry sleeps are disabled to exercise ConnectError without waiting
        "litellm.proxy.db.db_spend_update_writer.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        await db_writer._commit_spend_updates_to_db_with_redis(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=proxy_logging_obj,
        )

    restores = mock_redis_update_buffer.restore_transactions_to_redis.await_args_list
    assert [
        {name: rows for name, rows in call.kwargs["db_spend_update_transactions"].items() if rows} for call in restores
    ] == ([{"key_list_transactions": {"key-1": 1.5}}] if safe_to_resend else [])
    mock_batcher.litellm_teamtable.update_many.assert_called_once()
    mock_batcher.litellm_usertable.update_many.assert_called_once()


@pytest.mark.parametrize(("failure", "safe_to_resend"), _REQUEUE_SAFETY_CASES)
@pytest.mark.asyncio
async def test_failed_window_spend_commit_from_redis_is_restored_only_when_safe_to_resend(
    failure: Exception, safe_to_resend: bool
):
    db_writer = DBSpendUpdateWriter()
    window_transactions = (
        build_window_spend_transaction(
            entity_type="team",
            entity_id="team-1",
            window_duration="7d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=2.0,
        ),
    )
    mock_redis_update_buffer = AsyncMock()
    mock_redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(None, None, None, None, None, None, window_transactions, None)
    )
    mock_redis_update_buffer.restore_transactions_to_redis = AsyncMock()
    db_writer.redis_update_buffer = mock_redis_update_buffer
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    db = _WindowSpendFakeDB()
    db.query_raw = AsyncMock(side_effect=failure)

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    assert _window_spend_upserts(db) == []
    if safe_to_resend:
        mock_redis_update_buffer.restore_transactions_to_redis.assert_awaited_once_with(
            window_spend_update_transactions=window_transactions
        )
    else:
        mock_redis_update_buffer.restore_transactions_to_redis.assert_not_awaited()
    db_writer.pod_lock_manager.release_lock.assert_awaited_once()


@pytest.mark.parametrize(("failure", "safe_to_resend"), _REQUEUE_SAFETY_CASES)
@pytest.mark.asyncio
async def test_failed_window_spend_commit_is_requeued_only_when_the_rows_are_provably_uncommitted(
    failure: Exception, safe_to_resend: bool
):
    class _WindowSpendFailureDB(_WindowSpendFakeDB):
        def __init__(self, failure: Exception | None) -> None:
            super().__init__()
            self.failure = failure

        async def query_raw(self, query, *args):
            if self.failure is not None:
                raise self.failure
            return await super().query_raw(query, *args)

    db_writer = DBSpendUpdateWriter()
    transaction = build_window_spend_transaction(
        entity_type="key",
        entity_id="hashed-token",
        window_duration="30d",
        window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
        spend=0.5,
    )
    await db_writer.window_spend_update_queue.add_update(transaction)
    db = _WindowSpendFailureDB(failure)

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )
    db.failure = None
    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(db),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    assert len(_window_spend_upserts(db)) == (1 if safe_to_resend else 0)
    assert db_writer.window_spend_update_queue.update_queue.empty()


def _engine_error(message: str, error_code: str | None = None) -> EngineRequestError:
    """What prisma raises for a failed COMMIT: the engine's 500, which carries no SQLSTATE."""
    return EngineRequestError(
        SimpleNamespace(status=500), json.dumps({"is_panic": False, "message": message, "error_code": error_code})
    )


def _connector_error(reply: str) -> EngineRequestError:
    return _engine_error(f"Error in connector: Error querying the database: {reply}")


_CONNECTION_LOSSES: Final = [
    pytest.param("statement", _engine_error("Server has closed the connection.", "P1017"), True, id="before COMMIT"),
    pytest.param("commit", _engine_error("Server has closed the connection.", "P1017"), False, id="P1017"),
    *(
        pytest.param("commit", _connector_error(reply), False, id=reply)
        for reply in (
            "FATAL: terminating connection due to administrator command",
            "FATAL: server conn crashed?",
            "FATAL: pgbouncer is shutting down",
            "FATAL: a wording no pooler uses yet",
            "ERROR: odyssey: c1: remote server read/write error s1",
            "FATAL: canceling statement due to a wording no pooler uses yet",
            "Connection reset by peer (os error 104)",
            "unexpected end of file",
        )
    ),
    pytest.param("commit", httpx.ReadError("engine died"), False, id="query engine lost during COMMIT"),
    pytest.param("commit", AttributeError("'NoneType' object has no attribute 'get'"), False, id="unreadable reply"),
    pytest.param("commit", httpx.ConnectError("refused"), True, id="COMMIT never left the proxy"),
    pytest.param(
        "commit",
        _engine_error("Transaction failed due to a write conflict or a deadlock. Please retry", "P2034"),
        True,
        id="postgres rolled the COMMIT back",
    ),
    *(
        pytest.param("commit", _connector_error(reply), True, id=reply)
        for reply in (
            'ERROR: could not extend file "base/16384/24576": No space left on device',
            'ERROR: could not extend file "base/16384/24576": wrote only 4096 of 8192 bytes at block 7',
            "ERROR: canceling statement due to lock timeout",
            "ERROR: canceling statement due to user request",
        )
    ),
    pytest.param(
        "commit", UnprocessableEntityError(SimpleNamespace(status=422)), True, id="transaction expired before COMMIT"
    ),
]


class _ConnectionLosingDB(_DailySpendFakeDB):
    """Loses the connection once, either while a statement runs or after the server took the COMMIT."""

    def __init__(self, losing_at: str, failure: Exception) -> None:
        super().__init__(failing_table=None)
        self.losing_at: str | None = losing_at
        self.loss = failure

    def _lose(self, phase: str) -> None:
        if self.losing_at == phase:
            self.losing_at = None
            raise self.loss

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_ConnectionLosingDB"]:
        yield self
        self._lose("commit")


class _DailyConnectionLosingDB(_ConnectionLosingDB):
    async def execute_raw(self, query: str, *args: object) -> int:
        if "LiteLLM_DailyUserSpend" in query:
            self._lose("statement")
        return await super().execute_raw(query, *args)


class _WindowConnectionLosingDB(_ConnectionLosingDB):
    @asynccontextmanager
    async def _batch(self):
        self._lose("statement")
        yield self.batcher


@pytest.mark.parametrize(("losing_at", "failure", "sent_again"), _CONNECTION_LOSSES)
@pytest.mark.asyncio
async def test_daily_spend_is_not_sent_again_when_the_connection_is_lost_during_commit(
    losing_at: str, failure: Exception, sent_again: bool
):
    db_writer = DBSpendUpdateWriter()
    await db_writer.daily_spend_update_queue.add_update({"user-key": _daily_txn(user_id="user-1")})
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(_DailyConnectionLosingDB(losing_at, failure)),
        n_retry_times=0,
        proxy_logging_obj=proxy_logging_obj,
    )

    assert db_writer.daily_spend_update_queue.update_queue.empty() is not sent_again


@pytest.mark.parametrize(("losing_at", "failure", "sent_again"), _CONNECTION_LOSSES)
@pytest.mark.asyncio
async def test_window_spend_is_not_sent_again_when_the_connection_is_lost_during_commit(
    losing_at: str, failure: Exception, sent_again: bool
):
    db_writer = DBSpendUpdateWriter()
    await db_writer.window_spend_update_queue.add_update(
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-token",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=0.5,
        )
    )

    await db_writer._commit_spend_updates_to_db_without_redis_buffer(
        prisma_client=_WindowSpendFakePrisma(_WindowConnectionLosingDB(losing_at, failure)),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(),
    )

    assert db_writer.window_spend_update_queue.update_queue.empty() is not sent_again


@pytest.mark.parametrize(("losing_at", "failure", "sent_again"), _CONNECTION_LOSSES)
@pytest.mark.asyncio
async def test_key_spend_from_redis_is_not_restored_when_the_connection_is_lost_during_commit(
    losing_at: str, failure: Exception, sent_again: bool
):
    db_writer = DBSpendUpdateWriter()
    transactions = _empty_spend_transactions(key_list_transactions={"hashed-token": 0.5})
    db_writer.redis_update_buffer = AsyncMock()
    db_writer.redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline = AsyncMock(
        return_value=(transactions, None, None, None, None, None, None, None)
    )
    db_writer.pod_lock_manager = AsyncMock()
    db_writer.pod_lock_manager.acquire_lock = AsyncMock(return_value=True)
    db = _WindowConnectionLosingDB(losing_at, failure)
    db.batcher = MagicMock()
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    await db_writer._commit_spend_updates_to_db_with_redis(
        prisma_client=_WindowSpendFakePrisma(db), n_retry_times=0, proxy_logging_obj=proxy_logging_obj
    )

    assert db_writer.redis_update_buffer.restore_transactions_to_redis.await_count == int(sent_again)


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_does_not_stamp_key_settings_updated_at():
    """Spend flushes must leave settings_updated_at alone, or it decays into
    another `updated_at` and stops being an audit signal."""
    db_writer = DBSpendUpdateWriter()

    mock_batcher = MagicMock()
    mock_batcher.litellm_verificationtoken = MagicMock()
    mock_batcher.litellm_verificationtoken.update_many = MagicMock()
    mock_batcher.litellm_usertable = MagicMock()
    mock_batcher.litellm_usertable.update_many = MagicMock()
    mock_batcher.litellm_teamtable = MagicMock()
    mock_batcher.litellm_teamtable.update_many = MagicMock()
    mock_batcher.litellm_teammembership = MagicMock()
    mock_batcher.litellm_teammembership.update_many = MagicMock()
    mock_batcher.litellm_organizationtable = MagicMock()
    mock_batcher.litellm_organizationtable.update_many = MagicMock()
    mock_batcher.litellm_tagtable = MagicMock()
    mock_batcher.litellm_tagtable.update_many = MagicMock()
    mock_batcher.litellm_agentstable = MagicMock()
    mock_batcher.litellm_agentstable.update_many = MagicMock()

    mock_transaction = AsyncMock()
    mock_transaction.__aenter__ = AsyncMock(return_value=mock_transaction)
    mock_transaction.__aexit__ = AsyncMock(return_value=False)
    mock_transaction.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=mock_transaction)

    token = "hashed-token-abc"
    response_cost = 0.25
    db_spend_update_transactions = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {token: response_cost},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }

    with patch("litellm.proxy.utils.raise_failed_update_spend_exception"):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
            db_spend_update_transactions=db_spend_update_transactions,
        )

    mock_batcher.litellm_verificationtoken.update_many.assert_called_once()
    call_kwargs = mock_batcher.litellm_verificationtoken.update_many.call_args[1]
    assert call_kwargs["where"] == {"token": token}
    assert set(call_kwargs["data"]) == {"spend", "total_spend", "last_active"}
    assert call_kwargs["data"]["spend"] == {"increment": response_cost}


@pytest.mark.asyncio
async def test_commit_spend_updates_to_db_reports_each_completed_table():
    db_writer = DBSpendUpdateWriter()
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(MagicMock()))
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.call_details = {}
    on_table_committed = MagicMock()

    await db_writer._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging_obj,
        db_spend_update_transactions=_empty_spend_transactions(
            org_member_list_transactions={},
            project_list_transactions={},
            model_access_group_list_transactions={},
        ),
        on_table_committed=on_table_committed,
    )

    assert on_table_committed.call_args_list == [
        call("org_list_transactions"),
        call("org_member_list_transactions"),
        call("team_list_transactions"),
        call("user_list_transactions"),
        call("end_user_list_transactions"),
        call("team_member_list_transactions"),
        call("key_list_transactions"),
        call("project_list_transactions"),
        call("tag_list_transactions"),
        call("model_access_group_list_transactions"),
        call("agent_list_transactions"),
        call("customer_org_list_transactions"),
        call("customer_team_list_transactions"),
        call("customer_member_list_transactions"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transactions, table",
    [
        pytest.param(
            {"team_member_list_transactions": {"team_id::t1::user_id::u1": 0.5}},
            "team_member_list_transactions",
            id="team membership spend landed before its cache invalidation failed",
        ),
        pytest.param(
            {"project_list_transactions": {"p1": 0.5}},
            "project_list_transactions",
            id="project spend landed before its cache invalidation failed",
        ),
    ],
)
async def test_commit_spend_updates_to_db_reports_table_committed_before_cache_invalidation(
    transactions: dict[str, dict[str, float]], table: _SpendTableName
):
    db_writer = DBSpendUpdateWriter()
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_good_tx(MagicMock()))
    user_api_key_cache = MagicMock()
    user_api_key_cache.async_delete_cache = AsyncMock(side_effect=ConnectionError("redis down"))
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.call_details = {"user_api_key_cache": user_api_key_cache}
    committed = []

    with pytest.raises(ConnectionError):
        await db_writer._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=0,
            proxy_logging_obj=proxy_logging_obj,
            db_spend_update_transactions=_empty_spend_transactions(**transactions),
            on_table_committed=committed.append,
        )

    user_api_key_cache.async_delete_cache.assert_awaited_once()
    assert committed[-1] == table
    assert _spend_tables_left_to_send(_empty_spend_transactions(**transactions), committed, ConnectionError()) is None


@pytest.mark.asyncio
async def test_daily_transaction_internal_call_keeps_spend_but_not_request_counts():
    """Internal sub-calls (auto-router classifier, shadow eval's shadow and judge) bill
    spend and tokens to the key but are not requests the caller made: api_requests,
    successful_requests, and autorouter_savings_spend must all stay zero for them."""
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    def _payload(metadata: dict) -> dict:
        return {
            "request_id": "req-internal-1",
            "user": "test-user",
            "startTime": "2026-08-11T00:00:00",
            "api_key": "test-key",
            "model": "claude-sonnet-5",
            "custom_llm_provider": "anthropic",
            "model_group": "claude-sonnet-5",
            "call_type": "acompletion",
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "spend": 0.05,
            "metadata": json.dumps(metadata),
        }

    internal = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=_payload({"internal_call_origin": "shadow_eval_judge"}),
        prisma_client=mock_prisma,
        type="user",
    )
    user_sent = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=_payload({}),
        prisma_client=mock_prisma,
        type="user",
    )

    assert internal is not None and user_sent is not None
    assert internal["spend"] == 0.05
    assert internal["prompt_tokens"] == 100
    assert internal["api_requests"] == 0
    assert internal["successful_requests"] == 0
    assert internal["failed_requests"] == 0
    assert internal["autorouter_savings_spend"] == 0.0
    assert user_sent["api_requests"] == 1
    assert user_sent["successful_requests"] == 1


def _response_time_payload(request_duration_ms: object, metadata: dict | None = None) -> dict:
    return {
        "request_id": "req-timed-1",
        "user": "test-user",
        "startTime": "2026-09-15T00:00:00",
        "api_key": "test-key",
        "model": "gpt-5.5",
        "custom_llm_provider": "openai",
        "model_group": "gpt-5.5",
        "call_type": "acompletion",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "spend": 0.01,
        "request_duration_ms": request_duration_ms,
        "metadata": json.dumps(metadata or {}),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("request_duration_ms", [1234, 0])
async def test_daily_transaction_rolls_up_response_time_for_successful_requests(request_duration_ms: int):
    """A successful user-sent request contributes its request_duration_ms to the daily
    response-time sum and counts as one timed request, including a 0 ms duration."""
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=_response_time_payload(request_duration_ms),
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["total_response_time_ms"] == request_duration_ms
    assert transaction["timed_requests"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_status", "request_duration_ms", "metadata"),
    [
        ("failure", 1234, {}),
        ("success", None, {}),
        ("success", -5, {}),
        ("success", "1234", {}),
        ("success", 1234, {"internal_call_origin": "shadow_eval_judge"}),
    ],
    ids=["failed", "missing", "negative", "non_int", "internal_call"],
)
async def test_daily_transaction_excludes_untimed_requests_from_response_time(
    request_status: str, request_duration_ms: object, metadata: dict
):
    """Failed, internal, and missing/invalid-duration requests never enter the response-time
    average: both the duration sum and the timed_requests denominator stay at zero."""
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value=request_status)

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=_response_time_payload(request_duration_ms, metadata),
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["total_response_time_ms"] == 0
    assert transaction["timed_requests"] == 0


def _deadlock_error():
    from prisma.errors import RawQueryError

    return RawQueryError(
        data={"user_facing_error": {"error_code": "P2034", "meta": {"table": "LiteLLM_VerificationToken"}}}
    )


def _empty_spend_transactions(**overrides):
    base = {
        "user_list_transactions": {},
        "end_user_list_transactions": {},
        "key_list_transactions": {},
        "team_list_transactions": {},
        "team_member_list_transactions": {},
        "org_list_transactions": {},
        "tag_list_transactions": {},
        "agent_list_transactions": {},
    }
    return {**base, **overrides}


def _good_tx(mock_batcher):
    tx = AsyncMock()
    tx.__aenter__ = AsyncMock(return_value=tx)
    tx.__aexit__ = engine_call(False)
    tx.query_raw = engine_call([])
    tx.batch_ = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_batcher),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    return tx


def _failing_tx(error):
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(side_effect=error)
    tx.__aexit__ = AsyncMock(return_value=False)
    return tx


@pytest.mark.asyncio
async def test_commit_spend_updates_retries_deadlock_then_commits(monkeypatch):
    """Regression: a deadlock on the key-spend UPDATE is retried and commits the increment exactly once."""
    slept = []
    monkeypatch.setattr(
        "litellm.proxy.db.db_spend_update_writer.asyncio.sleep",
        AsyncMock(side_effect=lambda s: slept.append(s)),
    )

    mock_batcher = MagicMock()
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=[_failing_tx(_deadlock_error()), _good_tx(mock_batcher)])

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    await DBSpendUpdateWriter()._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=3,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=_empty_spend_transactions(key_list_transactions={"sk-abc": 0.5}),
    )

    assert mock_prisma_client.db.tx.call_count == 2
    mock_batcher.litellm_verificationtoken.update_many.assert_called_once()
    call_kwargs = mock_batcher.litellm_verificationtoken.update_many.call_args[1]
    assert call_kwargs["where"] == {"token": "sk-abc"}
    assert call_kwargs["data"]["spend"] == {"increment": 0.5}
    assert len(slept) == 1
    proxy_logging.failure_handler.assert_not_called()


@pytest.mark.asyncio
async def test_commit_spend_updates_raises_after_exhausting_deadlock_retries(monkeypatch):
    """A deadlock that never clears must surface after the retry budget is spent, not loop or swallow."""
    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", AsyncMock(return_value=None))

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=lambda *a, **k: _failing_tx(_deadlock_error()))

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    from prisma.errors import RawQueryError

    with pytest.raises(RawQueryError):
        await DBSpendUpdateWriter()._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=2,
            proxy_logging_obj=proxy_logging,
            db_spend_update_transactions=_empty_spend_transactions(key_list_transactions={"sk-abc": 0.5}),
        )

    assert mock_prisma_client.db.tx.call_count == 3


@pytest.mark.asyncio
async def test_commit_spend_updates_does_not_retry_non_deadlock_data_error(monkeypatch):
    """A non-retryable data-layer error raises on the first attempt, never retried against the increment."""
    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", AsyncMock(return_value=None))

    from prisma.errors import UniqueViolationError

    non_deadlock = UniqueViolationError(
        data={"user_facing_error": {"error_code": "P2002", "meta": {"table": "LiteLLM_VerificationToken"}}}
    )
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=lambda *a, **k: _failing_tx(non_deadlock))

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    with pytest.raises(UniqueViolationError):
        await DBSpendUpdateWriter()._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=3,
            proxy_logging_obj=proxy_logging,
            db_spend_update_transactions=_empty_spend_transactions(key_list_transactions={"sk-abc": 0.5}),
        )

    mock_prisma_client.db.tx.assert_called_once()


@pytest.mark.asyncio
async def test_update_daily_spend_retries_deadlock(monkeypatch):
    """The daily-spend upsert path retries a deadlock on the bulk upsert and then drains successfully."""
    outcomes = iter([_deadlock_error(), None])

    def first_attempt_deadlocks():
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome
        return 1

    mock_prisma_client = _RecordingPrisma(execute_raw=first_attempt_deadlocks)
    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", AsyncMock(return_value=None))
    daily_spend_transactions = {"k1": _daily_txn()}
    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=3,
        prisma_client=mock_prisma_client,
        proxy_logging_obj=proxy_logging,
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert len(mock_prisma_client.db.statements) == 2
    assert daily_spend_transactions == {}
    proxy_logging.failure_handler.assert_not_called()


@pytest.mark.parametrize(
    "transactions_key, sample_key",
    [
        ("user_list_transactions", "user-1"),
        ("team_list_transactions", "team-1"),
        ("team_member_list_transactions", "team_id::team-1::user_id::user-1"),
        ("org_list_transactions", "org-1"),
        ("org_member_list_transactions", "organization_id::org-1::user_id::user-1"),
        ("tag_list_transactions", "tag-1"),
        ("agent_list_transactions", "agent-1"),
    ],
)
@pytest.mark.asyncio
async def test_commit_spend_updates_retries_deadlock_on_every_entity_path(monkeypatch, transactions_key, sample_key):
    """Every per-entity spend path, not just keys, retries a deadlock instead of dropping the increment."""
    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", AsyncMock(return_value=None))

    mock_batcher = MagicMock()
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=[_failing_tx(_deadlock_error()), _good_tx(mock_batcher)])

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()
    proxy_logging.call_details = {}

    await DBSpendUpdateWriter()._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=3,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=_empty_spend_transactions(**{transactions_key: {sample_key: 0.5}}),
    )

    assert mock_prisma_client.db.tx.call_count == 2
    proxy_logging.failure_handler.assert_not_called()


_SPEND_UPDATE_PATHS: Final = [
    ("key_list_transactions", "sk-abc"),
    ("user_list_transactions", "user-1"),
    ("team_list_transactions", "team-1"),
    ("team_member_list_transactions", "team_id::team-1::user_id::user-1"),
    ("org_list_transactions", "org-1"),
    ("org_member_list_transactions", "organization_id::org-1::user_id::user-1"),
    ("tag_list_transactions", "tag-1"),
    ("agent_list_transactions", "agent-1"),
]


@pytest.mark.parametrize("transactions_key, sample_key", _SPEND_UPDATE_PATHS)
@pytest.mark.asyncio
async def test_commit_spend_updates_retries_a_rollup_lock_timeout_then_commits(
    monkeypatch, transactions_key, sample_key
):
    """A spend UPDATE cancelled under ``lock_timeout`` (55P03) never took its row lock, so the
    transaction rolled back with nothing applied. Every entity path retries it like a deadlock
    and lands the increment exactly once, instead of raising and dropping the drained batch.
    """
    slept = []
    monkeypatch.setattr(
        "litellm.proxy.db.db_spend_update_writer.asyncio.sleep",
        AsyncMock(side_effect=lambda s: slept.append(s)),
    )

    mock_batcher = MagicMock()
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=[_failing_tx(_lock_timeout_error()), _good_tx(mock_batcher)])

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()
    proxy_logging.call_details = {}

    await DBSpendUpdateWriter()._commit_spend_updates_to_db(
        prisma_client=mock_prisma_client,
        n_retry_times=3,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=_empty_spend_transactions(**{transactions_key: {sample_key: 0.5}}),
    )

    assert {
        "transactions_opened": mock_prisma_client.db.tx.call_count,
        "backoff_sleeps": len(slept),
        "failure_handler_calls": proxy_logging.failure_handler.await_count,
    } == {"transactions_opened": 2, "backoff_sleeps": 1, "failure_handler_calls": 0}


@pytest.mark.asyncio
async def test_commit_spend_updates_raises_after_exhausting_lock_timeout_retries(monkeypatch):
    """A row that stays locked past every retry still surfaces as a failure rather than
    looping forever or being swallowed; the budget is the same one deadlocks get."""
    monkeypatch.setattr("litellm.proxy.db.db_spend_update_writer.asyncio.sleep", AsyncMock(return_value=None))

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.tx = MagicMock(side_effect=lambda *a, **k: _failing_tx(_lock_timeout_error()))

    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()

    with pytest.raises(PrismaDataError, match="lock timeout"):
        await DBSpendUpdateWriter()._commit_spend_updates_to_db(
            prisma_client=mock_prisma_client,
            n_retry_times=2,
            proxy_logging_obj=proxy_logging,
            db_spend_update_transactions=_empty_spend_transactions(key_list_transactions={"sk-abc": 0.5}),
        )

    assert mock_prisma_client.db.tx.call_count == 3


def _responses_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "native",
                "litellm_params": {"model": "openai/gpt-5.1", "api_key": "sk-test"},
                "model_info": {"id": "dep-native"},
            },
            {
                "model_name": "bridged",
                "litellm_params": {"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-test"},
                "model_info": {"id": "dep-bridged"},
            },
            {
                "model_name": "forced-bridge",
                "litellm_params": {"model": "openai/gpt-5.1", "api_key": "sk-test", "use_chat_completions_api": True},
                "model_info": {"id": "dep-forced-bridge"},
            },
            {
                "model_name": "native-router",
                "litellm_params": {
                    "model": "azure_ai/model_router/model-router",
                    "api_base": "https://res.services.ai.azure.com/api/projects/proj/openai/v1",
                    "api_key": "sk-test",
                },
                "model_info": {"id": "dep-native-router"},
            },
            {
                "model_name": "azure-openai-router",
                "litellm_params": {
                    "model": "azure/model-router",
                    "api_base": "https://res.services.ai.azure.com/openai/v1",
                    "api_key": "sk-test",
                },
                "model_info": {"id": "dep-azure-openai-router"},
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, model_id, expects_flush",
    [
        ("aresponses", "dep-bridged", True),
        ("responses", "dep-bridged", True),
        ("aresponses", "dep-forced-bridge", True),
        ("aresponses", None, True),
        ("aresponses", "dep-native", False),
        ("responses", "dep-native", False),
        ("acompletion", "dep-bridged", False),
        ("aresponses", "dep-native-router", True),
        ("aresponses", "dep-azure-openai-router", False),
    ],
)
async def test_insert_spend_log_asks_for_an_immediate_flush_only_on_rows_the_bridge_reads_back(
    call_type: str, model_id: str | None, expects_flush: bool
):
    """
    A `previous_response_id` chained straight off a bridged turn reads that turn's row from the
    DB, so it cannot sit in this worker's queue until the monitor's next poll. A native Responses
    provider holds the conversation itself, so its row waits for the batch write like a chat row.
    """
    db_writer = DBSpendUpdateWriter()
    prisma = _tool_usage_prisma()
    prisma.spend_log_flush_requested = asyncio.Event()
    payload = {"request_id": "req-1", "call_type": call_type, "model_id": model_id}

    await db_writer._insert_spend_log_to_db(payload=payload, prisma_client=prisma, llm_router=_responses_router())

    assert prisma.spend_log_transactions == [payload]
    assert prisma.spend_log_flush_requested.is_set() is expects_flush


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answered_id, expects_flush",
    [pytest.param("chatcmpl-turn-1", True, id="bridged-turn"), pytest.param("resp_turn_1", False, id="native-turn")],
)
async def test_a_native_deployment_row_flushes_at_once_when_the_chat_bridge_answered_its_turn(
    answered_id: str, expects_flush: bool
):
    from litellm.responses.utils import ResponsesAPIRequestUtils

    prisma: Final = _tool_usage_prisma()
    prisma.spend_log_flush_requested = asyncio.Event()
    payload: Final = {
        "request_id": ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="dep-native", response_id=answered_id
        ),
        "call_type": "aresponses",
        "model_id": "dep-native",
    }

    await DBSpendUpdateWriter()._insert_spend_log_to_db(
        payload=payload, prisma_client=prisma, llm_router=_responses_router()
    )

    assert prisma.spend_log_flush_requested.is_set() is expects_flush


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_a_chatgpt_responses_row_queues_without_a_default_chatgpt_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path / "no-default-login"))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
    own_login: Final = tmp_path / "team" / "auth.json"
    own_login.parent.mkdir()
    own_login.write_text(json.dumps({"access_token": "at-team", "account_id": "acct-team"}))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chatgpt-team",
                "litellm_params": {"model": "chatgpt/gpt-5.6-terra", "chatgpt_auth_file": str(own_login)},
                "model_info": {"id": "dep-chatgpt"},
            }
        ]
    )
    prisma: Final = _tool_usage_prisma()
    prisma.spend_log_flush_requested = asyncio.Event()
    payload: Final = {"request_id": "req-1", "call_type": "aresponses", "model_id": "dep-chatgpt"}

    await DBSpendUpdateWriter()._insert_spend_log_to_db(payload=payload, prisma_client=prisma, llm_router=router)

    assert prisma.spend_log_transactions == [payload]
    assert prisma.spend_log_flush_requested.is_set() is False


def _batch_cost_payload() -> dict:
    return {
        **_minimal_spend_payload(),
        "request_id": "batch_abc_batch_cost",
        "call_type": "aretrieve_batch",
        "status": "success",
    }


def _spend_logs_prisma(inserted: int, existing: object, taken_over: int = 1) -> MagicMock:
    prisma = _tool_usage_prisma()
    prisma.jsonify_object = lambda data: dict(data)
    prisma.writer_db = prisma.db
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_spendlogs.create_many = AsyncMock(return_value=inserted)
    prisma.db.litellm_spendlogs.find_unique = AsyncMock(return_value=existing)
    prisma.db.litellm_spendlogs.update_many = AsyncMock(return_value=taken_over)
    return prisma


async def _update_database_with(
    db_writer: DBSpendUpdateWriter,
    prisma: MagicMock,
    payload: dict,
    disable_spend_logs: bool = False,
    response_cost: float = 0.25,
) -> bool:
    with (
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.disable_spend_logs", disable_spend_logs
        ),
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.prisma_client", prisma
        ),
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"
        ),
        patch(  # test-quality-ok: update_database imports the payload builder inside its body, no seam
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=payload,
        ),
    ):
        charged = await db_writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={"model": "gpt-5.6-luna", "call_type": payload["call_type"]},
            completion_response=None,
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=response_cost,
        )
        await asyncio.sleep(0)
        return charged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inserted", "existing", "charged"),
    [
        (1, None, True),
        (
            0,
            SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.25),
            False,
        ),
        (
            0,
            SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.0),
            True,
        ),
        (
            0,
            SimpleNamespace(call_type="aretrieve_batch", status="failure", spend=0.0),
            True,
        ),
        (
            0,
            SimpleNamespace(call_type="aembedding", status="success", spend=0.25),
            True,
        ),
        (0, None, True),
    ],
    ids=[
        "first_retrieve_owns_the_row",
        "another_retrieve_already_charged",
        "an_older_proxy_left_a_zero_row_while_the_batch_ran",
        "failed_retrieve_holds_the_row",
        "client_chosen_call_id_holds_the_row",
        "row_gone_between_insert_and_lookup",
    ],
)
async def test_update_database_charges_a_batch_only_from_the_retrieve_that_wrote_its_row(
    inserted: int, existing: object, charged: bool
):
    """
    Every retrieve of one batch shares one spend row, so the insert that lands first is
    the charge and every later retrieve must leave the counters alone (LIT-7048). A row
    that recorded no charge must not be able to take the charge away: neither one a
    client planted under the batch id, nor the $0 row a pre-upgrade proxy wrote every
    time it polled the batch while it was still running.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(inserted, existing)

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload()) is charged

    claimed_rows = prisma.db.litellm_spendlogs.create_many.await_args.kwargs
    assert claimed_rows["skip_duplicates"] is True
    assert [(row["request_id"], row["spend"]) for row in claimed_rows["data"]] == [("batch_abc_batch_cost", 0.25)]
    assert prisma.spend_log_transactions == []
    assert db_writer._batch_database_updates.await_count == (1 if charged else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("taken_over", "charged"),
    [(1, True), (0, False)],
    ids=["this_retrieve_takes_it_over", "another_one_got_there_first"],
)
async def test_update_database_charges_a_batch_whose_row_a_pre_upgrade_poll_left_at_zero(
    taken_over: int, charged: bool
):
    """
    A proxy without this fix wrote the batch's row at $0 on every poll of a running batch,
    and the row outlives the upgrade, so the charge has to land on the row itself. Charging
    without writing it there would charge again on every later retrieve (LIT-7048).
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    existing = SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.0)
    prisma = _spend_logs_prisma(0, existing, taken_over)

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload()) is charged

    taken = prisma.db.litellm_spendlogs.update_many.await_args.kwargs
    assert taken["where"] == {
        "request_id": "batch_abc_batch_cost",
        "call_type": "aretrieve_batch",
        "status": "success",
        "spend": 0.0,
    }
    assert taken["data"]["spend"] == 0.25
    assert "request_id" not in taken["data"]
    assert db_writer._batch_database_updates.await_count == (1 if charged else 0)


@pytest.mark.asyncio
async def test_update_database_leaves_a_batch_whose_zero_row_it_could_not_take_over_to_the_next_retrieve():
    """
    A DB that refuses the takeover leaves the row reading $0, so charging here would charge
    the batch again on every later retrieve. The retrieve that does take the row over is the
    one that charges.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    existing = SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.0)
    prisma = _spend_logs_prisma(0, existing)
    prisma.db.litellm_spendlogs.update_many = AsyncMock(side_effect=RuntimeError("db unreachable"))

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload()) is False

    assert db_writer._batch_database_updates.await_count == 0


@pytest.mark.asyncio
async def test_update_database_leaves_a_batch_that_cost_nothing_to_the_retrieve_that_wrote_its_row():
    """
    A batch every line of which failed costs $0, so its row reads $0 for the honest reason
    and the retrieve that wrote it is still the one that accounted it. Taking that row over
    on every later retrieve would count one batch as many requests.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    existing = SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.0)
    prisma = _spend_logs_prisma(0, existing)

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload(), response_cost=0.0) is False

    prisma.db.litellm_spendlogs.update_many.assert_not_called()
    assert db_writer._batch_database_updates.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inserted", "existing", "charged"),
    [
        (1, None, True),
        (
            0,
            SimpleNamespace(call_type="aretrieve_batch", status="success", spend=0.25),
            False,
        ),
    ],
    ids=["first_retrieve_owns_the_row", "another_retrieve_already_charged"],
)
async def test_update_database_charges_a_batch_once_even_with_spend_logs_disabled(
    inserted: int, existing: object, charged: bool
):
    """
    disable_spend_logs drops the per-request logs, not the batch's charge, so the one row
    that makes a batch chargeable exactly once is still written and still read back.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(inserted, existing)

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload(), True) is charged

    assert prisma.db.litellm_spendlogs.create_many.await_count == 1
    assert db_writer._batch_database_updates.await_count == (1 if charged else 0)


@pytest.mark.asyncio
async def test_update_database_writes_no_ordinary_spend_row_with_spend_logs_disabled():
    """The batch carve-out above stays a carve-out: every other row still goes unwritten."""
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(1, None)
    payload = {**_batch_cost_payload(), "call_type": "acompletion"}

    assert await _update_database_with(db_writer, prisma, payload, True) is True

    prisma.db.litellm_spendlogs.create_many.assert_not_called()
    assert prisma.spend_log_transactions == []
    assert db_writer._batch_database_updates.await_count == 1


_BATCH_CLAIM_FIELDS = {"request_id", "call_type", "status", "spend", "startTime", "endTime"}


def _logged_batch_cost_payload() -> dict:
    return {
        **_batch_cost_payload(),
        "api_key": "0e5b0e9e5f",
        "model": "gpt-5.6-luna",
        "user": "test-user",
        "metadata": '{"batch_models": ["gpt-5.6-luna"]}',
        "requester_ip_address": "127.0.0.1",
        "proxy_server_request": '{"headers": {"user-agent": "litellm-batch-cost-check"}}',
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disable_spend_logs", "logs_the_request"),
    [(False, True), (True, False)],
    ids=["spend_logs_on", "spend_logs_off"],
)
async def test_update_database_claims_a_batch_without_logging_the_request_that_polled_it(
    disable_spend_logs: bool, logs_the_request: bool
):
    """
    disable_spend_logs has to keep meaning that no request gets logged, and the batch's cost
    row is the one row it cannot drop, so with logging off that row carries only what tells
    the retrieves apart: no metadata, no requester IP, no key, model, or token counts.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(1, None)
    payload = _logged_batch_cost_payload()

    assert await _update_database_with(db_writer, prisma, payload, disable_spend_logs) is True

    claimed = prisma.db.litellm_spendlogs.create_many.await_args.kwargs["data"][0]
    assert set(claimed) == (set(payload) if logs_the_request else _BATCH_CLAIM_FIELDS)
    assert claimed["spend"] == 0.25
    assert db_writer._batch_database_updates.await_count == 1


@pytest.mark.asyncio
async def test_update_database_queues_only_the_claim_for_a_batch_it_could_not_write_with_logs_disabled():
    """A refused claim is retried through the queue, so what it queues has to stay unlogged too."""
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(0, None)
    prisma.db.litellm_spendlogs.create_many = AsyncMock(side_effect=RuntimeError("db unreachable"))

    assert await _update_database_with(db_writer, prisma, _logged_batch_cost_payload(), True) is True

    assert [set(row) for row in prisma.spend_log_transactions] == [_BATCH_CLAIM_FIELDS]
    assert db_writer._batch_database_updates.await_count == 1


@pytest.mark.asyncio
async def test_update_database_queues_a_batch_cost_row_it_could_not_claim():
    """An unreachable DB must not drop the batch's only spend row, nor its charge."""
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(0, None)
    prisma.db.litellm_spendlogs.create_many = AsyncMock(side_effect=RuntimeError("db unreachable"))

    assert await _update_database_with(db_writer, prisma, _batch_cost_payload()) is True

    assert [row["request_id"] for row in prisma.spend_log_transactions] == ["batch_abc_batch_cost"]
    assert db_writer._batch_database_updates.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {**_batch_cost_payload(), "call_type": "acompletion"},
        {**_batch_cost_payload(), "status": "failure"},
    ],
    ids=["not_a_batch_retrieve", "failed_batch_retrieve"],
)
async def test_update_database_queues_every_other_spend_row_for_the_next_flush(payload: dict):
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_prisma(1, None)

    assert await _update_database_with(db_writer, prisma, payload) is True

    prisma.db.litellm_spendlogs.create_many.assert_not_called()
    assert prisma.spend_log_transactions == [payload]
    assert db_writer._batch_database_updates.await_count == 1


def _video_status_payload(request_id: str = "video_abc_video_cost") -> dict:
    return {
        **_minimal_spend_payload(),
        "request_id": request_id,
        "call_type": "avideo_status",
        "status": "success",
    }


class _SpendLogsTable:
    """LiteLLM_SpendLogs keyed by its request_id primary key, as the writer's three queries see it."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    async def create_many(self, data: list[dict], skip_duplicates: bool) -> int:
        fresh = {row["request_id"]: dict(row) for row in data if row["request_id"] not in self.rows}
        self.rows.update(fresh)
        return len(fresh)

    async def find_unique(self, where: dict) -> SimpleNamespace | None:
        row = self.rows.get(where["request_id"])
        return None if row is None else SimpleNamespace(**row)

    async def update_many(self, data: dict, where: dict) -> int:
        row = self.rows.get(where["request_id"])
        if row is None or any(row.get(field) != value for field, value in where.items()):
            return 0
        row.update(data)
        return 1


def _spend_logs_table_prisma() -> MagicMock:
    prisma = _tool_usage_prisma()
    prisma.jsonify_object = lambda data: dict(data)
    prisma.db.litellm_spendlogs = _SpendLogsTable()
    prisma.writer_db.query_raw = AsyncMock(return_value=[])
    return prisma


async def _flush_queued_spend_logs(prisma: MagicMock) -> None:
    await prisma.db.litellm_spendlogs.create_many(data=prisma.spend_log_transactions, skip_duplicates=True)
    prisma.spend_log_transactions.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flushes_before_completion",
    [0, 1],
    ids=["rendering_poll_still_queued", "rendering_poll_already_written"],
)
async def test_update_database_charges_a_video_once_from_the_poll_that_sees_it_completed(
    flushes_before_completion: int,
):
    """
    A custom video provider reports the video's cost on the status poll that sees it completed,
    and clients poll a finished video again before they download it, so only that first completed
    poll may charge, and its spend row has to carry the charge (LIT-10404). The $0 poll written
    while the video was still rendering keeps the bare video id, so it lands on the create row.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    rendering = await _update_database_with(db_writer, prisma, _video_status_payload("video_abc"), response_cost=0.0)
    for _ in range(flushes_before_completion):
        await _flush_queued_spend_logs(prisma)
    completed = await _update_database_with(db_writer, prisma, _video_status_payload(), response_cost=0.42)
    repolled = await _update_database_with(db_writer, prisma, _video_status_payload(), response_cost=0.42)
    await _flush_queued_spend_logs(prisma)

    assert (rendering, completed, repolled) == (True, True, False)
    assert db_writer._batch_database_updates.await_count == 2
    rows = prisma.db.litellm_spendlogs.rows
    assert {request_id: (row["call_type"], row["spend"]) for request_id, row in rows.items()} == {
        "video_abc": ("avideo_status", 0.0),
        "video_abc_video_cost": ("avideo_status", 0.42),
    }


def _indexed_guardrail_request_ids(prisma: MagicMock, index_table: str) -> tuple[str, ...]:
    calls: Final = getattr(prisma.db, index_table).create_many.await_args_list
    batches: Final = tuple(call.kwargs["data"] for call in calls)
    return tuple(row["request_id"] for row in itertools.chain.from_iterable(batches))


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_spend_logs", [False, True], ids=["spend_logs_on", "spend_logs_off"])
@pytest.mark.parametrize("left_uncharged", [False, True], ids=["claimed_row", "taken_over_row"])
async def test_a_job_cost_row_counts_its_polls_guardrail_run_in_guardrail_usage_once(
    disable_spend_logs: bool, left_uncharged: bool
):
    """The job's cost row is written by its claim, not the spend log queue whose flush counts guardrail runs, so a
    finished video's guardrail run must still reach guardrail usage, once, and not when spend logs are off.
    """
    from litellm.repositories.table_repositories import (
        DailyGuardrailMetricsRepository,
        SpendLogGuardrailIndexRepository,
    )

    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()
    getattr(prisma.db, SpendLogGuardrailIndexRepository.table_name).create_many = AsyncMock(return_value=1)
    getattr(prisma.db, DailyGuardrailMetricsRepository.table_name).upsert = AsyncMock()
    if left_uncharged:
        prisma.db.litellm_spendlogs.rows["video_abc_video_cost"] = {**_video_status_payload(), "spend": 0.0}
    guarded_poll: Final = {
        **_video_status_payload(),
        "metadata": json.dumps(
            {"guardrail_information": [{"guardrail_name": "priced", "guardrail_status": "success"}]}
        ),
    }

    charged = [
        await _update_database_with(
            db_writer, prisma, guarded_poll, disable_spend_logs=disable_spend_logs, response_cost=0.43
        )
        for _ in range(2)
    ]

    assert charged == [True, False]
    assert _indexed_guardrail_request_ids(prisma, SpendLogGuardrailIndexRepository.table_name) == (
        () if disable_spend_logs else ("video_abc_video_cost",)
    )


def _job_poll(
    litellm_call_id: str,
    response_cost: float,
    status: str = "completed",
    polled_video_id: str = "video_abc",
    guardrail_cost: float = 0.0,
    call_type: str = "avideo_status",
) -> tuple[dict[str, object], object]:
    """The logging kwargs a job poll reaches the spend writer with: litellm logs the provider's own cost as
    response_cost and the guardrails' on top of it only in the standard logging payload.
    """
    from litellm.types.utils import LiteLLMBatch
    from litellm.types.videos.main import VideoObject

    polled_job = (
        VideoObject(id="video_abc", object="video", status=status)
        if call_type == "avideo_status"
        else LiteLLMBatch(
            id="batch_abc",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="f",
            object="batch",
            status=status,
            output_file_id="file-out",
        )
    )
    kwargs: Final[dict[str, object]] = {
        "model": "sora-2",
        "call_type": call_type,
        "litellm_call_id": litellm_call_id,
        "response_cost": response_cost - guardrail_cost,
        "polled_video_status": status,
        "litellm_params": {"metadata": {"user_api_key": "test-key"}, "video_id": polled_video_id},
        **(
            {
                "standard_logging_object": {
                    "response_cost": response_cost,
                    "guardrail_information": [{"guardrail_name": "priced", "guardrail_cost": guardrail_cost}],
                    "metadata": {},
                    "hidden_params": {},
                    "request_tags": [],
                    "model_map_information": None,
                }
            }
            if guardrail_cost
            else {}
        ),
    }
    return kwargs, polled_job


def _spend_writer_call(db_writer: DBSpendUpdateWriter, polled_job: object) -> Callable[..., Awaitable[bool]]:
    return functools.partial(
        db_writer.update_database,
        token="test-token",
        user_id="test-user",
        end_user_id=None,
        team_id=None,
        org_id=None,
        completion_response=polled_job,
        start_time=datetime.now(timezone.utc),
        end_time=datetime.now(timezone.utc),
    )


@contextmanager
def _proxy_globals(prisma: MagicMock) -> Iterator[None]:
    with (
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.prisma_client", prisma
        ),
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"
        ),
    ):
        yield


async def _update_database_for_video_poll(
    db_writer: DBSpendUpdateWriter,
    prisma: MagicMock,
    litellm_call_id: str,
    response_cost: float,
    status: str = "completed",
    polled_video_id: str = "video_abc",
    guardrail_cost: float = 0.0,
    call_type: str = "avideo_status",
) -> bool:
    kwargs, polled_job = _job_poll(litellm_call_id, response_cost, status, polled_video_id, guardrail_cost, call_type)
    with _proxy_globals(prisma):
        charged = await _spend_writer_call(db_writer, polled_job)(kwargs=kwargs, response_cost=response_cost)
        await asyncio.sleep(0)
        return charged


@pytest.mark.asyncio
async def test_update_database_charges_the_completed_polls_cost_and_not_a_running_polls():
    """A provider that also prices a running video must still have the completed poll's cost billed, once."""
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    running = await _update_database_for_video_poll(db_writer, prisma, "poll-1", 0.1, status="in_progress")
    completed = await _update_database_for_video_poll(db_writer, prisma, "poll-2", 0.42)
    repolled = await _update_database_for_video_poll(db_writer, prisma, "poll-3", 0.42)
    await _flush_queued_spend_logs(prisma)

    assert (running, completed, repolled) == (True, True, False)
    assert prisma.db.litellm_spendlogs.rows["video_abc_video_cost"]["spend"] == 0.42


@pytest.mark.asyncio
async def test_a_poll_paying_only_its_guardrail_cannot_take_the_jobs_charge_whatever_call_id_the_client_sent():
    """A client picks its own x-litellm-call-id, so a guardrail-only video poll naming the job's charge row, once or
    twice, must still be charged each time and leave the finished job's charge to the poll that sees it done. An
    unfinished batch retrieve never reaches the writer, and its row is named by the batch id the provider sent.
    """
    call_type: Final = "avideo_status"
    charge_row_id: Final = "video_abc_video_cost"
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    charged = [
        await _update_database_for_video_poll(
            db_writer, prisma, call_id, cost, status=status, guardrail_cost=0.01, call_type=call_type
        )
        for call_id, cost, status in (
            (charge_row_id, 0.01, "in_progress"),
            (charge_row_id, 0.01, "in_progress"),
            ("poll-3", 0.43, "completed"),
        )
    ]
    await _flush_queued_spend_logs(prisma)

    assert charged == [True, True, True]
    assert prisma.db.litellm_spendlogs.rows[charge_row_id]["spend"] == 0.43


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "charge_row_id"),
    [
        ("avideo_status", "video_abc_video_cost"),
        ("aretrieve_batch", "batch_abc_batch_cost"),
    ],
)
async def test_a_finished_job_cheaper_than_its_polls_guardrail_is_still_charged_once(call_type, charge_row_id):
    """A batch of a few cheap requests costs less than a priced guardrail on its retrieve, and the finished job's
    cost must still settle under its charge row once instead of being billed again on every poll.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    charged = [
        await _update_database_for_video_poll(
            db_writer, prisma, call_id, 0.01002775, guardrail_cost=0.01, call_type=call_type
        )
        for call_id in ("poll-1", "poll-2")
    ]
    await _flush_queued_spend_logs(prisma)

    assert charged == [True, False]
    assert {request_id: row["spend"] for request_id, row in prisma.db.litellm_spendlogs.rows.items()} == {
        charge_row_id: 0.01002775
    }


@pytest.mark.asyncio
async def test_a_finished_batch_that_cost_nothing_itself_settles_its_retrieves_guardrail_once():
    """A batch whose every request failed costs nothing itself, and its finished retrieves must still settle under
    the batch's charge row once, as they always have, instead of each paying the retrieve's guardrail again.
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    charged = [
        await _update_database_for_video_poll(
            db_writer, prisma, call_id, 0.01, status="failed", guardrail_cost=0.01, call_type="aretrieve_batch"
        )
        for call_id in ("poll-1", "poll-2", "poll-3")
    ]
    await _flush_queued_spend_logs(prisma)

    assert charged == [True, False, False]
    assert {request_id: row["spend"] for request_id, row in prisma.db.litellm_spendlogs.rows.items()} == {
        "batch_abc_batch_cost": 0.01
    }


@pytest.mark.asyncio
async def test_a_repeat_poll_of_a_finished_video_charges_its_guardrail_on_a_row_of_its_own():
    from litellm.proxy.hooks.proxy_track_cost_callback import _charge_request_cost

    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()
    await _update_database_for_video_poll(db_writer, prisma, "poll-1", 0.43, guardrail_cost=0.01)
    kwargs, polled_job = _job_poll("poll-2", 0.43, guardrail_cost=0.01)

    async def charge_spend(
        *, kwargs: dict[str, object], response_cost: float, budget_reservation: dict[str, object] | None
    ) -> bool:
        return await _spend_writer_call(db_writer, polled_job)(kwargs=kwargs, response_cost=response_cost)

    with _proxy_globals(prisma):
        repeat_charge = await _charge_request_cost(charge_spend, kwargs, 0.43, None)
        await asyncio.sleep(0)
    await _flush_queued_spend_logs(prisma)

    assert repeat_charge == 0.01
    assert {request_id: row["spend"] for request_id, row in prisma.db.litellm_spendlogs.rows.items()} == {
        "video_abc_video_cost": 0.43,
        "poll-2_guardrail_cost": 0.01,
    }


@pytest.mark.asyncio
async def test_update_database_charges_each_deployments_video_though_their_provider_ids_match():
    """A custom provider's own ids can repeat across deployments, so the cost row keys off the id the client polled."""
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()

    charged = [
        await _update_database_for_video_poll(db_writer, prisma, call_id, 0.42, polled_video_id=polled_id)
        for call_id, polled_id in (("poll-1", "video_dep_a"), ("poll-2", "video_dep_b"), ("poll-3", "video_dep_a"))
    ]

    assert charged == [True, True, False]
    assert {
        request_id: row["spend"]
        for request_id, row in prisma.db.litellm_spendlogs.rows.items()
        if request_id.endswith("_video_cost")
    } == {"video_dep_a_video_cost": 0.42, "video_dep_b_video_cost": 0.42}


@pytest.mark.asyncio
async def test_update_database_keeps_a_video_poll_that_reports_no_cost_off_the_create_row():
    """
    Built-in video providers charge at create and report nothing on the status poll, so those
    polls keep the ordinary queued write and still count as requests in the daily rollups. They
    share one row of their own, since a poll written under the create's id drops the create row
    whenever the poll is flushed first (#55740).
    """
    db_writer = DBSpendUpdateWriter()
    db_writer._batch_database_updates = AsyncMock()
    prisma = _spend_logs_table_prisma()
    await prisma.db.litellm_spendlogs.create_many(
        data=[{**_minimal_spend_payload(), "request_id": "video_abc", "call_type": "avideo_generation", "spend": 0.3}],
        skip_duplicates=True,
    )

    assert await _update_database_for_video_poll(db_writer, prisma, "poll-1", response_cost=0.0) is True
    assert await _update_database_for_video_poll(db_writer, prisma, "poll-2", response_cost=0.0) is True
    await _flush_queued_spend_logs(prisma)

    assert db_writer._batch_database_updates.await_count == 2
    rows = prisma.db.litellm_spendlogs.rows
    assert {request_id: (row["call_type"], row["spend"]) for request_id, row in rows.items()} == {
        "video_abc": ("avideo_generation", 0.3),
        "video_abc_video_status": ("avideo_status", 0.0),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "injected_deployment, attributed",
    [
        pytest.param("dep-of-this-row", True, id="this-deployment-injected"),
        pytest.param("dep-of-a-sibling-leg", False, id="a-sibling-deployment-injected"),
        pytest.param("", True, id="injected-before-a-deployment-was-chosen"),
    ],
)
async def test_caching_savings_are_attributed_to_the_deployment_that_was_injected(injected_deployment, attributed):
    """Retries, same-group failover and cross-model-group fallbacks all reuse one metadata
    bucket and one litellm_call_id, so a marker written by the leg that injected is
    visible to every sibling and nothing request-scoped can tell them apart.

    Naming the deployment it injected for is what keeps the credit on that leg: a row
    billed for a different deployment reads it as no injection, so no seam has to strip
    it and a deployment that injected nothing is never credited for the one that did.

    An injection that ran before any deployment was chosen, which is what the proxy does
    for prompt templates, is written into the payload every leg goes on to send, so it
    marks the request for all of them and each leg keeps the credit.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-fallback-leg",
        "user": "test-user",
        "startTime": "2026-07-17T00:00:00",
        "api_key": "test-key",
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "model_group": "claude-sonnet-5",
        "model_id": "dep-of-this-row",
        "call_type": "anthropic_messages",
        "prompt_tokens": 5000,
        "completion_tokens": 10,
        "spend": 0.05,
        "metadata": json.dumps(
            {
                "usage_object": {"cache_read_input_tokens": 4242, "cache_creation_input_tokens": 1111},
                "litellm_gateway_injected_cache": injected_deployment,
            }
        ),
    }

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["prompt_caching_savings_spend"] != 0.0
    assert (transaction["gateway_injected_caching_savings_spend"] != 0.0) is attributed


@pytest.mark.asyncio
async def test_daily_transaction_attributes_caching_savings_only_with_an_injection_marker():
    """Cached usage with no litellm_gateway_injected_cache marker is still a real saving.

    Client-sent cache_control and implicit provider caching leave no marker, so the row
    keeps the total the customer actually got while the gateway-attributed column stays
    empty, which is what separates what caching saved from what litellm can claim.
    """
    writer = DBSpendUpdateWriter()
    mock_prisma = MagicMock()
    mock_prisma.get_request_status = MagicMock(return_value="success")

    payload = {
        "request_id": "req-ungated-caching",
        "user": "test-user",
        "startTime": "2026-07-17T00:00:00",
        "api_key": "test-key",
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "model_group": "claude-sonnet-5",
        "call_type": "anthropic_messages",
        "prompt_tokens": 5000,
        "completion_tokens": 10,
        "spend": 0.05,
        "metadata": json.dumps(
            {"usage_object": {"cache_read_input_tokens": 4242, "cache_creation_input_tokens": 1111}}
        ),
    }

    transaction = await writer._common_add_spend_log_transaction_to_daily_transaction(
        payload=payload,
        prisma_client=mock_prisma,
        type="user",
    )

    assert transaction is not None
    assert transaction["cache_read_input_tokens"] == 4242
    assert transaction["cache_creation_input_tokens"] == 1111
    assert transaction["prompt_caching_savings_spend"] != 0.0
    assert transaction["gateway_injected_caching_savings_spend"] == 0.0


class _StallingDailySpendFakeDB(_DailySpendFakeDB):
    """Holds the daily upsert aimed at one table until it is cancelled, like a starved pool does.

    The rollback of that transaction waits for ``rollback_release``: the query engine only
    rolls back once the statement it is running has returned, which behind a lock takes
    as long as the lock is held."""

    def __init__(self, stalled_table: str) -> None:
        super().__init__(failing_table=None)
        self.stalled_table = stalled_table
        self.stalled = asyncio.Event()
        self.rollback_release = asyncio.Event()
        self.rolled_back = asyncio.Event()
        self.transaction_outcomes: list[str] = []

    async def execute_raw(self, query: str, *args: object) -> int:
        if self.stalled_table in query:
            self.stalled.set()
            await asyncio.Event().wait()
        return await super().execute_raw(query, *args)

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_StallingDailySpendFakeDB"]:
        try:
            yield self
        except BaseException:
            await self.rollback_release.wait()
            self.transaction_outcomes.append("rollback")
            self.rolled_back.set()
            raise
        self.transaction_outcomes.append("commit")


def _daily_entity_txn(entity_id_field: str) -> dict:
    return {key: value for key, value in _daily_txn().items() if key != "user_id"} | {entity_id_field: "entity-1"}


_DAILY_SPEND_ENTITIES: Final = [
    pytest.param("daily_spend_update_queue", "user", "user_id", "LiteLLM_DailyUserSpend", id="user"),
    pytest.param("daily_team_spend_update_queue", "team", "team_id", "LiteLLM_DailyTeamSpend", id="team"),
    pytest.param("daily_org_spend_update_queue", "org", "organization_id", "LiteLLM_DailyOrganizationSpend", id="org"),
    pytest.param("daily_tag_spend_update_queue", "tag", "tag", "LiteLLM_DailyTagSpend", id="tag"),
    pytest.param(
        "daily_end_user_spend_update_queue", "end_user", "end_user_id", "LiteLLM_DailyEndUserSpend", id="end_user"
    ),
    pytest.param("daily_agent_spend_update_queue", "agent", "agent_id", "LiteLLM_DailyAgentSpend", id="agent"),
]

_DAILY_SPEND_QUEUES: Final[dict[str, Callable[[DBSpendUpdateWriter], DailySpendUpdateQueue]]] = {
    "daily_spend_update_queue": lambda writer: writer.daily_spend_update_queue,
    "daily_team_spend_update_queue": lambda writer: writer.daily_team_spend_update_queue,
    "daily_org_spend_update_queue": lambda writer: writer.daily_org_spend_update_queue,
    "daily_tag_spend_update_queue": lambda writer: writer.daily_tag_spend_update_queue,
    "daily_end_user_spend_update_queue": lambda writer: writer.daily_end_user_spend_update_queue,
    "daily_agent_spend_update_queue": lambda writer: writer.daily_agent_spend_update_queue,
}

_DAILY_SPEND_COMMITS: Final = {
    "user": DBSpendUpdateWriter.update_daily_user_spend,
    "team": DBSpendUpdateWriter.update_daily_team_spend,
    "org": DBSpendUpdateWriter.update_daily_org_spend,
    "tag": DBSpendUpdateWriter.update_daily_tag_spend,
    "end_user": DBSpendUpdateWriter.update_daily_end_user_spend,
    "agent": DBSpendUpdateWriter.update_daily_agent_spend,
}


@pytest.mark.parametrize(("queue_name", "entity_type", "entity_id_field", "table"), _DAILY_SPEND_ENTITIES)
@pytest.mark.asyncio
async def test_daily_spend_batch_cancelled_mid_flight_is_rolled_back_requeued_and_written_once_by_the_next_flush(
    queue_name: str, entity_type: str, entity_id_field: str, table: str
):
    """Shutdown cancels the scheduler tick while a drained batch waits on the database. The
    batch has left the queue, so unless the cancellation puts it back, the final flush finds
    nothing and the spend is gone (F2). The upsert runs in an interactive transaction so a
    statement that did reach Postgres is rolled back with the cancel and the requeued rows
    land exactly once."""
    db_writer = DBSpendUpdateWriter()
    queue = _DAILY_SPEND_QUEUES[queue_name](db_writer)
    await queue.add_update({"key-a": _daily_entity_txn(entity_id_field)})
    await queue.add_update({"key-a": _daily_entity_txn(entity_id_field)})
    db = _StallingDailySpendFakeDB(stalled_table=table)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.failure_handler = AsyncMock()

    def flush(prisma_db: _DailySpendFakeDB):
        return db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type=entity_type,
            commit=_DAILY_SPEND_COMMITS[entity_type],
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(prisma_db),
            proxy_logging_obj=proxy_logging_obj,
        )

    tick = asyncio.ensure_future(flush(db))
    await asyncio.wait_for(db.stalled.wait(), timeout=5)
    tick.cancel()
    finished, _ = await asyncio.wait({tick}, timeout=1)
    assert finished == {tick}, "the cancelled tick must return before the rolled-back statement unwinds"
    with pytest.raises(asyncio.CancelledError):
        tick.result()

    assert not queue.update_queue.empty(), "the cancelled batch must go back on the queue before the rollback lands"
    assert db.transaction_outcomes == []
    db.rollback_release.set()
    await asyncio.wait_for(db.rolled_back.wait(), timeout=5)
    assert db.transaction_outcomes == ["rollback"]
    assert _daily_upserts(db, table) == []

    final_db = _DailySpendFakeDB(failing_table=None)
    await flush(final_db)

    (upsert,) = _daily_upserts(final_db, table)
    assert _row_values(upsert, entity_id_field) == ["entity-1"]
    assert _row_values(upsert, "spend") == [pytest.approx(0.2)]
    assert _row_values(upsert, "api_requests") == [2]
    assert queue.update_queue.empty()


@pytest.mark.asyncio
async def test_cancelled_flush_of_an_empty_daily_queue_requeues_nothing():
    """A cancel that lands with nothing drained must not push an empty batch onto the queue."""
    db_writer = DBSpendUpdateWriter()
    db = _StallingDailySpendFakeDB(stalled_table="LiteLLM_DailyUserSpend")

    class _CancellingQueue(type(db_writer.daily_spend_update_queue)):
        async def flush_and_get_aggregated_daily_spend_update_transactions(self):
            drained = await super().flush_and_get_aggregated_daily_spend_update_transactions()
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
            return drained

    queue = _CancellingQueue()
    with pytest.raises(asyncio.CancelledError):
        await db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type="user",
            commit=DBSpendUpdateWriter.update_daily_user_spend,
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(db),
            proxy_logging_obj=MagicMock(),
        )

    assert queue.update_queue.empty()


class _AnnouncingDailySpendFakeDB(_DailySpendFakeDB):
    """Signals ``written`` the moment the daily upsert has been committed."""

    def __init__(self) -> None:
        super().__init__(failing_table=None)
        self.written = asyncio.Event()

    async def execute_raw(self, query: str, *args: object) -> int:
        rows = await super().execute_raw(query, *args)
        self.written.set()
        return rows


@pytest.mark.asyncio
async def test_cancel_that_lands_after_the_daily_batch_committed_does_not_requeue_it():
    """The commit has returned but the tick has not resumed yet when the cancel arrives.
    Putting the batch back now would write the same spend twice on the final flush."""
    db_writer = DBSpendUpdateWriter()
    queue = db_writer.daily_spend_update_queue
    await queue.add_update({"key-a": _daily_txn()})
    db = _AnnouncingDailySpendFakeDB()

    tick = asyncio.ensure_future(
        db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type="user",
            commit=DBSpendUpdateWriter.update_daily_user_spend,
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(db),
            proxy_logging_obj=MagicMock(),
        )
    )
    await db.written.wait()
    tick.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tick

    assert len(_daily_upserts(db, "LiteLLM_DailyUserSpend")) == 1
    assert queue.update_queue.empty(), "a batch that already committed must not be requeued"


class _DrainedTagRedisBuffer:
    """Hands out one drained tag batch and records whatever is restored."""

    def __init__(self, drained: dict[str, DailyTagSpendTransaction]) -> None:
        self.drained = drained
        self.restored: list[dict[str, DailyTagSpendTransaction]] = []

    async def get_all_daily_tag_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyTagSpendTransaction]:
        return self.drained

    async def restore_transactions_to_redis(
        self, daily_tag_spend_update_transactions: dict[str, DailyTagSpendTransaction]
    ) -> None:
        self.restored.append(daily_tag_spend_update_transactions)


@pytest.mark.asyncio
async def test_tag_batch_drained_from_redis_and_cancelled_mid_flight_is_restored_before_its_rollback_returns():
    """The Redis tag drain is destructive. A shutdown cancel used to leave the batch nowhere:
    Redis no longer had it and the interactive transaction rolled the statement back."""
    db_writer = DBSpendUpdateWriter()
    drained = {"key-a": cast(DailyTagSpendTransaction, _daily_entity_txn("tag"))}
    redis_buffer = _DrainedTagRedisBuffer(drained)
    db_writer.redis_update_buffer = cast(RedisUpdateBuffer, redis_buffer)
    db = _StallingDailySpendFakeDB(stalled_table="LiteLLM_DailyTagSpend")

    tick = asyncio.ensure_future(
        db_writer._drain_and_commit_daily_tag_spend_from_redis(
            prisma_client=_WindowSpendFakePrisma(db),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )
    )
    await asyncio.wait_for(db.stalled.wait(), timeout=5)
    tick.cancel()
    finished, _ = await asyncio.wait({tick}, timeout=1)
    assert finished == {tick}, "the cancelled drain must return before the rolled-back statement unwinds"
    with pytest.raises(asyncio.CancelledError):
        tick.result()

    assert redis_buffer.restored == [drained], "the drained tag batch must be back in Redis before the rollback lands"
    assert db.transaction_outcomes == []
    db.rollback_release.set()
    await asyncio.wait_for(db.rolled_back.wait(), timeout=5)
    assert db.transaction_outcomes == ["rollback"]
    assert _daily_upserts(db, "LiteLLM_DailyTagSpend") == []


class _CommittingDailySpendFakeDB(_DailySpendFakeDB):
    """Runs the daily upsert at once but holds the COMMIT until released. A COMMIT that has left
    the client lands on the server whether or not the client keeps waiting for the reply.
    """

    def __init__(self) -> None:
        super().__init__(failing_table=None)
        self.committing = asyncio.Event()
        self.commit_release = asyncio.Event()
        self.transaction_outcomes: list[str] = []

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_CommittingDailySpendFakeDB"]:
        try:
            yield self
        except BaseException:
            self.transaction_outcomes.append("rollback")
            raise
        self.committing.set()
        try:
            await self.commit_release.wait()
        finally:
            self.transaction_outcomes.append("commit")


@pytest.mark.parametrize(("queue_name", "entity_type", "entity_id_field", "table"), _DAILY_SPEND_ENTITIES)
@pytest.mark.asyncio
async def test_cancel_that_lands_while_the_daily_batch_is_committing_waits_for_the_commit_and_does_not_requeue_it(
    queue_name: str, entity_type: str, entity_id_field: str, table: str
):
    """Shutdown cancels the tick after the COMMIT has left for Postgres. The server finishes that
    commit whatever the client does, so putting the batch back on the queue makes the final flush
    write the same spend a second time. The tick has to wait for the commit's outcome instead.
    """
    db_writer = DBSpendUpdateWriter()
    queue = _DAILY_SPEND_QUEUES[queue_name](db_writer)
    await queue.add_update({"key-a": _daily_entity_txn(entity_id_field)})
    await queue.add_update({"key-a": _daily_entity_txn(entity_id_field)})
    db = _CommittingDailySpendFakeDB()

    def flush(prisma_db: _DailySpendFakeDB):
        return db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type=entity_type,
            commit=_DAILY_SPEND_COMMITS[entity_type],
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(prisma_db),
            proxy_logging_obj=MagicMock(),
        )

    tick = asyncio.ensure_future(flush(db))
    await asyncio.wait_for(db.committing.wait(), timeout=5)
    tick.cancel()
    finished, _ = await asyncio.wait({tick}, timeout=0.2)
    assert finished == {tick}, "the cancelled tick must hand the in-flight commit's outcome to the next flush"
    with pytest.raises(asyncio.CancelledError):
        tick.result()
    assert len(queue.interrupted_commits) == 1

    db.commit_release.set()
    await queue.settle_interrupted_commits()

    assert db.transaction_outcomes == ["commit"]
    (upsert,) = _daily_upserts(db, table)
    assert _row_values(upsert, "api_requests") == [2]
    assert queue.update_queue.empty(), "a batch whose COMMIT already left for the server must not be requeued"

    final_db = _DailySpendFakeDB(failing_table=None)
    await flush(final_db)
    assert _daily_upserts(final_db, table) == [], "the final flush must not write the committed batch again"


@pytest.mark.asyncio
async def test_tag_batch_drained_from_redis_and_cancelled_while_committing_is_not_restored():
    """Same in-flight COMMIT as the in-memory path, but the drained rows live in Redis. Restoring
    them after the server committed writes the tag spend twice on the next tick."""
    db_writer = DBSpendUpdateWriter()
    drained = {"key-a": cast(DailyTagSpendTransaction, _daily_entity_txn("tag"))}
    redis_buffer = _DrainedTagRedisBuffer(drained)
    db_writer.redis_update_buffer = cast(RedisUpdateBuffer, redis_buffer)
    db = _CommittingDailySpendFakeDB()

    tick = asyncio.ensure_future(
        db_writer._drain_and_commit_daily_tag_spend_from_redis(
            prisma_client=_WindowSpendFakePrisma(db),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )
    )
    await asyncio.wait_for(db.committing.wait(), timeout=5)
    tick.cancel()
    finished, _ = await asyncio.wait({tick}, timeout=0.2)
    assert finished == {tick}, "the cancelled drain must hand the in-flight commit's outcome to the next drain"
    with pytest.raises(asyncio.CancelledError):
        tick.result()
    assert len(db_writer.interrupted_tag_commits) == 1

    db.commit_release.set()
    (settle,) = tuple(db_writer.interrupted_tag_commits)
    await settle

    assert db.transaction_outcomes == ["commit"]
    assert redis_buffer.restored == [], (
        "a tag batch whose COMMIT already left for the server must not be restored to Redis"
    )


class _CommitFailingDailySpendFakeDB(_CommittingDailySpendFakeDB):
    """COMMIT leaves for the server, which answers that it rolled the transaction back."""

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_CommitFailingDailySpendFakeDB"]:
        yield self
        self.committing.set()
        await self.commit_release.wait()
        self.transaction_outcomes.append("commit_failed")
        raise _engine_error("Transaction failed due to a write conflict or a deadlock. Please retry", "P2034")


@pytest.mark.asyncio
async def test_cancel_while_committing_requeues_the_batch_when_the_commit_itself_fails():
    """Waiting for the in-flight commit's outcome must not swallow a real commit failure:
    the batch still goes back on the queue and the next flush writes it once."""
    db_writer = DBSpendUpdateWriter()
    queue = db_writer.daily_spend_update_queue
    await queue.add_update({"key-a": _daily_txn()})
    await queue.add_update({"key-a": _daily_txn()})
    db = _CommitFailingDailySpendFakeDB()

    def flush(prisma_db: _DailySpendFakeDB):
        return db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type="user",
            commit=DBSpendUpdateWriter.update_daily_user_spend,
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(prisma_db),
            proxy_logging_obj=MagicMock(),
        )

    tick = asyncio.ensure_future(flush(db))
    await asyncio.wait_for(db.committing.wait(), timeout=5)
    tick.cancel()
    finished, _ = await asyncio.wait({tick}, timeout=0.2)
    assert finished == {tick}, "the cancelled tick must not eat the shutdown budget waiting on the commit"
    with pytest.raises(asyncio.CancelledError):
        tick.result()

    db.commit_release.set()
    await queue.settle_interrupted_commits()

    assert db.transaction_outcomes == ["commit_failed"]
    assert not queue.update_queue.empty(), "a batch whose COMMIT came back failed must be requeued"

    final_db = _DailySpendFakeDB(failing_table=None)
    await flush(final_db)
    (upsert,) = _daily_upserts(final_db, "LiteLLM_DailyUserSpend")
    assert _row_values(upsert, "api_requests") == [2]
    assert queue.update_queue.empty()


@pytest.mark.asyncio
async def test_shutdown_flush_that_lands_before_the_interrupted_commit_resolves_still_writes_a_failed_batch_once():
    """The cancelled tick returns right away, so a COMMIT can still be in flight when the
    shutdown flush runs. If that commit later fails, the flush must first settle it, pick the
    requeued rows back up, and write them exactly once instead of losing them."""
    db_writer = DBSpendUpdateWriter()
    queue = db_writer.daily_spend_update_queue
    await queue.add_update({"key-a": _daily_txn()})
    await queue.add_update({"key-a": _daily_txn()})
    db = _CommitFailingDailySpendFakeDB()

    def flush(prisma_db: _DailySpendFakeDB):
        return db_writer._flush_daily_spend_queue(
            queue=queue,
            entity_type="user",
            commit=DBSpendUpdateWriter.update_daily_user_spend,
            n_retry_times=0,
            prisma_client=_WindowSpendFakePrisma(prisma_db),
            proxy_logging_obj=MagicMock(),
        )

    tick = asyncio.ensure_future(flush(db))
    await asyncio.wait_for(db.committing.wait(), timeout=5)
    tick.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(tick, timeout=5)
    assert db.transaction_outcomes == [], "the COMMIT is still on the wire when the shutdown flush starts"

    final_db = _DailySpendFakeDB(failing_table=None)
    shutdown_flush = asyncio.ensure_future(flush(final_db))
    finished, _ = await asyncio.wait({shutdown_flush}, timeout=0.2)
    assert finished == set(), "the shutdown flush must wait for the interrupted commit's outcome"
    assert _daily_upserts(final_db, "LiteLLM_DailyUserSpend") == []

    db.commit_release.set()
    await asyncio.wait_for(shutdown_flush, timeout=5)

    (upsert,) = _daily_upserts(final_db, "LiteLLM_DailyUserSpend")
    assert _row_values(upsert, "api_requests") == [2]
    assert queue.update_queue.empty()


@pytest.mark.asyncio
async def test_shutdown_drain_that_lands_before_the_interrupted_tag_commit_resolves_restores_a_failed_batch():
    """Same ordering for the Redis tag path: the shutdown drain must settle the interrupted
    commit before the destructive drain, or a commit that fails late is never restored.
    """
    db_writer = DBSpendUpdateWriter()
    drained = {"key-a": cast(DailyTagSpendTransaction, _daily_entity_txn("tag"))}
    redis_buffer = _DrainedTagRedisBuffer(drained)
    db_writer.redis_update_buffer = cast(RedisUpdateBuffer, redis_buffer)
    db = _CommitFailingDailySpendFakeDB()

    def drain(prisma_db: _DailySpendFakeDB):
        return db_writer._drain_and_commit_daily_tag_spend_from_redis(
            prisma_client=_WindowSpendFakePrisma(prisma_db),
            n_retry_times=0,
            proxy_logging_obj=MagicMock(),
        )

    tick = asyncio.ensure_future(drain(db))
    await asyncio.wait_for(db.committing.wait(), timeout=5)
    tick.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(tick, timeout=5)
    assert db.transaction_outcomes == []

    final_db = _DailySpendFakeDB(failing_table=None)
    shutdown_drain = asyncio.ensure_future(drain(final_db))
    finished, _ = await asyncio.wait({shutdown_drain}, timeout=0.2)
    assert finished == set(), "the shutdown drain must wait for the interrupted commit's outcome"
    assert _daily_upserts(final_db, "LiteLLM_DailyTagSpend") == []

    db.commit_release.set()
    await asyncio.wait_for(shutdown_drain, timeout=5)

    assert redis_buffer.restored == [drained], "a tag batch whose COMMIT came back failed must be restored to Redis"
    (upsert,) = _daily_upserts(final_db, "LiteLLM_DailyTagSpend")
    assert _row_values(upsert, "api_requests") == [1]


def _lock_timeout_error() -> PrismaDataError:
    return PrismaDataError(
        data={
            "user_facing_error": {
                "is_panic": False,
                "message": "Error querying the database: canceling statement due to lock timeout",
                "meta": {"code": "55P03", "message": "canceling statement due to lock timeout"},
            }
        }
    )


@pytest.mark.asyncio
async def test_daily_spend_upsert_runs_under_the_rollup_lock_timeout():
    """The bulk daily upsert opens its transaction by bounding how long it may wait on
    rows another pod holds; the setting is transaction-local.
    """
    prisma_client = _RecordingPrisma()
    daily_spend_transactions = {
        "key": {
            "user_id": "user-1",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }

    await DBSpendUpdateWriter._update_daily_spend(
        n_retry_times=0,
        prisma_client=prisma_client,
        proxy_logging_obj=MagicMock(),
        daily_spend_transactions=daily_spend_transactions,
        entity_type="user",
        entity_id_field="user_id",
    )

    assert prisma_client.db.session_settings == [(f"SET LOCAL lock_timeout = {SPEND_ROLLUP_LOCK_TIMEOUT_MS}", ())]
    assert len(prisma_client.db.statements) == 1
    assert daily_spend_transactions == {}


@pytest.mark.asyncio
async def test_daily_spend_rows_survive_a_lock_timeout_for_the_next_flush():
    """A statement cancelled under ``lock_timeout`` (55P03) never applied, so its rows
    are not data Postgres refused: they stay queued for the next flush instead of being
    dropped the way a constraint violation is."""

    def cancelled_waiting_for_the_row() -> int:
        raise _lock_timeout_error()

    prisma_client = _RecordingPrisma(execute_raw=cancelled_waiting_for_the_row)
    proxy_logging = MagicMock()
    proxy_logging.failure_handler = AsyncMock()
    daily_spend_transactions = {
        "key": {
            "user_id": "user-1",
            "date": "2024-01-01",
            "api_key": "test-api-key",
            "model": "gpt-4",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "spend": 0.1,
            "api_requests": 1,
            "successful_requests": 1,
            "failed_requests": 0,
        }
    }

    with pytest.raises(PrismaDataError, match="lock timeout"):
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=0,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="user",
            entity_id_field="user_id",
        )

    assert len(prisma_client.db.statements) == 1
    assert list(daily_spend_transactions) == ["key"]


def test_record_request_error_feeds_the_failure_rollup_with_the_logged_status() -> None:
    from litellm.proxy.db import db_spend_update_writer as writer_module
    from litellm.proxy.db.request_error_tracking import RequestErrorAccumulator
    from litellm.types.proxy.request_errors import RequestErrorKey

    accumulator: Final = RequestErrorAccumulator()
    prisma_client: Final = MagicMock()
    prisma_client.get_request_status.side_effect = lambda payload: json.loads(payload["metadata"])["status"]
    failed_payload: Final[dict[str, object]] = {
        "startTime": datetime(2026, 10, 8, 23, 59, tzinfo=timezone.utc),
        "api_key": "hash-1",
        "team_id": "team-a",
        "user": "user-a",
        "model_group": "gpt-4o",
        "metadata": json.dumps({"status": "failure", "error_information": {"error_code": "503"}}),
    }
    ok_payload: Final[dict[str, object]] = {**failed_payload, "metadata": json.dumps({"status": "success"})}
    with patch.object(writer_module, "request_error_accumulator", accumulator):
        DBSpendUpdateWriter._record_request_error(payload=failed_payload, prisma_client=prisma_client)
        DBSpendUpdateWriter._record_request_error(payload=ok_payload, prisma_client=prisma_client)
    assert accumulator.drain() == {
        RequestErrorKey(
            date="2026-10-08",
            api_key="hash-1",
            team_id="team-a",
            user_id="user-a",
            model_group="gpt-4o",
            status_code=503,
        ): 1
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_error_logs", [False, True])
@pytest.mark.parametrize("status", ["success", "failure"])
async def test_completed_spend_survives_error_log_suppression(
    monkeypatch: pytest.MonkeyPatch, disable_error_logs: bool, status: str
) -> None:
    from litellm.proxy import proxy_server
    from litellm.types.utils import ModelResponse, Usage

    writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status.return_value = status
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"disable_error_logs": disable_error_logs, "use_spend_logs_ledger": False}
    )
    now: Final = datetime(2026, 10, 20, 12, tzinfo=timezone.utc)
    result: Final = ModelResponse(
        model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )
    assert await writer.update_database(
        token="test-token",
        user_id="test-user",
        end_user_id=None,
        team_id=None,
        org_id=None,
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_call_id": "completed-call",
            "litellm_params": {
                "metadata": {
                    "user_api_key": "test-token",
                    "user_api_key_user_id": "test-user",
                    "status": status,
                }
            },
        },
        completion_response=result,
        start_time=now,
        end_time=now,
        response_cost=0.23,
    )
    await drain_logging_tasks()
    assert len(prisma.spend_log_transactions) == (0 if status == "failure" and disable_error_logs else 1)
    updates: Final = await writer.daily_spend_update_queue.flush_all_updates_from_in_memory_queue()
    rows: Final = [row for update in updates for row in update.values()]
    assert len(rows) == 1
    assert rows[0]["spend"] == pytest.approx(0.23)
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (10, 5)


@pytest.mark.parametrize("ledger_enabled", [False, True])
@pytest.mark.asyncio
async def test_request_error_counts_survive_the_ledger_path_switch(
    monkeypatch: pytest.MonkeyPatch, ledger_enabled: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy.db import db_spend_update_writer as writer_module
    from litellm.proxy.db.request_error_tracking import RequestErrorAccumulator
    from litellm.types.proxy.request_errors import RequestErrorKey

    accumulator = RequestErrorAccumulator()
    prisma = _tool_usage_prisma()
    prisma.get_request_status.return_value = "failure"
    monkeypatch.setattr(writer_module, "request_error_accumulator", accumulator)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": ledger_enabled})
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    await DBSpendUpdateWriter().update_database(
        token="key",
        user_id="user",
        team_id=None,
        org_id=None,
        end_user_id=None,
        kwargs={
            "model": "ledger-test",
            "call_type": "acompletion",
            "litellm_call_id": "failed-request",
            "litellm_params": {
                "metadata": {
                    "user_api_key": "key",
                    "user_api_key_user_id": "user",
                    "status": "failure",
                    "error_information": {"error_code": "503"},
                }
            },
        },
        completion_response=None,
        start_time=now,
        end_time=now,
        response_cost=0,
    )
    await drain_logging_tasks()
    assert accumulator.drain() == {
        RequestErrorKey(
            date="2026-11-02",
            api_key=prisma.spend_log_transactions[0]["api_key"],
            team_id="",
            user_id="user",
            model_group="ledger-test",
            status_code=503,
        ): 1
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger_enabled", [False, True])
@pytest.mark.parametrize("call_type", ["aresponses", "aget_responses", "acancel_responses"])
@pytest.mark.parametrize(
    ("security_disabled", "status", "cost", "keep_read"),
    [
        (False, "success", 0.0, True),
        (True, "success", 0.0, False),
        (True, "success", None, False),
        (True, "success", 0.23, True),
        (True, "failure", 0.0, True),
    ],
)
async def test_unsecured_free_response_reads_count_without_touching_the_creation_spend_row(
    monkeypatch: pytest.MonkeyPatch,
    ledger_enabled: bool,
    call_type: str,
    security_disabled: bool,
    status: str,
    cost: float | None,
    keep_read: bool,
) -> None:
    from litellm.accounting.projection import project
    from litellm.proxy import proxy_server

    writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status.return_value = status
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"disable_responses_id_security": security_disabled, "use_spend_logs_ledger": ledger_enabled},
    )
    now: Final = datetime(2026, 11, 11, tzinfo=timezone.utc)
    assert await writer.update_database(
        token="test-token",
        user_id="test-user",
        end_user_id=None,
        team_id=None,
        org_id=None,
        kwargs={
            "model": "response-model",
            "call_type": call_type,
            "litellm_call_id": "read-call",
            "litellm_params": {"metadata": {"user_api_key": "test-token", "status": status}},
        },
        completion_response={"id": "resp-shared"},
        start_time=now,
        end_time=now,
        response_cost=cost,
    )
    await drain_logging_tasks()
    expected: Final = [call_type] if call_type == "aresponses" or keep_read else []
    logged: Final = [row for row in prisma.spend_log_transactions if row.get("accounting_log_disabled") is not True]
    assert [row["call_type"] for row in logged] == expected
    assert [
        row["call_type"]
        for row in prisma.spend_log_transactions
        if row.get("accounting_log_disabled") is True and row["request_id"] == "resp-shared"
    ] == []
    daily_user_requests: Final = (
        [
            dict(contribution.increments)["api_requests"]
            for contribution in itertools.chain.from_iterable(
                project(row["accounting_payload"]) for row in prisma.spend_log_transactions
            )
            if contribution.table == "LiteLLM_DailyUserSpend"
        ]
        if ledger_enabled
        else [
            row["api_requests"]
            for row in itertools.chain.from_iterable(
                update.values()
                for update in await writer.daily_spend_update_queue.flush_all_updates_from_in_memory_queue()
            )
        ]
    )
    assert daily_user_requests == [1]


class _SessionTotalsRedis:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}  # mutable-ok: stands in for Redis state

    async def async_increment(self, key: str, value: float, ttl: int | None = None, refresh_ttl: bool = False) -> float:
        self.values[key] = self.values.get(key, 0.0) + value
        return self.values[key]

    async def async_get_cache(self, key: str) -> object:
        return self.values.get(key)


def _session_writer() -> tuple[DBSpendUpdateWriter, SessionSpendTotals]:
    redis: Final = _SessionTotalsRedis()
    totals: Final = SessionSpendTotals(lambda: redis)
    writer: Final = DBSpendUpdateWriter(session_spend_totals=totals)
    writer._batch_database_updates = AsyncMock()  # pyright: ignore[reportPrivateUsage]  # the batch rollup needs a database this test does not stand up
    return writer, totals


async def _record_spend_row(writer: DBSpendUpdateWriter, spend: float, litellm_params: Mapping[str, object]) -> None:
    payload: Final[dict[str, object]] = {
        **_minimal_spend_payload(),
        "request_id": "req-1",
        "call_type": "anthropic_messages",
        "api_key": "hashed-key",
        "spend": spend,
        "status": "success",
    }
    with (
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.disable_spend_logs", False
        ),
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.prisma_client", _tool_usage_prisma()
        ),
        patch(  # test-quality-ok: update_database reads this proxy_server global at call time, no seam
            "litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"
        ),
        patch(  # test-quality-ok: update_database imports the payload builder inside its body, no seam
            "litellm.proxy.spend_tracking.spend_tracking_utils.get_logging_payload",
            return_value=payload,
        ),
    ):
        await writer.update_database(
            token="hashed-key",
            user_id="test-user",
            end_user_id=None,
            team_id=None,
            org_id=None,
            kwargs={"model": "claude-haiku-5-5", "litellm_params": dict(litellm_params)},
            completion_response=None,
            start_time=datetime(2026, 11, 10, 10, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 11, 10, 10, 0, 1, tzinfo=timezone.utc),
            response_cost=spend,
        )


_CALLER_SESSION: Final[Mapping[str, object]] = {
    "litellm_session_id": "cc-session-1",
    "metadata": {"session_id": "cc-session-1"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param(_CALLER_SESSION, id="direct-call"),
        pytest.param(
            {
                "litellm_session_id": "cc-session-1",
                "metadata": {"session_id": "cc-session-1", "trace_id": "cc-session-1"},
            },
            id="claude-code-session-header",
        ),
        pytest.param(
            {
                **_CALLER_SESSION,
                "metadata": {
                    "session_id": "cc-session-1",
                    "internal_call_origin": "autorouter_classifier",
                },
            },
            id="classifier-sub-call",
        ),
    ],
)
async def test_a_billed_row_in_a_caller_session_adds_its_spend_to_that_sessions_total(
    litellm_params: Mapping[str, object],
):
    writer, totals = _session_writer()

    await _record_spend_row(writer, 0.25, litellm_params)

    assert await totals.read("hashed-key", "cc-session-1") == 0.25
    assert await totals.read("another-key", "cc-session-1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "spend"),
    [
        pytest.param(
            {
                "litellm_session_id": "minted-1",
                "metadata": {
                    "session_id": "minted-1",
                    "litellm_session_id_generated": True,
                },
            },
            0.25,
            id="generated-session",
        ),
        pytest.param({"metadata": {}}, 0.25, id="no-session"),
        pytest.param(_CALLER_SESSION, 0.0, id="free-row"),
    ],
)
async def test_a_row_without_a_caller_session_or_cost_adds_nothing(litellm_params: Mapping[str, object], spend: float):
    writer, totals = _session_writer()

    await _record_spend_row(writer, spend, litellm_params)

    assert await totals.read("hashed-key", "cc-session-1") is None
    assert await totals.read("hashed-key", "minted-1") is None


_CUSTOMER: Final = CustomerHierarchyIds(customer_org_id="org-1")
_APP_ONLY: Final = CustomerHierarchyIds(app_id="app-1")


@pytest.mark.parametrize(
    ("settings", "charged", "ledger"),
    [
        ({}, None, False),
        ({}, _APP_ONLY, False),
        ({}, _CUSTOMER, True),
        ({"use_spend_logs_ledger": False}, None, False),
        ({"use_spend_logs_ledger": False}, _CUSTOMER, True),
        ({"use_spend_logs_ledger": True}, None, True),
        ({"use_spend_logs_ledger": True}, _CUSTOMER, True),
    ],
)
def test_unless_the_ledger_is_on_only_a_request_charged_to_a_customer_organization_stores_a_delivery(
    settings: dict[str, bool], charged: CustomerHierarchyIds | None, ledger: bool
) -> None:
    capture_spend_logs_ledger_setting({"use_spend_logs_ledger": False})()

    assert request_uses_spend_logs_ledger(settings, charged) is ledger


NOT_A_STRING_AGENT_IDS: Final = (
    pytest.param({"a": 1}, id="dict"),
    pytest.param([{"a": 1}], id="list_of_dicts"),
    pytest.param(("a",), id="tuple"),
    pytest.param({"a"}, id="set"),
    pytest.param(7, id="int"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", NOT_A_STRING_AGENT_IDS)
async def test_an_agent_id_that_is_not_a_string_enqueues_no_agent_spend_and_the_flush_keeps_the_other_entities(
    agent_id: object,
) -> None:
    writer: Final = DBSpendUpdateWriter()
    await writer.spend_update_queue.add_update(
        update=SpendUpdateQueueItem(entity_type=Litellm_EntityType.KEY, entity_id="key-1", response_cost=0.25)
    )

    await writer._update_agent_db(
        response_cost=0.25,
        agent_id=agent_id,  # pyright: ignore[reportArgumentType]  # request values are untyped
        prisma_client=MagicMock(),
    )

    transactions: Final = await writer.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert transactions["key_list_transactions"] == {"key-1": 0.25}
    assert transactions["agent_list_transactions"] == {}


@pytest.mark.asyncio
async def test_update_database_conforms_post_logging_payload_overrides() -> None:
    writer: Final = DBSpendUpdateWriter()
    writer._batch_database_updates = AsyncMock()
    prisma: Final = _tool_usage_prisma()

    with (
        patch(
            "litellm.proxy.proxy_server.disable_spend_logs", False
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
        patch(
            "litellm.proxy.proxy_server.litellm_proxy_budget_name", "test-budget"
        ),  # test-quality-ok: update_database reads this proxy_server module global at call time; no injection seam
    ):
        await writer.update_database(
            token="test-token",
            user_id="test-user",
            end_user_id=None,
            team_id=["t1"],  # pyright: ignore[reportArgumentType]  # simulates untyped list from request/header
            org_id=["o1"],  # pyright: ignore[reportArgumentType]  # simulates untyped list from request/header
            kwargs={"model": "gpt-4", "custom_llm_provider": "openai"},
            completion_response={},
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
            response_cost=[1.0],  # pyright: ignore[reportArgumentType]  # simulates untyped list from caller
        )
        await asyncio.sleep(0)

    assert len(prisma.spend_log_transactions) == 1
    queued_row: Final = prisma.spend_log_transactions[0]
    assert queued_row["spend"] == 0
    assert queued_row["team_id"] is None
    assert queued_row["organization_id"] is None
