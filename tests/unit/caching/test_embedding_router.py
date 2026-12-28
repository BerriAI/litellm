import asyncio
import copy
import datetime
import json
from collections.abc import AsyncIterator, Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request
from pydantic import TypeAdapter

import litellm
from litellm.accounting.projection import project
from litellm.accounting.snapshot import build_accounting_payload
from litellm.caching._embedding_router import (
    build_router_embedding_metadata,
    resolve_embedding_max_input_tokens,
    resolve_embedding_router,
    truncate_embedding_input,
)
from litellm.constants import SEMANTIC_CACHE_EMBEDDING_MARKER
from litellm.integrations.langsmith import LangsmithLogger
from litellm.litellm_core_utils.core_helpers import budget_reservation_from_metadata
from litellm.litellm_core_utils.internal_call_metadata import (
    IO_TOKEN_RESERVATION_KEYS,
    SOCKET_TURN_CAPACITY_RESERVATION_ID_KEY,
    SOCKET_TURN_TPM_RESERVATION_ID_KEY,
)
from litellm.litellm_core_utils.litellm_logging import (
    Logging,
    get_standard_logging_object_payload,
    request_model_access_groups_from_litellm_params,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.model_usage_rollup import build_model_usage_transaction
from litellm.proxy.hooks.parallel_request_limiter_v3 import socket_turn_reservation_id
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.proxy_server import proxy_logging_obj
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import PrismaClient
from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler
from litellm.types.utils import EmbeddingResponse, Usage
from litellm.utils import get_base_model_from_metadata

AUTHENTICATED_KEY: Final = "hashed-key-a"
FORGED_KEY: Final = "hashed-key-b"
FORGED_METADATA: Final = {"user_api_key": FORGED_KEY, "user_api_key_hash": FORGED_KEY, "user_api_key_team_id": "team-b"}
HTTP_ROUTE_BODIES: Final = (
    ("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/messages", {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/responses", {"model": "m", "input": "hi"}),
)
HTTP_ROUTE_IDS: Final = [path for path, _ in HTTP_ROUTE_BODIES]


def _proxy_request(path: str) -> MagicMock:
    request: Final = MagicMock(spec=Request)
    request.url = MagicMock()
    request.url.path = path
    request.url.__str__.return_value = f"http://localhost{path}"
    request.method = "POST"
    request.query_params = {}
    request.headers = {"Content-Type": "application/json"}
    request.client = MagicMock()
    request.client.host = "127.0.0.1"
    return request


async def _proxied_request_kwargs(
    path: str,
    body: Mapping[str, object],
    budget_reservation: dict[str, object] | None = None,
    matched_model_access_groups: list[str] | None = None,
) -> dict[str, object]:
    return await add_litellm_data_to_request(
        data=copy.deepcopy(dict(body)),
        request=_proxy_request(path),
        user_api_key_dict=UserAPIKeyAuth(
            api_key=AUTHENTICATED_KEY,
            team_id="team-a",
            budget_reservation=budget_reservation,
            matched_model_access_groups=matched_model_access_groups,
        ),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )


async def _no_events() -> AsyncIterator[object]:
    return
    yield


def _assert_charged_to_authenticated_key(embedding_metadata: Mapping[str, object]) -> None:
    assert embedding_metadata["user_api_key"] == AUTHENTICATED_KEY
    assert embedding_metadata["user_api_key_hash"] == AUTHENTICATED_KEY
    assert embedding_metadata["user_api_key_team_id"] == "team-a"
    assert FORGED_KEY not in embedding_metadata.values()
    assert embedding_metadata["semantic-cache-embedding"] is True
    assert embedding_metadata["semantic-cache-embedding-marker"] is SEMANTIC_CACHE_EMBEDDING_MARKER


def test_resolve_returns_router_when_model_is_a_deployment():
    router = MagicMock()
    assert (
        resolve_embedding_router("sem-embed", router, [{"model_name": "sem-embed"}])
        is router
    )


def test_resolve_returns_none_when_model_not_in_router():
    router = MagicMock()
    assert (
        resolve_embedding_router("sem-embed", router, [{"model_name": "other"}]) is None
    )


def test_resolve_returns_none_when_router_is_none():
    assert (
        resolve_embedding_router("sem-embed", None, [{"model_name": "sem-embed"}])
        is None
    )


def test_resolve_returns_none_when_model_list_is_none():
    router = MagicMock()
    assert resolve_embedding_router("sem-embed", router, None) is None


def test_resolve_skips_entries_missing_model_name():
    router = MagicMock()
    model_list = [
        {"litellm_params": {"model": "bedrock/x"}},
        {"model_name": "sem-embed"},
    ]
    assert resolve_embedding_router("sem-embed", router, model_list) is router
    assert resolve_embedding_router("other", router, [{"litellm_params": {}}]) is None


def test_build_metadata_forwards_sdk_metadata_without_a_proxy_stamp():
    metadata: Final = {"user_api_key": "sk-x", "user_api_key_team_id": "team-1", "trace_id": "t-1"}
    md: Final = build_router_embedding_metadata({"model": "m", "metadata": metadata})
    assert md == {
        "user_api_key": "sk-x",
        "user_api_key_team_id": "team-1",
        "trace_id": "t-1",
        "semantic-cache-embedding": True,
        "semantic-cache-embedding-marker": SEMANTIC_CACHE_EMBEDDING_MARKER,
        "internal_call_origin": "semantic_cache_embedding",
    }
    assert metadata == {"user_api_key": "sk-x", "user_api_key_team_id": "team-1", "trace_id": "t-1"}
    assert build_router_embedding_metadata({"model": "m"}) == {
        "semantic-cache-embedding": True,
        "semantic-cache-embedding-marker": SEMANTIC_CACHE_EMBEDDING_MARKER,
        "internal_call_origin": "semantic_cache_embedding",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_charges_the_authenticated_key_whatever_the_caller_metadata_says(
    path: str, body: Mapping[str, object]
):
    request_kwargs: Final = await _proxied_request_kwargs(
        path, {**body, "metadata": dict(FORGED_METADATA), "litellm_metadata": dict(FORGED_METADATA)}
    )

    _assert_charged_to_authenticated_key(build_router_embedding_metadata(request_kwargs))


@pytest.mark.asyncio
async def test_build_metadata_charges_the_connection_key_on_a_responses_websocket_turn(
    monkeypatch: pytest.MonkeyPatch,
):
    connection_kwargs: Final = await _proxied_request_kwargs("/v1/responses", {"model": "m", "input": "hi"})
    aresponses: Final = AsyncMock(side_effect=lambda **kwargs: _no_events())
    monkeypatch.setattr(litellm, "aresponses", aresponses)
    websocket: Final = MagicMock()
    websocket.send_text = AsyncMock()
    websocket.receive_text = AsyncMock(side_effect=ConnectionError("client left"))
    frame: Final = {
        "type": "response.create",
        "input": "hi",
        "metadata": dict(FORGED_METADATA),
        "litellm_metadata": dict(FORGED_METADATA),
    }
    handler: Final = ManagedResponsesWebSocketHandler(
        websocket=websocket,
        model="openai/gpt-5.4-mini",
        logging_obj=Logging(
            model="openai/gpt-5.4-mini",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="ws-connection-call",
            function_id="ws-connection",
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key=AUTHENTICATED_KEY, team_id="team-a"),
        litellm_metadata=connection_kwargs["litellm_metadata"],
        first_message=json.dumps(frame),
    )

    assert await handler.run() is None

    turn_kwargs: Final = aresponses.await_args.kwargs
    assert turn_kwargs["metadata"] == FORGED_METADATA
    _assert_charged_to_authenticated_key(build_router_embedding_metadata(turn_kwargs))


@pytest.mark.asyncio
async def test_build_metadata_ignores_an_unstamped_litellm_metadata_on_a_chat_request():
    request_kwargs: Final = await _proxied_request_kwargs(*HTTP_ROUTE_BODIES[0])
    planted: Final = {**request_kwargs, "litellm_metadata": dict(FORGED_METADATA)}

    _assert_charged_to_authenticated_key(build_router_embedding_metadata(planted))


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_leaves_the_parent_call_reservations_to_the_parent(path: str, body: Mapping[str, object]):
    reservation: Final = {"reserved_cost": 1.0}
    request_kwargs: Final = await _proxied_request_kwargs(path, body, budget_reservation=dict(reservation))
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    request_kwargs[stamped_bucket] = {
        **request_kwargs[stamped_bucket],
        **{key: f"parent-{key}" for key in IO_TOKEN_RESERVATION_KEYS},
        SOCKET_TURN_TPM_RESERVATION_ID_KEY: "tpm-turn",
        SOCKET_TURN_CAPACITY_RESERVATION_ID_KEY: "capacity-turn",
    }
    before: Final = copy.deepcopy(request_kwargs)

    md: Final = build_router_embedding_metadata(request_kwargs)

    _assert_charged_to_authenticated_key(md)
    assert md["user_api_key_auth"].team_id == "team-a"
    assert budget_reservation_from_metadata(md) is None
    assert not md.keys() & IO_TOKEN_RESERVATION_KEYS
    embedding_call: Final = {"litellm_params": {"metadata": md}}
    assert socket_turn_reservation_id(embedding_call, SOCKET_TURN_TPM_RESERVATION_ID_KEY) is None
    assert socket_turn_reservation_id(embedding_call, SOCKET_TURN_CAPACITY_RESERVATION_ID_KEY) is None
    assert request_kwargs == before
    assert budget_reservation_from_metadata(request_kwargs[stamped_bucket]) == reservation


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_leaves_the_parent_deployment_to_the_parent(path: str, body: Mapping[str, object]):
    request_kwargs: Final = await _proxied_request_kwargs(path, body)
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    parent_deployment: Final = {
        "model_group": "chat-model",
        "deployment": "openai/chat-model",
        "model_info": {"id": "chat-deployment", "base_model": "chat-base-model"},
        "api_base": "https://chat.example",
        "deployment_model_name": "chat-model",
        "model_group_alias": "chat-alias",
        "original_model_group": "chat-model",
        "kubernetes_pod_routing": {"pod": "chat-pod"},
    }
    request_kwargs[stamped_bucket] = {**request_kwargs[stamped_bucket], **parent_deployment}

    md: Final = build_router_embedding_metadata(request_kwargs)

    _assert_charged_to_authenticated_key(md)
    assert get_base_model_from_metadata({"litellm_params": {"metadata": md}}) is None
    assert not md.keys() & parent_deployment.keys()
    assert request_kwargs[stamped_bucket]["model_info"] == parent_deployment["model_info"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_gives_the_embedding_its_own_logging_records_in_the_parent_trace(
    path: str, body: Mapping[str, object]
):
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    parent_record_ids: Final = {
        "generation_id": "parent-generation",
        "id": "parent-run",
        "run_id": "parent-run",
        "parent_run_id": "root-run",
        "dotted_order": "20261222T000000000000Zroot-run.20261222T000001000000Zparent-run",
        "span_id": "parent-span",
        "step_id": "parent-step",
        "gcs_log_id": "parent-log",
        "update_trace_keys": ["output"],
    }
    trace_ids: Final = {"trace_id": "shared-trace", "existing_trace_id": "shared-trace", "parent_observation_id": "root"}
    request_kwargs: Final = await _proxied_request_kwargs(path, {**body, stamped_bucket: {**parent_record_ids, **trace_ids}})

    md: Final = build_router_embedding_metadata(request_kwargs)

    _assert_charged_to_authenticated_key(md)
    assert not md.keys() & parent_record_ids.keys()
    assert {key: md[key] for key in trace_ids} == trace_ids
    assert request_kwargs[stamped_bucket]["generation_id"] == "parent-generation"


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_gives_langsmith_an_embedding_run_its_batch_ingest_accepts(
    path: str, body: Mapping[str, object]
):
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    distributed_trace: Final = {
        "run_id": "child-run",
        "parent_run_id": "root-run",
        "trace_id": "root-run",
        "dotted_order": "20261222T000000000000Zroot-run.20261222T000001000000Zchild-run",
    }
    request_kwargs: Final = await _proxied_request_kwargs(path, {**body, stamped_bucket: distributed_trace})
    logger: Final = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")
    try:
        run: Final = logger._prepare_log_data(
            kwargs={
                "litellm_params": {"metadata": dict(build_router_embedding_metadata(request_kwargs))},
                "standard_logging_object": {
                    "id": "cache-embedding-call",
                    "response": {"data": []},
                    "metadata": {},
                    "startTime": 1.0,
                    "endTime": 2.0,
                    "request_tags": [],
                    "error_str": None,
                    "status": "success",
                    "response_cost": 0.0,
                    "prompt_tokens": 1,
                    "completion_tokens": 0,
                    "total_tokens": 1,
                },
            },
            response_obj=None,
            start_time=1.0,
            end_time=2.0,
            credentials=logger.default_credentials,
        )
    finally:
        if logger._flush_task is not None:
            logger._flush_task.cancel()
            await asyncio.gather(logger._flush_task, return_exceptions=True)

    segments: Final = run["dotted_order"].split(".")
    assert segments[-1].endswith(run["id"])
    assert run["id"] != "child-run"
    if run.get("parent_run_id") is None:
        assert run["trace_id"] == run["id"]
        assert len(segments) == 1
    else:
        assert len(segments) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_leaves_the_parent_guardrail_charge_to_the_parent(path: str, body: Mapping[str, object]):
    request_kwargs: Final = await _proxied_request_kwargs(path, body)
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    request_kwargs[stamped_bucket] = {
        **request_kwargs[stamped_bucket],
        "standard_logging_guardrail_information": [
            {"guardrail_name": "priced-guardrail", "guardrail_status": "success", "guardrail_cost": 0.01}
        ],
        "applied_guardrails": ["priced-guardrail"],
    }
    embedding_cost: Final = 1.4e-07
    now: Final = datetime.datetime.now()

    payload: Final = get_standard_logging_object_payload(
        kwargs={
            "litellm_call_id": "cache-embedding-call",
            "model": "text-embedding-3-small",
            "response_cost": embedding_cost,
            "litellm_params": {"metadata": dict(build_router_embedding_metadata(request_kwargs))},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=Logging(
            model="text-embedding-3-small",
            messages=[],
            stream=False,
            call_type="aembedding",
            start_time=0,
            litellm_call_id="cache-embedding-call",
            function_id="cache-embedding",
        ),
        status="success",
    )

    assert payload is not None
    assert payload["response_cost"] == pytest.approx(embedding_cost)
    assert not payload["guardrail_information"]
    assert not payload["metadata"].get("applied_guardrails")
    assert request_kwargs[stamped_bucket]["applied_guardrails"] == ["priced-guardrail"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_leaves_the_parent_routing_decision_and_savings_to_the_parent(
    path: str, body: Mapping[str, object]
):
    request_kwargs: Final = await _proxied_request_kwargs(path, body)
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    routing_decision: Final = {"router_model_name": "auto-router", "routed_model": "gpt-5.4-mini"}
    request_kwargs[stamped_bucket] = {
        **request_kwargs[stamped_bucket],
        "routing_decision": routing_decision,
        "autorouter_savings": 0.25,
        "autorouter_savings_estimate": {"version": 1, "status": "estimated", "reason": "uncached_usage"},
    }
    now: Final = datetime.datetime.now()

    payload: Final = get_standard_logging_object_payload(
        kwargs={
            "litellm_call_id": "cache-embedding-call",
            "model": "text-embedding-3-small",
            "response_cost": 1.4e-07,
            "litellm_params": {"metadata": dict(build_router_embedding_metadata(request_kwargs))},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=Logging(
            model="text-embedding-3-small",
            messages=[],
            stream=False,
            call_type="aembedding",
            start_time=0,
            litellm_call_id="cache-embedding-call",
            function_id="cache-embedding",
        ),
        status="success",
    )

    assert payload is not None
    assert payload["metadata"].get("routing_decision") is None
    assert payload["autorouter_savings"] is None
    assert payload["autorouter_savings_estimate"] is None
    assert request_kwargs[stamped_bucket]["routing_decision"] == routing_decision


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_build_metadata_leaves_the_parent_access_group_debit_to_the_parent(path: str, body: Mapping[str, object]):
    request_kwargs: Final = await _proxied_request_kwargs(path, body, matched_model_access_groups=["grp"])
    stamped_bucket: Final = "metadata" if path == "/v1/chat/completions" else "litellm_metadata"
    now: Final = datetime.datetime.now()

    payload: Final = get_standard_logging_object_payload(
        kwargs={
            "litellm_call_id": "cache-embedding-call",
            "model": "text-embedding-3-small",
            "response_cost": 1.4e-07,
            "litellm_params": {"metadata": dict(build_router_embedding_metadata(request_kwargs))},
        },
        init_response_obj={},
        start_time=now,
        end_time=now,
        logging_obj=Logging(
            model="text-embedding-3-small",
            messages=[],
            stream=False,
            call_type="aembedding",
            start_time=0,
            litellm_call_id="cache-embedding-call",
            function_id="cache-embedding",
        ),
        status="success",
    )

    assert request_model_access_groups_from_litellm_params({"metadata": request_kwargs[stamped_bucket]}) == ("grp",)
    assert payload is not None
    assert not payload["request_model_access_groups"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), HTTP_ROUTE_BODIES, ids=HTTP_ROUTE_IDS)
async def test_a_cache_embedding_row_adds_spend_and_tokens_but_no_request(path: str, body: Mapping[str, object]):
    request_kwargs: Final = await _proxied_request_kwargs(path, body)
    started: Final = datetime.datetime(2026, 12, 23, tzinfo=datetime.timezone.utc)
    payload: Final = get_logging_payload(
        kwargs={
            "model": "text-embedding-3-small",
            "custom_llm_provider": "openai",
            "call_type": "aembedding",
            "litellm_call_id": "cache-embedding-call",
            "litellm_params": {"metadata": dict(build_router_embedding_metadata(request_kwargs))},
        },
        response_obj=EmbeddingResponse(
            model="text-embedding-3-small", usage=Usage(prompt_tokens=8, completion_tokens=0, total_tokens=8)
        ),
        start_time=started,
        end_time=started,
    )
    row: Final = {**payload, "spend": 1.6e-07, "request_duration_ms": 25}

    legacy: Final = await DBSpendUpdateWriter()._common_add_spend_log_transaction_to_daily_transaction(
        row, PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging_obj), "team"
    )
    projected: Final = project(
        TypeAdapter(dict[str, object]).validate_json(
            json.dumps(
                build_accounting_payload(
                    row,
                    entities={"api_key": payload["api_key"], "team": "team-a"},
                    model_access_groups=(),
                    windows=(),
                    router=lambda: None,
                ),
                default=str,
            )
        )
    )

    assert legacy is not None
    assert (legacy["spend"], legacy["prompt_tokens"], legacy["api_requests"], legacy["successful_requests"]) == (
        pytest.approx(1.6e-07),
        8,
        0,
        0,
    )
    team_daily: Final = dict(next(item for item in projected if item.table == "LiteLLM_DailyTeamSpend").increments)
    assert (team_daily["spend"], team_daily["prompt_tokens"], team_daily["api_requests"]) == (
        pytest.approx(1.6e-07),
        8,
        0,
    )
    model_daily: Final = dict(next(item for item in projected if item.table == "LiteLLM_DailyModelUsage").increments)
    assert model_daily["spend"] == pytest.approx(1.6e-07)
    model_usage: Final = build_model_usage_transaction(row)
    assert model_usage is not None
    assert model_usage.spend == pytest.approx(1.6e-07)


def test_resolve_max_input_tokens_prefers_configured_over_deployment():
    router = MagicMock()
    router.registry.return_value.group.return_value = (8191, None)
    assert resolve_embedding_max_input_tokens(512, "sem-embed", router) == 512
    router.registry.return_value.group.assert_not_called()


def test_resolve_max_input_tokens_falls_back_to_deployment_limit():
    router = MagicMock()
    router.registry.return_value.group.return_value = (8191, 4096)
    assert resolve_embedding_max_input_tokens(None, "sem-embed", router) == 8191
    router.registry.return_value.group.assert_called_once_with("sem-embed", field="token_limits")


def test_resolve_max_input_tokens_is_none_without_router_or_deployment_limit():
    router = MagicMock()
    router.registry.return_value.group.return_value = (None, None)
    assert resolve_embedding_max_input_tokens(None, "sem-embed", router) is None
    assert resolve_embedding_max_input_tokens(None, "sem-embed", None) is None


def test_truncate_embedding_input_keeps_prompt_within_limit():
    prompt = "The quick brown fox jumps over the lazy dog"
    assert truncate_embedding_input(prompt, "sem-embed", None) == prompt
    assert truncate_embedding_input(prompt, "sem-embed", 100) == prompt
    token_count = len(litellm.encode(model="sem-embed", text=prompt))
    assert truncate_embedding_input(prompt, "sem-embed", token_count) == prompt


def test_truncate_embedding_input_cuts_prompt_to_token_limit():
    prompt = " ".join(f"word{i}" for i in range(400))
    truncated = truncate_embedding_input(prompt, "sem-embed", 50)
    assert prompt.startswith(truncated)
    assert len(truncated) < len(prompt)
    assert len(litellm.encode(model="sem-embed", text=truncated)) == 50
