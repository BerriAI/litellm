from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from litellm.proxy._types import LiteLLMRoutes, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.litellm_pre_call_utils import (
    _get_responses_client_metadata_session_id,
    _request_session_id,
    add_litellm_data_to_request,
)
from litellm.proxy.response_api_endpoints.endpoints import _first_ws_frame_client_metadata
from litellm.proxy.spend_tracking.codex_thread_usage_endpoints import (
    CodexThreadUsageItem,
    CodexThreadUsageQueryResponse,
    router,
)


def _test_client(auth: UserAPIKeyAuth) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: auth
    return TestClient(app)


def _fake_prisma(rows: Sequence[dict[str, object]]) -> MagicMock:
    prisma = MagicMock()
    prisma.db.query_raw = AsyncMock(return_value=list(rows))
    return prisma


def _http_request(headers: dict[str, str] | None = None) -> Request:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "POST", "path": "/v1/responses", "headers": raw_headers})


@pytest.mark.parametrize(
    "path",
    [
        "/wham/usage/thread_usage/query",
        "/api/codex/usage/thread_usage/query",
    ],
)
def test_codex_thread_usage_endpoints_aggregate_micros_and_preserve_order(path: str) -> None:
    auth = UserAPIKeyAuth(api_key="hashed-key-a")
    prisma = _fake_prisma(
        [
            {"session_id": "thread-2", "total_spend": 0.0000126},
            {"session_id": "thread-1", "total_spend": 1.234567},
        ]
    )
    client = _test_client(auth)

    with patch("litellm.proxy.proxy_server.prisma_client", prisma):
        response = client.post(
            path,
            json={"thread_ids": [" thread-1 ", "missing-thread", "thread-2", "thread-1", "   "]},
        )

    assert response.status_code == 200, response.text
    parsed = CodexThreadUsageQueryResponse.model_validate(response.json())
    assert parsed == CodexThreadUsageQueryResponse(
        items=(
            CodexThreadUsageItem(
                thread_id="thread-1",
                estimated_usage_credits_micros=1_234_567,
                estimated_usage_usd_micros=1_234_567,
            ),
            CodexThreadUsageItem(
                thread_id="thread-2",
                estimated_usage_credits_micros=13,
                estimated_usage_usd_micros=13,
            ),
        )
    )
    prisma.db.query_raw.assert_awaited_once()
    _sql, queried_ids, queried_key = prisma.db.query_raw.await_args.args
    assert queried_ids == ["thread-1", "missing-thread", "thread-2"]
    assert queried_key == "hashed-key-a"


def test_codex_thread_usage_empty_input_or_missing_api_key_skips_db() -> None:
    prisma = _fake_prisma([])
    with patch("litellm.proxy.proxy_server.prisma_client", prisma):
        client_with_key = _test_client(UserAPIKeyAuth(api_key="hashed-key-a"))
        empty_resp = client_with_key.post("/wham/usage/thread_usage/query", json={"thread_ids": ["  "]})
        assert empty_resp.status_code == 200, empty_resp.text
        assert empty_resp.json() == {"items": []}

        client_without_key = _test_client(UserAPIKeyAuth(api_key=None))
        no_key_resp = client_without_key.post("/api/codex/usage/thread_usage/query", json={"thread_ids": ["thread-1"]})
        assert no_key_resp.status_code == 200, no_key_resp.text
        assert no_key_resp.json() == {"items": []}

    prisma.db.query_raw.assert_not_awaited()


def test_codex_thread_usage_falls_back_to_redis_session_totals_when_no_db() -> None:
    auth = UserAPIKeyAuth(api_key="hashed-key-redis")
    session_totals = MagicMock()
    session_totals.read = AsyncMock(side_effect=[0.042, None])
    proxy_logging = MagicMock(session_spend_totals=session_totals)
    client = _test_client(auth)

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
    ):
        response = client.post(
            "/wham/usage/thread_usage/query",
            json={"thread_ids": ["thread-redis", "thread-missing"]},
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "items": [
            {
                "thread_id": "thread-redis",
                "estimated_usage_credits_micros": 42_000,
                "estimated_usage_usd_micros": 42_000,
            }
        ]
    }
    assert session_totals.read.await_count == 2


def test_codex_thread_usage_uses_redis_when_disable_spend_logs_enabled() -> None:
    client = _test_client(UserAPIKeyAuth(api_key="hashed-key-disabled-logs"))

    prisma = MagicMock()
    prisma.db.query_raw = AsyncMock(return_value=[])
    session_totals = MagicMock()
    session_totals.read = AsyncMock(side_effect=[0.125, None])
    proxy_logging = MagicMock()
    proxy_logging.session_spend_totals = session_totals

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
    ):
        response = client.post(
            "/api/codex/usage/thread_usage/query",
            json={"thread_ids": ["thread-disabled-logs", "thread-missing"]},
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "items": [
            {
                "thread_id": "thread-disabled-logs",
                "estimated_usage_credits_micros": 125_000,
                "estimated_usage_usd_micros": 125_000,
            }
        ]
    }
    prisma.db.query_raw.assert_not_awaited()
    assert session_totals.read.await_count == 2


@pytest.mark.parametrize(
    "route",
    [
        "/wham/usage/thread_usage/query",
        "/api/codex/usage/thread_usage/query",
    ],
)
def test_virtual_key_route_checks_allow_codex_thread_usage_routes(route: str) -> None:
    restricted_key = UserAPIKeyAuth(api_key="hashed-key", allowed_routes=["llm_api_routes"])
    assert route in LiteLLMRoutes.self_managed_routes.value
    assert RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=restricted_key) is True


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"client_metadata": {"thread_id": "thr-123", "session_id": "sess-456"}}, "thr-123"),
        ({"client_metadata": {"session_id": "sess-456"}}, "sess-456"),
        ({"client_metadata": {"thread_id": "   ", "session_id": " sess-789 "}}, "sess-789"),
        ({"client_metadata": {}}, None),
        ({"client_metadata": "not-a-dict"}, None),
        ({}, None),
    ],
)
def test_extract_responses_client_metadata_session_id(body: dict[str, object], expected: str | None) -> None:
    assert _get_responses_client_metadata_session_id(body) == expected


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_extracts_client_metadata_thread_id() -> None:
    auth = UserAPIKeyAuth(api_key="hashed-key")
    request = _http_request()
    data: dict[str, object] = {
        "model": "gpt-4o-mini",
        "input": "hello",
        "client_metadata": {"thread_id": "codex-thr-001", "session_id": "codex-sess-001"},
    }

    enriched = await add_litellm_data_to_request(
        data=data,
        request=request,
        general_settings={},
        user_api_key_dict=auth,
        version="1.0.0",
        proxy_config=MagicMock(get_config=MagicMock(return_value={})),
    )

    assert enriched["litellm_session_id"] == "codex-thr-001"
    metadata = enriched.get("litellm_metadata") or enriched.get("metadata")
    assert isinstance(metadata, dict)
    assert metadata["session_id"] == "codex-thr-001"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_keeps_explicit_header_and_metadata_session_over_client_metadata() -> None:
    auth = UserAPIKeyAuth(api_key="hashed-key")
    header_request = _http_request({"x-litellm-session-id": "header-sess-12345678"})
    header_data: dict[str, object] = {
        "model": "gpt-4o-mini",
        "client_metadata": {"thread_id": "codex-thr-001"},
    }
    enriched_header = await add_litellm_data_to_request(
        data=header_data,
        request=header_request,
        general_settings={},
        user_api_key_dict=auth,
        version="1.0.0",
        proxy_config=MagicMock(get_config=MagicMock(return_value={})),
    )
    assert enriched_header["litellm_session_id"] == "header-sess-12345678"

    metadata_request = _http_request()
    metadata_data: dict[str, object] = {
        "model": "gpt-4o-mini",
        "metadata": {"session_id": "explicit-meta-sess"},
        "client_metadata": {"thread_id": "codex-thr-001"},
    }
    enriched_meta = await add_litellm_data_to_request(
        data=metadata_data,
        request=metadata_request,
        general_settings={},
        user_api_key_dict=auth,
        version="1.0.0",
        proxy_config=MagicMock(get_config=MagicMock(return_value={})),
    )
    assert enriched_meta.get("litellm_session_id") != "codex-thr-001"


def test_request_session_id_falls_back_to_client_metadata() -> None:
    req = _http_request()
    assert _request_session_id(req, {"client_metadata": {"thread_id": "thr-route-1"}}) == "thr-route-1"
    assert (
        _request_session_id(
            _http_request({"x-litellm-session-id": "hdr-12345678"}),
            {"client_metadata": {"thread_id": "thr-route-1"}},
        )
        == "hdr-12345678"
    )


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        ('{"type":"response.create","client_metadata":{"thread_id":"ws-thr-1"}}', {"thread_id": "ws-thr-1"}),
        (
            '{"type":"response.create","response":{"client_metadata":{"session_id":"ws-sess-2"}}}',
            {"session_id": "ws-sess-2"},
        ),
        ('{"type":"response.create","model":"gpt-4o-mini"}', None),
        ("not-json", None),
    ],
)
def test_first_ws_frame_client_metadata_extracts_top_level_and_nested(
    frame: str, expected: dict[str, str] | None
) -> None:
    result = _first_ws_frame_client_metadata(frame)
    assert (dict(result) if result is not None else None) == expected
