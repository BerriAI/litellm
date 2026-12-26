import asyncio
import base64
import contextvars
import copy
import gzip
import json
import logging
import os
import sys
import threading
import uuid
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import Final, Literal, Optional, cast
from unittest.mock import AsyncMock, MagicMock, call, patch
from uuid import UUID

import httpx
import jwt
import pytest
import respx
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response, UploadFile, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter, ValidationError
from starlette.datastructures import URL, FormData, Headers, QueryParams
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.types import Message

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.constants import (
    ANTHROPIC_COMPATIBLE_MAX_USER_ID_LENGTH,
    ANTHROPIC_MAX_USER_ID_LENGTH,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    REDACTED_HEADER_VALUE,
    WEBSOCKET_CLOSE_REASON_MAX_BYTES,
)
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils import logging_utils
from litellm.llms.custom_llm import CustomLLM
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._lazy_features import LazyFeature, attach_lazy_features
from litellm.proxy._types import LiteLLM_JWTAuth, ProxyErrorTypes, ProxyException, ScopeMapping, UserAPIKeyAuth
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
from litellm.proxy.hooks.parallel_request_limiter_v3 import atomic_check_and_increment_by_n
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.proxy.auth.user_api_key_auth import COMMITTED_BUDGET_SPEND_PARAM
from litellm.types.proxy.carried_budget_state import CommittedBudgetSpend, EntitySpendCounterKeys
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import router as llm_passthrough_router
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    DEFAULT_PASS_THROUGH_REQUEST_TIMEOUT_SECONDS,
    LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
    STORED_PROMPT_PROBE_MODEL,
    WALKOUT_TURN_DRAIN_SECONDS,
    HttpPassThroughEndpointHelpers,
    InitPassThroughEndpointHelpers,
    SafeRouteAdder,
    WebsocketFrameModelAllowed,
    WebsocketFrameModelGate,
    WebsocketFrameModelRefused,
    WebsocketFrameModelVerdict,
    _build_passthrough_failure_request_payload,
    _parse_request_data_by_content_type,
    _registered_pass_through_routes,
    _truncate_upstream_error_body,
    _update_metadata_with_tags_in_header,
    _with_trace_context,
    chat_completion_pass_through_endpoint,
    create_pass_through_route,
    initialize_pass_through_endpoints,
    pass_through_request,
    resolve_llm_passthrough_timeout,
    ClientFrameGrant,
    WebsocketClientFrameGate,
    resolve_pass_through_request_timeout,
    set_env_variables_in_header,
    websocket_passthrough_request,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_websocket_passthrough_logging_handler import (
    openai_websocket_frame_kind,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.rate_limits import RateLimitScope
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.types import utils as types_utils
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs, StandardLoggingPayload
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY,
    LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY,
    EndpointType,
    PassthroughStandardLoggingPayload,
    WebSocketSessionUsage,
)
from litellm.types.passthrough_endpoints.vertex_ai import VertexPassThroughCredentials
from tests._master_key import MASTER_KEY
from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from tests.unit.proxy.spend_tracking.native_budgets_replica import native_reservation
from tests.unit.test_router.core.scripted_host import ScriptedHost, completion_response, rust_core

MESSAGE_START_SSE_FRAME = b'event: message_start\ndata: {"type": "message_start"}\n\n'
PROTOCOL_CONSTRAINED_PASS_THROUGH_ROUTES: Final = MappingProxyType(
    {
        "/comprehendmedical": frozenset({"POST"}),
        "/comprehendmedical/{operation}": frozenset({"POST"}),
        "/transcribe": frozenset({"POST"}),
        "/transcribe/{operation}": frozenset({"POST"}),
        "/tinyfish/{endpoint:path}": frozenset({"GET", "POST"}),
        "/laya/v1/systemone": frozenset({"POST"}),
        "/bespoke/v1/systemone": frozenset({"POST"}),
        "/eu_jev/v1/systemone": frozenset({"POST"}),
        "/opensearch/{endpoint:path}": frozenset({"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"}),
    }
)


def test_with_trace_context_without_opentelemetry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "litellm.integrations.otel.plumbing.context", None)

    headers = _with_trace_context({"authorization": "x"}, parent_span=None)

    assert headers == {"authorization": "x"}
    assert "traceparent" not in headers


# Test is_multipart
def test_is_multipart():
    # Test with multipart content type
    request = MagicMock(spec=Request)
    request.headers = Headers({"content-type": "multipart/form-data; boundary=123"})
    assert HttpPassThroughEndpointHelpers.is_multipart(request) is True

    # Test with non-multipart content type
    request.headers = Headers({"content-type": "application/json"})
    assert HttpPassThroughEndpointHelpers.is_multipart(request) is False

    # Test with no content type
    request.headers = Headers({})
    assert HttpPassThroughEndpointHelpers.is_multipart(request) is False


@pytest.mark.parametrize(
    ("url", "expected_endpoint_type"),
    [
        pytest.param("https://api.anthropic.com/v1/messages", EndpointType.ANTHROPIC, id="anthropic-host"),
        pytest.param("http://127.0.0.1:8190/v1/messages", EndpointType.ANTHROPIC, id="local-messages-route"),
        pytest.param(
            "https://gateway.example.com/anthropic/v1/messages/",
            EndpointType.ANTHROPIC,
            id="alternate-host-messages-route",
        ),
        pytest.param(
            "https://gateway.example.com/v1/messages/batches",
            EndpointType.GENERIC,
            id="generic-batches-route",
        ),
        pytest.param(
            "https://gateway.example.com/v1/messages/count_tokens",
            EndpointType.GENERIC,
            id="generic-count-tokens-route",
        ),
        pytest.param("https://gateway.example.com/v1/other", EndpointType.GENERIC, id="generic-route"),
        pytest.param(
            "https://vertex.example.com/v1/models/x:streamRawPredict",
            EndpointType.VERTEX_AI,
            id="vertex-stream-raw-predict",
        ),
    ],
)
def test_get_endpoint_type_classifies_anthropic_messages_routes(url: str, expected_endpoint_type: EndpointType) -> None:
    assert HttpPassThroughEndpointHelpers.get_endpoint_type(url) == expected_endpoint_type


# Test _build_request_files_from_upload_file
@pytest.mark.asyncio
async def test_build_request_files_from_upload_file():
    # Test with FastAPI UploadFile
    file_content = b"test content"
    file = BytesIO(file_content)
    # Create SpooledTemporaryFile with content type headers
    headers = Headers({"content-type": "text/plain"})
    upload_file = UploadFile(file=file, filename="test.txt", headers=headers)
    upload_file.read = AsyncMock(return_value=file_content)

    result = await HttpPassThroughEndpointHelpers._build_request_files_from_upload_file(upload_file)
    assert result == ("test.txt", file_content, "text/plain")

    # Test with Starlette UploadFile
    file2 = BytesIO(file_content)
    starlette_file = StarletteUploadFile(
        file=file2,
        filename="test2.txt",
        headers=Headers({"content-type": "text/plain"}),
    )
    starlette_file.read = AsyncMock(return_value=file_content)

    result = await HttpPassThroughEndpointHelpers._build_request_files_from_upload_file(starlette_file)
    assert result == ("test2.txt", file_content, "text/plain")


# Test make_multipart_http_request
@pytest.mark.asyncio
async def test_make_multipart_http_request():
    # Mock request with file and form field
    request = MagicMock(spec=Request)
    request.method = "POST"

    # Mock form data
    file_content = b"test file content"
    file = BytesIO(file_content)
    # Create SpooledTemporaryFile with content type headers
    headers = Headers({"content-type": "text/plain"})
    upload_file = UploadFile(file=file, filename="test.txt", headers=headers)
    upload_file.read = AsyncMock(return_value=file_content)

    form_data = FormData([("file", upload_file), ("text_field", "test value")])
    request.form = AsyncMock(return_value=form_data)

    # Mock httpx client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=mock_response)

    # Test the function
    response = await HttpPassThroughEndpointHelpers.make_multipart_http_request(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com"),
        headers={},
        requested_query_params=None,
    )

    # Verify the response
    assert response == mock_response

    # Verify the client call
    async_client.request.assert_called_once()
    call_args = async_client.request.call_args[1]

    assert call_args["method"] == "POST"
    assert str(call_args["url"]) == "http://test.com"
    assert call_args["files"] == [("file", ("test.txt", file_content, "text/plain"))]
    assert call_args["data"] == {"text_field": ["test value"]}


@pytest.mark.asyncio
async def test_make_multipart_http_request_forwards_repeated_fields():
    """
    Regression: a client sending several parts under the same field name
    (e.g. ``-F file=@a.pdf -F file=@b.pdf``) must have every part forwarded.
    Starlette's ``FormData.items()`` collapses duplicate keys to the last value,
    so the handler must read ``multi_items()`` and emit one httpx files tuple per
    file plus a list value per repeated non-file field.
    """
    request = MagicMock(spec=Request)
    request.method = "POST"

    def _upload(filename: str, content: bytes) -> UploadFile:
        f = UploadFile(
            file=BytesIO(content),
            filename=filename,
            headers=Headers({"content-type": "application/pdf"}),
        )
        f.read = AsyncMock(return_value=content)
        return f

    form_data = FormData(
        [
            ("file", _upload("a.pdf", b"PDF-ONE")),
            ("file", _upload("b.pdf", b"PDF-TWO")),
            ("other_parameter", "xxx"),
            ("other_parameter", "yyy"),
        ]
    )
    request.form = AsyncMock(return_value=form_data)

    mock_response = MagicMock()
    mock_response.status_code = 200
    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=mock_response)

    await HttpPassThroughEndpointHelpers.make_multipart_http_request(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com"),
        headers={},
        requested_query_params=None,
    )

    call_args = async_client.request.call_args[1]

    assert call_args["files"] == [
        ("file", ("a.pdf", b"PDF-ONE", "application/pdf")),
        ("file", ("b.pdf", b"PDF-TWO", "application/pdf")),
    ]
    assert call_args["data"] == {"other_parameter": ["xxx", "yyy"]}


@pytest.mark.asyncio
async def test_make_multipart_http_request_fileless_form_stays_multipart():
    """
    Regression for #36493: a multipart form with no file parts was forwarded
    through httpx's ``data=`` alone, which downgrades the request to
    application/x-www-form-urlencoded. Every field must go through ``files``
    as a ``(field_name, (None, value))`` tuple so httpx keeps the
    multipart/form-data encoding the client sent.
    """
    request = MagicMock(spec=Request)
    request.method = "POST"
    form_data = FormData([("prompt", "a cat surfing"), ("model", "sora-2"), ("seconds", "4")])
    request.form = AsyncMock(return_value=form_data)

    mock_response = MagicMock()
    mock_response.status_code = 200
    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=mock_response)

    await HttpPassThroughEndpointHelpers.make_multipart_http_request(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com"),
        headers={},
        requested_query_params=None,
    )

    call_args = async_client.request.call_args[1]

    assert call_args["files"] == (
        ("prompt", (None, "a cat surfing")),
        ("model", (None, "sora-2")),
        ("seconds", (None, "4")),
    )
    assert call_args["data"] is None


@pytest.mark.asyncio
async def test_make_multipart_http_request_removes_content_type_header():
    """
    Test that make_multipart_http_request removes the content-type header
    to prevent boundary mismatch errors.

    When forwarding multipart requests, the original content-type header contains
    a boundary that doesn't match the new boundary httpx generates. This test
    verifies that the content-type header is removed so httpx can set it correctly.
    """
    # Mock request with form data
    request = MagicMock(spec=Request)
    request.method = "POST"

    # Mock form data with both file and regular field
    file_content = b"test file content"
    file = BytesIO(file_content)
    headers = Headers({"content-type": "text/plain"})
    upload_file = UploadFile(file=file, filename="test.txt", headers=headers)
    upload_file.read = AsyncMock(return_value=file_content)

    form_data = FormData([("file", upload_file), ("key", "value")])
    request.form = AsyncMock(return_value=form_data)

    # Mock httpx client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}

    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=mock_response)

    # Headers with content-type containing old boundary (this is what causes the issue)
    original_headers = {
        "content-type": "multipart/form-data; boundary=--------------------------416423083260054165225918",
        "user-agent": "PostmanRuntime/7.49.0",
        "Authorization": "bearer sk-9876",
    }

    # Test the function
    response = await HttpPassThroughEndpointHelpers.make_multipart_http_request(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com"),
        headers=original_headers,
        requested_query_params={"param": "value"},
    )

    # Verify the response
    assert response == mock_response

    # Verify the client call
    async_client.request.assert_called_once()
    call_args = async_client.request.call_args[1]

    # CRITICAL ASSERTION: content-type header should be removed
    assert "content-type" not in call_args["headers"]

    # Other headers should be preserved
    assert call_args["headers"]["user-agent"] == "PostmanRuntime/7.49.0"
    assert call_args["headers"]["Authorization"] == "bearer sk-9876"

    # Verify other parameters are correct
    assert call_args["method"] == "POST"
    assert str(call_args["url"]) == "http://test.com"
    assert call_args["files"] == [("file", ("test.txt", file_content, "text/plain"))]
    assert call_args["data"] == {"key": ["value"]}
    assert call_args["params"] == {"param": "value"}

    # Verify the original headers dict was not modified (copy was used)
    assert "content-type" in original_headers


@pytest.mark.asyncio
async def test_non_streaming_http_request_handler_multipart_with_non_empty_parsed_body():
    """
    Regression: pass_through_request injects litellm_logging_obj into _parsed_body before
    forwarding. Multipart uploads must still use files=, not json=_parsed_body.
    """
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.headers = Headers({"content-type": "multipart/form-data; boundary=------------------------test"})

    file_content = b"test file content"
    file = BytesIO(file_content)
    upload_headers = Headers({"content-type": "text/plain"})
    upload_file = UploadFile(file=file, filename="test.txt", headers=upload_headers)
    upload_file.read = AsyncMock(return_value=file_content)
    request.form = AsyncMock(return_value=FormData([("file", upload_file)]))

    mock_response = MagicMock()
    mock_response.status_code = 200
    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=mock_response)

    await HttpPassThroughEndpointHelpers.non_streaming_http_request_handler(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com"),
        headers={},
        requested_query_params=None,
        _parsed_body={"litellm_logging_obj": MagicMock()},
        forward_multipart=True,
    )

    async_client.request.assert_called_once()
    call_args = async_client.request.call_args[1]
    assert "files" in call_args
    assert "json" not in call_args
    assert call_args["files"] == [("file", ("test.txt", file_content, "text/plain"))]


@pytest.mark.parametrize("existing_api_base", [None, "http://existing.example/search"])
def test_build_passthrough_failure_request_payload_carries_masked_api_base(existing_api_base: str | None) -> None:
    logging_obj: Final = LiteLLMLoggingObj(
        model="passthrough",
        messages=[],
        stream=False,
        call_type=CallTypes.pass_through.value,
        start_time=datetime(2026, 1, 1),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )
    logging_obj.pre_call(
        input={},
        api_key="",
        additional_args={
            "complete_input_dict": {},
            "api_base": "http://upstream.example/search?api-version=1",
            "headers": {},
        },
    )
    params: Final = {"metadata": {}, **({"api_base": existing_api_base} if existing_api_base else {})}
    payload: Final = _build_passthrough_failure_request_payload(
        parsed_body={},
        kwargs={"litellm_params": params},
        logging_obj=logging_obj,
        custom_llm_provider=None,
    )
    assert payload["litellm_params"]["api_base"] == (
        existing_api_base or logging_obj.model_call_details["litellm_params"]["api_base"]
    )
    assert params == {"metadata": {}, **({"api_base": existing_api_base} if existing_api_base else {})}


@pytest.mark.asyncio
async def test_pass_through_request_failure_handler():
    """
    Test that the failure handler is called when pass_through_request fails

    Critical Test: When a users pass through endpoint request fails, we must log the failure code, exception in litellm spend logs.
    """
    request_failure = httpx.HTTPError("Request failed")
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")

    failure: Final = await _run_passthrough_failure(
        "http://test.com", None, request_failure, user_api_key_dict=user_api_key_dict
    )

    assert failure.user_api_key_dict is user_api_key_dict
    assert failure.original_exception is request_failure
    assert "Request failed" in (failure.traceback_str or "")
    assert failure.request_data["contents"] == "not a list"
    assert failure.request_data["model"] == ""
    assert failure.request_data["litellm_params"]["api_base"] == "http://test.com"


@pytest.mark.asyncio
async def test_pass_through_request_preserves_proxy_exception_status():
    original = ProxyException(
        message="Invalid 'limit': integer above maximum value. Expected a value <= 100, but got 101 instead.",
        type="invalid_request_error",
        param="limit",
        code=400,
        openai_code="integer_above_max_value",
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=original)

        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.body = AsyncMock(return_value=b"")
        mock_request.headers = Headers({})
        mock_request.query_params = QueryParams({"limit": "101"})

        with pytest.raises(ProxyException) as exc:
            await pass_through_request(
                request=mock_request,
                target="http://test.com/v1/batches",
                custom_headers={},
                user_api_key_dict=MagicMock(),
            )

        assert exc.value is original
        assert exc.value.code == "400"
        assert exc.value.param == "limit"


def test_is_langfuse_route():
    """
    Test that the is_langfuse_route method correctly identifies Langfuse routes
    """
    handler = PassThroughEndpointLogging()

    # Test positive cases
    assert handler.is_langfuse_route("http://localhost:4000/langfuse/api/public/traces") is True
    assert handler.is_langfuse_route("https://proxy.example.com/langfuse/api/public/sessions") is True
    assert handler.is_langfuse_route("/langfuse/api/public/ingestion") is True
    assert handler.is_langfuse_route("http://localhost:4000/langfuse/") is True

    # Test negative cases
    assert handler.is_langfuse_route("https://api.openai.com/v1/chat/completions") is False
    assert handler.is_langfuse_route("http://localhost:4000/anthropic/v1/messages") is False
    assert handler.is_langfuse_route("https://example.com/other") is False
    assert handler.is_langfuse_route("") is False


def test_is_vertex_route_ignores_plain_predict_path_segment():
    """
    Regression for LIT-4527: a custom (non-Vertex) passthrough URL whose path
    contains a plain `predict`/`search` segment must not be classified as a
    Vertex route, otherwise its success logging is routed into the Vertex
    handler, the Vertex-shaped transform fails, and no log row is recorded.

    Real Vertex custom methods are invoked with the GCP `resource:method` colon
    syntax, so only the colon form should count as Vertex.
    """
    handler = PassThroughEndpointLogging()

    assert handler.is_vertex_route("https://upstream.example.com/ml/api/v1/time-series-forecast/predict") is False
    assert handler.is_vertex_route("https://upstream.example.com/api/v1/search") is False
    assert handler.is_vertex_route("https://upstream.example.com/predict/generateContent") is False

    assert (
        handler.is_vertex_route(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/google/models/m:predict"
        )
        is True
    )
    assert (
        handler.is_vertex_route(
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/anthropic/models/claude:rawPredict"
        )
        is True
    )
    assert (
        handler.is_vertex_route(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/google/models/m:generateContent"
        )
        is True
    )
    assert (
        handler.is_vertex_route(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/google/models/m:predictLongRunning"
        )
        is True
    )
    assert handler.is_vertex_route("https://discoveryengine.googleapis.com/v1/x:search") is True

    assert (
        handler.is_vertex_route(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/batchPredictionJobs"
        )
        is True
    )


def test_interactions_create_routes_are_tracked_for_vertex_and_gemini():
    """
    Regression for LIT-6896: Interactions API (gemini-omni) passthrough responses
    were never handed to the Vertex/Gemini logging handlers, so SpendLogs rows
    landed with zero tokens and zero spend. Only the create URL is billable;
    GET/DELETE on an interaction id and non-Google `/interactions` URLs stay generic.
    """
    handler = PassThroughEndpointLogging()
    vertex_create = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/interactions"
    gemini_create = "https://generativelanguage.googleapis.com/v1beta/interactions"

    assert handler.is_vertex_route(vertex_create) is True
    assert handler.is_vertex_route(f"{vertex_create}/abc123") is False
    assert handler.is_vertex_route("https://upstream.example.com/api/interactions") is False
    assert handler.is_vertex_route("https://upstream.example.com/locations/eu/interactions") is False
    assert (
        handler.is_vertex_route(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/interactions"
        )
        is True
    )

    assert handler.is_gemini_route(gemini_create, custom_llm_provider="gemini") is True
    assert handler.is_gemini_route(f"{gemini_create}/abc123", custom_llm_provider="gemini") is False
    assert handler.is_gemini_route(gemini_create, custom_llm_provider=None) is False


@pytest.mark.asyncio
async def test_custom_passthrough_predict_path_logs_via_generic_handler():
    """
    Regression for LIT-4527: an upstream-successful custom passthrough request to
    a `/predict` path (non-Vertex body) must still produce a log row. Before the
    fix it was routed into VertexPassthroughLoggingHandler, which failed on the
    non-Vertex body and dropped the log entirely.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    handler = PassThroughEndpointLogging()
    handler.handle_logging = AsyncMock()

    mock_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {}

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.text = '{"forecast": [1, 2, 3]}'

    url_route = "https://upstream.example.com/ml/api/v1/time-series-forecast/predict"
    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url=url_route,
        request_body={"series": [1, 2]},
        request_method="POST",
    )

    with patch(
        "litellm.proxy.pass_through_endpoints.success_handler.VertexPassthroughLoggingHandler.vertex_passthrough_handler"
    ) as mock_vertex_handler:
        await handler.pass_through_async_success_handler(
            httpx_response=mock_response,
            response_body={"forecast": [1, 2, 3]},
            logging_obj=mock_logging_obj,
            url_route=url_route,
            result="",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            request_body={"series": [1, 2]},
            passthrough_logging_payload=passthrough_logging_payload,
        )

    mock_vertex_handler.assert_not_called()
    handler.handle_logging.assert_awaited_once()
    logged_object = handler.handle_logging.call_args.kwargs["standard_logging_response_object"]
    assert logged_object == {"response": '{"forecast": [1, 2, 3]}'}


@pytest.mark.asyncio
async def test_langfuse_passthrough_no_logging():
    """
    Test that langfuse pass-through requests skip logging by returning early
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    handler = PassThroughEndpointLogging()

    # Mock the logging object
    mock_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {}

    # Mock httpx response for langfuse request
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.text = '{"status": "success"}'

    # Create langfuse URL
    langfuse_url = "http://localhost:4000/langfuse/api/public/traces"

    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url=langfuse_url,
        request_body={"test": "data"},
        request_method="POST",
    )

    # Call the success handler with langfuse route
    result = await handler.pass_through_async_success_handler(
        httpx_response=mock_response,
        response_body={"status": "success"},
        logging_obj=mock_logging_obj,
        url_route=langfuse_url,
        result="",
        start_time=datetime.now(),
        end_time=datetime.now(),
        cache_hit=False,
        request_body={"test": "data"},
        passthrough_logging_payload=passthrough_logging_payload,
    )

    # Should return None (early return) and not proceed with logging
    assert result is None

    # Verify that the passthrough_logging_payload was still set (this happens before the langfuse check)
    assert mock_logging_obj.model_call_details["passthrough_logging_payload"] == passthrough_logging_payload


def test_construct_target_url_with_subpath():
    """
    Test that construct_target_url_with_subpath correctly constructs target URLs
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    # Test with include_subpath=False
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com", subpath="api/v1", include_subpath=False
    )
    assert result == "http://example.com"

    # Test with include_subpath=True and no subpath
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com", subpath="", include_subpath=True
    )
    assert result == "http://example.com"

    # Test with include_subpath=True and subpath
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com", subpath="api/v1", include_subpath=True
    )
    assert result == "http://example.com/api/v1"

    # Test with base_target already ending with /
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com/", subpath="api/v1", include_subpath=True
    )
    assert result == "http://example.com/api/v1"

    # Test with subpath starting with /
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com", subpath="/api/v1", include_subpath=True
    )
    assert result == "http://example.com/api/v1"

    # Test with both conditions
    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com/", subpath="/api/v1", include_subpath=True
    )
    assert result == "http://example.com/api/v1"

    result = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://example.com", subpath="api/../v1/", include_subpath=True
    )
    assert result == "http://example.com/v1/"


@pytest.mark.parametrize(
    "subpath",
    ["admin/users", "public/../admin", "../../admin", "/admin/", "./admin", "admin?", "public?x/../admin#"],
)
def test_forwarded_route_is_the_path_the_forwarder_sends_upstream(subpath: str) -> None:
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    target: Final = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
        base_target="http://upstream.test/base", subpath=subpath, include_subpath=True
    )
    forwarded: Final = HttpPassThroughEndpointHelpers.forwarded_route(endpoint_path="/svc", subpath=subpath)

    assert "/svc" + httpx.URL(target).path.removeprefix("/base") == forwarded


def test_add_exact_path_route():
    """
    Test that add_exact_path_route correctly adds exact path routes
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
    )

    # Mock FastAPI app
    mock_app = MagicMock()

    # Test data
    path = "/test/path"
    target = "http://example.com"
    custom_headers = {"x-custom": "header"}
    forward_headers = True
    merge_query_params = False
    dependencies = []

    # Call the function
    InitPassThroughEndpointHelpers.add_exact_path_route(
        app=mock_app,
        path=path,
        target=target,
        custom_headers=custom_headers,
        forward_headers=forward_headers,
        merge_query_params=merge_query_params,
        dependencies=dependencies,
        cost_per_request=None,
        endpoint_id="test-endpoint-id",
    )

    # Verify add_api_route was called with correct parameters
    mock_app.add_api_route.assert_called_once()
    call_args = mock_app.add_api_route.call_args[1]

    assert call_args["path"] == path
    assert call_args["methods"] == ["GET", "POST", "PUT", "DELETE", "PATCH"]
    assert call_args["dependencies"] == dependencies
    assert callable(call_args["endpoint"])


def test_add_subpath_route():
    """
    Test that add_subpath_route correctly adds wildcard routes for sub-paths
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
    )

    # Mock FastAPI app
    mock_app = MagicMock()

    # Test data
    path = "/test/path"
    target = "http://example.com"
    custom_headers = {"x-custom": "header"}
    forward_headers = True
    merge_query_params = False
    dependencies = []

    # Call the function
    InitPassThroughEndpointHelpers.add_subpath_route(
        app=mock_app,
        path=path,
        target=target,
        custom_headers=custom_headers,
        forward_headers=forward_headers,
        merge_query_params=merge_query_params,
        dependencies=dependencies,
        cost_per_request=None,
        endpoint_id="test-endpoint-id",
    )

    # Verify add_api_route was called with correct parameters
    mock_app.add_api_route.assert_called_once()
    call_args = mock_app.add_api_route.call_args[1]

    # Should have wildcard path
    expected_wildcard_path = f"{path}/{{subpath:path}}"
    assert call_args["path"] == expected_wildcard_path
    assert call_args["methods"] == ["GET", "POST", "PUT", "DELETE", "PATCH"]
    assert call_args["dependencies"] == dependencies
    assert callable(call_args["endpoint"])


def test_add_subpath_route_on_a_loaded_lazy_app_outranks_the_builtin_prefix_route():
    """
    A DB pass-through endpoint created after a lazy feature loaded must still
    dispatch ahead of that feature's overlapping built-in prefix route.
    """
    from fastapi import FastAPI
    from starlette.routing import Match

    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        app: Final = FastAPI()

        async def builtin():
            return {"handler": "builtin"}

        app.add_api_route("/typesafe/{endpoint:path}", builtin, methods=["GET"])
        builtin_route: Final = next(
            route for route in app.router.routes if getattr(route, "path", "") == "/typesafe/{endpoint:path}"
        )
        app.state.lazy_routes = MappingProxyType({"tests.fake_lazy_feature": (builtin_route,)})

        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/typesafe",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="test-runtime-endpoint-id",
            methods=["GET"],
        )

        scope: Final = {
            "type": "http",
            "method": "GET",
            "path": "/typesafe/health",
            "root_path": "",
            "headers": [],
            "query_string": b"",
        }
        matched: Final = next(route for route in app.router.routes if route.matches(dict(scope))[0] is Match.FULL)
        assert getattr(matched.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True, (
            "the first full match under /typesafe must be the configured pass-through route"
        )
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


def test_add_subpath_route_respects_the_builtin_routes_first_flag(monkeypatch: pytest.MonkeyPatch):
    """
    With LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST set, a runtime-added configured
    route keeps losing to the loaded feature's overlapping built-in prefix route.
    """
    from fastapi import FastAPI
    from starlette.routing import Match

    monkeypatch.setenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", "true")

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        app: Final = FastAPI()

        async def builtin():
            return {"handler": "builtin"}

        app.add_api_route("/typesafe/{endpoint:path}", builtin, methods=["GET"])
        builtin_route: Final = next(
            route for route in app.router.routes if getattr(route, "path", "") == "/typesafe/{endpoint:path}"
        )
        app.state.lazy_routes = MappingProxyType({"tests.fake_lazy_feature": (builtin_route,)})

        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/typesafe",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="test-runtime-endpoint-id-flag",
            methods=["GET"],
        )

        scope: Final = {
            "type": "http",
            "method": "GET",
            "path": "/typesafe/health",
            "root_path": "",
            "headers": [],
            "query_string": b"",
        }
        matched: Final = next(route for route in app.router.routes if route.matches(dict(scope))[0] is Match.FULL)
        assert matched.endpoint is builtin, "the flag keeps the built-in prefix route first"
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


def test_deleting_a_runtime_subpath_route_hands_its_prefix_back_to_the_builtin_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Match, Route

    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    monkeypatch.delenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", raising=False)
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        app: Final = FastAPI()

        async def builtin() -> dict[str, str]:
            return {"handler": "builtin"}

        app.add_api_route("/typesafe/{endpoint:path}", builtin, methods=["GET"])
        builtin_route: Final = next(
            route for route in app.router.routes if getattr(route, "path", "") == "/typesafe/{endpoint:path}"
        )
        app.state.lazy_routes = MappingProxyType({"tests.fake_lazy_feature": (builtin_route,)})
        endpoint_id: Final = "test-runtime-endpoint-id-deletion"

        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/typesafe",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id=endpoint_id,
            methods=["GET"],
        )

        scope: Final = {
            "type": "http",
            "method": "GET",
            "path": "/typesafe/v1/systemone",
            "root_path": "",
            "headers": [],
            "query_string": b"",
        }
        configured_match: Final = next(
            route for route in app.router.routes if route.matches(dict(scope))[0] is Match.FULL
        )
        assert getattr(configured_match.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True

        InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id)
        SafeRouteAdder.remove_unregistered_routes(app)

        builtin_match: Final = next(route for route in app.router.routes if route.matches(dict(scope))[0] is Match.FULL)
        assert builtin_match.endpoint is builtin
        assert not any(
            isinstance(route, Route)
            and route.path == "/typesafe/{subpath:path}"
            and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
            for route in app.router.routes
        )
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_drops_the_route_of_an_endpoint_that_left_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)

        departed_endpoint: Final = {
            "id": "test-sync-departed-endpoint",
            "path": "/sync-departed",
            "target": "http://example.com",
        }
        retained_endpoint: Final = {
            "id": "test-sync-retained-endpoint",
            "path": "/sync-retained",
            "target": "http://example.com",
        }
        await initialize_pass_through_endpoints([departed_endpoint, retained_endpoint])
        await initialize_pass_through_endpoints([retained_endpoint])

        marked_routes: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert not any(route.path == "/sync-departed" for route in marked_routes)
        assert any(route.path == "/sync-retained" for route in marked_routes)
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_with_a_broken_route_registers_the_others_and_drops_departed_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    def endpoint(name: str) -> dict[str, object]:
        return {"id": f"test-sync-{name}", "path": f"/sync-{name}", "target": "http://example.com"}

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([endpoint("departed"), endpoint("broken"), endpoint("kept")])

        failures: Final = await initialize_pass_through_endpoints(
            [
                {**endpoint("broken"), "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}},
                endpoint("kept"),
                endpoint("added"),
            ]
        )

        assert [(failure.path, type(failure.error)) for failure in failures] == [("/sync-broken", KeyError)]

        served_paths: Final = frozenset(
            route.path
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert served_paths == {"/sync-broken", "/sync-kept", "/sync-added"}
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_keeps_serving_a_broken_route_that_was_saved_without_an_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    legacy: Final = {"path": "/sync-legacy", "target": "http://example.com"}
    other: Final = {"id": "test-sync-other", "path": "/sync-other", "target": "http://example.com"}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(legacy), dict(other)])

        failures: Final = await initialize_pass_through_endpoints(
            [{**legacy, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}, dict(other)]
        )

        assert [(failure.path, type(failure.error)) for failure in failures] == [("/sync-legacy", KeyError)]

        served_paths: Final = frozenset(
            route.path
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert served_paths == {"/sync-legacy", "/sync-other"}
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_id", [None, "test-sync-old-id"], ids=["gained-an-id", "changed-its-id"])
async def test_sync_keeps_serving_a_broken_route_whose_id_changed_in_the_same_save(
    monkeypatch: pytest.MonkeyPatch, saved_id: str | None
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved: Final[dict[str, object]] = {"path": "/sync-reidentified", "target": "http://example.com"}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([saved if saved_id is None else {**saved, "id": saved_id}])
        broken: Final = {**saved, "id": "test-sync-new-id", "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}

        first_failures: Final = await initialize_pass_through_endpoints([dict(broken)])
        second_failures: Final = await initialize_pass_through_endpoints([dict(broken)])

        assert [
            [(failure.path, type(failure.error)) for failure in failures]
            for failures in (first_failures, second_failures)
        ] == [[("/sync-reidentified", KeyError)]] * 2
        served_paths: Final = [
            route.path
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        ]
        assert served_paths == ["/sync-reidentified"]
        assert [route["path"] for route in _registered_pass_through_routes.values()] == ["/sync-reidentified"]
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_keeps_serving_a_broken_route_beside_a_working_route_on_the_same_path_with_other_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Match

    from litellm.proxy import proxy_server

    reads: Final[dict[str, object]] = {"path": "/sync-split", "target": "http://example.com", "methods": ["GET"]}
    writes: Final[dict[str, object]] = {**reads, "methods": ["POST"]}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(reads), dict(writes)])
        broken_reads: Final = {**reads, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}

        registry_sizes: Final = []
        for _ in range(3):
            await initialize_pass_through_endpoints([dict(broken_reads), dict(writes)])
            registry_sizes.append(len(_registered_pass_through_routes))

        served_methods: Final = [
            method
            for method in ("GET", "POST")
            if any(
                route.matches({"type": "http", "path": "/sync-split", "method": method})[0] is Match.FULL
                for route in app.router.routes
            )
        ]
        assert (served_methods, registry_sizes) == (["GET", "POST"], [2, 2, 2])
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_stops_serving_a_deleted_route_that_shared_its_path_with_a_broken_route_keeping_its_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Match

    from litellm.proxy import proxy_server

    reads: Final[dict[str, object]] = {
        "id": "reads-id",
        "path": "/sync-deleted-sibling",
        "target": "http://example.com",
        "methods": ["GET"],
    }
    writes: Final[dict[str, object]] = {**reads, "id": "writes-id", "methods": ["POST"]}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(reads), dict(writes)])

        await initialize_pass_through_endpoints([{**reads, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}])

        served_methods: Final = [
            method
            for method in ("GET", "POST")
            if any(
                route.matches({"type": "http", "path": "/sync-deleted-sibling", "method": method})[0] is Match.FULL
                for route in app.router.routes
            )
        ]
        assert (served_methods, len(_registered_pass_through_routes)) == (["GET"], 1)
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.parametrize("kept_methods", [["GET", "POST"], ["get", "post"]])
@pytest.mark.asyncio
async def test_sync_serves_a_working_replacement_ahead_of_the_kept_version_of_a_broken_route_on_its_methods(
    monkeypatch: pytest.MonkeyPatch, kept_methods: list[str]
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints(
            [{"path": "/sync-overlap", "target": "http://old.test", "methods": kept_methods}]
        )

        await initialize_pass_through_endpoints(
            [
                {
                    "path": "/sync-overlap",
                    "target": "http://broken.test",
                    "methods": ["GET"],
                    "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"},
                },
                {"path": "/sync-overlap", "target": "http://new.test", "methods": ["POST"]},
            ]
        )

        targets: Final = [
            (InitPassThroughEndpointHelpers.get_registered_pass_through_route("/sync-overlap", method) or {})
            .get("passthrough_params", {})
            .get("target")
            for method in ("GET", "POST")
        ]
        assert targets == ["http://old.test", "http://new.test"]
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_keeps_a_broken_route_ahead_of_a_working_parent_route_listed_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    child: Final[dict[str, object]] = {"path": "/sync-api/private", "target": "http://child.test", "methods": ["GET"]}
    parent: Final[dict[str, object]] = {"path": "/sync-api", "target": "http://parent.test", "include_subpath": True}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(child), dict(parent)])

        await initialize_pass_through_endpoints(
            [{**child, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}, dict(parent)]
        )

        serving: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route("/sync-api/private", "GET")
        assert serving is not None and serving["passthrough_params"]["target"] == "http://child.test"
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_answers_every_method_of_a_kept_route_again_once_its_working_replacement_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    def targets() -> list[object]:
        return [
            (InitPassThroughEndpointHelpers.get_registered_pass_through_route("/sync-return", method) or {})
            .get("passthrough_params", {})
            .get("target")
            for method in ("GET", "POST")
        ]

    old: Final[dict[str, object]] = {
        "id": "route-a",
        "path": "/sync-return",
        "target": "http://old.test",
        "methods": ["GET", "POST"],
    }
    broken: Final[dict[str, object]] = {**old, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(old)])

        await initialize_pass_through_endpoints(
            [
                dict(broken),
                {"id": "route-b", "path": "/sync-return", "target": "http://new.test", "methods": ["GET", "POST"]},
            ]
        )
        with_replacement: Final = targets()
        await initialize_pass_through_endpoints([dict(broken)])

        assert (with_replacement, targets()) == (
            ["http://new.test", "http://new.test"],
            ["http://old.test", "http://old.test"],
        )
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_serves_a_working_exact_route_ahead_of_a_kept_subpath_route_on_the_path_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    old: Final[dict[str, object]] = {
        "id": "route-a",
        "path": "/sync-bare",
        "target": "http://old.test",
        "include_subpath": True,
        "methods": ["GET"],
    }
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(old)])

        await initialize_pass_through_endpoints(
            [
                {**old, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}},
                {"id": "route-b", "path": "/sync-bare", "target": "http://new.test", "methods": ["GET"]},
            ]
        )

        targets: Final = [
            (InitPassThroughEndpointHelpers.get_registered_pass_through_route(path, "GET") or {})
            .get("passthrough_params", {})
            .get("target")
            for path in ("/sync-bare", "/sync-bare/below")
        ]
        assert targets == ["http://new.test", "http://old.test"]
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_keeps_a_child_route_ahead_of_a_working_parent_route_added_beside_a_broken_parent_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    reads: Final[dict[str, object]] = {
        "path": "/sync-scope",
        "target": "http://parent.test",
        "include_subpath": True,
        "methods": ["GET"],
    }
    narrow: Final[dict[str, object]] = {
        "path": "/sync-scope/narrow",
        "target": "http://narrow.test",
        "methods": ["POST"],
    }
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        await initialize_pass_through_endpoints([dict(reads), dict(narrow)])

        await initialize_pass_through_endpoints(
            [
                {**reads, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}},
                dict(narrow),
                {**reads, "methods": ["POST"]},
            ]
        )

        serving: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route("/sync-scope/narrow", "POST")
        assert serving is not None and serving["passthrough_params"]["target"] == "http://narrow.test"
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_does_not_grow_the_registry_when_a_broken_route_shares_its_path_with_a_working_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    from litellm.proxy import proxy_server

    working: Final[dict[str, object]] = {"path": "/sync-shared", "target": "http://example.com"}
    broken: Final = {**working, "headers": {"LANGFUSE_PUBLIC_KEY": "pk-lf-test"}}
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

        registry_sizes: Final = []
        for _ in range(3):
            await initialize_pass_through_endpoints([dict(broken), dict(working)])
            registry_sizes.append(len(_registered_pass_through_routes))

        assert registry_sizes == [1, 1, 1]
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_sync_keeps_a_departed_route_when_builtin_routes_come_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    monkeypatch.setenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", "true")
    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)

        departed_endpoint: Final = {
            "id": "test-sync-departed-endpoint",
            "path": "/sync-departed",
            "target": "http://example.com",
        }
        retained_endpoint: Final = {
            "id": "test-sync-retained-endpoint",
            "path": "/sync-retained",
            "target": "http://example.com",
        }
        await initialize_pass_through_endpoints([departed_endpoint, retained_endpoint])
        await initialize_pass_through_endpoints([retained_endpoint])

        marked_routes: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert any(route.path == "/sync-departed" for route in marked_routes)
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


def test_remove_unregistered_routes_keeps_routes_still_backed_by_the_registry() -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/registry-exact",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="test-registry-exact",
            methods=["GET"],
        )
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/registry-subpath",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="test-registry-subpath",
            methods=["GET"],
        )
        before: Final = tuple(app.router.routes)

        SafeRouteAdder.remove_unregistered_routes(app)

        marked_routes: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert tuple(route.path for route in marked_routes) == (
            "/registry-exact",
            "/registry-subpath/{subpath:path}",
        )
        assert tuple(app.router.routes) == before
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


def test_remove_unregistered_routes_drops_unregistered_methods() -> None:
    from fastapi import FastAPI
    from starlette.routing import Match, Route

    from litellm.proxy._types import LiteLLMRoutes
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    saved_openai_routes: Final = tuple(LiteLLMRoutes.openai_routes.value)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/x",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="a",
            methods=["GET"],
        )
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/x",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="b",
            methods=["POST"],
        )

        InitPassThroughEndpointHelpers.remove_endpoint_routes("a")
        SafeRouteAdder.remove_unregistered_routes(app)

        marked_routes: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route)
            and route.path == "/x"
            and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert len(marked_routes) == 1
        post_route: Final = marked_routes[0]
        assert "POST" in (post_route.methods or ())

        get_scope: Final = {
            "type": "http",
            "method": "GET",
            "path": "/x",
            "root_path": "",
            "headers": [],
            "query_string": b"",
        }
        post_scope: Final = {**get_scope, "method": "POST"}
        post_match: Final = next(route for route in app.router.routes if route.matches(post_scope)[0] is Match.FULL)
        assert post_match is post_route
        assert getattr(post_match.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True

        client: Final = TestClient(app)
        with client:
            response: Final = client.get("/x")
        assert response.status_code == 405
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)
        LiteLLMRoutes.openai_routes.value[:] = saved_openai_routes


def test_remove_unregistered_routes_keeps_overlapping_method_route() -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy._types import LiteLLMRoutes
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    saved_openai_routes: Final = tuple(LiteLLMRoutes.openai_routes.value)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/x",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="a",
            methods=["GET", "POST"],
        )
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/x",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="b",
            methods=["POST"],
        )
        routes_before: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route)
            and route.path == "/x"
            and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert len(routes_before) == 1

        InitPassThroughEndpointHelpers.remove_endpoint_routes("a")
        SafeRouteAdder.remove_unregistered_routes(app)

        marked_routes: Final = tuple(
            route
            for route in app.router.routes
            if isinstance(route, Route)
            and route.path == "/x"
            and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
        )
        assert marked_routes == routes_before
        assert "POST" in (marked_routes[0].methods or ())
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)
        LiteLLMRoutes.openai_routes.value[:] = saved_openai_routes


def test_add_subpath_route_for_an_unrelated_prefix_leaves_the_route_order_untouched():
    """
    A runtime-added configured route under a prefix no loaded feature claims must
    not pay for or trigger the full route-table reorder.
    """
    from fastapi import FastAPI

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        app: Final = FastAPI()

        async def builtin():
            return {"handler": "builtin"}

        app.add_api_route("/typesafe/{endpoint:path}", builtin, methods=["GET"])
        builtin_route: Final = next(
            route for route in app.router.routes if getattr(route, "path", "") == "/typesafe/{endpoint:path}"
        )
        app.state.lazy_routes = MappingProxyType({"tests.fake_lazy_feature": (builtin_route,)})
        before: Final = list(app.router.routes)

        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/other",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="test-runtime-endpoint-id-unrelated",
            methods=["GET"],
        )

        assert list(app.router.routes)[:-1] == before, "an unrelated add must not reorder existing routes"
        assert len(app.router.routes) == len(before) + 1
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_pass_through_handler_rejects_unregistered_method():
    """
    Stale FastAPI routes can remain after an endpoint is updated from all methods
    to a restricted method list. The handler must enforce the current registry.
    """
    from fastapi import HTTPException

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_route,
    )

    endpoint_func = create_pass_through_route(
        endpoint="/test/path",
        target="http://example.com",
    )
    request = MagicMock(spec=Request)
    request.method = "GET"

    with (
        patch.dict(os.environ, {"SERVER_ROOT_PATH": ""}),
        patch(
            "litellm.proxy.auth.auth_utils.get_request_route",
            return_value="/test/path",
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._parse_request_data_by_content_type",
            new_callable=AsyncMock,
            return_value=({}, {}, None, False),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            {
                "test-endpoint-id:exact:/test/path:POST": {
                    "endpoint_id": "test-endpoint-id",
                    "path": "/test/path",
                    "type": "exact",
                    "methods": ["POST"],
                    "passthrough_params": {
                        "target": "http://example.com",
                        "custom_headers": {},
                        "forward_headers": False,
                        "merge_query_params": False,
                    },
                }
            },
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await endpoint_func(
                request=request,
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
            )

    assert exc_info.value.status_code == 405


@pytest.mark.asyncio
async def test_initialize_pass_through_endpoints_with_include_subpath():
    """
    Test that initialize_pass_through_endpoints adds wildcard routes when include_subpath is True
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        initialize_pass_through_endpoints,
    )

    # Mock the helper functions directly
    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.add_exact_path_route"
    ) as mock_add_exact_route:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.add_subpath_route"
        ) as mock_add_subpath_route:
            with patch(
                "litellm.proxy.proxy_server.premium_user",
                True,
            ):
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.set_env_variables_in_header"
                ) as mock_set_env:
                    mock_set_env.return_value = {}

                    # Test endpoint with include_subpath=True
                    endpoints = [
                        {
                            "path": "/test/endpoint",
                            "target": "http://example.com",
                            "include_subpath": True,
                        }
                    ]

                    await initialize_pass_through_endpoints(endpoints)

                    # Should be called once for exact path and once for subpath
                    mock_add_exact_route.assert_called_once()
                    mock_add_subpath_route.assert_called_once()

                    # Verify exact path route call
                    exact_call_args = mock_add_exact_route.call_args[1]
                    assert exact_call_args["path"] == "/test/endpoint"
                    assert exact_call_args["target"] == "http://example.com"

                    # Verify subpath route call
                    subpath_call_args = mock_add_subpath_route.call_args[1]
                    assert subpath_call_args["path"] == "/test/endpoint"
                    assert subpath_call_args["target"] == "http://example.com"


@pytest.mark.asyncio
async def test_initialize_pass_through_endpoints_without_include_subpath():
    """
    Test that initialize_pass_through_endpoints only adds exact route when include_subpath is False
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        initialize_pass_through_endpoints,
    )

    # Mock the helper functions directly
    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.add_exact_path_route"
    ) as mock_add_exact_route:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.add_subpath_route"
        ) as mock_add_subpath_route:
            with patch(
                "litellm.proxy.proxy_server.premium_user",
                True,
            ):
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.set_env_variables_in_header"
                ) as mock_set_env:
                    mock_set_env.return_value = {}

                    # Test endpoint with include_subpath=False (default)
                    endpoints = [
                        {
                            "path": "/test/endpoint",
                            "target": "http://example.com",
                            "include_subpath": False,
                        }
                    ]

                    await initialize_pass_through_endpoints(endpoints)

                    # Should be called only once for exact path
                    mock_add_exact_route.assert_called_once()
                    mock_add_subpath_route.assert_not_called()

                    # Verify exact path route call
                    exact_call_args = mock_add_exact_route.call_args[1]
                    assert exact_call_args["path"] == "/test/endpoint"
                    assert exact_call_args["target"] == "http://example.com"


def test_set_cost_per_request():
    """
    Test that _set_cost_per_request correctly sets the cost in logging object and kwargs
    """

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    handler = PassThroughEndpointLogging()

    # Mock the logging object
    mock_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {}

    # Test with cost_per_request set
    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url="http://example.com/api",
        request_body={"test": "data"},
        request_method="POST",
        cost_per_request=0.50,
    )

    kwargs = {"some_existing_key": "value"}

    # Call the method
    result_kwargs = handler._set_cost_per_request(
        logging_obj=mock_logging_obj,
        passthrough_logging_payload=passthrough_logging_payload,
        kwargs=kwargs,
    )

    # Verify that response_cost is set in kwargs and logging object
    assert result_kwargs["response_cost"] == 0.50
    assert mock_logging_obj.model_call_details["response_cost"] == 0.50
    assert result_kwargs["some_existing_key"] == "value"  # Existing kwargs preserved


def test_set_cost_per_request_none():
    """
    Test that _set_cost_per_request does nothing when cost_per_request is None
    """
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    handler = PassThroughEndpointLogging()

    # Mock the logging object
    mock_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {}

    # Test with cost_per_request not set (None)
    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url="http://example.com/api",
        request_body={"test": "data"},
        request_method="POST",
        cost_per_request=None,
    )

    kwargs = {"some_existing_key": "value"}

    # Call the method
    result_kwargs = handler._set_cost_per_request(
        logging_obj=mock_logging_obj,
        passthrough_logging_payload=passthrough_logging_payload,
        kwargs=kwargs,
    )

    # Verify that response_cost is not set
    assert "response_cost" not in result_kwargs
    assert "response_cost" not in mock_logging_obj.model_call_details
    assert result_kwargs["some_existing_key"] == "value"  # Existing kwargs preserved


@pytest.mark.asyncio
async def test_pass_through_success_handler_with_cost_per_request():
    """
    Test that the success handler correctly processes cost_per_request
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    handler = PassThroughEndpointLogging()

    # Mock the logging object
    mock_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {}

    # Mock the _handle_logging method to capture the call
    handler.handle_logging = AsyncMock()

    # Mock httpx response
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.text = '{"status": "success", "data": "test"}'

    # Create passthrough logging payload with cost_per_request
    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url="http://example.com/api",
        request_body={"test": "data"},
        request_method="POST",
        cost_per_request=1.25,
    )

    start_time = datetime.now()
    end_time = datetime.now()

    # Call the success handler
    await handler.pass_through_async_success_handler(
        httpx_response=mock_response,
        response_body={"status": "success", "data": "test"},
        logging_obj=mock_logging_obj,
        url_route="http://example.com/api",
        result="",
        start_time=start_time,
        end_time=end_time,
        cache_hit=False,
        request_body={"test": "data"},
        passthrough_logging_payload=passthrough_logging_payload,
    )

    # Verify that the logging object has the cost set
    assert mock_logging_obj.model_call_details["response_cost"] == 1.25

    # Verify that _handle_logging was called with the correct kwargs
    handler.handle_logging.assert_called_once()
    call_kwargs = handler.handle_logging.call_args[1]
    assert call_kwargs["response_cost"] == 1.25


@pytest.mark.asyncio
async def test_create_pass_through_route_with_cost_per_request():
    """
    Test that create_pass_through_route correctly passes cost_per_request to the endpoint function
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_route,
    )

    # Create the endpoint function with cost_per_request
    unique_path = "/test/path/unique/cost_per_request"
    endpoint_func = create_pass_through_route(
        endpoint=unique_path,
        target="http://example.com",
        custom_headers={},
        _forward_headers=True,
        _merge_query_params=False,
        dependencies=[],
        cost_per_request=3.75,
    )

    # Mock the pass_through_request function to capture its call
    with (
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_request") as mock_pass_through,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.is_registered_pass_through_route"
        ) as mock_is_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.get_registered_pass_through_route"
        ) as mock_get_registered,
    ):
        mock_pass_through.return_value = MagicMock()
        mock_is_registered.return_value = True
        mock_get_registered.return_value = None

        # Create mock request
        mock_request = MagicMock(spec=Request)
        mock_request.url = MagicMock()
        mock_request.url.path = unique_path
        mock_request.path_params = {}
        mock_request.query_params = QueryParams({})

        # Call the endpoint function
        # Create a proper UserAPIKeyAuth mock
        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test-key"

        await endpoint_func(
            request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
            fastapi_response=MagicMock(),
        )

        # Verify that pass_through_request was called with cost_per_request
        mock_pass_through.assert_called_once()
        call_kwargs = mock_pass_through.call_args[1]
        assert call_kwargs["cost_per_request"] == 3.75


def test_resolve_pass_through_request_timeout_precedence():
    assert resolve_pass_through_request_timeout(endpoint_timeout=900) == 900.0

    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"pass_through_request_timeout": 1200},
    ):
        assert resolve_pass_through_request_timeout() == 1200.0
        assert resolve_pass_through_request_timeout(endpoint_timeout=800) == 800.0

    with patch("litellm.proxy.proxy_server.general_settings", {}):
        assert resolve_pass_through_request_timeout() == DEFAULT_PASS_THROUGH_REQUEST_TIMEOUT_SECONDS


def test_resolve_llm_passthrough_timeout_precedence():
    assert resolve_llm_passthrough_timeout(kwargs={"timeout": 45}) == 45.0
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"request_timeout": 30},
            litellm_params={"timeout": 60},
        )
        == 30.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            litellm_params={"timeout": 90},
        )
        == 90.0
    )

    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"pass_through_request_timeout": 6},
    ):
        assert resolve_llm_passthrough_timeout() == 6.0


@pytest.mark.parametrize("blank", ("", "   "))
def test_resolve_llm_passthrough_timeout_skips_a_blank_timeout(blank: str):
    assert resolve_llm_passthrough_timeout(kwargs={"timeout": blank}, litellm_params={"timeout": "300"}) == 300.0
    assert resolve_llm_passthrough_timeout(litellm_params={"timeout": blank}, router_timeout=120) == 120.0


def test_resolve_llm_passthrough_timeout_honors_explicit_global_request_timeout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.request_timeout", 44.0, raising=False)
    monkeypatch.setattr("litellm.request_timeout_explicitly_set", True, raising=False)

    with patch("litellm.proxy.proxy_server.general_settings", {"pass_through_request_timeout": 6}):
        assert resolve_llm_passthrough_timeout() == 44.0
        assert resolve_llm_passthrough_timeout(kwargs={"stream": True}) == 44.0
        assert resolve_llm_passthrough_timeout(router_timeout=120) == 120.0
        assert resolve_llm_passthrough_timeout(kwargs={"stream": True}, router_stream_timeout=900) == 900.0
        assert resolve_llm_passthrough_timeout(litellm_params={"timeout": 90}) == 90.0
        assert resolve_llm_passthrough_timeout(kwargs={"timeout": 45}) == 45.0


def test_resolve_llm_passthrough_timeout_skips_unset_global_request_timeout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.request_timeout", float(DEFAULT_REQUEST_TIMEOUT_SECONDS), raising=False)
    monkeypatch.setattr("litellm.request_timeout_explicitly_set", False, raising=False)

    with patch("litellm.proxy.proxy_server.general_settings", {"pass_through_request_timeout": 6}):
        assert resolve_llm_passthrough_timeout() == 6.0
    with patch("litellm.proxy.proxy_server.general_settings", {}):
        assert resolve_llm_passthrough_timeout() == DEFAULT_PASS_THROUGH_REQUEST_TIMEOUT_SECONDS


def test_resolve_llm_passthrough_timeout_stream_timeout_precedence():
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": True, "stream_timeout": 1800, "timeout": 45},
        )
        == 1800.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": True, "timeout": 45},
            litellm_params={"stream_timeout": 1800, "timeout": 90},
        )
        == 1800.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": True, "timeout": 45},
            litellm_params={"timeout": 90},
            router_timeout=120,
            router_stream_timeout=1800,
        )
        == 1800.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": True},
            router_stream_timeout="1800",
        )
        == 1800.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": True},
            litellm_params={"timeout": 90},
            router_timeout=120,
        )
        == 90.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": False, "stream_timeout": 1800},
            litellm_params={"stream_timeout": 1800, "timeout": 90},
            router_stream_timeout=1800,
        )
        == 90.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            litellm_params={"stream_timeout": 1800},
            router_timeout=120,
            router_stream_timeout=1800,
        )
        == 120.0
    )


@pytest.mark.parametrize(
    "stream, expected",
    [(None, 90.0), (0, 90.0), ("", 90.0), (1, 1800.0), ("yes", 1800.0)],
)
def test_resolve_llm_passthrough_timeout_reads_stream_by_truthiness(stream: object, expected: float):
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"stream": stream},
            litellm_params={"stream_timeout": 1800, "timeout": 90},
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs, litellm_params, expected",
    [
        ({"stream": True, "stream_timeout": 1800, "timeout": httpx.Timeout(30.0)}, {}, 1800.0),
        ({"stream": False}, {"stream_timeout": httpx.Timeout(30.0), "timeout": 90}, 90.0),
        ({"timeout": 45}, {"request_timeout": httpx.Timeout(30.0)}, 45.0),
    ],
)
def test_resolve_llm_passthrough_timeout_validates_only_the_winning_value(
    kwargs: dict[str, object], litellm_params: dict[str, object], expected: float
):
    assert resolve_llm_passthrough_timeout(kwargs=kwargs, litellm_params=litellm_params) == expected


def test_resolve_llm_passthrough_timeout_uses_the_deployment_timeout_for_the_requests_service_tier():
    litellm_params = {
        "timeout": 610,
        "stream_timeout": 30,
        "timeout_by_service_tier": {"flex": 900},
        "stream_timeout_by_service_tier": {"flex": 950},
    }
    assert resolve_llm_passthrough_timeout(kwargs={"service_tier": "flex"}, litellm_params=litellm_params) == 900.0
    assert resolve_llm_passthrough_timeout(kwargs={"service_tier": "default"}, litellm_params=litellm_params) == 610.0
    assert (
        resolve_llm_passthrough_timeout(kwargs={"service_tier": "flex", "timeout": 20}, litellm_params=litellm_params)
        == 20.0
    )
    assert (
        resolve_llm_passthrough_timeout(kwargs={"service_tier": "flex", "stream": True}, litellm_params=litellm_params)
        == 950.0
    )
    assert (
        resolve_llm_passthrough_timeout(
            kwargs={"service_tier": "flex", "stream": True},
            litellm_params={"timeout": 610, "stream_timeout": 30, "timeout_by_service_tier": {"flex": 900}},
        )
        == 30.0
    )


def test_resolve_llm_passthrough_timeout_rejects_a_non_numeric_winner():
    with pytest.raises(ValidationError):
        resolve_llm_passthrough_timeout(kwargs={"timeout": httpx.Timeout(30.0)})


@pytest.mark.asyncio
async def test_pass_through_request_uses_resolved_timeout():
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])

            mock_client = MagicMock()
            mock_client.client = MagicMock()
            mock_client.client.request = AsyncMock(side_effect=httpx.HTTPError("Request failed"))
            mock_get_client.return_value = mock_client

            mock_request = MagicMock(spec=Request)
            mock_request.method = "POST"
            mock_request.body = AsyncMock(return_value=b'{"test": "data"}')
            mock_request.headers = Headers({})
            mock_request.query_params = QueryParams({})

            mock_user_api_key_dict = MagicMock()

            with pytest.raises(TypeError):
                await pass_through_request(
                    request=mock_request,
                    target="http://test.com",
                    custom_headers={},
                    user_api_key_dict=mock_user_api_key_dict,
                    timeout=1500,
                )

            mock_get_client.assert_called_once()
            assert mock_get_client.call_args[1]["params"]["timeout"] == 1500


@pytest.mark.asyncio
async def test_pass_through_request_logs_anthropic_base64_source_as_placeholder_and_forwards_it_whole():
    image: Final = "QUJD" * 4096
    body: Final = {
        "model": "claude-haiku-5-5",
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ],
    }
    logging_obj, sent_body = await _send_pass_through_with_upstream_down(body)

    logged: Final = (
        logging_obj.model_call_details["messages"][0]["content"],
        logging_obj.model_call_details["input"][0]["content"],
    )
    assert all(image not in text and "[base64_data truncated: 12.0KB]" in text for text in logged)
    assert json.loads(sent_body)["messages"][0]["content"][0]["source"]["data"] == image


@pytest.mark.asyncio
async def test_pass_through_request_copies_a_long_history_for_logging_off_the_event_loop():
    turns: Final = tuple(
        {"role": "user" if turn % 2 == 0 else "assistant", "content": f"turn {turn} " + "x" * 1_000}
        for turn in range(300)
    )
    body: Final = {"model": "claude-haiku-5-5", "max_tokens": 16, "messages": list(turns)}
    scan_threads: Final[list[int]] = []
    original_scan: Final = logging_utils._truncate_base64_in_string

    def recording_scan(value: str) -> str:
        scan_threads.append(threading.get_ident())
        return original_scan(value)

    with patch.object(logging_utils, "_truncate_base64_in_string", recording_scan):
        logging_obj, _ = await _send_pass_through_with_upstream_down(body)

    assert scan_threads
    assert threading.get_ident() not in scan_threads
    assert all("turn 299 " in logging_obj.model_call_details[field][0]["content"] for field in ("messages", "input"))


async def _send_pass_through_with_upstream_down(body: dict[str, object]) -> tuple[LiteLLMLoggingObj, bytes]:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})

    sent_bodies: Final[list[bytes]] = []
    logging_objs: Final[list[LiteLLMLoggingObj]] = []

    def refuse_upstream(upstream_request: httpx.Request) -> httpx.Response:
        sent_bodies.append(upstream_request.read())
        raise httpx.ConnectError("upstream down", request=upstream_request)

    def capture_logging_obj(**kwargs):
        logging_objs.append(kwargs["data"]["litellm_logging_obj"])
        return kwargs["data"]

    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client") as mock_get_client,
    ):
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=capture_logging_obj)
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_get_client.return_value.client = httpx.AsyncClient(transport=httpx.MockTransport(refuse_upstream))
        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target="http://test.com/v1/messages",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(),
                custom_body=body,
            )
    return logging_objs[0], sent_bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_client_pricing_override", [True, False])
async def test_pass_through_request_strips_client_guardrail_information(allow_client_pricing_override: bool):
    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=RuntimeError("stop before upstream"))
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target="http://test.com",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(
                    metadata={"allow_client_pricing_override": allow_client_pricing_override}
                ),
                custom_body={
                    "model": "gpt-4o",
                    "input_cost_per_token": 0.5,
                    "metadata": {
                        "trace_id": "keep-me",
                        "standard_logging_guardrail_information": [{"guardrail_name": "forged", "guardrail_cost": 5.0}],
                    },
                },
            )

    hooked_body: Final = mock_proxy_logging.pre_call_hook.call_args.kwargs["data"]
    assert hooked_body["metadata"] == {"trace_id": "keep-me", "user_api_key_team_id": None, "headers": {}}
    assert ("input_cost_per_token" in hooked_body) is allow_client_pricing_override


@pytest.mark.asyncio
@pytest.mark.parametrize("currency", ["EUR", "USD"])
async def test_pass_through_request_rejects_pricing_currency_before_any_hook_or_upstream(currency: str) -> None:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=RuntimeError("must not be reached"))
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        with pytest.raises(ProxyException) as rejected:
            await pass_through_request(
                request=mock_request,
                target="http://test.com",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(metadata={"allow_client_pricing_override": True}),
                custom_body={"model": "gpt-5.4-mini", "pricing_currency": currency, "input_cost_per_token": 0.5},
            )

    assert rejected.value.code == "400"
    assert rejected.value.param == "pricing_currency"
    mock_proxy_logging.pre_call_hook.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"pricing_currency": None}], ids=["omitted", "null"])
async def test_pass_through_request_keeps_usd_prices_without_an_explicit_pricing_currency(
    body: dict[str, object],
) -> None:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=RuntimeError("stop before upstream"))
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target="http://test.com",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(metadata={"allow_client_pricing_override": True}),
                custom_body={"model": "gpt-5.4-mini", "input_cost_per_token": 0.5, **body},
            )

    hooked_body: Final = mock_proxy_logging.pre_call_hook.call_args.kwargs["data"]
    assert hooked_body["input_cost_per_token"] == 0.5
    assert "pricing_currency" not in hooked_body


@pytest.mark.asyncio
async def test_create_pass_through_route_forwards_timeout():
    unique_path = "/test/path/unique/timeout"
    endpoint_func = create_pass_through_route(
        endpoint=unique_path,
        target="http://example.com",
        custom_headers={},
        _forward_headers=True,
        _merge_query_params=False,
        dependencies=[],
        timeout=1800,
    )

    with (
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_request") as mock_pass_through,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.is_registered_pass_through_route"
        ) as mock_is_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.get_registered_pass_through_route"
        ) as mock_get_registered,
    ):
        mock_pass_through.return_value = MagicMock()
        mock_is_registered.return_value = True
        mock_get_registered.return_value = None

        mock_request = MagicMock(spec=Request)
        mock_request.url = MagicMock()
        mock_request.url.path = unique_path
        mock_request.path_params = {}
        mock_request.query_params = QueryParams({})

        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test-key"

        await endpoint_func(
            request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
            fastapi_response=MagicMock(),
        )

        call_kwargs = mock_pass_through.call_args[1]
        assert call_kwargs["timeout"] == 1800


def test_initialize_pass_through_endpoints_with_cost_per_request():
    """
    Test that initialize_pass_through_endpoints correctly passes cost_per_request to route creation
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
    )

    # Mock FastAPI app
    mock_app = MagicMock()

    # Test exact path route with cost_per_request
    InitPassThroughEndpointHelpers.add_exact_path_route(
        app=mock_app,
        path="/test/path",
        target="http://example.com",
        custom_headers={},
        forward_headers=True,
        merge_query_params=False,
        dependencies=[],
        cost_per_request=5.00,
        endpoint_id="test-endpoint-id-1",
    )

    # Verify add_api_route was called
    mock_app.add_api_route.assert_called_once()
    call_args = mock_app.add_api_route.call_args[1]

    # Verify the endpoint function was created with cost_per_request
    # We can't directly test the internal cost_per_request value, but we can verify
    # that the endpoint function was created properly
    assert call_args["path"] == "/test/path"
    assert callable(call_args["endpoint"])

    # Reset mock for subpath test
    mock_app.reset_mock()

    # Test subpath route with cost_per_request
    InitPassThroughEndpointHelpers.add_subpath_route(
        app=mock_app,
        path="/test/path",
        target="http://example.com",
        custom_headers={},
        forward_headers=True,
        merge_query_params=False,
        dependencies=[],
        cost_per_request=7.50,
        endpoint_id="test-endpoint-id-2",
    )

    # Verify add_api_route was called for subpath
    mock_app.add_api_route.assert_called_once()
    call_args = mock_app.add_api_route.call_args[1]

    # Verify the wildcard path and endpoint function
    assert call_args["path"] == "/test/path/{subpath:path}"
    assert callable(call_args["endpoint"])


@pytest.mark.asyncio
async def test_pass_through_request_contains_proxy_server_request_in_kwargs():
    """
    Test that pass_through_request (parent method) correctly includes proxy_server_request
    in kwargs passed to the success handler.

    Critical Test: Ensures that when pass_through_request is called, the kwargs passed to
    downstream methods contain the proxy server request details (url, method, body).
    """
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler"
        ) as mock_http_handler:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    with patch(
                        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_response_body"
                    ) as mock_get_response_body:
                        # Setup mock for pre_call_hook and post_call_failure_hook
                        mock_proxy_logging.pre_call_hook = AsyncMock(return_value={"test": "data"})
                        mock_proxy_logging.post_call_failure_hook = AsyncMock()
                        mock_proxy_logging.post_call_response_headers_hook = AsyncMock(
                            return_value={"x-callback-test": "value"}
                        )

                        # Setup mock for http response
                        mock_response = MagicMock()
                        mock_response.status_code = 200
                        mock_response.headers = {}
                        mock_response.aread = AsyncMock(return_value=b'{"success": true}')
                        mock_response.text = '{"success": true}'
                        mock_response.raise_for_status = MagicMock()

                        # Mock the HTTP request handler directly
                        mock_http_handler.return_value = mock_response

                        # Mock response body parser
                        mock_get_response_body.return_value = {"success": True}

                        # Mock headers for custom headers
                        mock_processing.get_custom_headers.return_value = {}

                        # Mock success handler to capture kwargs
                        mock_success_handler.return_value = None

                        # Create mock request
                        mock_request = MagicMock(spec=Request)
                        mock_request.method = "POST"
                        mock_request.url = httpx.URL("http://test-proxy.com/api/endpoint")
                        mock_request.body = AsyncMock(return_value=b'{"message": "test request"}')
                        mock_request.headers = Headers({})
                        mock_request.query_params = QueryParams({})

                        mock_user_api_key_dict = UserAPIKeyAuth(
                            api_key="test-api-key",
                            key_alias="test-alias",
                            user_email="test@example.com",
                            user_id="test-user-id",
                            team_id="test-team-id",
                            org_id="test-org-id",
                            team_alias="test-team-alias",
                            end_user_id="test-end-user-id",
                            request_route="/api/endpoint",
                        )

                        # Call pass_through_request (the parent method)
                        await pass_through_request(
                            request=mock_request,
                            target="http://target-api.com/endpoint",
                            custom_headers={"X-Custom": "header"},
                            user_api_key_dict=mock_user_api_key_dict,
                        )

                        # Verify the success handler was called
                        mock_success_handler.assert_called_once()

                        # Extract the kwargs passed to the success handler
                        call_kwargs = mock_success_handler.call_args[1]

                        # Verify that litellm_params exists in kwargs
                        assert "litellm_params" in call_kwargs
                        litellm_params = call_kwargs["litellm_params"]

                        # Verify that proxy_server_request exists in litellm_params
                        assert "proxy_server_request" in litellm_params
                        proxy_server_request = litellm_params["proxy_server_request"]

                        # Verify the proxy_server_request contains expected fields
                        assert "url" in proxy_server_request
                        assert "method" in proxy_server_request
                        assert "body" in proxy_server_request

                        # Verify the values match the original request
                        assert proxy_server_request["url"] == str(mock_request.url)
                        assert proxy_server_request["method"] == mock_request.method
                        # The body should be the value returned by pre_call_hook, not the original request body
                        assert proxy_server_request["body"] == {"test": "data"}

                        # Verify other required kwargs are present
                        assert "call_type" in call_kwargs
                        assert call_kwargs["call_type"] == "pass_through_endpoint"
                        assert "litellm_call_id" in call_kwargs
                        assert "passthrough_logging_payload" in call_kwargs

                        # Verify metadata contains user information
                        assert "metadata" in litellm_params
                        metadata = litellm_params["metadata"]
                        assert metadata["user_api_key_hash"] == "test-api-key"
                        assert metadata["user_api_key_alias"] == "test-alias"
                        assert metadata["user_api_key_user_email"] == "test@example.com"
                        assert metadata["user_api_key_user_id"] == "test-user-id"


@pytest.mark.asyncio
async def test_pass_through_request_streaming_marks_logging_obj_as_stream():
    """
    Regression: a streaming pass-through request must flag its logging object as
    streaming (logging_obj.stream and model_call_details["stream"]) before the
    response is dispatched, so cost/success callbacks treat it as a stream and the
    streaming dedup guard fires instead of double-logging.
    """
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.PassThroughStreamingHandler.chunk_processor"
            ) as mock_chunk_processor:
                mock_proxy_logging.pre_call_hook = AsyncMock(return_value={"model": "claude-3", "stream": True})
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(
                    return_value={"x-callback-test": "value"}
                )

                upstream_response = MagicMock()
                upstream_response.status_code = 200
                upstream_response.headers = {}
                upstream_response.raise_for_status = MagicMock()

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                async def _empty_chunks(*args, **kwargs):
                    return
                    yield  # pragma: no cover

                mock_chunk_processor.return_value = _empty_chunks()

                mock_request = MagicMock(spec=Request)
                mock_request.method = "POST"
                mock_request.url = httpx.URL("http://test-proxy.com/v1/messages")
                mock_request.body = AsyncMock(return_value=b'{"model": "claude-3", "stream": true}')
                mock_request.headers = Headers({})
                mock_request.query_params = QueryParams({})

                await pass_through_request(
                    request=mock_request,
                    target="http://target-api.com/v1/messages",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=True,
                )

                async_client.send.assert_awaited_once()
                assert async_client.send.call_args.kwargs["stream"] is True

                mock_chunk_processor.assert_called_once()
                logging_obj = mock_chunk_processor.call_args.kwargs["litellm_logging_obj"]
                assert logging_obj.stream is True
                assert logging_obj.model_call_details["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("body_stream", [None, True], ids=["stream-absent", "stream-true"])
async def test_pass_through_request_preserves_caller_streaming_request_field(body_stream):
    captured_hook_data: dict[str, object] = {}

    async def capture_pre_call(user_api_key_dict, data, call_type, endpoint_type: EndpointType):
        captured_hook_data.update(data)
        return data

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.PassThroughStreamingHandler.chunk_processor"
            ) as mock_chunk_processor:
                mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=capture_pre_call)
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})

                upstream_response = MagicMock()
                upstream_response.status_code = 200
                upstream_response.headers = {}
                upstream_response.raise_for_status = MagicMock()

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                async def _empty_chunks(*args, **kwargs):
                    return
                    yield  # pragma: no cover

                mock_chunk_processor.return_value = _empty_chunks()

                mock_request = MagicMock(spec=Request)
                mock_request.method = "POST"
                mock_request.url = httpx.URL(
                    "http://test-proxy.com/gemini/v1beta/models/gemini-pro:streamGenerateContent"
                )
                mock_request.scope = {"path": "/gemini/v1beta/models/gemini-pro:streamGenerateContent"}
                request_body: Final = {
                    "contents": [{"parts": [{"text": "hi"}]}],
                    "is_streaming_request": "caller-value",
                    **({"stream": True} if body_stream is True else {}),
                }
                mock_request.body = AsyncMock(return_value=json.dumps(request_body).encode())
                mock_request.headers = Headers({"content-type": "application/json"})
                mock_request.query_params = QueryParams({})

                await pass_through_request(
                    request=mock_request,
                    target="https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:streamGenerateContent",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=True,
                )

                assert captured_hook_data.get("is_streaming_request") == "caller-value"
                assert captured_hook_data.get("stream") is body_stream

                upstream_json = async_client.build_request.call_args.kwargs["json"]
                assert upstream_json["is_streaming_request"] == "caller-value"
                assert "litellm_server_streaming_classification" not in upstream_json
                assert upstream_json["contents"] == request_body["contents"]


@pytest.mark.asyncio
async def test_streaming_pass_through_drops_marker_after_hook_rebuilds_body_from_json():
    async def json_rebuilding_pre_call(user_api_key_dict, data, call_type, endpoint_type: EndpointType):
        rebuilt = json.loads(json.dumps({k: v for k, v in data.items() if k != "litellm_logging_obj"}))
        return {**rebuilt, "litellm_logging_obj": data["litellm_logging_obj"]}

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.PassThroughStreamingHandler.chunk_processor"
            ) as mock_chunk_processor:
                mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=json_rebuilding_pre_call)
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})

                upstream_response = MagicMock()
                upstream_response.status_code = 200
                upstream_response.headers = {}
                upstream_response.raise_for_status = MagicMock()

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                async def _empty_chunks(*args, **kwargs):
                    return
                    yield  # pragma: no cover

                mock_chunk_processor.return_value = _empty_chunks()

                mock_request = MagicMock(spec=Request)
                mock_request.method = "POST"
                mock_request.url = httpx.URL("http://test-proxy.com/openai/v1/chat/completions")
                mock_request.scope = {"path": "/openai/v1/chat/completions"}
                request_body: Final = {
                    "model": "gpt-5-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
                mock_request.body = AsyncMock(return_value=json.dumps(request_body).encode())
                mock_request.headers = Headers({"content-type": "application/json"})
                mock_request.query_params = QueryParams({})

                await pass_through_request(
                    request=mock_request,
                    target="https://api.openai.com/v1/chat/completions",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                )

                upstream_json = async_client.build_request.call_args.kwargs["json"]
                assert upstream_json == request_body, upstream_json


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_stream", "body_stream", "expected_streaming"),
    [
        (True, False, False),
        (False, True, True),
        (True, None, True),
        (None, None, False),
    ],
    ids=["body-disables-route-stream", "body-enables-streaming", "route-enables-absent-body", "both-absent"],
)
async def test_passthrough_guardrails_follow_effective_relay_stream_decision(
    route_stream: bool | None,
    body_stream: bool | None,
    expected_streaming: bool,
):
    async def return_pre_call_data(
        user_api_key_dict: UserAPIKeyAuth,
        data: dict[str, object],
        call_type: str,
        endpoint_type: EndpointType,
    ) -> dict[str, object]:
        return dict(data)

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.PassThroughStreamingHandler.chunk_processor"
            ) as mock_chunk_processor:
                mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=return_pre_call_data)
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})

                upstream_response = MagicMock()
                upstream_response.status_code = 200
                upstream_response.headers = {}
                upstream_response.aread = AsyncMock(return_value=b"{}")
                upstream_response.text = "{}"
                upstream_response.raise_for_status = MagicMock()

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                async_client.request = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                async def empty_chunks() -> AsyncIterator[bytes]:
                    yield b""

                mock_chunk_processor.return_value = empty_chunks()

                request_body: Final = {
                    "message": "hello",
                    **({"stream": body_stream} if body_stream is not None else {}),
                }
                mock_request = MagicMock(spec=Request)
                mock_request.method = "POST"
                mock_request.url = httpx.URL("http://test-proxy.com/guardrail-stream-scope")
                mock_request.scope = {"path": "/guardrail-stream-scope"}
                mock_request.body = AsyncMock(return_value=json.dumps(request_body).encode())
                mock_request.headers = Headers({"content-type": "application/json"})
                mock_request.query_params = QueryParams({})

                await pass_through_request(
                    request=mock_request,
                    target="http://upstream.test/guardrail-stream-scope",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=route_stream,
                )
                hook_data: Final[dict[str, object]] = mock_proxy_logging.pre_call_hook.call_args.kwargs["data"]

    streaming_guardrail: Final = CustomGuardrail(
        guardrail_name="streaming-only",
        default_on=True,
        event_hook=GuardrailEventHooks.pre_call,
        stream_scope="streaming",
    )
    non_streaming_guardrail: Final = CustomGuardrail(
        guardrail_name="non-streaming-only",
        default_on=True,
        event_hook=GuardrailEventHooks.pre_call,
        stream_scope="non_streaming",
    )
    assert streaming_guardrail.should_run_guardrail(hook_data, GuardrailEventHooks.pre_call) is expected_streaming
    assert (
        non_streaming_guardrail.should_run_guardrail(hook_data, GuardrailEventHooks.pre_call) is not expected_streaming
    )


@pytest.mark.asyncio
async def test_pass_through_request_sse_response_marks_logging_obj_as_stream():
    """
    Regression: a request that is not flagged as streaming up front but whose
    upstream response comes back as an SSE stream (content-type text/event-stream)
    must still flag its logging object as streaming before dispatch. Otherwise the
    cost/success callbacks treat the assembled stream as a non-stream and the dedup
    guard never fires, double-logging the request.
    """
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.PassThroughStreamingHandler.chunk_processor"
            ) as mock_chunk_processor:
                mock_proxy_logging.pre_call_hook = AsyncMock(return_value={"model": "claude-3"})
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(
                    return_value={"x-callback-test": "value"}
                )

                upstream_response = MagicMock()
                upstream_response.status_code = 200
                upstream_response.headers = {"content-type": "text/event-stream"}
                upstream_response.raise_for_status = MagicMock()

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                async def _empty_chunks(*args, **kwargs):
                    return
                    yield  # pragma: no cover

                mock_chunk_processor.return_value = _empty_chunks()

                mock_request = MagicMock(spec=Request)
                mock_request.method = "POST"
                mock_request.url = httpx.URL("http://test-proxy.com/v1/messages")
                mock_request.body = AsyncMock(return_value=b'{"model": "claude-3"}')
                mock_request.headers = Headers({})
                mock_request.query_params = QueryParams({})

                await pass_through_request(
                    request=mock_request,
                    target="http://target-api.com/v1/messages",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=False,
                )

                async_client.send.assert_awaited_once()

                mock_chunk_processor.assert_called_once()
                logging_obj = mock_chunk_processor.call_args.kwargs["litellm_logging_obj"]
                assert logging_obj.stream is True
                assert logging_obj.model_call_details["stream"] is True


@pytest.mark.asyncio
async def test_pass_through_request_streamed_response_is_owned_by_the_caller():
    """
    Regression: with passthrough_managed_object_ids on, a streamed
    POST /openai_passthrough/v1/responses left the raw resp_ id in the stream and
    recorded no owner, so any other key could read, continue, and delete it.
    """
    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    raw_id = "resp_0123456789abcdef"
    upstream_body = (
        b'event: response.created\ndata: {"type": "response.created", "response": {"id": "%s"}}\n\n'
        b'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "%s"}}\n\n'
    ) % (raw_id.encode(), raw_id.encode())
    prisma_client = MagicMock()
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_managedobjecttable.upsert = AsyncMock(return_value=None)
    prisma_client.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=upstream_body, headers={"content-type": "text/event-stream"})

    real_handler = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_dict = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key = next(key for key, cached in cache_dict.items() if cached is real_handler)
    cache_dict[cache_key] = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)))

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, endpoint_type: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})
    mock_proxy_logging.get_proxy_hook = MagicMock(return_value=MagicMock())

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.scope = {"path": "/openai_passthrough/v1/responses"}
    mock_request.url = MagicMock()
    mock_request.url.path = "/openai_passthrough/v1/responses"
    mock_request.body = AsyncMock(return_value=b'{"model": "gpt-5.1", "input": "hi", "stream": true}')
    mock_request.headers = Headers({"content-type": "application/json"})
    mock_request.query_params = QueryParams({})

    flag_on = {"passthrough_managed_object_ids": True}
    proxy_server_globals = (
        patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging),  # test-quality-ok: read at call time
        patch("litellm.proxy.proxy_server.general_settings", flag_on),  # test-quality-ok: read at call time
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client),  # test-quality-ok: read at call time
    )

    try:
        with ExitStack() as stack:
            for patched_global in proxy_server_globals:
                stack.enter_context(patched_global)
            response = await pass_through_request(
                request=mock_request,
                target="https://api.openai.com/v1/responses",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(user_id="user-a", team_id="team-a"),
                custom_llm_provider="openai",
            )
            streamed = b"".join([chunk async for chunk in response.body_iterator])
    finally:
        cache_dict[cache_key] = real_handler

    assert response.status_code == 200
    prisma_client.db.litellm_managedobjecttable.upsert.assert_awaited_once()
    created = prisma_client.db.litellm_managedobjecttable.upsert.await_args.kwargs["data"]["create"]
    assert created["created_by"] == "user-a"
    assert created["team_id"] == "team-a"
    assert created["model_object_id"] == f"passthrough:openai:{raw_id}"
    managed_id = created["unified_object_id"]
    assert raw_id.encode() not in streamed
    assert streamed == upstream_body.replace(raw_id.encode(), managed_id.encode())


@pytest.mark.asyncio
async def test_create_pass_through_endpoint():
    """
    Test creating a new pass-through endpoint

    This test verifies that the create_pass_through_endpoints function:
    1. Accepts a PassThroughGenericEndpoint object
    2. Auto-generates an ID if not provided
    3. Adds the endpoint to the database
    4. Returns the created endpoint with the generated ID
    """
    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughEndpointResponse,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        with patch("litellm.proxy.proxy_server.update_config_general_settings") as mock_update_config:
            # Mock existing config (empty list)
            mock_get_config.return_value = ConfigFieldInfo(field_name="pass_through_endpoints", field_value=[])

            # Create test endpoint data
            test_endpoint = PassThroughGenericEndpoint(
                path="/test/endpoint",
                target="http://example.com/api",
                headers={"Authorization": "Bearer test-token"},
                include_subpath=True,
                cost_per_request=0.50,
            )

            # Mock user API key dict
            mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

            # Call the create function
            result = await create_pass_through_endpoints(
                data=test_endpoint,
                request=MagicMock(spec=Request),
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify the result
            assert isinstance(result, PassThroughEndpointResponse)
            assert len(result.endpoints) == 1

            created_endpoint = result.endpoints[0]
            assert created_endpoint.path == "/test/endpoint"
            assert created_endpoint.target == "http://example.com/api"
            assert created_endpoint.headers == {"Authorization": "Bearer test-token"}
            assert created_endpoint.include_subpath is True
            assert created_endpoint.cost_per_request == 0.50
            assert created_endpoint.id is not None  # Should be auto-generated

            # Verify database calls
            mock_get_config.assert_called_once_with(
                field_name="pass_through_endpoints",
                user_api_key_dict=mock_user_api_key_dict,
            )

            mock_update_config.assert_called_once()
            update_call_args = mock_update_config.call_args[1]
            assert update_call_args["data"].field_name == "pass_through_endpoints"
            assert len(update_call_args["data"].field_value) == 1
            assert update_call_args["data"].field_value[0]["path"] == "/test/endpoint"
            assert update_call_args["data"].field_value[0]["id"] is not None


@pytest.mark.asyncio
async def test_update_pass_through_endpoint():
    """
    Test updating an existing pass-through endpoint

    This test verifies that the update_pass_through_endpoints function:
    1. Finds the existing endpoint by ID
    2. Updates only the provided fields (partial updates)
    3. Preserves the existing ID
    4. Updates the database with the modified endpoint
    5. Returns the updated endpoint
    """
    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughEndpointResponse,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        update_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        with patch("litellm.proxy.proxy_server.update_config_general_settings") as mock_update_config:
            # Create existing endpoint data
            existing_endpoint_id = "test-endpoint-123"
            existing_endpoints = [
                {
                    "id": existing_endpoint_id,
                    "path": "/test/endpoint",
                    "target": "http://example.com/api",
                    "headers": {"Authorization": "Bearer old-token"},
                    "include_subpath": False,
                    "cost_per_request": 0.25,
                }
            ]

            # Mock existing config
            mock_get_config.return_value = ConfigFieldInfo(
                field_name="pass_through_endpoints", field_value=existing_endpoints
            )

            # Create update data (partial update)
            update_data = PassThroughGenericEndpoint(
                path="/test/endpoint",  # Keep same path
                target="http://newapi.com/v2",  # Update target
                headers={
                    "Authorization": "Bearer new-token",
                    "X-Custom": "header",
                },  # Update headers
                cost_per_request=0.75,  # Update cost
                # include_subpath not provided - should preserve existing value
            )

            # Mock user API key dict
            mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

            # Call the update function
            result = await update_pass_through_endpoints(
                endpoint_id=existing_endpoint_id,
                data=update_data,
                request=MagicMock(spec=Request),
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify the result
            assert isinstance(result, PassThroughEndpointResponse)
            assert len(result.endpoints) == 1

            updated_endpoint = result.endpoints[0]
            assert updated_endpoint.id == existing_endpoint_id  # ID preserved
            assert updated_endpoint.path == "/test/endpoint"
            assert updated_endpoint.target == "http://newapi.com/v2"  # Updated
            assert updated_endpoint.headers == {
                "Authorization": "Bearer new-token",
                "X-Custom": "header",
            }  # Updated
            assert updated_endpoint.include_subpath is False  # Preserved existing value
            assert updated_endpoint.cost_per_request == 0.75  # Updated

            # Verify database calls
            mock_get_config.assert_called_once_with(
                field_name="pass_through_endpoints",
                user_api_key_dict=mock_user_api_key_dict,
            )

            mock_update_config.assert_called_once()
            update_call_args = mock_update_config.call_args[1]
            assert update_call_args["data"].field_name == "pass_through_endpoints"
            assert len(update_call_args["data"].field_value) == 1
            updated_data = update_call_args["data"].field_value[0]
            assert updated_data["id"] == existing_endpoint_id
            assert updated_data["target"] == "http://newapi.com/v2"
            assert updated_data["cost_per_request"] == 0.75


@pytest.mark.asyncio
async def test_create_pass_through_endpoint_auth_true_enforces_allowlist():
    """
    Regression: a pass-through endpoint created through the management API with
    auth=true (the model default) must be treated as allowlist-enforced. The
    create path registers FastAPI routes with dependencies=None, so deriving
    enforcement from dependency metadata let a key with broad llm_api_routes
    access call the route without an allowed_passthrough_routes match.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_endpoints,
    )

    registry: dict = {}

    with (
        patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config,
        patch("litellm.proxy.proxy_server.update_config_general_settings"),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            registry,
        ),
    ):
        mock_get_config.return_value = ConfigFieldInfo(field_name="pass_through_endpoints", field_value=[])

        # auth is not passed -> defaults to True on PassThroughGenericEndpoint
        endpoint = PassThroughGenericEndpoint(
            path="/secure-passthrough",
            target="http://example.com/api",
            methods=["POST"],
        )
        await create_pass_through_endpoints(
            data=endpoint,
            request=MagicMock(spec=Request),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert any(value.get("auth") is True for value in registry.values())
        assert RouteChecks.is_auth_enforced_pass_through_route(route="/secure-passthrough", method="POST") is True

        post_request = MagicMock(spec=Request)
        post_request.method = "POST"

        without_allowlist = UserAPIKeyAuth(user_id="u", allowed_routes=["llm_api_routes"])
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/secure-passthrough",
                valid_token=without_allowlist,
                request=post_request,
            )
        assert exc_info.value.status_code == 403
        assert "allowed_passthrough_routes" in exc_info.value.detail

        with_allowlist = UserAPIKeyAuth(
            user_id="u",
            allowed_routes=["llm_api_routes"],
            metadata={"allowed_passthrough_routes": ["/secure-passthrough"]},
        )
        assert (
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/secure-passthrough",
                valid_token=with_allowlist,
                request=post_request,
            )
            is True
        )


@pytest.mark.asyncio
async def test_update_pass_through_endpoint_auth_true_enforces_allowlist():
    """
    Regression: editing a pass-through endpoint through the management API must
    keep an auth=true route allowlist-enforced. remove_endpoint_routes drops the
    old registry entry, so the re-registration has to record the auth flag.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        update_pass_through_endpoints,
    )

    registry: dict = {}
    existing_endpoint_id = "edit-me-123"
    existing_endpoints = [
        {
            "id": existing_endpoint_id,
            "path": "/edited-passthrough",
            "target": "http://example.com/api",
            "auth": True,
            "methods": ["POST"],
        }
    ]

    with (
        patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config,
        patch("litellm.proxy.proxy_server.update_config_general_settings"),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            registry,
        ),
    ):
        mock_get_config.return_value = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=existing_endpoints
        )

        update_data = PassThroughGenericEndpoint(
            path="/edited-passthrough",
            target="http://newapi.com/v2",
            methods=["POST"],
        )
        await update_pass_through_endpoints(
            endpoint_id=existing_endpoint_id,
            data=update_data,
            request=MagicMock(spec=Request),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert RouteChecks.is_auth_enforced_pass_through_route(route="/edited-passthrough", method="POST") is True

        post_request = MagicMock(spec=Request)
        post_request.method = "POST"

        without_allowlist = UserAPIKeyAuth(user_id="u", allowed_routes=["llm_api_routes"])
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.is_virtual_key_allowed_to_call_route(
                route="/edited-passthrough",
                valid_token=without_allowlist,
                request=post_request,
            )
        assert exc_info.value.status_code == 403
        assert "allowed_passthrough_routes" in exc_info.value.detail


@pytest.mark.asyncio
async def test_update_pass_through_endpoint_preserves_auth_false():
    """
    Regression: editing an unrelated field on an auth=false pass-through must not
    silently flip it to auth=true. auth defaults to True on the request model, so a
    naive exclude_none merge would overwrite the stored auth=false and start
    rejecting every team/key that lacks allowed_passthrough_routes.
    """
    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        update_pass_through_endpoints,
    )

    registry: dict = {}
    existing_endpoint_id = "public-forwarder-123"
    existing_endpoints = [
        {
            "id": existing_endpoint_id,
            "path": "/public-passthrough",
            "target": "http://example.com/api",
            "auth": False,
            "methods": ["POST"],
        }
    ]

    with (
        patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config,
        patch("litellm.proxy.proxy_server.update_config_general_settings") as mock_update_config,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
            registry,
        ),
    ):
        mock_get_config.return_value = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=existing_endpoints
        )

        update_data = PassThroughGenericEndpoint(
            path="/public-passthrough",
            target="http://newapi.com/v2",
            methods=["POST"],
        )
        result = await update_pass_through_endpoints(
            endpoint_id=existing_endpoint_id,
            data=update_data,
            request=MagicMock(spec=Request),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert result.endpoints[0].auth is False

        persisted = mock_update_config.call_args[1]["data"].field_value[0]
        assert persisted["auth"] is False

        assert RouteChecks.is_auth_enforced_pass_through_route(route="/public-passthrough", method="POST") is False


@pytest.mark.asyncio
async def test_update_pass_through_endpoint_keeps_serving_the_old_route_until_the_new_one_is_registered():
    from litellm.proxy._types import ConfigFieldInfo, PassThroughGenericEndpoint, UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        update_pass_through_endpoints,
    )

    def registered_target() -> object:
        registered: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(route="/operator") or {}
        return registered.get("passthrough_params", {}).get("target")

    targets_during_db_write: Final[list[object]] = []

    async def record_registered_target(**_: object) -> None:
        targets_during_db_write.append(registered_target())

    with (
        patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config,
        patch("litellm.proxy.proxy_server.update_config_general_settings", side_effect=record_registered_target),
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes", {}),
    ):
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=FastAPI(),
            path="/operator",
            target="http://old.example/api",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="operator-route",
            methods=["POST"],
        )
        mock_get_config.return_value = ConfigFieldInfo(
            field_name="pass_through_endpoints",
            field_value=[
                {"id": "operator-route", "path": "/operator", "target": "http://old.example/api", "methods": ["POST"]}
            ],
        )
        await update_pass_through_endpoints(
            endpoint_id="operator-route",
            data=PassThroughGenericEndpoint(path="/operator", target="http://new.example/api", methods=["POST"]),
            request=MagicMock(spec=Request),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert (targets_during_db_write, registered_target()) == (["http://old.example/api"], "http://new.example/api")


@pytest.mark.asyncio
async def test_update_pass_through_endpoint_not_found():
    """
    Test updating a non-existent pass-through endpoint raises HTTPException
    """
    from fastapi import HTTPException

    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        update_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        # Mock existing config with different endpoint
        existing_endpoints = [
            {
                "id": "different-endpoint-456",
                "path": "/different/endpoint",
                "target": "http://different.com/api",
                "headers": {},
                "include_subpath": False,
                "cost_per_request": 0.0,
            }
        ]

        mock_get_config.return_value = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=existing_endpoints
        )

        # Create update data
        update_data = PassThroughGenericEndpoint(path="/test/endpoint", target="http://newapi.com/v2")

        # Mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

        # Call the update function with non-existent ID
        with pytest.raises(HTTPException) as exc_info:
            await update_pass_through_endpoints(
                endpoint_id="non-existent-endpoint-123",
                data=update_data,
                request=MagicMock(spec=Request),
                user_api_key_dict=mock_user_api_key_dict,
            )

        # Verify the exception
        assert exc_info.value.status_code == 404
        assert "not found" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_delete_pass_through_endpoint():
    """
    Test deleting an existing pass-through endpoint

    This test verifies that the delete_pass_through_endpoints function:
    1. Finds the existing endpoint by ID
    2. Removes it from the database
    3. Returns the deleted endpoint
    """
    from litellm.proxy._types import (
        ConfigFieldInfo,
        PassThroughEndpointResponse,
        UserAPIKeyAuth,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        delete_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        with patch("litellm.proxy.proxy_server.update_config_general_settings") as mock_update_config:
            # Create existing endpoint data
            endpoint_to_delete_id = "test-endpoint-123"
            other_endpoint_id = "other-endpoint-456"
            existing_endpoints = [
                {
                    "id": endpoint_to_delete_id,
                    "path": "/test/endpoint",
                    "target": "http://example.com/api",
                    "headers": {"Authorization": "Bearer test-token"},
                    "include_subpath": True,
                    "cost_per_request": 0.50,
                },
                {
                    "id": other_endpoint_id,
                    "path": "/other/endpoint",
                    "target": "http://other.com/api",
                    "headers": {},
                    "include_subpath": False,
                    "cost_per_request": 0.25,
                },
            ]

            # Mock existing config
            mock_get_config.return_value = ConfigFieldInfo(
                field_name="pass_through_endpoints", field_value=existing_endpoints
            )

            # Mock user API key dict
            mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

            # Call the delete function
            result = await delete_pass_through_endpoints(
                endpoint_id=endpoint_to_delete_id,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify the result
            assert isinstance(result, PassThroughEndpointResponse)
            assert len(result.endpoints) == 1

            deleted_endpoint = result.endpoints[0]
            assert deleted_endpoint.id == endpoint_to_delete_id
            assert deleted_endpoint.path == "/test/endpoint"
            assert deleted_endpoint.target == "http://example.com/api"
            assert deleted_endpoint.headers == {"Authorization": "Bearer test-token"}
            assert deleted_endpoint.include_subpath is True
            assert deleted_endpoint.cost_per_request == 0.50

            # Verify database calls
            mock_get_config.assert_called_once_with(
                field_name="pass_through_endpoints",
                user_api_key_dict=mock_user_api_key_dict,
            )

            mock_update_config.assert_called_once()
            update_call_args = mock_update_config.call_args[1]
            assert update_call_args["data"].field_name == "pass_through_endpoints"
            # Should only have the other endpoint remaining
            assert len(update_call_args["data"].field_value) == 1
            remaining_endpoint = update_call_args["data"].field_value[0]
            assert remaining_endpoint["id"] == other_endpoint_id
            assert remaining_endpoint["path"] == "/other/endpoint"


@pytest.mark.asyncio
async def test_delete_pass_through_endpoint_removes_its_starlette_route(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from starlette.routing import Route

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ConfigFieldInfo, UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import delete_pass_through_endpoints
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    saved_registry: Final = dict(_registered_pass_through_routes)
    try:
        _registered_pass_through_routes.clear()
        app: Final = FastAPI()
        monkeypatch.setattr(proxy_server, "app", app)
        endpoint_id: Final = "test-endpoint-route-delete"
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path="/delete-route",
            target="http://example.com",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id=endpoint_id,
            methods=["GET"],
        )
        monkeypatch.setattr(
            proxy_server,
            "get_config_general_settings",
            AsyncMock(
                return_value=ConfigFieldInfo(
                    field_name="pass_through_endpoints",
                    field_value=[{"id": endpoint_id, "path": "/delete-route", "target": "http://example.com"}],
                )
            ),
        )
        monkeypatch.setattr(proxy_server, "update_config_general_settings", AsyncMock(return_value=None))

        await delete_pass_through_endpoints(
            endpoint_id=endpoint_id,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert not any(
            isinstance(route, Route)
            and route.path == "/delete-route"
            and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
            for route in app.router.routes
        )
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)


@pytest.mark.asyncio
async def test_delete_pass_through_endpoint_not_found():
    """
    Test deleting a non-existent pass-through endpoint raises HTTPException
    """
    from fastapi import HTTPException

    from litellm.proxy._types import ConfigFieldInfo, UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        delete_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        # Mock existing config with different endpoint
        existing_endpoints = [
            {
                "id": "different-endpoint-456",
                "path": "/different/endpoint",
                "target": "http://different.com/api",
                "headers": {},
                "include_subpath": False,
                "cost_per_request": 0.0,
            }
        ]

        mock_get_config.return_value = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=existing_endpoints
        )

        # Mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

        # Call the delete function with non-existent ID
        with pytest.raises(HTTPException) as exc_info:
            await delete_pass_through_endpoints(
                endpoint_id="non-existent-endpoint-123",
                user_api_key_dict=mock_user_api_key_dict,
            )

        # Verify the exception
        assert exc_info.value.status_code == 400
        assert "not found" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_get_pass_through_endpoints_includes_config_and_db():
    """
    Test that get_pass_through_endpoints returns both config-defined and DB endpoints,
    with correct is_from_config flag. Config-only endpoints have is_from_config=True,
    DB endpoints have is_from_config=False. When same path exists in both, DB overrides.
    """
    from litellm.proxy._types import (
        PassThroughEndpointResponse,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        get_pass_through_endpoints,
    )

    # Config-defined endpoints (from config file)
    config_endpoints = [
        {
            "path": "/v1/rerank",
            "target": "https://api.cohere.com/v1/rerank",
            "headers": {"content-type": "application/json"},
        },
        {
            "path": "/v1/config-only",
            "target": "https://config.example.com/api",
            "headers": {},
        },
    ]

    # DB endpoints (one overlaps with config path, one is DB-only)
    db_endpoints = [
        {
            "id": "db-endpoint-1",
            "path": "/v1/rerank",  # Same as config - DB should override
            "target": "https://db-override.com/v1/rerank",
            "headers": {},
            "include_subpath": False,
        },
        {
            "id": "db-endpoint-2",
            "path": "/db/only",
            "target": "https://db-only.example.com/api",
            "headers": {},
            "include_subpath": False,
        },
    ]

    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        MagicMock(),
    ):
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._get_pass_through_endpoints_from_db",
            new_callable=AsyncMock,
        ) as mock_get_db:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints._get_pass_through_endpoints_from_config"
            ) as mock_get_config:
                db_objects = [PassThroughGenericEndpoint(**ep, is_from_config=False) for ep in db_endpoints]
                config_objects = [PassThroughGenericEndpoint(**ep, is_from_config=True) for ep in config_endpoints]
                mock_get_db.return_value = db_objects
                mock_get_config.return_value = config_objects

                mock_user = MagicMock(spec=UserAPIKeyAuth)

                result = await get_pass_through_endpoints(
                    endpoint_id=None,
                    user_api_key_dict=mock_user,
                    team_id=None,
                )

    assert isinstance(result, PassThroughEndpointResponse)
    # config_only: /v1/config-only (not in db_paths)
    # db: /v1/rerank (overrides config), /db/only
    # So we should have: /v1/config-only (from config) + /v1/rerank + /db/only (from db)
    assert len(result.endpoints) == 3

    # Check is_from_config values
    by_path = {ep.path: ep for ep in result.endpoints}
    assert by_path["/v1/config-only"].is_from_config is True
    assert by_path["/v1/rerank"].is_from_config is False  # DB overrides
    assert by_path["/db/only"].is_from_config is False

    # Verify DB override: /v1/rerank should have DB target
    assert by_path["/v1/rerank"].target == "https://db-override.com/v1/rerank"


def test_get_pass_through_endpoints_from_config_skips_malformed():
    """
    Test that _get_pass_through_endpoints_from_config skips malformed endpoints
    and returns only valid ones, without raising.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _get_pass_through_endpoints_from_config,
    )

    # Mix of valid and malformed config endpoints
    config_passthrough_endpoints = [
        {"path": "/valid/1", "target": "https://valid1.example.com"},
        {},  # Missing required path and target
        {"path": "/missing-target"},  # Missing required target
        {"target": "https://example.com"},  # Missing required path
        {"path": "/valid/2", "target": "https://valid2.example.com", "headers": {}},
    ]

    with patch(
        "litellm.proxy.proxy_server.config_passthrough_endpoints",
        config_passthrough_endpoints,
    ):
        result = _get_pass_through_endpoints_from_config()

    # Only the 2 valid endpoints should be returned
    assert len(result) == 2
    paths = {ep.path for ep in result}
    assert "/valid/1" in paths
    assert "/valid/2" in paths
    for ep in result:
        assert ep.is_from_config is True


@pytest.mark.asyncio
async def test_delete_pass_through_endpoint_empty_list():
    """
    Test deleting from an empty endpoint list raises HTTPException
    """
    from fastapi import HTTPException

    from litellm.proxy._types import ConfigFieldInfo, UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        delete_pass_through_endpoints,
    )

    # Mock the database functions
    with patch("litellm.proxy.proxy_server.get_config_general_settings") as mock_get_config:
        # Mock empty config
        mock_get_config.return_value = ConfigFieldInfo(field_name="pass_through_endpoints", field_value=None)

        # Mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

        # Call the delete function
        with pytest.raises(HTTPException) as exc_info:
            await delete_pass_through_endpoints(
                endpoint_id="any-endpoint-123", user_api_key_dict=mock_user_api_key_dict
            )

        # Verify the exception
        assert exc_info.value.status_code == 400
        assert "no pass-through endpoints setup" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_pass_through_request_query_params_forwarding():
    """
    Test that query parameters from the original request are properly forwarded to the target URL.

    This test verifies the fix for the bug where query parameters like api-version were being lost
    when forwarding requests to Azure OpenAI and other pass-through endpoints.
    """
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler"
        ) as mock_http_handler:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    with patch(
                        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_response_body"
                    ) as mock_get_response_body:
                        # Setup mock for pre_call_hook
                        test_body = {"name": "Azure Assistant", "model": "gpt-4o"}
                        mock_proxy_logging.pre_call_hook = AsyncMock(return_value=test_body)
                        mock_proxy_logging.post_call_response_headers_hook = AsyncMock(
                            return_value={"x-callback-test": "value"}
                        )

                        # Setup mock for http response
                        mock_response = MagicMock()
                        mock_response.status_code = 200
                        mock_response.headers = {"content-type": "application/json"}
                        mock_response.aread = AsyncMock(return_value=b'{"id": "asst_123", "object": "assistant"}')
                        mock_response.text = '{"id": "asst_123", "object": "assistant"}'
                        mock_response.raise_for_status = MagicMock()

                        # Mock the HTTP request handler to capture the call
                        mock_http_handler.return_value = mock_response

                        # Mock response body parser
                        mock_get_response_body.return_value = {
                            "id": "asst_123",
                            "object": "assistant",
                        }

                        # Mock headers for custom headers
                        mock_processing.get_custom_headers.return_value = {}

                        # Mock success handler
                        mock_success_handler.return_value = None

                        # Create mock request with query parameters (Azure API version)
                        mock_request = MagicMock(spec=Request)
                        mock_request.method = "POST"
                        mock_request.url = httpx.URL("http://localhost:4000/azure-assistant/openai/assistants")
                        mock_request.body = AsyncMock(return_value=json.dumps(test_body).encode())
                        mock_request.headers = Headers({"Content-Type": "application/json"})

                        # Create QueryParams with api-version parameter
                        mock_request.query_params = QueryParams([("api-version", "2025-01-01-preview")])

                        # Create mock user API key dict
                        mock_user_api_key_dict = UserAPIKeyAuth(api_key=MASTER_KEY)

                        # Call pass_through_request
                        await pass_through_request(
                            request=mock_request,
                            target="https://krris-m2f9a9i7-eastus2.openai.azure.com/openai/assistants",
                            custom_headers={"Authorization": "Bearer azure_token"},
                            user_api_key_dict=mock_user_api_key_dict,
                        )

                        # Verify the HTTP handler was called
                        mock_http_handler.assert_called_once()

                        # Extract the call arguments to verify query parameters were passed
                        call_kwargs = mock_http_handler.call_args[1]

                        # The key assertion: query parameters should be preserved and passed to the HTTP handler
                        assert "requested_query_params" in call_kwargs
                        assert call_kwargs["requested_query_params"] == {"api-version": "2025-01-01-preview"}
                        assert call_kwargs.get("forward_multipart") is False

                        # Verify the target URL is correct
                        assert (
                            str(call_kwargs["url"])
                            == "https://krris-m2f9a9i7-eastus2.openai.azure.com/openai/assistants"
                        )

                        # Verify the request body is preserved
                        assert call_kwargs["_parsed_body"] == test_body


class _FakeManagedFilesHook:
    def __init__(self, file_row: SimpleNamespace):
        self._file_row = file_row

    async def get_unified_file_id(self, file_id: str, litellm_parent_otel_span=None) -> SimpleNamespace:
        return self._file_row


async def _run_pass_through_and_capture_wire_url(
    target: str,
    incoming_query: str,
    merge_query_params: bool = False,
    default_query_params: dict | None = None,
    custom_llm_provider: str | None = None,
    managed_files_hook: _FakeManagedFilesHook | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    iap_authenticated: bool = False,
) -> httpx.URL:
    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    recorded_requests = []

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        recorded_requests.append(upstream_request)
        return httpx.Response(200, json={"ok": True})

    real_handler = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_dict = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key = next((key for key, cached in cache_dict.items() if cached is real_handler), None)
    assert cache_key is not None, (
        "PassThroughEndpoint client not found in in_memory_llm_clients_cache; "
        "get_async_httpx_client may not be caching this provider."
    )
    cache_dict[cache_key] = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)))

    mock_request = MagicMock(spec=Request)
    mock_request.method = "GET"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams(incoming_query)
    mock_request.state.iap_authenticated = iap_authenticated
    mock_request.body = AsyncMock(return_value=b"")

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, endpoint_type=None: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})
    mock_proxy_logging.get_proxy_hook = MagicMock(return_value=managed_files_hook)

    try:
        with ExitStack() as stack:
            stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging))
            if managed_files_hook is not None:
                stack.enter_context(
                    patch(
                        "litellm.proxy.proxy_server.general_settings",
                        {"passthrough_managed_object_ids": True},
                    )
                )
                stack.enter_context(patch("litellm.proxy.proxy_server.prisma_client", None))
            response = await pass_through_request(
                request=mock_request,
                target=target,
                custom_headers={},
                user_api_key_dict=user_api_key_dict if user_api_key_dict is not None else UserAPIKeyAuth(),
                merge_query_params=merge_query_params,
                default_query_params=default_query_params,
                custom_llm_provider=custom_llm_provider,
            )
    finally:
        cache_dict[cache_key] = real_handler

    assert response.status_code == 200
    assert len(recorded_requests) == 1
    return recorded_requests[0].url


@pytest.mark.asyncio
@pytest.mark.parametrize("iap_authenticated", [False, True])
async def test_passthrough_query_keeps_gateway_key_only_without_iap(monkeypatch, iap_authenticated):
    key = uuid.uuid4().hex
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", key)

    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://upstream.example.test/search",
        incoming_query=f"api-key={key}&api-version=example",
        iap_authenticated=iap_authenticated,
    )

    expected = {"api-version": "example"} if iap_authenticated else {"api-version": "example", "api-key": key}
    assert dict(wire_url.params) == expected


@pytest.mark.asyncio
async def test_pass_through_request_merge_query_params_preserves_target_query_on_wire():
    """
    Regression test: with merge_query_params=True, the target URL's own query
    params must survive on the final outgoing request. Passing the incoming
    params via httpx's params= replaces the URL's entire query string, which
    used to silently drop the merged target params.
    """
    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://www.bing.com/search?setLang=en-US&mkt=en-US",
        incoming_query="q=litellm",
        merge_query_params=True,
    )
    assert dict(wire_url.params) == {
        "setLang": "en-US",
        "mkt": "en-US",
        "q": "litellm",
    }


@pytest.mark.asyncio
async def test_pass_through_request_default_query_params_reach_the_wire():
    """
    default_query_params are sent with every request and can be overridden
    per-key by client-provided query params; params the client does not
    override must not be dropped from the outgoing request.
    """
    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://example.com/api",
        incoming_query="limit=5&api-version=client-version",
        default_query_params={"api-version": "2024-01-01", "setLang": "en-US"},
    )
    assert dict(wire_url.params) == {
        "api-version": "client-version",
        "setLang": "en-US",
        "limit": "5",
    }


@pytest.mark.asyncio
async def test_pass_through_request_without_merge_replaces_target_query():
    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://www.bing.com/search?setLang=en-US",
        incoming_query="q=litellm",
    )
    assert dict(wire_url.params) == {"q": "litellm"}


@pytest.mark.asyncio
async def test_pass_through_request_preserves_target_query_without_client_query():
    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://example.com/v1/models/gemini:streamGenerateContent?alt=sse",
        incoming_query="",
    )
    assert dict(wire_url.params) == {"alt": "sse"}


@pytest.mark.asyncio
async def test_config_pass_through_without_configured_headers_preserves_no_authorization(tmp_path, monkeypatch):
    proxy = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/no-configured-headers", "target": "http://upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[],
    )
    await _run_db_sync_cycle(proxy)

    response, upstream_requests = await _send_through_proxy("/no-configured-headers", {})

    assert response.status_code == 200
    assert len(upstream_requests) == 1
    assert str(upstream_requests[0].url) == "http://upstream.test/api"
    assert "authorization" not in upstream_requests[0].headers


@pytest.mark.asyncio
async def test_config_pass_through_forwards_configured_authorization_header(tmp_path, monkeypatch):
    proxy = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {
                "path": "/configured-headers",
                "target": "http://upstream.test/api",
                "headers": {"Authorization": "Bearer configured-token"},
                "auth": False,
            }
        ],
        db_pass_through_endpoints=[],
    )
    await _run_db_sync_cycle(proxy)

    response, upstream_requests = await _send_through_proxy("/configured-headers", {})

    assert response.status_code == 200
    assert len(upstream_requests) == 1
    assert str(upstream_requests[0].url) == "http://upstream.test/api"
    assert upstream_requests[0].headers["authorization"] == "Bearer configured-token"


@pytest.mark.asyncio
async def test_langfuse_pass_through_headers_resolve_environment_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-key")

    headers: Final = await set_env_variables_in_header(
        {
            "LANGFUSE_PUBLIC_KEY": "os.environ/LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY": "os.environ/LANGFUSE_SECRET_KEY",
        }
    )

    assert headers == {"Authorization": "Basic " + base64.b64encode(b"public-key:secret-key").decode("ascii")}


@pytest.mark.asyncio
async def test_pass_through_rpm_limit_is_sequential_and_scoped_per_key(tmp_path, monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyLogging, hash_token, user_api_key_cache

    proxy = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[{"path": "/rpm-rerank", "target": "http://upstream.test/rerank", "auth": True}],
        db_pass_through_endpoints=[],
        master_key=MASTER_KEY,
    )
    await _run_db_sync_cycle(proxy)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        ProxyLogging(user_api_key_cache=user_api_key_cache),
    )
    proxy_server.proxy_logging_obj._init_litellm_callbacks()

    keys = tuple(f"sk-test-{uuid.uuid4().hex}" for _ in range(2))
    for key in keys:
        user_api_key_cache.set_cache(
            AuthObject.virtual_key(hash_token(key)),
            UserAPIKeyAuth(
                token=hash_token(key),
                rpm_limit=1,
                metadata={"allowed_passthrough_routes": ["/rpm-rerank"]},
            ),
        )

    responses = tuple(
        [
            await _send_through_proxy("/rpm-rerank", {"Authorization": f"Bearer {key}"})
            for key in (keys[0], keys[0], keys[1])
        ]
    )

    assert tuple(response.status_code for response, _ in responses) == (200, 429, 200)
    assert tuple(len(requests) for _, requests in responses) == (1, 0, 1)


@pytest.mark.asyncio
async def test_pass_through_request_merge_query_params_rewrites_managed_ids_on_the_wire():
    """
    Regression test: on merge-enabled endpoints the managed-ID rewrite must see
    the incoming query params before they are folded into the URL. Folding
    first bakes the un-rewritten managed ID into the URL and hands the rewriter
    None, leaking the managed ID upstream.
    """
    from litellm.proxy.pass_through_endpoints.managed_id_codec import new_managed_id

    managed_id = new_managed_id("openai", "file-raw-123")
    hook = _FakeManagedFilesHook(SimpleNamespace(created_by="user-1", team_id=None))
    wire_url = await _run_pass_through_and_capture_wire_url(
        target="https://api.openai.com/v1/files/content?api-version=preview",
        incoming_query=f"file_id={managed_id}",
        merge_query_params=True,
        custom_llm_provider="openai",
        managed_files_hook=hook,
        user_api_key_dict=UserAPIKeyAuth(user_id="user-1"),
    )
    assert dict(wire_url.params) == {
        "api-version": "preview",
        "file_id": "file-raw-123",
    }


@pytest.mark.asyncio
async def test_pass_through_request_follows_redirect_to_final_response(httpx_transport):
    """
    The proxy must follow the upstream redirect and return the final response,
    not the 302.
    """
    from unittest.mock import MagicMock

    from fastapi import Request
    from starlette.datastructures import Headers, QueryParams

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    mock_request = MagicMock(spec=Request)
    mock_request.method = "GET"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams("")

    async def mock_body():
        return b""

    mock_request.body = mock_body

    mock_user_api_key_dict = UserAPIKeyAuth()

    with respx.mock(assert_all_called=True) as upstream:
        upstream.get("https://upstream.test/redirect/1").respond(302, headers={"Location": "/get"})
        upstream.get("https://upstream.test/get").respond(200, json={"url": "https://upstream.test/get"})

        response = await pass_through_request(
            request=mock_request,
            target="https://upstream.test/redirect/1",
            custom_headers={},
            user_api_key_dict=mock_user_api_key_dict,
        )
        requested_urls: Final = [str(call.request.url) for call in upstream.calls]

    assert response.status_code == 200
    assert json.loads(bytes(response.body))["url"] == "https://upstream.test/get"
    assert requested_urls == [
        "https://upstream.test/redirect/1",
        "https://upstream.test/get",
    ]


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_with_filter():
    """
    Test that _filter_endpoints_by_team_allowed_routes correctly filters endpoints
    when team has allowed_passthrough_routes in metadata
    """
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/allowed1", target="http://example.com/api1"),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/allowed2", target="http://example.com/api2"),
        PassThroughGenericEndpoint(id="endpoint-3", path="/api/notallowed", target="http://example.com/api3"),
    ]

    # Mock prisma client
    mock_prisma_client = MagicMock()
    mock_team = MagicMock()
    mock_team.metadata = {"allowed_passthrough_routes": ["/api/allowed1", "/api/allowed2"]}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    # Call the function
    result = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    # Should only return allowed endpoints
    assert len(result) == 2
    assert result[0].path == "/api/allowed1"
    assert result[1].path == "/api/allowed2"

    # Verify database call
    mock_prisma_client.db.litellm_teamtable.find_unique.assert_called_once_with(where={"team_id": "test-team-123"})


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_team_not_found():
    """
    Test that _filter_endpoints_by_team_allowed_routes raises HTTPException
    when team is not found
    """
    from fastapi import HTTPException

    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/test", target="http://example.com/api"),
    ]

    # Mock prisma client to return None (team not found)
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)

    # Call the function and expect HTTPException
    with pytest.raises(HTTPException) as exc_info:
        await _filter_endpoints_by_team_allowed_routes(
            team_id="non-existent-team",
            pass_through_endpoints=endpoints,
            prisma_client=mock_prisma_client,
        )

    # Verify the exception
    assert exc_info.value.status_code == 404
    assert "Team not found" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_no_metadata():
    """
    Test that _filter_endpoints_by_team_allowed_routes returns all endpoints
    when team has no metadata
    """
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/test1", target="http://example.com/api1"),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/test2", target="http://example.com/api2"),
    ]

    # Mock prisma client with team that has None metadata
    mock_prisma_client = MagicMock()
    mock_team = MagicMock()
    mock_team.metadata = None
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    # Call the function
    result = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    # Should return all endpoints when no metadata
    assert len(result) == 2
    assert result[0].path == "/api/test1"
    assert result[1].path == "/api/test2"


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_no_allowed_routes_key():
    """
    Test that _filter_endpoints_by_team_allowed_routes returns all endpoints
    when team metadata doesn't have allowed_passthrough_routes key
    """
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/test1", target="http://example.com/api1"),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/test2", target="http://example.com/api2"),
    ]

    # Mock prisma client with team that has metadata but no allowed_passthrough_routes
    mock_prisma_client = MagicMock()
    mock_team = MagicMock()
    mock_team.metadata = {"some_other_key": "some_value"}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    # Call the function
    result = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    # Should return all endpoints when allowed_passthrough_routes key doesn't exist
    assert len(result) == 2
    assert result[0].path == "/api/test1"
    assert result[1].path == "/api/test2"


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_empty_allowed_list():
    """
    Test that _filter_endpoints_by_team_allowed_routes returns empty list
    when team has empty allowed_passthrough_routes list
    """
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/test1", target="http://example.com/api1"),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/test2", target="http://example.com/api2"),
    ]

    # Mock prisma client with team that has empty allowed_passthrough_routes
    mock_prisma_client = MagicMock()
    mock_team = MagicMock()
    mock_team.metadata = {"allowed_passthrough_routes": []}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    # Call the function
    result = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    # Should return empty list when allowed_passthrough_routes is empty
    assert len(result) == 0


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_partial_match():
    """
    Test that _filter_endpoints_by_team_allowed_routes correctly filters
    when only some endpoints match allowed routes
    """
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    # Create test endpoints
    endpoints = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/openai", target="http://example.com/openai"),
        PassThroughGenericEndpoint(
            id="endpoint-2",
            path="/api/anthropic",
            target="http://example.com/anthropic",
        ),
        PassThroughGenericEndpoint(id="endpoint-3", path="/api/azure", target="http://example.com/azure"),
        PassThroughGenericEndpoint(id="endpoint-4", path="/api/cohere", target="http://example.com/cohere"),
    ]

    # Mock prisma client with team that allows only 2 routes
    mock_prisma_client = MagicMock()
    mock_team = MagicMock()
    mock_team.metadata = {"allowed_passthrough_routes": ["/api/openai", "/api/azure"]}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    # Call the function
    result = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    # Should return only the 2 allowed endpoints
    assert len(result) == 2
    assert result[0].path == "/api/openai"
    assert result[1].path == "/api/azure"


@pytest.mark.asyncio
async def test_bedrock_router_passthrough_metadata_initialization():
    """
    Test that bedrock router passthrough properly initializes metadata for hooks.

    This test verifies the fix for issue #15826 where metadata.headers and
    litellm_params.proxy_server_request were missing for /bedrock passthrough
    requests with router models.

    The fix ensures router bedrock models use the same common processing path
    as non-router models, which properly initializes all metadata structures.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_passthrough_router_model,
    )

    # Mock ProxyBaseLLMRequestProcessing to verify it's used
    with patch("litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing") as mock_processing_class:
        # Setup mock instance
        mock_processor = MagicMock()
        mock_processing_class.return_value = mock_processor

        # Mock successful response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.aread = AsyncMock(return_value=b'{"content": [{"text": "Hello"}]}')
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value=mock_response)

        # Create mock request with headers
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = httpx.URL("http://localhost:4000/bedrock/model/my-model/invoke")
        mock_request.headers = Headers(
            {
                "content-type": "application/json",
                "authorization": "Bearer sk-test-key",
                "x-custom-header": "test-value",
            }
        )
        mock_request.query_params = QueryParams({})

        # Create mock user API key dict with all required fields
        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "sk-test-key"
        mock_user_api_key_dict.key_alias = "test-alias"
        mock_user_api_key_dict.user_id = "user-123"
        mock_user_api_key_dict.team_id = "team-123"

        # Mock other required dependencies
        mock_router = MagicMock()
        mock_proxy_logging = MagicMock()
        mock_general_settings = {}
        mock_proxy_config = MagicMock()
        mock_select_data_generator = MagicMock()

        request_body = {
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "Hello"}],
            "anthropic_version": "bedrock-2023-05-31",
        }

        # Call the function
        result = await handle_bedrock_passthrough_router_model(
            model="my-bedrock-model",
            endpoint="/model/my-bedrock-model/invoke",
            request=mock_request,
            request_body=request_body,
            llm_router=mock_router,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging,
            general_settings=mock_general_settings,
            proxy_config=mock_proxy_config,
            select_data_generator=mock_select_data_generator,
            user_model=None,
            user_temperature=None,
            user_request_timeout=None,
            user_max_tokens=None,
            user_api_base=None,
            version="1.0",
        )

        # Verify that ProxyBaseLLMRequestProcessing was instantiated
        # This is the KEY assertion - router models now use the common processing path
        mock_processing_class.assert_called_once()

        # Verify that base_passthrough_process_llm_request was called
        # This proves we're using the common processing path that initializes metadata
        mock_processor.base_passthrough_process_llm_request.assert_called_once()

        # Verify the call included all required parameters for proper metadata initialization
        call_kwargs = mock_processor.base_passthrough_process_llm_request.call_args[1]

        # These are the critical parameters that ensure metadata is properly initialized:
        assert call_kwargs["request"] == mock_request, "Request must be passed for header extraction"
        assert call_kwargs["user_api_key_dict"] == mock_user_api_key_dict, "User API key dict needed for metadata"
        assert call_kwargs["proxy_logging_obj"] == mock_proxy_logging, "Logging obj needed for hooks"
        assert call_kwargs["llm_router"] == mock_router, "Router needed for model routing"
        assert call_kwargs["model"] == "my-bedrock-model", "Model name must be passed"

        # Verify response was returned
        assert result == mock_response


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_adds_headers_to_metadata():
    """
    Test that add_litellm_data_to_request adds headers to metadata for guardrails.

    This test verifies the fix for issue #17477 where guardrails couldn't access
    request headers (like User-Agent) on Bedrock pass-through endpoints.

    The fix ensures headers are available in data["metadata"]["headers"] so
    guardrails can validate User-Agent, API keys, and other header-based checks.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Create mock request with headers including User-Agent
    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = MagicMock()
    mock_request.url.path = "/bedrock/model/my-model/converse"
    mock_request.headers = Headers(
        {
            "content-type": "application/json",
            "user-agent": "claude-cli/2.0.69 (external, cli)",
            "authorization": "Bearer sk-test-key",
            "x-custom-header": "test-value",
        }
    )
    mock_request.query_params = QueryParams({})

    # Create mock user API key dict
    mock_user_api_key_dict = UserAPIKeyAuth()

    # Create mock proxy config
    mock_proxy_config = MagicMock()
    mock_proxy_config.pass_through_endpoints = []

    # Initial data dict (simulating Bedrock pass-through)
    data = {
        "model": "my-bedrock-model",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=mock_request,
        user_api_key_dict=mock_user_api_key_dict,
        proxy_config=mock_proxy_config,
        general_settings={},
        version="1.0",
    )

    # Verify headers are added to litellm_metadata for guardrails.
    # Bedrock passthrough uses litellm_metadata to prevent key-level
    # tags from leaking into the provider payload (GH#30629).
    assert "litellm_metadata" in result, "litellm_metadata should be present in result"
    assert "headers" in result["litellm_metadata"], "headers should be present in litellm_metadata"
    assert isinstance(result["litellm_metadata"]["headers"], dict), "headers should be a dictionary"

    # Verify specific headers are accessible (important for guardrails)
    headers = result["litellm_metadata"]["headers"]
    assert "user-agent" in headers or "User-Agent" in headers, "User-Agent header should be accessible in metadata"

    # Also verify proxy_server_request has headers (original location)
    assert "proxy_server_request" in result
    assert "headers" in result["proxy_server_request"]


@pytest.mark.asyncio
async def test_create_pass_through_route_custom_body_url_target():
    """
    Test that programmatic callers (e.g. Bedrock proxy) can attach a JSON body via
    request.state[LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY]; it is forwarded to
    pass_through_request and takes precedence over the request-parsed body.

    We cannot use a `custom_body: dict` route parameter: FastAPI would treat it as
    the HTTP body and reject multipart/form-data before the handler runs.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_route,
    )

    unique_path = "/test/path/unique/custom_body_url"
    endpoint_func = create_pass_through_route(
        endpoint=unique_path,
        target="https://bedrock-agent-runtime.us-east-1.amazonaws.com",
        custom_headers=Headers(
            {
                "Authorization": "AWS4-HMAC-SHA256 signed",
                "Content-Type": "application/json",
            }
        ),
        _forward_headers=True,
    )

    with (
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_request") as mock_pass_through,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.is_registered_pass_through_route"
        ) as mock_is_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.get_registered_pass_through_route"
        ) as mock_get_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._parse_request_data_by_content_type"
        ) as mock_parse_request,
    ):
        mock_pass_through.return_value = MagicMock()
        mock_is_registered.return_value = True
        mock_get_registered.return_value = None
        # Simulate the request parser returning a different body
        mock_parse_request.return_value = (
            {},  # query_params_data
            {"parsed_from_request": True},  # custom_body_data (from request)
            None,  # file_data
            False,  # stream
        )

        mock_request = MagicMock(spec=Request)
        mock_request.url = MagicMock()
        mock_request.url.path = unique_path
        mock_request.path_params = {}
        mock_request.query_params = QueryParams({})
        mock_request.state = SimpleNamespace()

        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test-key"

        # The caller-supplied body (e.g. from bedrock_proxy_route)
        bedrock_body = {
            "retrievalQuery": {"text": "What is in the knowledge base?"},
        }

        setattr(mock_request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY, bedrock_body)

        await endpoint_func(
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=mock_user_api_key_dict,
        )

        mock_pass_through.assert_called_once()
        call_kwargs = mock_pass_through.call_args[1]

        # The critical assertion: custom_body takes precedence over
        # the body parsed from the raw request
        assert call_kwargs["custom_body"] == bedrock_body
        # HeadersDict-like custom_headers (e.g. botocore SigV4) must be coerced
        # to a plain dict so signed headers actually reach the upstream.
        assert call_kwargs["custom_headers"] == {
            "authorization": "AWS4-HMAC-SHA256 signed",
            "content-type": "application/json",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("body_type", [bytes, bytearray])
async def test_pass_through_request_non_streaming_uses_content_for_state_raw_body(
    body_type: type[bytes] | type[bytearray],
) -> None:
    """
    Bedrock SigV4 path: exact signed bytes live on request.state; upstream must receive
    content=... even if pre_call_hook mutates the parsed dict (would change json=).
    """
    # Bytes that were signed (simulated); parsed body + hook will diverge on purpose.
    raw_signed: Final = body_type(b'{"retrievalQuery":{"text":"signed"},"sig":"intact"}')
    parsed_from_wire = {"retrievalQuery": {"text": "signed"}, "sig": "intact"}

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.query_params = QueryParams({})
    mock_request.headers = Headers({"Content-Type": "application/json"})
    mock_request.state = SimpleNamespace()
    setattr(mock_request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, raw_signed)
    mock_request.body = AsyncMock(return_value=json.dumps(parsed_from_wire).encode("utf-8"))

    mock_user = UserAPIKeyAuth(api_key="sk-test")

    upstream = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"ok": true}',
        request=httpx.Request(
            "POST",
            "https://bedrock-agent-runtime.us-east-1.amazonaws.com/knowledgebases/KB/retrieve",
        ),
    )

    mock_async_client = AsyncMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=upstream)
    mock_client_obj = MagicMock()
    mock_client_obj.client = mock_async_client

    async def _hook_mutates_body(**kwargs):
        data = kwargs["data"]
        if isinstance(data, dict):
            data["hook_mutated"] = True
        return data

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
            return_value=mock_client_obj,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.pre_call_hook",
            new=AsyncMock(side_effect=_hook_mutates_body),
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_response_headers_hook",
            new=AsyncMock(return_value={}),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ),
    ):
        await pass_through_request(
            request=mock_request,
            target="https://bedrock-agent-runtime.us-east-1.amazonaws.com/knowledgebases/KB/retrieve",
            custom_headers={"content-type": "application/json"},
            user_api_key_dict=mock_user,
            stream=False,
        )

    mock_async_client.build_request.assert_called_once()
    build_kw = mock_async_client.build_request.call_args[1]
    assert build_kw.get("content") == raw_signed
    assert "json" not in build_kw
    mock_async_client.send.assert_awaited_once()
    assert mock_async_client.send.call_args.kwargs.get("stream") is True


@pytest.mark.asyncio
async def test_pass_through_request_streaming_uses_content_for_state_raw_body():
    """Streaming pass-through with state raw body must use build_request(..., content=...)."""
    raw_signed = b'{"model":"m","stream":true}'
    parsed_from_wire = {"model": "m", "stream": True}

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.query_params = QueryParams({})
    mock_request.headers = Headers({"Content-Type": "application/json"})
    mock_request.state = SimpleNamespace()
    setattr(mock_request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, raw_signed)
    mock_request.body = AsyncMock(return_value=json.dumps(parsed_from_wire).encode("utf-8"))

    mock_user = UserAPIKeyAuth(api_key="sk-test")

    mock_built = MagicMock()
    mock_async_client = AsyncMock()
    mock_async_client.build_request = MagicMock(return_value=mock_built)
    stream_resp = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=b"data: {}\n\n",
        request=httpx.Request("POST", "https://example.com/v1/messages"),
    )
    mock_async_client.send = AsyncMock(return_value=stream_resp)
    mock_client_obj = MagicMock()
    mock_client_obj.client = mock_async_client

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
            return_value=mock_client_obj,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.pre_call_hook",
            new=AsyncMock(side_effect=lambda **kw: kw["data"]),
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_response_headers_hook",
            new=AsyncMock(return_value={}),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ),
    ):
        response = await pass_through_request(
            request=mock_request,
            target="https://example.com/v1/messages",
            custom_headers={"Authorization": "Bearer x"},
            user_api_key_dict=mock_user,
            stream=None,
        )

    from fastapi.responses import StreamingResponse

    assert isinstance(response, StreamingResponse)
    mock_async_client.build_request.assert_called_once()
    br_kw = mock_async_client.build_request.call_args[1]
    assert br_kw.get("content") == raw_signed
    assert "json" not in br_kw


@pytest.mark.asyncio
async def test_create_pass_through_route_no_custom_body_falls_back():
    """
    Test that the URL-based endpoint_func falls back to the request-parsed body
    when custom_body is not provided.

    This ensures the default pass-through behavior is preserved — only the
    Bedrock proxy route (and similar callers) supply a pre-built body.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        create_pass_through_route,
    )

    unique_path = "/test/path/unique/no_custom_body"
    endpoint_func = create_pass_through_route(
        endpoint=unique_path,
        target="http://example.com/api",
        custom_headers={},
    )

    with (
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_request") as mock_pass_through,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.is_registered_pass_through_route"
        ) as mock_is_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.InitPassThroughEndpointHelpers.get_registered_pass_through_route"
        ) as mock_get_registered,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._parse_request_data_by_content_type"
        ) as mock_parse_request,
    ):
        mock_pass_through.return_value = MagicMock()
        mock_is_registered.return_value = True
        mock_get_registered.return_value = None
        request_parsed_body = {"key": "from_request"}
        mock_parse_request.return_value = (
            {},  # query_params_data
            request_parsed_body,  # custom_body_data
            None,  # file_data
            False,  # stream
        )

        mock_request = MagicMock(spec=Request)
        mock_request.url = MagicMock()
        mock_request.url.path = unique_path
        mock_request.path_params = {}
        mock_request.query_params = QueryParams({})
        mock_request.state = SimpleNamespace()

        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test-key"

        # Call without state body — should use the request-parsed body
        await endpoint_func(
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=mock_user_api_key_dict,
        )

        mock_pass_through.assert_called_once()
        call_kwargs = mock_pass_through.call_args[1]

        # Should fall back to the body parsed from the request
        assert call_kwargs["custom_body"] == request_parsed_body


def test_is_registered_pass_through_route_with_custom_root():
    """
    Registry stores bare paths; incoming routes may be bare (get_request_route)
    or prefixed (request.url.path). Both should resolve via normalization.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        _registered_pass_through_routes,
    )

    # Clear the registry first
    _registered_pass_through_routes.clear()

    # Register a pass-through route with endpoint format: {endpoint_id}:exact:{path}
    endpoint_id = "test-endpoint-123"
    path = "/api/endpoint"
    route_key = f"{endpoint_id}:exact:{path}"
    _registered_pass_through_routes[route_key] = {
        "target": "http://example.com",
        "headers": {},
    }

    with patch("litellm.proxy.utils.get_server_root_path", return_value="/proxy"):
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/proxy/api/endpoint") is True
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/api/endpoint") is True

    with patch("litellm.proxy.utils.get_server_root_path", return_value="/"):
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/api/endpoint") is True
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/proxy/api/endpoint") is False

    # Clean up
    _registered_pass_through_routes.clear()


def test_get_registered_pass_through_route_with_custom_root():
    """
    get_registered_pass_through_route matches bare registry paths against
    bare or SERVER_ROOT_PATH-prefixed incoming routes.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        _registered_pass_through_routes,
    )

    # Clear the registry first
    _registered_pass_through_routes.clear()

    # Register a pass-through route
    endpoint_id = "test-endpoint-456"
    path = "/chat/completions"
    target_config = {
        "target": "http://api.example.com/v1/chat/completions",
        "headers": {"Authorization": "Bearer token123"},
        "forward_headers": True,
    }
    route_key = f"{endpoint_id}:exact:{path}"
    _registered_pass_through_routes[route_key] = target_config

    with patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"):
        # Prefixed incoming route
        result = InitPassThroughEndpointHelpers.get_registered_pass_through_route("/litellm/chat/completions")
        assert result is not None
        assert result["target"] == "http://api.example.com/v1/chat/completions"
        assert result["headers"]["Authorization"] == "Bearer token123"

        # Bare incoming route (get_request_route convention)
        result = InitPassThroughEndpointHelpers.get_registered_pass_through_route("/chat/completions")
        assert result is not None
        assert result["target"] == "http://api.example.com/v1/chat/completions"

    with patch("litellm.proxy.utils.get_server_root_path", return_value="/"):
        result = InitPassThroughEndpointHelpers.get_registered_pass_through_route("/chat/completions")
        assert result is not None
        assert result["target"] == "http://api.example.com/v1/chat/completions"

    # Clean up
    _registered_pass_through_routes.clear()


@pytest.mark.parametrize(
    "server_root_path,route_type,incoming_route,should_match",
    [
        ("", "subpath", "/ml/api/v1/time-series-forecast/predict", True),
        ("", "exact", "/ml", True),
        ("", "exact", "/ml/extra", False),
        ("/llmproxy", "subpath", "/ml/api/v1/time-series-forecast/predict", True),
        (
            "/llmproxy",
            "subpath",
            "/llmproxy/ml/api/v1/time-series-forecast/predict",
            True,
        ),
        ("/llmproxy", "exact", "/ml", True),
        ("/llmproxy", "exact", "/llmproxy/ml", True),
        ("/llmproxy", "subpath", "/other/api", False),
    ],
)
def test_db_registered_pass_through_route_bare_path_convention(
    server_root_path, route_type, incoming_route, should_match
):
    """
    Regression: #28547 / SERVER_ROOT_PATH — registry stores bare /ml paths;
    get_request_route() supplies bare paths; prefixed url.path must still match.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
        _registered_pass_through_routes,
    )

    _registered_pass_through_routes.clear()
    endpoint_id = "customer-ml"
    path = "/ml"
    route_key = f"{endpoint_id}:{route_type}:{path}:GET,POST"
    _registered_pass_through_routes[route_key] = {
        "endpoint_id": endpoint_id,
        "path": path,
        "type": route_type,
        "target": "https://example.com",
        "methods": ["GET", "POST"],
    }

    with patch(
        "litellm.proxy.utils.get_server_root_path",
        return_value=server_root_path,
    ):
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route(incoming_route) is should_match

    _registered_pass_through_routes.clear()


def test_mapped_pass_through_routes_with_server_root_path():
    """
    Mapped passthrough routes (vertex_ai, bedrock, etc) should match
    even when SERVER_ROOT_PATH is set and the incoming route is prefixed.

    Regression test for https://github.com/BerriAI/litellm/issues/22272
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        InitPassThroughEndpointHelpers,
    )

    with patch("litellm.proxy.utils.get_server_root_path", return_value="/litellm"):
        # prefixed route should match mapped routes like /vertex_ai
        assert (
            InitPassThroughEndpointHelpers.is_registered_pass_through_route("/litellm/vertex_ai/v1/projects/foo")
            is True
        )
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/litellm/bedrock/model/invoke") is True

        # bare route without prefix should not match when root is set
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/vertex_ai/v1/projects/foo") is False


@pytest.mark.asyncio
async def test_multipart_passthrough_preserves_boundary():
    """
    Test that multipart/form-data requests through passthrough preserve the boundary
    and can be correctly parsed by the upstream server.

    Regression test for multipart boundary stripping issue.
    """
    from io import BytesIO

    # Mock the httpx request to verify files are passed correctly
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = httpx.Headers({"content-type": "application/json"})
    mock_response.aread = AsyncMock(return_value=b'{"filename": "test.txt", "size": 17}')
    mock_response.text = '{"filename": "test.txt", "size": 17}'

    async def mock_httpx_request(method, url, **kwargs):
        # Verify that files parameter is passed (not json)
        assert "files" in kwargs, "Files should be passed for multipart requests"
        file_parts = [value for name, value in kwargs["files"] if name == "file"]
        assert len(file_parts) == 1, "File field should be in files"

        # Verify content-type is NOT in headers (httpx will set it with correct boundary)
        headers = kwargs.get("headers", {})
        assert "content-type" not in headers, "content-type should be removed for multipart"

        filename, content, content_type = file_parts[0]
        assert filename == "test.txt"
        assert content == b"test file content"
        assert content_type == "text/plain"

        return mock_response

    async_client = MagicMock()
    async_client.request = AsyncMock(side_effect=mock_httpx_request)

    # Create mock request
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.headers = Headers({"content-type": "multipart/form-data; boundary=test123"})

    # Mock form data
    file_content = b"test file content"
    file = BytesIO(file_content)
    headers = Headers({"content-type": "text/plain"})
    upload_file = UploadFile(file=file, filename="test.txt", headers=headers)
    upload_file.read = AsyncMock(return_value=file_content)

    form_data = FormData([("file", upload_file)])
    request.form = AsyncMock(return_value=form_data)

    # Test the multipart handler directly
    response = await HttpPassThroughEndpointHelpers.make_multipart_http_request(
        request=request,
        async_client=async_client,
        url=httpx.URL("http://test.com/upload"),
        headers={},
        requested_query_params=None,
    )

    # Verify the response
    assert response.status_code == 200
    async_client.request.assert_called_once()


def test_get_response_headers_strips_server_and_date():
    """Regression: forwarding the upstream's Server/Date headers causes
    uvicorn to add its own and strict HTTP parsers (aiohttp) reject the
    response with 'Duplicate Server header found'. The helper must strip
    headers that the ASGI server writes itself."""
    upstream_headers = httpx.Headers(
        {
            "server": "cloudflare",
            "date": "Fri, 24 Apr 2026 23:26:19 GMT",
            "content-type": "application/json",
            "content-length": "123",
            "transfer-encoding": "chunked",
            "content-encoding": "gzip",
            "connection": "keep-alive",
            "keep-alive": "timeout=5",
            "x-request-id": "req_abc",
            "anthropic-ratelimit-requests-remaining": "100",
        }
    )

    result = HttpPassThroughEndpointHelpers.get_response_headers(upstream_headers)

    lowered_keys = {k.lower() for k in result}
    for stripped in (
        "server",
        "date",
        "content-length",
        "transfer-encoding",
        "content-encoding",
        "connection",
        "keep-alive",
    ):
        assert stripped not in lowered_keys, f"{stripped!r} must not be forwarded by passthrough"

    # Application/business headers must still pass through.
    lowered = {k.lower(): v for k, v in result.items()}
    assert lowered["content-type"] == "application/json"
    assert lowered["x-request-id"] == "req_abc"
    assert lowered["anthropic-ratelimit-requests-remaining"] == "100"


class TestStaleRouteCleanupOnReload:
    """Regression tests for the PERF-13 / issue #19921 reload leak.

    ``initialize_pass_through_endpoints`` is re-run every 30s by the
    ``add_deployment_job`` scheduler. Endpoints sourced from the DB/config
    without a persisted ``id`` get a fresh UUID each cycle, so their route key
    ("{id}:{type}:{path}:{methods}") changes every reload. The old cleanup
    called ``remove_endpoint_routes(route_key)`` which matches on ``endpoint_id``
    and therefore never matched a route key, so ``_registered_pass_through_routes``
    grew without bound. That unbounded dict turned the O(n) per-cycle cleanup and
    the per-request ``is_registered_pass_through_route`` scan into a CPU sink.
    """

    def setup_method(self):
        _registered_pass_through_routes.clear()

    def teardown_method(self):
        _registered_pass_through_routes.clear()

    @staticmethod
    def _patches():
        stack = ExitStack()
        stack.enter_context(
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.SafeRouteAdder.add_api_route_if_not_exists"
            )
        )
        stack.enter_context(patch("litellm.proxy.proxy_server.premium_user", True))
        mock_set_env = stack.enter_context(
            patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.set_env_variables_in_header")
        )
        mock_set_env.return_value = {}
        return stack

    @staticmethod
    def _paths_in_registry():
        return sorted(v["path"] for v in _registered_pass_through_routes.values())

    @pytest.mark.asyncio
    async def test_registry_stays_bounded_across_reloads_for_idless_endpoint(self):
        """A DB/config endpoint with no id must not grow the registry per reload.

        Mutation check: with the old ``remove_endpoint_routes`` call this asserts
        2 but the registry holds ``2 * num_cycles`` entries, so it fails.
        """
        num_cycles = 25
        with self._patches():
            for _ in range(num_cycles):
                # Fresh dict each cycle mirrors the DB loader rebuilding objects;
                # a reused dict would cache the minted id and hide the bug.
                await initialize_pass_through_endpoints(
                    [
                        {
                            "path": "/vertex-passthrough",
                            "target": "http://example.com",
                            "include_subpath": True,
                        }
                    ]
                )

        assert len(_registered_pass_through_routes) == 2
        assert self._paths_in_registry() == [
            "/vertex-passthrough",
            "/vertex-passthrough",
        ]

    @pytest.mark.asyncio
    async def test_departed_endpoint_is_removed_on_next_reload(self):
        """A route present in one cycle but absent the next is dropped.

        Mutation check: the old cleanup leaves the departed ``/a`` key behind,
        so the registry would hold both paths instead of only ``/b``.
        """
        with self._patches():
            await initialize_pass_through_endpoints([{"path": "/a", "target": "http://example.com"}])
            assert self._paths_in_registry() == ["/a"]

            await initialize_pass_through_endpoints([{"path": "/b", "target": "http://example.com"}])

        assert self._paths_in_registry() == ["/b"]

    @pytest.mark.asyncio
    async def test_live_route_survives_reload_and_stays_resolvable(self):
        """The currently-registered route must remain after the stale-key sweep.

        Guards against a cleanup that over-removes (e.g. stripping the shared
        path of the freshly re-registered endpoint).
        """
        with self._patches():
            for _ in range(3):
                await initialize_pass_through_endpoints(
                    [
                        {
                            "path": "/live-passthrough",
                            "target": "http://example.com",
                            "include_subpath": True,
                        }
                    ]
                )

        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/live-passthrough")
        assert InitPassThroughEndpointHelpers.is_registered_pass_through_route("/live-passthrough/some/subpath")


# Regression (LIT-3538): a pre-call guardrail block on a passthrough endpoint
# must be logged at WARNING without a traceback, not as an ERROR with a full
# stack trace. The generic ``except Exception`` in ``pass_through_request`` used
# to call ``verbose_proxy_logger.exception(...)`` for every exception, so an
# intentional guardrail block (which the rest of the codebase already classifies
# via ``CustomGuardrail._is_guardrail_intervention``) produced scary error noise
# even though the client correctly receives the 4xx.
from fastapi import HTTPException as _FastAPIHTTPException

from litellm.exceptions import (
    BlockedPiiEntityError,
    GuardrailRaisedException,
    ModifyResponseException,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

_PT_MODULE = "litellm.proxy.pass_through_endpoints.pass_through_endpoints"


def _lit3538_user_api_key_dict():
    d = MagicMock()
    d.api_key = "sk-test"
    d.user_id = "user-1"
    d.team_id = "team-1"
    d.org_id = None
    d.metadata = {}
    d.team_metadata = {}
    d.parent_otel_span = None
    d.request_route = "/mock/echo"
    return d


def _lit3538_request():
    r = MagicMock()
    r.method = "POST"
    r.query_params = {}
    r.url = httpx.URL("http://testserver/mock/echo")
    r.state = SimpleNamespace()
    headers = MagicMock()
    headers.copy.return_value = {}
    r.headers = headers
    return r


async def _drive_pass_through_block(raised_exception):
    """Drive the real ``pass_through_request`` so its pre_call_hook raises
    ``raised_exception``, returning (status_code, logger_mock)."""
    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=raised_exception)
    proxy_logging.post_call_failure_hook = AsyncMock()
    proxy_logging.get_proxy_hook = MagicMock(return_value=None)

    logger = MagicMock()

    patches = [
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        patch(f"{_PT_MODULE}.verbose_proxy_logger", logger),
        patch(
            f"{_PT_MODULE}.read_request_body",
            new_callable=AsyncMock,
            return_value={},
        ),
        patch(f"{_PT_MODULE}.safe_get_request_headers", return_value={}),
        patch(
            "litellm.proxy.pass_through_endpoints.passthrough_guardrails."
            "PassthroughGuardrailHandler.collect_guardrails",
            return_value=[],
        ),
    ]

    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        status_code = None
        try:
            await pass_through_request(
                request=_lit3538_request(),
                target="https://upstream.example/echo",
                custom_headers={"Content-Type": "application/json"},
                user_api_key_dict=_lit3538_user_api_key_dict(),
                stream=False,
            )
        except Exception as e:  # ProxyException carrying the original status
            status_code = getattr(e, "code", None) or getattr(e, "status_code", None)
    return status_code, logger


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail_exception, expected_code",
    [
        (
            GuardrailRaisedException(guardrail_name="g", message="blocked"),
            400,
        ),
        (
            BlockedPiiEntityError(entity_type="EMAIL", guardrail_name="presidio"),
            400,
        ),
        (
            _FastAPIHTTPException(status_code=400, detail={"error": "Violated moderation policy"}),
            400,
        ),
    ],
)
async def test_pre_call_guardrail_block_logs_warning_not_exception(guardrail_exception, expected_code):
    status_code, logger = await _drive_pass_through_block(guardrail_exception)

    assert int(status_code) == expected_code
    assert logger.exception.call_count == 0, "guardrail block must not be logged as an ERROR with a traceback"
    assert logger.warning.call_count == 1, "guardrail block must be logged once at WARNING"


@pytest.mark.asyncio
async def test_non_guardrail_exception_still_logs_with_traceback():
    status_code, logger = await _drive_pass_through_block(RuntimeError("upstream connection reset"))

    assert int(status_code) == 500
    assert logger.exception.call_count == 1, "a genuine failure must still be logged via verbose_proxy_logger.exception"
    assert logger.warning.call_count == 0, "a genuine failure must not be downgraded to WARNING"


# Regression: generic config-based passthrough (`pass_through_request`) used to
# call `response.raise_for_status()` on upstream errors and re-raise as an
# `HTTPException`, which the outer `except` block then reshaped into a
# `ProxyException` (`{"error": {"message": "<stringified upstream body>", ...}}`).
# Upstream error responses must reach the client byte-for-byte, with the
# original status code, exactly like success responses already do.
_UPSTREAM_ERROR_BODY = {
    "error": "Permission denied",
    "error_code": "ACCESS_DENIED",
    "request_id": "req_mock_403",
    "trace_id": "trace_mock_403",
}


@pytest.mark.asyncio
async def test_pass_through_request_non_streaming_upstream_error_returned_unchanged():
    upstream_content = json.dumps(_UPSTREAM_ERROR_BODY).encode("utf-8")
    upstream_response = httpx.Response(
        status_code=403,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("POST", "http://target-api.com/api/denied"),
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}
                    mock_success_handler.return_value = None

                    async_client = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    mock_request = MagicMock(spec=Request)
                    mock_request.method = "POST"
                    mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/denied")
                    mock_request.body = AsyncMock(return_value=b'{"action": "read"}')
                    mock_request.headers = Headers({"content-type": "application/json"})
                    mock_request.query_params = QueryParams({})

                    response = await pass_through_request(
                        request=mock_request,
                        target="http://target-api.com/api/denied",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )
                    await asyncio.sleep(0)

    assert response.status_code == 403
    body = json.loads(response.body)
    # Exact dict equality proves the upstream body was forwarded verbatim,
    # not stringified into a ProxyException's `error.message` field.
    assert body == _UPSTREAM_ERROR_BODY
    assert set(body.keys()) != {"error"} or not isinstance(body["error"], dict)

    # Regression: the success handler has no status-code awareness, so it must
    # never be called for a 4xx/5xx upstream response - otherwise the same
    # request gets recorded as both a failure and a success in SpendLogs.
    mock_success_handler.assert_not_called()

    # Regression: post_call_failure_hook (spend-tracking, alerting callbacks)
    # must still fire for upstream errors even though the client-facing
    # response is unchanged and no ProxyException is raised.
    from fastapi import HTTPException

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    failure_call_kwargs = mock_proxy_logging.post_call_failure_hook.call_args.kwargs
    # Must be reported as HTTPException, not the raw httpx error: ProxyLogging's
    # alerting only excludes HTTPException/ProxyException from its "High"
    # severity llm_exceptions alert, so a raw HTTPStatusError here would page
    # ops for every routine upstream 4xx returned through passthrough.
    assert isinstance(failure_call_kwargs["original_exception"], HTTPException)
    assert failure_call_kwargs["original_exception"].status_code == 403

    # Regression: the failure-hook log payload's response_body must reflect
    # the upstream error JSON, not None, so downstream spend-tracking/logging
    # integrations can see what the upstream actually returned.
    assert failure_call_kwargs["request_data"]["response_body"] == _UPSTREAM_ERROR_BODY


@pytest.mark.asyncio
async def test_pass_through_request_upstream_error_failure_hook_exception_is_swallowed():
    """
    A broken failure-hook callback (e.g. a misconfigured alerting integration)
    must never take down the passthrough response - the upstream error body
    must still reach the client unchanged, and the callback's exception must
    only be logged, not raised.
    """
    upstream_content = json.dumps(_UPSTREAM_ERROR_BODY).encode("utf-8")
    upstream_response = httpx.Response(
        status_code=403,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("POST", "http://target-api.com/api/denied"),
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock(
                        side_effect=RuntimeError("alerting integration misconfigured")
                    )
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}
                    mock_success_handler.return_value = None

                    async_client = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    mock_request = MagicMock(spec=Request)
                    mock_request.method = "POST"
                    mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/denied")
                    mock_request.body = AsyncMock(return_value=b'{"action": "read"}')
                    mock_request.headers = Headers({"content-type": "application/json"})
                    mock_request.query_params = QueryParams({})

                    response = await pass_through_request(
                        request=mock_request,
                        target="http://target-api.com/api/denied",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )
                    await asyncio.sleep(0)

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    assert response.status_code == 403
    assert json.loads(response.body) == _UPSTREAM_ERROR_BODY


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_returned_unchanged():
    from fastapi.responses import StreamingResponse

    upstream_content = json.dumps(_UPSTREAM_ERROR_BODY).encode("utf-8")
    upstream_response = httpx.Response(
        status_code=403,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("GET", "http://target-api.com/api/stream-denied"),
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
            ) as mock_success_handler:
                mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                mock_success_handler.return_value = None

                async_client = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                mock_request = MagicMock(spec=Request)
                mock_request.method = "GET"
                mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/stream-denied")
                mock_request.body = AsyncMock(return_value=b"")
                mock_request.headers = Headers({})
                mock_request.query_params = QueryParams({})

                response = await pass_through_request(
                    request=mock_request,
                    target="http://target-api.com/api/stream-denied",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=True,
                )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 403

    streamed_chunks = [chunk async for chunk in response.body_iterator]
    await asyncio.sleep(0)
    streamed_bytes = b"".join(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks)
    assert streamed_bytes == upstream_content
    assert json.loads(streamed_bytes) == _UPSTREAM_ERROR_BODY

    # Regression: chunk_processor's end-of-stream success logging has no
    # status-code awareness, so it must never fire for a 4xx/5xx upstream
    # response - otherwise the same request gets recorded as both a failure
    # (via the hook below) and a success in SpendLogs.
    mock_success_handler.assert_not_called()

    # Regression: post_call_failure_hook must still fire for streaming
    # upstream errors, mirroring the non-streaming behavior, and must also
    # report an HTTPException (not the raw httpx error) to avoid triggering
    # a "High" severity llm_exceptions alert for a routine upstream 4xx.
    from fastapi import HTTPException

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    failure_call_kwargs = mock_proxy_logging.post_call_failure_hook.call_args.kwargs
    assert isinstance(failure_call_kwargs["original_exception"], HTTPException)
    assert failure_call_kwargs["original_exception"].status_code == 403


class _UpstreamErrorBodyStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self._body: Final = body

    async def __aiter__(self):
        yield self._body


def _upstream_error_request() -> MagicMock:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/v1beta/models/claude-nope-9:generateContent")
    mock_request.body = AsyncMock(return_value=b'{"contents": []}')
    mock_request.headers = Headers({"content-type": "application/json"})
    mock_request.query_params = QueryParams({})
    return mock_request


@pytest.mark.asyncio
async def test_pass_through_request_non_streaming_upstream_error_body_logged_and_in_failure_detail(
    caplog: pytest.LogCaptureFixture,
):
    upstream_body: Final = {
        "error": {
            "code": 404,
            "message": "Publisher Model `publishers/anthropic/models/claude-nope-9` was not found or your project does not have access",
            "status": "NOT_FOUND",
        }
    }
    upstream_content: Final = json.dumps(upstream_body).encode("utf-8")
    upstream_response: Final = httpx.Response(
        status_code=404,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:generateContent"),
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
                ) as mock_processing:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:generateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )

    warning_messages: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    upstream_warnings: Final = [
        message for message in warning_messages if "upstream" in message and "returned 404" in message
    ]
    assert len(upstream_warnings) == 1, warning_messages
    assert "was not found or your project" in upstream_warnings[0]
    assert "/v1beta/models/claude-nope-9:generateContent" in upstream_warnings[0]

    assert response.status_code == 404
    assert response.body == upstream_content

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    failure_call_kwargs: Final = mock_proxy_logging.post_call_failure_hook.call_args.kwargs
    original_exception: Final = failure_call_kwargs["original_exception"]
    assert isinstance(original_exception, HTTPException)
    assert original_exception.status_code == 404
    assert "was not found or your project" in original_exception.detail


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_body_reaches_client_and_failure_detail():
    upstream_content: Final = (
        b'data: {"error": {"code": 403, "message": "stream access was not found or your project lacks"}}\n\n'
    )
    upstream_response: Final = httpx.Response(
        status_code=403,
        headers={"content-type": "text/event-stream"},
        stream=_UpstreamErrorBodyStream(upstream_content),
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
            ) as mock_success_handler:
                mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                mock_success_handler.return_value = None

                async_client: Final = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                response: Final = await pass_through_request(
                    request=_upstream_error_request(),
                    target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                    stream=True,
                )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 403
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == upstream_content

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    original_exception: Final = mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"]
    assert "was not found or your project" in original_exception.detail


@pytest.mark.asyncio
async def test_truncate_upstream_error_body_caps_at_log_limit():
    short_body: Final = "x" * 4096
    assert _truncate_upstream_error_body(short_body) == short_body

    long_body: Final = "a" * 5000
    truncated: Final = _truncate_upstream_error_body(long_body)
    assert truncated == f"{'a' * 4096}... (truncated at 4096 chars)"

    upstream_response: Final = httpx.Response(
        status_code=500,
        headers={"content-type": "text/plain"},
        content=long_body.encode("utf-8"),
        request=httpx.Request("POST", "http://target-api.com/api/big-error"),
    )
    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                mock_proxy_logging.post_call_failure_hook = AsyncMock()
                mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                mock_processing.get_custom_headers.return_value = {}

                async_client: Final = MagicMock()
                async_client.build_request = MagicMock(return_value=MagicMock())
                async_client.send = AsyncMock(return_value=upstream_response)
                mock_get_client.return_value = MagicMock(client=async_client)

                await pass_through_request(
                    request=_upstream_error_request(),
                    target="http://target-api.com/api/big-error",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(),
                )

    detail: Final = mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"].detail
    assert detail == f"Upstream passthrough request failed with status 500: {'a' * 4096}... (truncated at 4096 chars)"


@pytest.mark.asyncio
async def test_pass_through_request_upstream_error_log_strips_provider_key_from_url():
    upstream_content: Final = b'{"error": "denied"}'
    upstream_response: Final = httpx.Response(
        status_code=404,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request(
            "POST",
            "http://target-api.com/v1beta/models/claude-nope-9:generateContent?key=AIzaSySecretProviderKey123",
        ),
    )

    with patch.object(verbose_proxy_logger, "warning") as mock_warning:
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
                ) as mock_processing:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:generateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )

    upstream_warnings: Final = [
        call
        for call in mock_warning.call_args_list
        if call.args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s"
    ]
    assert len(upstream_warnings) == 1, mock_warning.call_args_list
    logged_url: Final = str(upstream_warnings[0].args[2])
    assert "/v1beta/models/claude-nope-9:generateContent" in logged_url
    assert "AIzaSySecretProviderKey123" not in logged_url
    assert "key=" not in logged_url


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_off_message_logging", [True, False])
async def test_passthrough_upstream_error_body_redacted_when_message_logging_off(
    turn_off_message_logging: bool,
):
    upstream_content: Final = b'{"error": {"message": "upstream body says the project was not found"}}'
    upstream_response: Final = httpx.Response(
        status_code=404,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:generateContent"),
    )
    user_api_key_dict: Final = MagicMock()
    user_api_key_dict.metadata = {
        "logging": [
            {
                "callback_name": "prometheus",
                "callback_type": "success_and_failure",
                "callback_vars": {"turn_off_message_logging": turn_off_message_logging},
            }
        ]
    }
    user_api_key_dict.team_metadata = None
    user_api_key_dict.team_id = None

    with patch.object(verbose_proxy_logger, "warning") as mock_warning:
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
                ) as mock_processing:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:generateContent",
                        custom_headers={},
                        user_api_key_dict=user_api_key_dict,
                    )

    assert response.status_code == 404
    assert response.body == upstream_content

    upstream_warnings: Final = [
        call
        for call in mock_warning.call_args_list
        if call.args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s"
    ]
    assert len(upstream_warnings) == 1, mock_warning.call_args_list
    logged_body: Final = str(upstream_warnings[0].args[4])

    mock_proxy_logging.post_call_failure_hook.assert_called_once()
    detail: Final = mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"].detail

    if turn_off_message_logging:
        assert logged_body == "redacted-by-litellm"
        assert "upstream body says the project was not found" not in logged_body
        assert detail == "Upstream passthrough request failed with status 404: redacted-by-litellm"
    else:
        assert "upstream body says the project was not found" in logged_body
        assert detail == f"Upstream passthrough request failed with status 404: {upstream_content.decode()}"


class _ChunkedUpstreamErrorBodyStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks: Final = chunks
        self.served: int = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            self.served += 1
            yield chunk


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_reads_only_preview_and_relays_full_body():
    chunk_size: Final = 1024
    chunks: Final = tuple(b"x" * chunk_size for _ in range(10))
    upstream_content: Final = b"".join(chunks)
    body_stream: Final = _ChunkedUpstreamErrorBodyStream(chunks)
    upstream_response: Final = httpx.Response(
        status_code=500,
        headers={"content-type": "text/plain"},
        stream=body_stream,
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    served_at_warning: list[int] = []
    real_warning: Final = verbose_proxy_logger.warning

    def _recording_warning(*args, **kwargs):
        if args and args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s":
            served_at_warning.append(body_stream.served)
        return real_warning(*args, **kwargs)

    with patch.object(verbose_proxy_logger, "warning", side_effect=_recording_warning):
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_success_handler.return_value = None

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                        stream=True,
                    )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 500
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == upstream_content

    assert served_at_warning == [5], (
        "each raw chunk is yielded as-is; five 1024-byte chunks are the first point the preview budget is exceeded"
    )
    expected_body: Final = f"{'x' * 4096}... (truncated at 4096 chars)"
    assert (
        mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"].detail
        == f"Upstream passthrough request failed with status 500: {expected_body}"
    )


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_single_large_chunk_stays_bounded():
    first_chunk: Final = b"x" * 65536
    second_chunk: Final = b'{"error": "tail"}'
    upstream_content: Final = first_chunk + second_chunk
    body_stream: Final = _ChunkedUpstreamErrorBodyStream((first_chunk, second_chunk))
    upstream_response: Final = httpx.Response(
        status_code=500,
        headers={"content-type": "text/plain"},
        stream=body_stream,
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    served_at_warning: list[int] = []
    real_warning: Final = verbose_proxy_logger.warning

    def _recording_warning(*args, **kwargs):
        if args and args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s":
            served_at_warning.append(body_stream.served)
        return real_warning(*args, **kwargs)

    with patch.object(verbose_proxy_logger, "warning", side_effect=_recording_warning):
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_success_handler.return_value = None

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                        stream=True,
                    )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 500
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == upstream_content

    assert served_at_warning == [1], (
        "the rechunked preview is served from the first raw chunk; the second must not be pulled before the warning"
    )
    expected_body: Final = f"{'x' * 4096}... (truncated at 4096 chars)"
    assert (
        mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"].detail
        == f"Upstream passthrough request failed with status 500: {expected_body}"
    )


class _UpstreamErrorBodyStreamDropping(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"error": "half'
        raise httpx.ReadError("peer reset")


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_body_read_failure_keeps_status_and_partial_body():
    """
    Regression: a 502 whose upstream dies while the error preview is being read
    must still reach the client with status 502 and the bytes already received;
    the read failure must not escape as a ProxyException 500.
    """
    upstream_response: Final = httpx.Response(
        status_code=502,
        headers={"content-type": "application/json"},
        stream=_UpstreamErrorBodyStreamDropping(),
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    recorded_warnings: list[tuple] = []
    real_warning: Final = verbose_proxy_logger.warning

    def _recording_warning(*args, **kwargs):
        if args and str(args[0]).startswith("pass_through_endpoint: upstream"):
            recorded_warnings.append(args)
        return real_warning(*args, **kwargs)

    with patch.object(verbose_proxy_logger, "warning", side_effect=_recording_warning):
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_success_handler.return_value = None

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                        stream=True,
                    )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 502
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == b'{"error": "half'
    await upstream_response.aclose()

    rendered: Final = [str(args[0]) for args in recorded_warnings]
    formats: Final = [args[0] for args in recorded_warnings]
    assert any(
        fmt == "pass_through_endpoint: upstream %s %s returned %s: %s" and '{"error": "half' in str(args[4])
        for args, fmt in zip(recorded_warnings, formats)
    ), rendered
    assert any(
        fmt == "pass_through_endpoint: upstream error body read failed after %d bytes: %s"
        and args[1] == 15
        and args[2] == "ReadError"
        for args, fmt in zip(recorded_warnings, formats)
    ), rendered


class _UpstreamErrorGzipStreamDropping(httpx.AsyncByteStream):
    def __init__(self, flushed_prefix: bytes) -> None:
        self._flushed_prefix: Final = flushed_prefix

    async def __aiter__(self):
        yield self._flushed_prefix
        raise httpx.ReadError("peer reset")


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_gzip_read_failure_relays_decoded_partial():
    """
    Regression: a mid-read failure on a gzip upstream must relay the decoded
    plaintext, not the compressed bytes; the relay strips content-encoding so
    raw compressed bytes would reach the client as garbage.
    """
    plaintext: Final = b'{"error": "half'
    compressor: Final = zlib.compressobj(level=6, wbits=31)
    flushed_prefix: Final = compressor.compress(plaintext) + compressor.flush(zlib.Z_SYNC_FLUSH)
    upstream_response: Final = httpx.Response(
        status_code=502,
        headers={"content-type": "application/json", "content-encoding": "gzip"},
        stream=_UpstreamErrorGzipStreamDropping(flushed_prefix),
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    recorded_warnings: list[tuple] = []
    real_warning: Final = verbose_proxy_logger.warning

    def _recording_warning(*args, **kwargs):
        if args and str(args[0]).startswith("pass_through_endpoint: upstream"):
            recorded_warnings.append(args)
        return real_warning(*args, **kwargs)

    with patch.object(verbose_proxy_logger, "warning", side_effect=_recording_warning):
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_success_handler.return_value = None

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                        stream=True,
                    )

    assert isinstance(response, StreamingResponse)
    assert response.status_code == 502
    assert "content-encoding" not in response.headers
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == plaintext
    await upstream_response.aclose()

    rendered: Final = [str(args[0]) for args in recorded_warnings]
    assert any(
        args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s" and plaintext.decode() in str(args[4])
        for args in recorded_warnings
    ), rendered


@pytest.mark.asyncio
async def test_pass_through_request_streaming_upstream_error_gzip_body_decoded_for_log_and_client():
    upstream_content: Final = b'{"error": {"message": "gzipped upstream says the project was not found"}}'
    compressed: Final = gzip.compress(upstream_content)
    upstream_response: Final = httpx.Response(
        status_code=502,
        headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
        stream=_ChunkedUpstreamErrorBodyStream((compressed[:10], compressed[10:])),
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent"),
    )

    with patch.object(verbose_proxy_logger, "warning") as mock_warning:
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_success_handler.return_value = None

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    response: Final = await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:streamGenerateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                        stream=True,
                    )

    assert isinstance(response, StreamingResponse)
    streamed_chunks: Final = [chunk async for chunk in response.body_iterator]
    streamed_bytes: Final = b"".join(
        chunk if isinstance(chunk, bytes) else chunk.encode("utf-8") for chunk in streamed_chunks
    )
    assert streamed_bytes == upstream_content

    upstream_warnings: Final = [
        call
        for call in mock_warning.call_args_list
        if call.args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s"
    ]
    assert len(upstream_warnings) == 1, mock_warning.call_args_list
    logged_body: Final = str(upstream_warnings[0].args[4])
    assert "gzipped upstream says the project was not found" in logged_body


@pytest.mark.asyncio
async def test_pass_through_request_upstream_error_body_sanitized_against_log_forging():
    upstream_content: Final = b'{"error": "line one"}\n2026-01-01 FAKE LOG LINE\x1b[31m'
    upstream_response: Final = httpx.Response(
        status_code=404,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("POST", "http://target-api.com/v1beta/models/claude-nope-9:generateContent"),
    )

    with patch.object(verbose_proxy_logger, "warning") as mock_warning:
        with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
                ) as mock_processing:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}

                    async_client: Final = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    await pass_through_request(
                        request=_upstream_error_request(),
                        target="http://target-api.com/v1beta/models/claude-nope-9:generateContent",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )

    upstream_warnings: Final = [
        call
        for call in mock_warning.call_args_list
        if call.args[0] == "pass_through_endpoint: upstream %s %s returned %s: %s"
    ]
    assert len(upstream_warnings) == 1, mock_warning.call_args_list
    logged_body: Final = str(upstream_warnings[0].args[4])
    assert logged_body == '{"error": "line one"} 2026-01-01 FAKE LOG LINE [31m'
    assert "\n" not in logged_body
    assert "\x1b" not in logged_body

    detail: Final = mock_proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"].detail
    assert (
        detail
        == 'Upstream passthrough request failed with status 404: {"error": "line one"} 2026-01-01 FAKE LOG LINE [31m'
    )


class _UpstreamDroppingMidStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"id": "chatcmpl-1", "choices": [{"delta": {"content": "hi"}}]}\n\n'
        raise httpx.ReadError("upstream dropped the connection mid-stream")


async def _relay_everything(body_iterator) -> list:
    return [chunk async for chunk in body_iterator]


@pytest.mark.asyncio
async def test_pass_through_request_mid_stream_upstream_drop_fires_failure_hook():
    """
    Regression: a 200 stream whose upstream dies mid-body used to end with no
    proxy-level failure hook at all, so the request left no spend row, no
    failure metric, and no alert; the pre-stream 4xx/5xx path already fires it.
    """
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_UpstreamDroppingMidStream(), headers={"content-type": "text/event-stream"})

    real_handler = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_dict = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key = next(key for key, cached in cache_dict.items() if cached is real_handler)
    cache_dict[cache_key] = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)))

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, endpoint_type=None: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
    mock_proxy_logging.get_proxy_hook = MagicMock(return_value=None)

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.scope = {"path": "/relay-chat"}
    mock_request.url = MagicMock()
    mock_request.url.path = "/relay-chat"
    mock_request.body = AsyncMock(return_value=b'{"model": "gpt-5.6", "stream": true}')
    mock_request.headers = Headers({"content-type": "application/json"})
    mock_request.query_params = QueryParams({})

    try:
        with patch(  # test-quality-ok: proxy_logging_obj is a proxy_server module global read inside pass_through_request; there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
        ):
            response = await pass_through_request(
                request=mock_request,
                target="http://target-api.com/v1/chat/completions",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
                stream=True,
            )
            with pytest.raises(httpx.ReadError):
                await _relay_everything(response.body_iterator)
            await asyncio.sleep(0)
    finally:
        cache_dict[cache_key] = real_handler

    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()
    failure_call_kwargs = mock_proxy_logging.post_call_failure_hook.call_args.kwargs
    assert isinstance(failure_call_kwargs["original_exception"], httpx.ReadError)
    request_data = failure_call_kwargs["request_data"]
    assert request_data["litellm_call_id"]
    assert request_data["model"] == "gpt-5.6"
    assert isinstance(request_data["litellm_logging_obj"], LiteLLMLoggingObj)


@pytest.mark.asyncio
async def test_pass_through_request_non_streaming_success_unchanged():
    """Success (2xx) passthrough behavior must remain unchanged by the error fix."""
    upstream_success_body = {"status": "ok", "message": "mock upstream success"}
    upstream_content = json.dumps(upstream_success_body).encode("utf-8")
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json"},
        content=upstream_content,
        request=httpx.Request("GET", "http://target-api.com/api/success"),
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        with patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
        ) as mock_get_client:
            with patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
            ) as mock_processing:
                with patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
                ) as mock_success_handler:
                    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
                    mock_proxy_logging.post_call_failure_hook = AsyncMock()
                    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
                    mock_processing.get_custom_headers.return_value = {}
                    mock_success_handler.return_value = None

                    async_client = MagicMock()
                    async_client.build_request = MagicMock(return_value=MagicMock())
                    async_client.send = AsyncMock(return_value=upstream_response)
                    mock_get_client.return_value = MagicMock(client=async_client)

                    mock_request = MagicMock(spec=Request)
                    mock_request.method = "GET"
                    mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/success")
                    mock_request.body = AsyncMock(return_value=b"")
                    mock_request.headers = Headers({})
                    mock_request.query_params = QueryParams({})

                    response = await pass_through_request(
                        request=mock_request,
                        target="http://target-api.com/api/success",
                        custom_headers={},
                        user_api_key_dict=UserAPIKeyAuth(),
                    )
                    await asyncio.sleep(0)

    assert response.status_code == 200
    assert json.loads(response.body) == upstream_success_body
    # Regression guard: the failure hook must only fire for upstream errors,
    # never for a successful upstream response.
    mock_proxy_logging.post_call_failure_hook.assert_not_called()
    # ...and the success handler must still fire exactly once for a 2xx,
    # proving the status_code gate doesn't also swallow real successes.
    mock_success_handler.assert_called_once()


@pytest.mark.asyncio
async def test_failed_byte_stream_releases_reserved_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.budget_reservation import (
        get_reserved_counter_keys,
        reconcile_budget_reservation,
        release_unbound_budget_reservation,
        reserve_budget_for_request,
    )
    from litellm.redis.stores.connection import connect
    from litellm.redis.stores.spend_counters import SpendCounterStore
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _relay_passthrough_response_bytes

    store: Final = SpendCounterStore(connect(None).spend_counters())
    monkeypatch.setattr(proxy_server, "spend_counter_store", store)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "reserved-byte-stream",
                "litellm_params": {
                    "model": "openai/gpt-6.1-sol",
                    "api_key": "test-key",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.01,
                },
            }
        ]
    )
    reservation: Final = await reserve_budget_for_request(
        request_body={
            "model": "reserved-byte-stream",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
        },
        route="/v1/chat/completions",
        llm_router=router,
        valid_token=UserAPIKeyAuth(token="reserved-byte-stream-key", max_budget=100.0, spend=0.0),
        team_object=None,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=proxy_server.user_api_key_cache,
        proxy_logging_obj=proxy_server.proxy_logging_obj,
    )
    assert reservation is not None
    counter: Final = next(iter(get_reserved_counter_keys(budget_reservation=reservation)))
    assert store.get_local(counter) == pytest.approx(reservation["reserved_cost"])
    started: Final = datetime(2026, 1, 1)
    logging_obj: Final = LiteLLMLoggingObj(
        model="reserved-byte-stream",
        messages=[],
        stream=True,
        call_type="passthrough",
        start_time=started,
        litellm_call_id="reserved-byte-stream",
        function_id="reserved-byte-stream",
    )
    logging_obj.update_environment_variables(
        litellm_params={"metadata": {"user_api_key_budget_reservation": reservation}}, optional_params={}
    )
    upstream: Final = httpx.Response(
        429, content=b"quota", request=httpx.Request("GET", "https://files.invalid/stream")
    )
    try:
        async for _chunk in _relay_passthrough_response_bytes(
            response=upstream,
            request_body={},
            url_route=str(upstream.url),
            start_time=started,
            logging_obj=logging_obj,
            custom_llm_provider=None,
            success_handler_kwargs={},
        ):
            pass
        await release_unbound_budget_reservation(reservation)
        assert store.get_local(counter) == pytest.approx(0.0)
    finally:
        await reconcile_budget_reservation(reservation, actual_cost=0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_status_code, claimed_by_the_success_handler",
    [(200, True), (500, False)],
    ids=["success-claims-the-reservation", "upstream-error-leaves-it-for-the-request-end-release"],
)
async def test_pass_through_request_claims_the_budget_reservation_only_when_its_success_handler_runs(
    upstream_status_code: int, claimed_by_the_success_handler: bool
):
    reservation: Final = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="hashed")
    user_api_key_dict.budget_reservation = reservation
    upstream_response: Final = httpx.Response(
        status_code=upstream_status_code,
        headers={"content-type": "application/json"},
        content=b'{"status": "upstream"}',
        request=httpx.Request("POST", "http://target-api.com/api/generate"),
    )

    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client") as mock_get_client,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
        ) as mock_processing,
        patch("litellm.litellm_core_utils.logging_worker.GLOBAL_LOGGING_WORKER") as mock_worker,
    ):
        mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
        mock_processing.get_custom_headers.return_value = {}
        mock_worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: async_coroutine.close()
        )
        async_client = MagicMock()
        async_client.build_request = MagicMock(return_value=MagicMock())
        async_client.send = AsyncMock(return_value=upstream_response)
        mock_get_client.return_value = MagicMock(client=async_client)
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/generate")
        mock_request.body = AsyncMock(return_value=b'{"prompt": "hi"}')
        mock_request.headers = Headers({"content-type": "application/json"})
        mock_request.query_params = QueryParams({})

        response = await pass_through_request(
            request=mock_request,
            target="http://target-api.com/api/generate",
            custom_headers={},
            user_api_key_dict=user_api_key_dict,
        )

    assert response.status_code == upstream_status_code
    assert reservation["callback_bound"] is claimed_by_the_success_handler
    assert mock_worker.ensure_initialized_and_enqueue.call_count == int(claimed_by_the_success_handler)


@pytest.mark.asyncio
async def test_pass_through_request_leaves_the_budget_reservation_for_the_request_end_release_when_its_success_handler_cannot_be_enqueued():
    reservation: Final = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="hashed")
    user_api_key_dict.budget_reservation = reservation
    upstream_response: Final = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"status": "upstream"}',
        request=httpx.Request("POST", "http://target-api.com/api/generate"),
    )

    def refuse_to_enqueue(async_coroutine):
        async_coroutine.close()
        raise RuntimeError("logging worker is shutting down")

    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client") as mock_get_client,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.ProxyBaseLLMRequestProcessing"
        ) as mock_processing,
        patch("litellm.litellm_core_utils.logging_worker.GLOBAL_LOGGING_WORKER") as mock_worker,
    ):
        mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
        mock_processing.get_custom_headers.return_value = {}
        mock_worker.ensure_initialized_and_enqueue = MagicMock(side_effect=refuse_to_enqueue)
        async_client = MagicMock()
        async_client.build_request = MagicMock(return_value=MagicMock())
        async_client.send = AsyncMock(return_value=upstream_response)
        mock_get_client.return_value = MagicMock(client=async_client)
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/generate")
        mock_request.body = AsyncMock(return_value=b'{"prompt": "hi"}')
        mock_request.headers = Headers({"content-type": "application/json"})
        mock_request.query_params = QueryParams({})

        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target="http://target-api.com/api/generate",
                custom_headers={},
                user_api_key_dict=user_api_key_dict,
            )

    assert reservation["callback_bound"] is False


@pytest.mark.asyncio
async def test_pass_through_request_internal_failure_still_raises_proxy_exception():
    """
    Internal proxy failures (e.g. a hook raising before any upstream request is
    made) must still surface as ProxyException, distinct from upstream
    passthrough errors which are now returned unchanged.
    """
    from litellm.proxy._types import ProxyException

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=RuntimeError("auth backend unavailable"))
        mock_proxy_logging.post_call_failure_hook = AsyncMock()

        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url = httpx.URL("http://test-proxy.com/mock-upstream/api/success")
        mock_request.body = AsyncMock(return_value=b"")
        mock_request.headers = Headers({})
        mock_request.query_params = QueryParams({})

        with pytest.raises(ProxyException) as exc_info:
            await pass_through_request(
                request=mock_request,
                target="http://target-api.com/api/success",
                custom_headers={},
                user_api_key_dict=MagicMock(),
            )

    assert int(exc_info.value.code) == 500
    assert "auth backend unavailable" in exc_info.value.message


class _RecordingUpstreamByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks
        self.chunks_served = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            self.chunks_served += 1
            yield chunk

    async def aclose(self):
        self.closed = True


class _FakeUpstreamTransport(httpx.AsyncBaseTransport):
    def __init__(self, status_code, headers, stream):
        self._status_code = status_code
        self._headers = headers
        self._stream = stream

    async def handle_async_request(self, request):
        return httpx.Response(
            status_code=self._status_code,
            headers=self._headers,
            stream=self._stream,
            request=request,
        )


def _inject_fake_passthrough_client(transport, timeout):
    """Dependency-inject a fake upstream via the client cache that
    get_async_httpx_client resolves passthrough clients from (no monkeypatching
    of the HTTP layer). The cache entry is located by calling the production
    get_async_httpx_client and identity-scanning the cache for the handler it
    returned, so the internal cache-key format is never duplicated here. Must
    run inside the test's event loop because cache keys are loop-scoped.
    Returns (client, cleanup)."""
    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    real_handler = get_async_httpx_client(
        httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(timeout)},
    )
    cache = litellm.in_memory_llm_clients_cache
    cache_key = next(
        (key for key, cached in cache.cache_dict.items() if cached is real_handler),
        None,
    )
    assert cache_key is not None, (
        "PassThroughEndpoint client not found in in_memory_llm_clients_cache; "
        "get_async_httpx_client may not be caching this provider."
    )
    fake_client = httpx.AsyncClient(transport=transport)
    cache.cache_dict[cache_key] = SimpleNamespace(client=fake_client)

    def _cleanup():
        cache.cache_dict.pop(cache_key, None)

    return fake_client, _cleanup


def _enter_relay_logging_mocks(stack, parsed_body):
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    mock_proxy_logging = stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj"))
    mock_proxy_logging.pre_call_hook = AsyncMock(return_value=parsed_body)
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
    mock_success_handler = stack.enter_context(
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler"
        )
    )
    mock_success_handler.return_value = None
    stack.enter_context(patch.object(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", new=MagicMock()))
    return mock_proxy_logging, mock_success_handler


def _relay_client_request(method: str = "GET", headers: Mapping[str, str] | None = None) -> Request:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = method
    mock_request.url = httpx.URL("http://localhost:4000/passthrough-relay/results")
    mock_request.body = AsyncMock(return_value=b"")
    mock_request.headers = Headers({} if headers is None else headers)
    mock_request.query_params = QueryParams({})
    return cast(Request, mock_request)


@pytest.mark.asyncio
async def test_forward_all_passthrough_headers_excludes_proxy_assertion(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _relay_request_headers

    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Iap-Assertion"})
    assertion: Final = uuid.uuid4().hex.encode()
    request: Final = Request(
        {
            "type": "http",
            "path": "/vendor",
            "headers": [(b"x-iap-assertion", assertion), (b"x-pass-x-iap-assertion", assertion), (b"x-test", b"ok")],
        }
    )
    result: Final = await _relay_request_headers(request, {}, True, True, lambda headers: headers, None)

    assert result == {"x-test": "ok"}


@pytest.mark.parametrize("with_iap", [True, False])
@pytest.mark.asyncio
async def test_forward_all_passthrough_headers_keeps_cookies_only_without_iap(
    with_iap: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _relay_request_headers

    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_jwt_auth": True, "litellm_key_header_name": "X-Iap-Assertion"}
    )
    assertion: Final = jwt.encode({"sub": "iap-user"}, os.urandom(32), algorithm="HS256")
    cookie: Final = f"session={uuid.uuid4().hex}"
    headers: Final = [(b"cookie", cookie.encode()), (b"x-test", b"ok")]
    if with_iap:
        headers.extend([(b"x-iap-assertion", assertion.encode()), (b"x-pass-cookie", cookie.encode())])
    request: Final = Request({"type": "http", "path": "/vendor", "headers": headers})

    result: Final = await _relay_request_headers(request, {}, True, True, lambda incoming: incoming, None)

    assert result == ({"x-test": "ok"} if with_iap else {"x-test": "ok", "cookie": cookie})


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_headers", [True, False])
async def test_iap_passthrough_drops_litellm_key_before_header_alias_expansion(
    forward_headers: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _relay_request_headers

    key: Final = uuid.uuid4().hex
    monkeypatch.setattr(proxy_server, "master_key", key)
    request: Final = Request(
        {"type": "http", "headers": [(b"x-pass-custom-provider-key", key.encode()), (b"x-pass-region", b"test")]}
    )
    request.state.iap_authenticated = True
    headers: Final = await _relay_request_headers(request, {}, forward_headers, True, lambda incoming: incoming, None)

    assert headers == ({"x-pass-region": "test", "region": "test"} if forward_headers else {"region": "test"})


@pytest.mark.asyncio
@pytest.mark.parametrize("span_source", ["auth_parent_span", "ambient_span"])
async def test_pass_through_request_propagates_active_trace_context(span_source: str):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    captured: dict[str, httpx.Headers] = {}

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        captured["headers"] = upstream_request.headers
        return httpx.Response(200, json={"ok": True}, request=upstream_request)

    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(transport_handler), timeout=None)
    tracer = TracerProvider().get_tracer("test")
    try:
        with ExitStack() as stack:
            _enter_relay_logging_mocks(stack, {})
            if span_source == "auth_parent_span":
                span = tracer.start_span("litellm_request")
                stack.callback(span.end)
                user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", parent_otel_span=span)
            else:
                span = stack.enter_context(tracer.start_as_current_span("passthrough"))
                user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
            response = await pass_through_request(
                request=_relay_client_request(method="POST"),
                target="http://internal-api.test/v1/generate",
                custom_headers={},
                user_api_key_dict=user_api_key_dict,
            )
    finally:
        cleanup()
        await fake_client.aclose()

    assert response.status_code == 200
    propagated = get_current_span(TraceContextTextMapPropagator().extract(captured["headers"]))
    assert propagated.get_span_context().trace_id == span.get_span_context().trace_id
    assert propagated.get_span_context().span_id == span.get_span_context().span_id


def _client_json_request(path: str, query: bytes, headers: Sequence[tuple[bytes, bytes]], body: object) -> Request:
    payload: Final = json.dumps(body).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": ("proxy.test", 80),
            "path": path,
            "query_string": query,
            "headers": [(b"content-type", b"application/json"), *headers],
        },
        receive,
    )


@dataclass(frozen=True, slots=True)
class _PassThroughHookView:
    pre_call_context: object
    pre_call_metadata: Mapping[str, object]
    post_call_context: object
    post_call_metadata: Mapping[str, object]
    logged_metadata: Mapping[str, object]
    upstream_body: Mapping[str, object]


class _HeaderRecordingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="header-guardrail",
            event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
            default_on=True,
        )
        self.pre_call_data: list[dict[str, object]] = []
        self.post_call_data: list[dict[str, object]] = []

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        context: Final = data.get("proxy_server_request")
        if isinstance(context, dict):
            context["headers"]["hl-roundtrip-id"] = "stamped-by-pre-call"
        self.pre_call_data.append(copy.copy(data))
        return data

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        self.post_call_data.append(copy.copy(data))
        return response


async def _send_through_pass_through(
    request: Request, strip_litellm_params: bool, auth: UserAPIKeyAuth, monkeypatch: pytest.MonkeyPatch
) -> _PassThroughHookView:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    guardrail: Final = _HeaderRecordingGuardrail()
    upstream_bodies: Final[list[bytes]] = []

    def logged_metadata() -> Mapping[str, object]:
        logging_obj: Final = guardrail.pre_call_data[0]["litellm_logging_obj"]
        assert isinstance(logging_obj, LiteLLMLoggingObj)
        return dict(logging_obj.model_call_details["litellm_params"]["metadata"])

    def upstream(upstream_request: httpx.Request) -> httpx.Response:
        upstream_bodies.append(upstream_request.read())
        return httpx.Response(200, json={"ok": True}, request=upstream_request)

    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(upstream), timeout=None)
    try:
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache())
                )
            )
            stack.enter_context(
                patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging.pass_through_async_success_handler",
                    new=AsyncMock(return_value=None),
                )
            )
            stack.enter_context(
                patch.object(
                    GLOBAL_LOGGING_WORKER,
                    "ensure_initialized_and_enqueue",
                    new=MagicMock(side_effect=lambda async_coroutine: async_coroutine.close()),
                )
            )
            response: Final = await pass_through_request(
                request=request,
                target="http://upstream.test/v1/messages",
                custom_headers={},
                user_api_key_dict=auth,
                guardrails_config=["header-guardrail"],
                strip_litellm_params=strip_litellm_params,
            )
    finally:
        cleanup()
        await fake_client.aclose()

    assert response.status_code == 200
    return _PassThroughHookView(
        pre_call_context=guardrail.pre_call_data[0].get("proxy_server_request"),
        pre_call_metadata=dict(guardrail.pre_call_data[0].get("metadata") or {}),
        post_call_context=guardrail.post_call_data[0].get("proxy_server_request"),
        post_call_metadata=dict(guardrail.post_call_data[0].get("metadata") or {}),
        logged_metadata=logged_metadata(),
        upstream_body=json.loads(upstream_bodies[0]),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("strip_litellm_params", [True, False])
@pytest.mark.parametrize("client_sent_context", [False, True])
async def test_pass_through_pre_call_hook_sees_the_real_request_which_never_goes_upstream(
    strip_litellm_params: bool, client_sent_context: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", f"sk-{uuid.uuid4().hex}")
    virtual_key: Final = f"sk-{uuid.uuid4().hex}"
    forged: Final = {"url": "http://forged.test", "headers": {"x-moderate-images": "from-body"}}
    client_metadata: Final = {"headers": {"x-moderate-images": "from-body"}, "tag": "keep"}
    body: Final = {
        "model": "claude-haiku-5-5",
        **({"proxy_server_request": forged, "metadata": client_metadata} if client_sent_context else {}),
    }
    request: Final = _client_json_request(
        "/anthropic/v1/messages",
        b"beta=true",
        [
            (b"x-moderate-images", b"yes"),
            (b"x-api-key", virtual_key.encode()),
            (b"litellm_user_api_key", virtual_key.encode()),
            (b"x-tenant-key", virtual_key.encode()),
            (b"x-pass-x-service-key", b"upstream-only-secret"),
        ],
        body,
    )

    view: Final = await _send_through_pass_through(
        request, strip_litellm_params, UserAPIKeyAuth(api_key=virtual_key), monkeypatch
    )
    hook_context: Final = view.pre_call_context

    assert isinstance(hook_context, dict)
    assert hook_context["url"] == "http://proxy.test/anthropic/v1/messages?beta=***REDACTED***"
    assert hook_context["method"] == "POST"
    assert hook_context["headers"]["x-moderate-images"] == "yes"
    assert virtual_key not in json.dumps(hook_context)
    assert "upstream-only-secret" not in json.dumps(hook_context)
    assert view.post_call_context == hook_context
    assert view.post_call_context["headers"]["hl-roundtrip-id"] == "stamped-by-pre-call"
    assert view.pre_call_metadata["headers"] == hook_context["headers"]
    assert view.post_call_metadata["headers"] == hook_context["headers"]
    assert view.pre_call_metadata.get("tag") == ("keep" if client_sent_context else None)
    assert "headers" not in view.logged_metadata
    assert view.logged_metadata.get("tag") == ("keep" if client_sent_context else None)
    client_value_forwarded: Final = client_sent_context and not strip_litellm_params
    assert view.upstream_body.get("proxy_server_request") == (forged if client_value_forwarded else None)
    assert view.upstream_body.get("metadata") == (client_metadata if client_value_forwarded else None)


@pytest.mark.asyncio
async def test_pass_through_pre_call_hook_url_hides_every_query_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    virtual_key: Final = f"sk-{uuid.uuid4().hex}"
    request: Final = _client_json_request(
        "/gemini/v1beta/models/gemini-3.8-flash:generateContent",
        f"alt=sse&key={virtual_key}&api_key={virtual_key}-upstream".encode(),
        [],
        {"contents": []},
    )

    hook_context: Final = (
        await _send_through_pass_through(
            request, strip_litellm_params=True, auth=UserAPIKeyAuth(), monkeypatch=monkeypatch
        )
    ).pre_call_context

    assert isinstance(hook_context, dict)
    hook_url: Final = httpx.URL(hook_context["url"])
    assert virtual_key not in hook_context["url"]
    assert hook_url.path == "/gemini/v1beta/models/gemini-3.8-flash:generateContent"
    assert dict(hook_url.params) == {
        "alt": REDACTED_HEADER_VALUE,
        "key": REDACTED_HEADER_VALUE,
        "api_key": REDACTED_HEADER_VALUE,
    }


async def _relay_with_trace_headers(
    inbound_headers: dict[str, str] | Headers, forward_headers: bool, *, preserve_trace_context: bool = False
):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    captured: dict[str, httpx.Headers] = {}

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        captured["headers"] = upstream_request.headers
        return httpx.Response(200, json={"ok": True}, request=upstream_request)

    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(transport_handler), timeout=None)
    tracer = TracerProvider().get_tracer("test")
    try:
        with ExitStack() as stack:
            _enter_relay_logging_mocks(stack, {})
            span = tracer.start_span(
                "litellm_request", context=TraceContextTextMapPropagator().extract(inbound_headers)
            )
            stack.callback(span.end)
            request = _relay_client_request(method="POST")
            request.headers = inbound_headers if isinstance(inbound_headers, Headers) else Headers(inbound_headers)
            response = await pass_through_request(
                request=request,
                target="http://internal-api.test/v1/generate",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", parent_otel_span=span),
                forward_headers=forward_headers,
                preserve_trace_context=preserve_trace_context,
            )
    finally:
        cleanup()
        await fake_client.aclose()
    assert response.status_code == 200
    return captured["headers"], span


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_headers", [False, True])
async def test_pass_through_request_keeps_x_pass_trace_headers_when_otel_span_is_active(forward_headers: bool):
    caller_traceparent = "00-11111111111111111111111111111111-2222222222222222-01"

    upstream_headers, span = await _relay_with_trace_headers(
        {"x-pass-traceparent": caller_traceparent, "x-pass-tracestate": "vendor=caller"},
        forward_headers=forward_headers,
    )

    assert upstream_headers["traceparent"] == caller_traceparent
    assert upstream_headers["tracestate"] == "vendor=caller"
    assert format(span.get_span_context().trace_id, "032x") not in upstream_headers["traceparent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_headers", [False, True])
async def test_pass_through_request_preserves_caller_trace_context_when_enabled(forward_headers: bool):
    caller_traceparent = "00-11111111111111111111111111111111-2222222222222222-01"
    upstream_headers, _ = await _relay_with_trace_headers(
        {"traceparent": caller_traceparent, "tracestate": "vendor=caller", "baggage": "key=value"},
        forward_headers=forward_headers,
        preserve_trace_context=True,
    )

    assert upstream_headers["traceparent"] == caller_traceparent
    assert upstream_headers["tracestate"] == "vendor=caller"
    assert upstream_headers.get("baggage") == ("key=value" if forward_headers else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_headers", [False, True])
async def test_pass_through_request_preserves_multiple_tracestate_values(forward_headers: bool):
    upstream_headers, _ = await _relay_with_trace_headers(
        Headers(raw=[(b"tracestate", b"first=value"), (b"tracestate", b"second=value")]),
        forward_headers=forward_headers,
        preserve_trace_context=True,
    )

    assert upstream_headers["tracestate"] == "first=value,second=value"


@pytest.mark.asyncio
async def test_pass_through_request_does_not_inject_proxy_trace_context_when_preserving():
    upstream_headers, _ = await _relay_with_trace_headers(
        {"x-pass-anthropic-beta": "beta-1"}, forward_headers=False, preserve_trace_context=True
    )

    assert "traceparent" not in upstream_headers
    assert "tracestate" not in upstream_headers
    assert upstream_headers["anthropic-beta"] == "beta-1"


@pytest.mark.asyncio
async def test_pass_through_request_without_caller_trace_headers_still_propagates_proxy_span():
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    upstream_headers, span = await _relay_with_trace_headers({"x-pass-anthropic-beta": "beta-1"}, forward_headers=False)

    propagated = get_current_span(TraceContextTextMapPropagator().extract(upstream_headers))
    assert propagated.get_span_context().span_id == span.get_span_context().span_id
    assert upstream_headers["anthropic-beta"] == "beta-1"


@pytest.mark.asyncio
async def test_pass_through_request_relays_non_json_body_without_buffering():
    """
    Regression (LIT-4009): non-SSE passthrough responses used to be fully
    buffered in proxy memory (content = await response.aread()) before a single
    byte reached the client, ballooning proxy RSS to a multiple of the body size
    for large non-JSON downloads (e.g. Anthropic batch results .jsonl files) and
    producing near-total TTFB dead air that let intermediaries kill the silent
    connection mid-download.

    A non-JSON 2xx body must be relayed as a StreamingResponse whose chunks are
    pulled from the upstream one at a time, with zero chunks consumed before the
    handler returns, upstream status/headers plus x-litellm-* headers preserved,
    and the success-handler logging fired with response_body=None once the
    stream completes. Pre-fix, the handler returned a plain Response after
    reading the entire body, so these assertions fail on the old code.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    upstream_chunks = (
        b'{"custom_id": "a", "result": {}}\n',
        b'{"custom_id": "b", "result": {}}\n',
        b'{"custom_id": "c", "result": {}}\n',
    )
    upstream_stream = _RecordingUpstreamByteStream(upstream_chunks)
    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=200,
            headers={
                "content-type": "application/x-jsonl",
                "x-upstream-marker": "batch-results",
                "content-length": str(sum(len(c) for c in upstream_chunks)),
            },
            stream=upstream_stream,
        ),
        timeout=311.0,
    )
    try:
        with ExitStack() as stack:
            _, mock_success_handler = _enter_relay_logging_mocks(stack, {})

            response = await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/messages/batches/b1/results",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=311.0,
            )

            assert isinstance(response, StreamingResponse)
            assert upstream_stream.chunks_served == 0
            mock_success_handler.assert_not_called()

            iterator = response.body_iterator
            first_chunk = await iterator.__anext__()
            assert first_chunk == upstream_chunks[0]
            assert upstream_stream.chunks_served == 1

            remaining = [chunk async for chunk in iterator]
            assert b"".join([first_chunk, *remaining]) == b"".join(upstream_chunks)
            assert upstream_stream.closed is True

            assert response.status_code == 200
            assert response.headers["x-upstream-marker"] == "batch-results"
            assert "x-litellm-call-id" in response.headers
            assert "content-length" not in response.headers

            mock_success_handler.assert_called_once()
            success_kwargs = mock_success_handler.call_args.kwargs
            assert success_kwargs["response_body"] is None
            assert success_kwargs["url_route"] == "http://upstream.test/v1/messages/batches/b1/results"
    finally:
        cleanup()
        await fake_client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["application/json", "application/x-amz-json-1.1"])
async def test_pass_through_request_json_response_stays_buffered_for_logging(content_type: str):
    """
    JSON responses (content-type application/json, and the AWS JSON protocol
    media types AWS services such as Amazon Transcribe answer with) must keep
    the buffered behavior: spend logging and guardrails inspect the parsed body,
    so the handler reads the full upstream body and passes the parsed dict to
    the success handler instead of handing it a relayed, already closed response.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    upstream_chunks = (b'{"id": "file-123"', b', "status": "processed"}')
    upstream_stream = _RecordingUpstreamByteStream(upstream_chunks)
    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=200,
            headers={"content-type": content_type},
            stream=upstream_stream,
        ),
        timeout=312.0,
    )
    try:
        with ExitStack() as stack:
            _, mock_success_handler = _enter_relay_logging_mocks(stack, {})

            response = await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/files/file-123",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=312.0,
            )

            assert not isinstance(response, StreamingResponse)
            assert response.status_code == 200
            assert response.body == b"".join(upstream_chunks)
            assert upstream_stream.chunks_served == len(upstream_chunks)

            mock_success_handler.assert_called_once()
            success_kwargs = mock_success_handler.call_args.kwargs
            assert success_kwargs["response_body"] == {
                "id": "file-123",
                "status": "processed",
            }
    finally:
        cleanup()
        await fake_client.aclose()


@pytest.mark.asyncio
async def test_pass_through_request_upstream_error_body_stays_buffered():
    """
    Upstream errors are never relayed as a stream, whatever their content-type:
    the body must stay available for the failure hook and reach the client
    buffered with the upstream status code, exactly as before the fix.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    upstream_stream = _RecordingUpstreamByteStream((b"upstream ", b"exploded"))
    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=502,
            headers={"content-type": "application/x-jsonl"},
            stream=upstream_stream,
        ),
        timeout=313.0,
    )
    try:
        with ExitStack() as stack:
            mock_proxy_logging, mock_success_handler = _enter_relay_logging_mocks(stack, {})

            response = await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/messages/batches/b1/results",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=313.0,
            )

            assert not isinstance(response, StreamingResponse)
            assert response.status_code == 502
            assert response.body == b"upstream exploded"
            mock_proxy_logging.post_call_failure_hook.assert_called_once()
            mock_success_handler.assert_not_called()
    finally:
        cleanup()
        await fake_client.aclose()


_UPSTREAM_JSON_ERROR: Final = b'{"error": {"message": "bad request", "type": "invalid_request_error"}}'


async def _relay_upstream_through_pass_through_request(
    general_settings, status_code, content_type, body, callback_headers=None
):
    from litellm.proxy._types import UserAPIKeyAuth

    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=status_code,
            headers={"content-type": content_type},
            stream=_RecordingUpstreamByteStream((body,)),
        ),
        timeout=313.0,
    )
    try:
        with ExitStack() as stack:
            mock_proxy_logging, _ = _enter_relay_logging_mocks(stack, {})
            mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=callback_headers)
            stack.enter_context(patch("litellm.proxy.proxy_server.general_settings", general_settings))
            return await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/messages",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=313.0,
            )
    finally:
        cleanup()
        await fake_client.aclose()


@pytest.mark.asyncio
async def test_pass_through_error_body_carries_the_call_id_when_opted_in():
    """With include_call_id_in_error_body on, a buffered upstream JSON error gets a top-level
    litellm_call_id byte-identical to the x-litellm-call-id header, and content-length still
    matches the rewritten body."""
    response = await _relay_upstream_through_pass_through_request(
        {"include_call_id_in_error_body": True}, 400, "application/json", _UPSTREAM_JSON_ERROR
    )

    call_id = response.headers["x-litellm-call-id"]
    assert response.status_code == 400
    assert json.loads(response.body) == {**json.loads(_UPSTREAM_JSON_ERROR), "litellm_call_id": call_id}
    assert int(response.headers["content-length"]) == len(response.body)


@pytest.mark.asyncio
async def test_pass_through_error_body_call_id_follows_a_restamped_header():
    """A post_call_response_headers_hook that rewrites x-litellm-call-id wins in the header, so the
    body copies the emitted header value rather than the id the proxy generated."""
    response = await _relay_upstream_through_pass_through_request(
        {"include_call_id_in_error_body": True},
        400,
        "application/json",
        _UPSTREAM_JSON_ERROR,
        callback_headers={"x-litellm-call-id": "restamped-by-hook"},
    )

    assert response.headers["x-litellm-call-id"] == "restamped-by-hook"
    assert json.loads(response.body)["litellm_call_id"] == "restamped-by-hook"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings, status_code, content_type, body",
    [
        ({}, 400, "application/json", _UPSTREAM_JSON_ERROR),
        ({"include_call_id_in_error_body": True}, 502, "text/plain", b"upstream exploded"),
        ({"include_call_id_in_error_body": True}, 200, "application/json", b'{"id": "msg_1", "type": "message"}'),
    ],
)
async def test_pass_through_body_stays_byte_identical_outside_the_opt_in(
    general_settings, status_code, content_type, body
):
    """Opted out, a non-JSON error, or a success body: the upstream bytes are relayed as-is."""
    response = await _relay_upstream_through_pass_through_request(general_settings, status_code, content_type, body)

    assert response.status_code == status_code
    assert response.body == body
    assert "x-litellm-call-id" in response.headers


def _echo_upstream_body(upstream_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, content=upstream_request.content, headers={"content-type": "application/json"}, request=upstream_request
    )


async def _relayed_body(response: Response) -> bytes:
    if isinstance(response, StreamingResponse):
        return b"".join([chunk async for chunk in response.body_iterator])
    return bytes(response.body)


async def _relay_through_pass_through(
    client_body: Mapping[str, object],
    target: str,
    guardrails_config: dict[str, object] | None,
    custom_body: dict[str, object] | None = None,
    strip_litellm_params: bool = True,
    headers: tuple[tuple[bytes, bytes], ...] = (),
    before_route: Callable[[Request], Coroutine[object, object, None]] | None = None,
    key_metadata: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    async def receive() -> Mapping[str, object]:
        return {"type": "http.request", "body": json.dumps(dict(client_body)).encode()}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/my-claude-route",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *headers],
        },
        receive,
    )
    if before_route is not None:
        await before_route(request)
    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(_echo_upstream_body), timeout=None)
    try:
        with ExitStack() as stack:
            _enter_relay_logging_mocks(stack, {})
            stack.enter_context(
                patch(
                    "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache())
                )
            )
            response: Final = await pass_through_request(
                request=request,
                target=target,
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test", metadata=dict(key_metadata or {})),
                custom_body=custom_body,
                guardrails_config=guardrails_config,
                strip_litellm_params=strip_litellm_params,
            )
            relayed: Final = await _relayed_body(response)
    finally:
        cleanup()
        await fake_client.aclose()

    assert response.status_code == 200
    return MappingProxyType(json.loads(relayed))


_MESSAGES_BODY: Final = MappingProxyType(
    {"model": "claude-sonnet-4-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
)
_ANTHROPIC_MESSAGES: Final = "https://api.anthropic.com/v1/messages"


@pytest.fixture
def no_configured_anthropic_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    "client_metadata, target, forwarded_metadata",
    [
        ({"user_id": "user-1"}, _ANTHROPIC_MESSAGES, {"user_id": "user-1"}),
        ({"user_id": "user-1"}, f"{_ANTHROPIC_MESSAGES}/", {"user_id": "user-1"}),
        ({"user_id": "user-1"}, f"{_ANTHROPIC_MESSAGES}?beta=true", {"user_id": "user-1"}),
        (
            {"user_id": "user-1", "tags": ["a"], "trace_id": "t", "generation_name": "g", "foo": "bar"},
            _ANTHROPIC_MESSAGES,
            {"user_id": "user-1"},
        ),
        ({"user_id": "1234567890"}, _ANTHROPIC_MESSAGES, {"user_id": "1234567890"}),
        ({"tags": ["a"], "foo": "bar"}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": "a@example.com"}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": "x" * (ANTHROPIC_MAX_USER_ID_LENGTH + 1)}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": 42}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": "line one\nline two"}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": "a\x1f@example.com"}, _ANTHROPIC_MESSAGES, None),
        ({"user_id": "user-1"}, f"{_ANTHROPIC_MESSAGES}/count_tokens", None),
        ({"user_id": "user-1"}, f"{_ANTHROPIC_MESSAGES}/batches", None),
        ({"user_id": "user-1"}, "https://api.anthropic.com/v1/models", None),
        ({"user_id": "user-1"}, "https://other-vendor.test/anthropic/v1/messages", None),
        ({"user_id": "user-1"}, "https://other-vendor.test/v1/responses", None),
        ({"user_id": "user-1"}, "https://other-vendor.test/v1/chat/completions", None),
    ],
    ids=[
        "messages",
        "messages-trailing-slash",
        "messages-with-query",
        "user-id-beside-litellm-and-unknown-keys",
        "digits-user-id",
        "no-user-id",
        "email-user-id",
        "over-long-user-id",
        "integer-user-id",
        "newline-user-id",
        "control-character-before-at-sign",
        "count-tokens",
        "batches",
        "other-anthropic-path",
        "other-vendor-messages",
        "other-vendor-responses",
        "other-vendor-chat-completions",
    ],
)
async def test_pass_through_forwards_only_an_acceptable_user_id_to_anthropic_messages(
    stream: bool, client_metadata: object, target: str, forwarded_metadata: Mapping[str, object] | None
) -> None:
    client_body: Final = MappingProxyType(
        {**_MESSAGES_BODY, "metadata": client_metadata, **({"stream": True} if stream else {})}
    )
    body_without_metadata: Final = {k: v for k, v in client_body.items() if k != "metadata"}

    relayed: Final = await _relay_through_pass_through(client_body, target, guardrails_config=None)

    assert relayed == (
        body_without_metadata
        if forwarded_metadata is None
        else {**body_without_metadata, "metadata": forwarded_metadata}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
@pytest.mark.parametrize("base_env", ["ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"])
@pytest.mark.parametrize(
    "target, forwarded",
    [
        ("http://gateway.test:8080/anthropic/v1/messages", True),
        ("http://gateway.test:9090/v1/messages", False),
        ("http://other-gateway.test:8080/v1/messages", False),
    ],
    ids=["configured-upstream", "other-port", "other-host"],
)
async def test_pass_through_treats_the_configured_anthropic_base_as_anthropic(
    monkeypatch: pytest.MonkeyPatch, base_env: str, target: str, forwarded: bool
) -> None:
    monkeypatch.setenv(base_env, "http://gateway.test:8080/anthropic")
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": {"user_id": "user-1"}})

    relayed: Final = await _relay_through_pass_through(client_body, target, guardrails_config=None)

    assert relayed == (client_body if forwarded else _MESSAGES_BODY)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
@pytest.mark.parametrize(
    "user_id_length, target, forwarded",
    [
        (ANTHROPIC_COMPATIBLE_MAX_USER_ID_LENGTH, "http://gateway.test/v1/messages", True),
        (ANTHROPIC_COMPATIBLE_MAX_USER_ID_LENGTH + 1, "http://gateway.test/v1/messages", False),
        (ANTHROPIC_MAX_USER_ID_LENGTH, _ANTHROPIC_MESSAGES, True),
    ],
    ids=["at-the-configured-base-limit", "over-the-configured-base-limit", "direct-anthropic-keeps-its-limit"],
)
async def test_pass_through_caps_the_user_id_for_a_configured_anthropic_compatible_base(
    monkeypatch: pytest.MonkeyPatch, user_id_length: int, target: str, forwarded: bool
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_BASE", "http://gateway.test")
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": {"user_id": "u" * user_id_length}})

    relayed: Final = await _relay_through_pass_through(client_body, target, guardrails_config=None)

    assert relayed == (client_body if forwarded else _MESSAGES_BODY)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
@pytest.mark.parametrize(
    "default_on, event_hook, guardrails_config, client_fields, stream_scope, forwarded",
    [
        (False, GuardrailEventHooks.pre_call, None, {}, None, True),
        (False, GuardrailEventHooks.pre_call, {"unregistered-guard": {}}, {}, None, True),
        (True, GuardrailEventHooks.post_call, None, {}, None, True),
        (True, GuardrailEventHooks.pre_call, None, {}, None, False),
        (False, GuardrailEventHooks.pre_call, {"pii-guard": {}}, {}, None, False),
        (False, GuardrailEventHooks.pre_call, None, {"litellm_metadata": {"guardrails": ["pii-guard"]}}, None, False),
        (False, GuardrailEventHooks.pre_call, {"pii-guard": {}}, {"litellm_metadata": {"guardrails": []}}, None, False),
        (True, GuardrailEventHooks.pre_call, None, {"stream": True}, "streaming", False),
        (True, GuardrailEventHooks.pre_call, None, {}, "streaming", True),
        (True, GuardrailEventHooks.pre_call, None, {"stream": True}, "non_streaming", True),
        (True, GuardrailEventHooks.pre_call, None, {}, "non_streaming", False),
    ],
    ids=[
        "guardrail-not-requested",
        "guardrail-not-registered",
        "default-on-post-call-guardrail",
        "default-on-pre-call-guardrail",
        "guardrail-on-the-route",
        "guardrail-in-litellm-metadata",
        "route-guardrail-beside-an-empty-client-list",
        "streaming-guardrail-on-a-stream",
        "streaming-guardrail-off-a-stream",
        "non-streaming-guardrail-on-a-stream",
        "non-streaming-guardrail-off-a-stream",
    ],
)
async def test_pass_through_keeps_the_user_id_from_routes_a_guardrail_scans(
    default_on: bool,
    event_hook: GuardrailEventHooks,
    guardrails_config: dict[str, object] | None,
    client_fields: Mapping[str, object],
    stream_scope: str | None,
    forwarded: bool,
) -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name="pii-guard", default_on=default_on, event_hook=event_hook, stream_scope=stream_scope
    )
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": {"user_id": "user-1"}, **client_fields})
    body_without_client_fields: Final = {
        k: v for k, v in client_body.items() if k not in ("metadata", "litellm_metadata")
    }

    with patch.object(litellm, "callbacks", [guardrail]):
        relayed: Final = await _relay_through_pass_through(
            client_body, _ANTHROPIC_MESSAGES, guardrails_config=guardrails_config
        )

    assert relayed == (
        {**body_without_client_fields, "metadata": {"user_id": "user-1"}} if forwarded else body_without_client_fields
    )


_SERVICE_BODY: Final = MappingProxyType(
    {
        "jsonrpc": "2.0",
        "id": 7,
        "metadata": {"source": "checkout", "tags": ["svc"]},
        "litellm_metadata": {"note": "kept"},
        "tags": ["billing"],
        "user": "u1",
        "order": {"sku": "a-1"},
        "client_id": "svc",
        "timeout": 5,
        "params": {"q": "hi"},
    }
)
_SERVICE_TARGET: Final = "http://orders.test/v1/orders"


class _BlockedWordGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any("forbiddenword" in text for text in inputs.get("texts", [])):
            raise HTTPException(status_code=400, detail="blocked")
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize("strip_litellm_params", [True, False], ids=["default", "opted-out"])
async def test_pass_through_forwards_litellm_named_body_keys_only_when_the_route_opts_out(
    strip_litellm_params: bool,
) -> None:
    relayed: Final = await _relay_through_pass_through(
        _SERVICE_BODY, _SERVICE_TARGET, guardrails_config=None, strip_litellm_params=strip_litellm_params
    )

    stripped: Final = {k: v for k, v in _SERVICE_BODY.items() if k not in types_utils.all_litellm_params}
    expected: Final = stripped if strip_litellm_params else _SERVICE_BODY
    assert relayed == expected
    assert list(relayed) == list(expected)
    assert stripped != _SERVICE_BODY


async def _merge_header_tags_as_auth_does(request: Request) -> None:
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
        request=request,
        request_data=await read_request_body(request),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
    )


@pytest.mark.asyncio
async def test_opted_out_pass_through_keeps_auth_merged_header_tags_out_of_the_forwarded_metadata() -> None:
    relayed: Final = await _relay_through_pass_through(
        _SERVICE_BODY,
        _SERVICE_TARGET,
        guardrails_config=None,
        strip_litellm_params=False,
        headers=((b"x-litellm-tags", b"hdr-tag"),),
        before_route=_merge_header_tags_as_auth_does,
    )

    assert relayed == _SERVICE_BODY


@pytest.mark.asyncio
async def test_opted_out_pass_through_keeps_route_guardrail_data_out_of_the_forwarded_metadata() -> None:
    guardrail: Final = _BlockedWordGuardrail(guardrail_name="route-guard", event_hook=GuardrailEventHooks.pre_call)

    with patch.object(litellm, "callbacks", [guardrail]):
        relayed: Final = await _relay_through_pass_through(
            _SERVICE_BODY, _SERVICE_TARGET, guardrails_config={"route-guard": {}}, strip_litellm_params=False
        )

    assert relayed == _SERVICE_BODY


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
async def test_opted_out_pass_through_scans_the_forwarded_metadata(field: str) -> None:
    guardrail: Final = _BlockedWordGuardrail(guardrail_name="route-guard", event_hook=GuardrailEventHooks.pre_call)
    client_body: Final = MappingProxyType({**_SERVICE_BODY, field: {"note": "forbiddenword"}})

    with patch.object(litellm, "callbacks", [guardrail]), pytest.raises(ProxyException) as blocked:
        await _relay_through_pass_through(
            client_body, _SERVICE_TARGET, guardrails_config={"route-guard": {}}, strip_litellm_params=False
        )

    assert blocked.value.code == "400"


@pytest.mark.asyncio
async def test_opted_out_pass_through_targeted_guardrail_fields_read_the_forwarded_values() -> None:
    guardrail: Final = _BlockedWordGuardrail(guardrail_name="route-guard", event_hook=GuardrailEventHooks.pre_call)
    client_body: Final = MappingProxyType({**_SERVICE_BODY, "metadata": {"guardrails": ["forbiddenword"]}})

    with patch.object(litellm, "callbacks", [guardrail]), pytest.raises(ProxyException) as blocked:
        await _relay_through_pass_through(
            client_body,
            _SERVICE_TARGET,
            guardrails_config={"route-guard": {"request_fields": ["metadata.guardrails"]}},
            strip_litellm_params=False,
        )

    assert blocked.value.code == "400"


class _MaskingPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
    ) -> dict:
        data["metadata"]["source"] = "[MASKED]"
        data["metadata"]["hook_state"] = "internal"
        data["params"]["q"] = "[MASKED]"
        del data["tags"]
        return data


@pytest.mark.asyncio
async def test_opted_out_pass_through_forwards_a_pre_call_hook_edit_to_the_client_keys() -> None:
    guardrail: Final = _BlockedWordGuardrail(guardrail_name="route-guard", event_hook=GuardrailEventHooks.pre_call)

    with patch.object(litellm, "callbacks", [guardrail, _MaskingPreCallHook()]):
        relayed: Final = await _relay_through_pass_through(
            _SERVICE_BODY, _SERVICE_TARGET, guardrails_config={"route-guard": {}}, strip_litellm_params=False
        )

    expected: Final = {
        **{k: v for k, v in _SERVICE_BODY.items() if k != "tags"},
        "metadata": {"source": "[MASKED]", "tags": ["svc"]},
        "params": {"q": "[MASKED]"},
    }
    assert relayed == expected
    assert list(relayed) == list(expected)


class _DeepCopyingPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
    ) -> dict:
        copy.deepcopy(data)
        return data


@pytest.mark.asyncio
@pytest.mark.parametrize("strip_litellm_params", [True, False], ids=["default", "opted-out"])
async def test_pass_through_forwards_when_a_pre_call_hook_deep_copies_its_data(strip_litellm_params: bool) -> None:
    with patch.object(litellm, "callbacks", [_DeepCopyingPreCallHook()]):
        relayed: Final = await _relay_through_pass_through(
            _SERVICE_BODY, _SERVICE_TARGET, guardrails_config=None, strip_litellm_params=strip_litellm_params
        )

    stripped: Final = {k: v for k, v in _SERVICE_BODY.items() if k not in types_utils.all_litellm_params}
    assert relayed == (stripped if strip_litellm_params else _SERVICE_BODY)


class _TaggingPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
    ) -> dict:
        data["metadata"]["tags"] = [*data["metadata"]["tags"], "hook-tag"]
        return data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_metadata", "forwarded_metadata"),
    [
        ({"source": "checkout", "tags": ["svc"]}, {"source": "checkout", "tags": ["svc", "hook-tag"]}),
        ({"source": "checkout", "tags": "svc"}, {"source": "checkout", "tags": "svc"}),
        (None, None),
    ],
    ids=["tags-list", "tags-string", "metadata-null"],
)
async def test_opted_out_pass_through_keeps_header_tags_out_when_a_hook_edits_the_tags(
    client_metadata: object, forwarded_metadata: object
) -> None:
    client_body: Final = MappingProxyType(
        {**{k: v for k, v in _SERVICE_BODY.items() if k != "litellm_metadata"}, "metadata": client_metadata}
    )

    with patch.object(litellm, "callbacks", [_TaggingPreCallHook()]):
        relayed: Final = await _relay_through_pass_through(
            client_body,
            _SERVICE_TARGET,
            guardrails_config=None,
            strip_litellm_params=False,
            headers=((b"x-litellm-tags", b"hdr-tag"),),
            before_route=_merge_header_tags_as_auth_does,
        )

    assert relayed == {**client_body, "metadata": forwarded_metadata}


class _CleaningPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
    ) -> dict:
        data["metadata"]["note"] = "clean"
        return data


@pytest.mark.asyncio
async def test_opted_out_pass_through_guardrail_checks_the_value_an_earlier_hook_cleaned() -> None:
    guardrail: Final = _BlockedWordGuardrail(guardrail_name="route-guard", event_hook=GuardrailEventHooks.pre_call)
    client_body: Final = MappingProxyType({**_SERVICE_BODY, "metadata": {"note": "forbiddenword"}})

    with patch.object(litellm, "callbacks", [_CleaningPreCallHook(), guardrail]):
        relayed: Final = await _relay_through_pass_through(
            client_body, _SERVICE_TARGET, guardrails_config={"route-guard": {}}, strip_litellm_params=False
        )

    assert relayed == {**client_body, "metadata": {"note": "clean"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_client_pricing_override", [False, True])
async def test_opted_out_pass_through_forwards_the_client_pricing_currency(
    allow_client_pricing_override: bool,
) -> None:
    client_body: Final = MappingProxyType({"id": 7, "pricing_currency": "EUR", "amount": 5})

    relayed: Final = await _relay_through_pass_through(
        client_body,
        _SERVICE_TARGET,
        guardrails_config=None,
        strip_litellm_params=False,
        key_metadata={"allow_client_pricing_override": allow_client_pricing_override},
    )

    assert relayed == client_body
    assert list(relayed) == list(client_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "strips"),
    [(False, False), ("false", False), ("0", False), ("off", False), (True, True), ("true", True), (1, True)],
)
async def test_config_strip_litellm_params_parses_yaml_style_booleans(configured: object, strips: bool) -> None:
    endpoint: Final = {
        "id": "orders-route",
        "path": "/orders",
        "target": "http://orders.test",
        "strip_litellm_params": configured,
    }
    with (
        patch.dict(_registered_pass_through_routes, clear=True),
        patch("litellm.proxy.proxy_server.app", FastAPI()),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.config_passthrough_endpoints", None),
    ):
        await initialize_pass_through_endpoints([endpoint])
        registered: Final = tuple(_registered_pass_through_routes.values())

    assert registered
    assert all(route["passthrough_params"]["strip_litellm_params"] is strips for route in registered)


@pytest.mark.asyncio
async def test_config_strip_litellm_params_typo_keeps_the_default_and_the_other_routes() -> None:
    endpoints: Final = (
        {"id": "typo-route", "path": "/typo", "target": "http://typo.test", "strip_litellm_params": "flase"},
        {"id": "orders-route", "path": "/orders", "target": "http://orders.test", "strip_litellm_params": False},
    )
    with (
        patch.dict(_registered_pass_through_routes, clear=True),
        patch("litellm.proxy.proxy_server.app", FastAPI()),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.config_passthrough_endpoints", None),
    ):
        await initialize_pass_through_endpoints([dict(endpoint) for endpoint in endpoints])
        strips_by_path: Final = {
            route["path"]: route["passthrough_params"]["strip_litellm_params"]
            for route in _registered_pass_through_routes.values()
        }

    assert strips_by_path == {"/typo": True, "/orders": False}


@pytest.mark.asyncio
async def test_config_strip_litellm_params_typo_is_logged_once_across_config_syncs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    path: Final = f"/typo-{uuid.uuid4().hex}"
    endpoint: Final = MappingProxyType(
        {"id": "typo-route", "path": path, "target": "http://typo.test", "strip_litellm_params": "flase"}
    )
    with (
        patch.dict(_registered_pass_through_routes, clear=True),
        patch("litellm.proxy.proxy_server.app", FastAPI()),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.config_passthrough_endpoints", None),
        caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name),
    ):
        for _ in range(3):
            await initialize_pass_through_endpoints([dict(endpoint)])

    typo_errors: Final = [r for r in caplog.records if r.levelno == logging.ERROR and path in r.getMessage()]
    assert len(typo_errors) == 1
    assert "flase" in typo_errors[0].getMessage()


_MISTRAL_CHAT_BODY: Final = MappingProxyType(
    {"model": "devstral-latest", "messages": [{"role": "user", "content": "hi"}]}
)
_VIBE_METADATA: Final = MappingProxyType({"call_source": "vibe_code", "call_type": "main_call", "host_kind": "local"})


@pytest.fixture
def no_configured_mistral_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_BASE", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_mistral_base")
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    "target, forwarded",
    [
        ("https://api.mistral.ai/v1/chat/completions", True),
        ("https://api.mistral.ai/v1/chat/completions/", True),
        ("https://api.mistral.ai/v1/models", False),
        ("https://other-vendor.test/v1/chat/completions", False),
    ],
    ids=["chat-completions", "chat-completions-trailing-slash", "other-mistral-path", "other-vendor"],
)
async def test_pass_through_forwards_the_client_metadata_to_mistral_chat_completions(
    stream: bool, target: str, forwarded: bool
) -> None:
    client_body: Final = MappingProxyType(
        {**_MISTRAL_CHAT_BODY, "metadata": dict(_VIBE_METADATA), **({"stream": True} if stream else {})}
    )
    body_without_metadata: Final = {k: v for k, v in client_body.items() if k != "metadata"}

    relayed: Final = await _relay_through_pass_through(client_body, target, guardrails_config=None)

    assert relayed == (client_body if forwarded else body_without_metadata)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target, forwarded",
    [
        ("http://mistral-gateway.test:8080/v1/chat/completions", True),
        ("http://mistral-gateway.test:9090/v1/chat/completions", False),
    ],
    ids=["configured-upstream", "other-port"],
)
async def test_pass_through_treats_the_configured_mistral_base_as_mistral(
    monkeypatch: pytest.MonkeyPatch, target: str, forwarded: bool
) -> None:
    monkeypatch.setenv("MISTRAL_API_BASE", "http://mistral-gateway.test:8080")
    client_body: Final = MappingProxyType({**_MISTRAL_CHAT_BODY, "metadata": dict(_VIBE_METADATA)})

    relayed: Final = await _relay_through_pass_through(client_body, target, guardrails_config=None)

    assert relayed == (client_body if forwarded else _MISTRAL_CHAT_BODY)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_mistral_base")
@pytest.mark.parametrize(
    "client_metadata, forwarded_metadata",
    [
        ({**_VIBE_METADATA, "tags": ["team-a"], "trace": {"id": "t1"}, "attempt": 2}, dict(_VIBE_METADATA)),
        ({"tags": ["team-a"]}, None),
    ],
    ids=["mixed-with-strings", "no-strings"],
)
async def test_pass_through_forwards_only_string_metadata_values_to_mistral(
    client_metadata: dict[str, object], forwarded_metadata: dict[str, str] | None
) -> None:
    client_body: Final = MappingProxyType({**_MISTRAL_CHAT_BODY, "metadata": client_metadata})

    relayed: Final = await _relay_through_pass_through(
        client_body, "https://api.mistral.ai/v1/chat/completions", guardrails_config=None
    )

    expected_metadata: Final = {} if forwarded_metadata is None else {"metadata": forwarded_metadata}
    assert relayed == {**_MISTRAL_CHAT_BODY, **expected_metadata}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_mistral_base")
async def test_pass_through_forwards_only_the_client_metadata_beside_a_post_call_guardrail() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name="post-guard", event_hook=GuardrailEventHooks.post_call)
    client_body: Final = MappingProxyType({**_MISTRAL_CHAT_BODY, "metadata": dict(_VIBE_METADATA)})

    with patch.object(litellm, "callbacks", [guardrail]):
        relayed: Final = await _relay_through_pass_through(
            client_body, "https://api.mistral.ai/v1/chat/completions", guardrails_config={"post-guard": {}}
        )

    assert relayed == client_body


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_mistral_base")
async def test_pass_through_keeps_the_mistral_metadata_from_routes_a_guardrail_scans() -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name="pii-guard", default_on=True, event_hook=GuardrailEventHooks.pre_call
    )
    client_body: Final = MappingProxyType({**_MISTRAL_CHAT_BODY, "metadata": dict(_VIBE_METADATA)})

    with patch.object(litellm, "callbacks", [guardrail]):
        relayed: Final = await _relay_through_pass_through(
            client_body, "https://api.mistral.ai/v1/chat/completions", guardrails_config=None
        )

    assert relayed == _MISTRAL_CHAT_BODY


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
async def test_pass_through_warns_without_the_value_when_it_drops_a_refused_user_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": {"user_id": "person@example.com"}})

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        await _relay_through_pass_through(client_body, _ANTHROPIC_MESSAGES, guardrails_config=None)

    assert "Not forwarding metadata.user_id" in caplog.text
    assert "person@example.com" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
async def test_pass_through_drops_metadata_that_is_not_an_object() -> None:
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": "user-1"})

    relayed: Final = await _relay_through_pass_through(client_body, _ANTHROPIC_MESSAGES, guardrails_config=None)

    assert relayed == _MESSAGES_BODY


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_configured_anthropic_base")
async def test_pass_through_custom_body_replaces_the_client_user_id() -> None:
    client_body: Final = MappingProxyType({**_MESSAGES_BODY, "metadata": {"user_id": "user-1"}})

    relayed: Final = await _relay_through_pass_through(
        client_body, _ANTHROPIC_MESSAGES, guardrails_config=None, custom_body=dict(_MESSAGES_BODY)
    )

    assert relayed == _MESSAGES_BODY


_PARTIAL_RELAY_WARNING_MARKER = "ended before upstream body was fully relayed"


@pytest.mark.asyncio
async def test_pass_through_relay_client_disconnect_logs_partial_relay_warning(caplog):
    """
    Regression: when the client disconnects mid-relay (GeneratorExit), the
    proxy log must record that the upstream body was only partially delivered,
    including the route and the byte count that reached the client, while the
    success handler still fires so the partial delivery produces a spend-log
    row. Pre-fix, the finally block fired the success handler silently and a
    partial delivery was indistinguishable from a complete one.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    upstream_chunks = (b'{"custom_id": "a"}\n', b'{"custom_id": "b"}\n')
    upstream_stream = _RecordingUpstreamByteStream(upstream_chunks)
    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=200,
            headers={"content-type": "application/x-jsonl"},
            stream=upstream_stream,
        ),
        timeout=314.0,
    )
    try:
        with ExitStack() as stack:
            _, mock_success_handler = _enter_relay_logging_mocks(stack, {})

            response = await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/messages/batches/b1/results",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=314.0,
            )

            assert isinstance(response, StreamingResponse)
            iterator = response.body_iterator
            first_chunk = await iterator.__anext__()
            assert first_chunk == upstream_chunks[0]

            with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
                await iterator.aclose()

            partial_relay_warnings = [
                record.getMessage()
                for record in caplog.records
                if record.levelno == logging.WARNING and _PARTIAL_RELAY_WARNING_MARKER in record.getMessage()
            ]
            assert len(partial_relay_warnings) == 1
            assert "http://upstream.test/v1/messages/batches/b1/results" in partial_relay_warnings[0]
            assert f"{len(first_chunk)} bytes were sent to the client" in partial_relay_warnings[0]

            assert upstream_stream.closed is True
            mock_success_handler.assert_called_once()
            assert mock_success_handler.call_args.kwargs["response_body"] is None
    finally:
        cleanup()
        await fake_client.aclose()


@pytest.mark.asyncio
async def test_pass_through_relay_full_consumption_logs_no_partial_relay_warning(caplog):
    """
    A fully consumed relay must not be reported as a partial delivery: the
    success handler fires and no partial-relay warning is logged.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    upstream_chunks = (b'{"custom_id": "a"}\n', b'{"custom_id": "b"}\n')
    upstream_stream = _RecordingUpstreamByteStream(upstream_chunks)
    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=200,
            headers={"content-type": "application/x-jsonl"},
            stream=upstream_stream,
        ),
        timeout=315.0,
    )
    try:
        with ExitStack() as stack:
            _, mock_success_handler = _enter_relay_logging_mocks(stack, {})

            response = await pass_through_request(
                request=_relay_client_request(),
                target="http://upstream.test/v1/messages/batches/b1/results",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-relay-test"),
                timeout=315.0,
            )

            assert isinstance(response, StreamingResponse)
            with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
                relayed = [chunk async for chunk in response.body_iterator]

            assert b"".join(relayed) == b"".join(upstream_chunks)
            assert not any(_PARTIAL_RELAY_WARNING_MARKER in record.getMessage() for record in caplog.records)
            mock_success_handler.assert_called_once()
    finally:
        cleanup()
        await fake_client.aclose()


class _StandardLoggingPayloadRecorder(CustomLogger):
    """Stands in for a real logging integration so the assertions run against
    the StandardLoggingPayload that spend tracking consumes, not an internal."""

    def __init__(self):
        super().__init__()
        self.payloads = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.payloads.append(kwargs.get("standard_logging_object"))


@contextmanager
def _recording_success_callback():
    import litellm

    recorder = _StandardLoggingPayloadRecorder()
    original = litellm._async_success_callback
    litellm._async_success_callback = [*original, recorder]
    try:
        yield recorder
    finally:
        litellm._async_success_callback = original


def _enter_upstream_usage_mocks(stack, parsed_body):
    """Same seams as _enter_relay_logging_mocks, but leaves the real
    pass-through success handler in place and captures the coroutines the
    logging worker would have run so the test can await them."""
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    mock_proxy_logging = stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj"))
    mock_proxy_logging.pre_call_hook = AsyncMock(return_value=parsed_body)
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value=None)
    mock_proxy_logging.get_proxy_hook = MagicMock(return_value=None)

    enqueued = []
    stack.enter_context(
        patch.object(
            GLOBAL_LOGGING_WORKER,
            "ensure_initialized_and_enqueue",
            new=MagicMock(side_effect=lambda async_coroutine: enqueued.append(async_coroutine)),
        )
    )
    return mock_proxy_logging, enqueued


async def _run_upstream_reporting_passthrough(
    upstream_headers: Mapping[str, str],
    status_code: int = 200,
    cost_per_request: float | None = None,
    request_headers: Mapping[str, str] | None = None,
    request_body: Mapping[str, object] | None = None,
) -> tuple[list[object], MagicMock]:
    """Drive a generic pass-through against an upstream that reports its own
    cost/usage. Returns (recorded standard logging payloads, proxy logging mock)."""
    from litellm.proxy._types import UserAPIKeyAuth

    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=status_code,
            headers={"content-type": "application/json", **upstream_headers},
            stream=_RecordingUpstreamByteStream((b'{"answer": "ok"}',)),
        ),
        timeout=None,
    )
    try:
        with ExitStack() as stack:
            mock_proxy_logging, enqueued = _enter_upstream_usage_mocks(stack, dict(request_body or {}))
            with _recording_success_callback() as recorder:
                await pass_through_request(
                    request=_relay_client_request(method="POST", headers=request_headers),
                    target="http://internal-api.test/v1/summarize",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-upstream-usage", team_id="team-fil"),
                    custom_body=dict(request_body) if request_body else None,
                    cost_per_request=cost_per_request,
                )
                for coroutine in enqueued:
                    await coroutine
        return recorder.payloads, mock_proxy_logging
    finally:
        cleanup()
        await fake_client.aclose()


@pytest.mark.asyncio
async def test_pass_through_logging_uses_trace_header_and_generates_without_one() -> None:
    trace_id: Final[str] = "4bf92f3577b34da6a3ce929d0e0e4736"
    trace_payloads, _ = await _run_upstream_reporting_passthrough(
        upstream_headers=MappingProxyType({}),
        request_headers=MappingProxyType({"x-litellm-trace-id": trace_id}),
    )
    logged_trace_id: Final[str] = cast(types_utils.StandardLoggingPayload, trace_payloads[0])["trace_id"]
    assert logged_trace_id == trace_id

    generated_payloads, _ = await _run_upstream_reporting_passthrough(upstream_headers=MappingProxyType({}))
    generated_trace_id: Final[str] = cast(types_utils.StandardLoggingPayload, generated_payloads[0])["trace_id"]
    assert str(UUID(generated_trace_id)) == generated_trace_id
    assert generated_trace_id != trace_id


@pytest.mark.asyncio
async def test_passthrough_records_cost_and_tokens_reported_by_upstream():
    """
    A pass-through target that prices the request itself reports the totals in
    x-litellm-response-cost / x-litellm-total-tokens. LiteLLM must record those
    values verbatim; before this, a generic pass-through always logged 0 spend
    and 0 tokens because there was nothing in the body to price.
    """
    payloads, _ = await _run_upstream_reporting_passthrough(
        {
            "x-litellm-response-cost": "0.000415",
            "x-litellm-total-tokens": "1874",
        }
    )

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.000415
    assert payloads[0]["total_tokens"] == 1874


@pytest.mark.asyncio
async def test_passthrough_records_zero_when_upstream_reports_zero():
    payloads, _ = await _run_upstream_reporting_passthrough(
        {"x-litellm-response-cost": "0", "x-litellm-total-tokens": "0"}
    )

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.0
    assert payloads[0]["total_tokens"] == 0


@pytest.mark.asyncio
async def test_passthrough_records_zero_when_upstream_reports_nothing():
    payloads, _ = await _run_upstream_reporting_passthrough({})

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.0
    assert payloads[0]["total_tokens"] == 0


@pytest.mark.asyncio
async def test_passthrough_records_upstream_reported_cost_on_error_response():
    """
    An upstream that already burned tokens before failing still reports them on
    the error response, so the spend must land on the failure row rather than
    being dropped because the status code was >= 400.
    """
    import litellm

    _, mock_proxy_logging = await _run_upstream_reporting_passthrough(
        {
            "x-litellm-response-cost": "0.00021",
            "x-litellm-total-tokens": "930",
        },
        status_code=500,
    )

    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()
    request_data = mock_proxy_logging.post_call_failure_hook.await_args.kwargs["request_data"]
    assert request_data["response_cost"] == 0.00021
    assert request_data["combined_usage_object"] == litellm.Usage(total_tokens=930)


@pytest.mark.asyncio
async def test_passthrough_error_response_without_usage_headers_records_no_spend():
    _, mock_proxy_logging = await _run_upstream_reporting_passthrough({}, status_code=500)

    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()
    request_data = mock_proxy_logging.post_call_failure_hook.await_args.kwargs["request_data"]
    assert "combined_usage_object" not in request_data


_UPSTREAM_SUMMARIZER_HEADERS: Final = MappingProxyType(
    {
        "x-litellm-response-cost": "0.0123",
        "x-litellm-total-tokens": "4210",
        "x-litellm-upstream-model": "support-summarizer",
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("request_body", [None, {"model": "gpt-4o"}], ids=["no_body_model", "body_model"])
async def test_passthrough_records_model_reported_by_upstream(request_body: Mapping[str, object] | None):
    """A product endpoint takes no `model`, so without the header its spend lands
    under `unknown`. The upstream's name wins over a body `model` too, and the
    reported cost is kept even though the name is not in the price map."""
    payloads, _ = await _run_upstream_reporting_passthrough(_UPSTREAM_SUMMARIZER_HEADERS, request_body=request_body)

    assert len(payloads) == 1
    logged: Final = cast(types_utils.StandardLoggingPayload, payloads[0])
    assert (logged["model"], logged["response_cost"], logged["total_tokens"]) == (
        "support-summarizer",
        0.0123,
        4210,
    ), logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_body", "expected_model"),
    [(None, "unknown"), ({"model": "gpt-4o"}, "gpt-4o")],
    ids=["no_body_model", "body_model"],
)
async def test_passthrough_without_model_header_keeps_request_model(
    request_body: Mapping[str, object] | None, expected_model: str
):
    payloads, _ = await _run_upstream_reporting_passthrough(
        {"x-litellm-response-cost": "0.0123", "x-litellm-total-tokens": "4210"}, request_body=request_body
    )

    assert len(payloads) == 1
    assert cast(types_utils.StandardLoggingPayload, payloads[0])["model"] == expected_model, payloads[0]


@pytest.mark.asyncio
async def test_passthrough_records_upstream_reported_model_on_error_response():
    import litellm

    _, mock_proxy_logging = await _run_upstream_reporting_passthrough(
        _UPSTREAM_SUMMARIZER_HEADERS, status_code=500, request_body={"model": "gpt-4o"}
    )

    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()
    request_data: Final = mock_proxy_logging.post_call_failure_hook.await_args.kwargs["request_data"]
    assert (request_data["model"], request_data["response_cost"], request_data["combined_usage_object"]) == (
        "support-summarizer",
        0.0123,
        litellm.Usage(total_tokens=4210),
    ), request_data


@pytest.mark.asyncio
async def test_streaming_passthrough_records_cost_tokens_and_model_reported_by_upstream():
    """
    The totals and model name are reported in the response headers, which are
    known before the first byte of the stream, so a streamed pass-through must
    record the same spend and model a buffered one does.
    """
    from fastapi.responses import StreamingResponse

    from litellm.proxy._types import UserAPIKeyAuth

    fake_client, cleanup = _inject_fake_passthrough_client(
        _FakeUpstreamTransport(
            status_code=200,
            headers={
                "content-type": "text/event-stream",
                "x-litellm-response-cost": "0.00312",
                "x-litellm-total-tokens": "4021",
                "x-litellm-upstream-model": "support-summarizer",
            },
            stream=_RecordingUpstreamByteStream((b'data: {"delta": "hi"}\n\n',)),
        ),
        timeout=None,
    )
    try:
        with ExitStack() as stack:
            _, enqueued = _enter_upstream_usage_mocks(stack, {})
            with _recording_success_callback() as recorder:
                response = await pass_through_request(
                    request=_relay_client_request(method="POST"),
                    target="http://internal-api.test/v1/summarize",
                    custom_headers={},
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-upstream-usage", team_id="team-fil"),
                )
                assert isinstance(response, StreamingResponse)
                assert [chunk async for chunk in response.body_iterator] == [b'data: {"delta": "hi"}\n\n']
                for coroutine in enqueued:
                    await coroutine
    finally:
        cleanup()
        await fake_client.aclose()

    assert len(recorder.payloads) == 1
    assert recorder.payloads[0]["response_cost"] == 0.00312
    assert recorder.payloads[0]["total_tokens"] == 4021
    assert recorder.payloads[0]["model"] == "support-summarizer"


@pytest.mark.asyncio
async def test_upstream_reported_cost_survives_default_cost_per_request():
    """
    PassThroughGenericEndpoint.cost_per_request defaults to 0.0, so every
    config-defined endpoint forwards a 0.0 flat cost even when the operator
    never configured one. That flat estimate must not overwrite the real cost
    the upstream reported for the request.
    """
    payloads, _ = await _run_upstream_reporting_passthrough(
        {
            "x-litellm-response-cost": "0.000415",
            "x-litellm-total-tokens": "1874",
        },
        cost_per_request=0.0,
    )

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.000415


@pytest.mark.asyncio
async def test_configured_cost_per_request_still_applies_without_usage_headers():
    payloads, _ = await _run_upstream_reporting_passthrough({}, cost_per_request=0.25)

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.25


@pytest.mark.asyncio
async def test_unusable_upstream_cost_records_zero_not_the_flat_estimate():
    """
    A target that speaks this contract owns the cost for the request. When the
    value it sends is unusable the contract records 0, rather than falling back
    to a flat cost_per_request the upstream just contradicted.
    """
    payloads, _ = await _run_upstream_reporting_passthrough(
        {"x-litellm-response-cost": "not-a-number", "x-litellm-total-tokens": "1874"},
        cost_per_request=0.05,
    )

    assert len(payloads) == 1
    assert payloads[0]["response_cost"] == 0.0
    assert payloads[0]["total_tokens"] == 1874


class FakeUpstreamWebSocket:
    """Serves the given frames in order, then closes normally, the way a real websockets connection does"""

    def __init__(self, *frames: str | bytes):
        self._frames = iter(frames)
        self.close = AsyncMock()
        self.send = AsyncMock()

    async def recv(self, decode: bool | None = None):
        from websockets.exceptions import ConnectionClosedOK
        from websockets.frames import Close

        frame = next(self._frames, None)
        if frame is None:
            raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=Close(1000, ""), rcvd_then_sent=True)
        return frame


class FakeUpstreamConnect:
    def __init__(self, upstream_ws: FakeUpstreamWebSocket):
        self._upstream_ws = upstream_ws

    async def __aenter__(self):
        return self._upstream_ws

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_websocket_passthrough_forwards_non_ascii_first_frame():
    from starlette.websockets import WebSocketState

    first_frame = json.dumps(
        {"type": "session.created", "session": {"instructions": "Hablas español, ¿sí?"}},
        ensure_ascii=False,
    )
    upstream_ws = FakeUpstreamWebSocket(first_frame)

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock()
    websocket.send_bytes = AsyncMock()
    websocket.close = AsyncMock()
    websocket.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
    websocket.headers = {}
    websocket.client_state = WebSocketState.CONNECTED

    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
            return_value=FakeUpstreamConnect(upstream_ws),
        ),
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as mock_worker,
    ):
        mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
        mock_proxy_logging.post_call_success_hook = AsyncMock()
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_proxy_logging.arelease_responses_websocket_slot = AsyncMock()
        mock_worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: async_coroutine.close()
        )
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://api.openai.com/v1/realtime?model=gpt-realtime",
            custom_headers={"Authorization": "Bearer sk-test"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/openai/v1/realtime",
            accept_websocket=True,
        )

    websocket.send_text.assert_awaited_once()
    forwarded = json.loads(websocket.send_text.await_args.args[0])
    assert forwarded["session"]["instructions"] == "Hablas español, ¿sí?"
    assert all(call.kwargs.get("code") != 1011 for call in websocket.close.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(("key_team", "runs"), [("team-a", True), ("team-b", False), (None, False)])
async def test_websocket_passthrough_team_guardrail_follows_the_key_team(key_team, runs):
    from starlette.websockets import WebSocketState

    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    guardrail = CustomGuardrail(
        guardrail_name="team-guard",
        event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
        default_on=True,
    )
    guardrail.team_id = "team-a"
    decisions = []

    def _pre_call(*, user_api_key_dict, data, call_type, endpoint_type=None):
        decisions.append(guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call))
        return data

    def _post_call(*, data, user_api_key_dict, response):
        decisions.append(guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call))

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock()
    websocket.close = AsyncMock()
    websocket.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
    websocket.headers = {}
    websocket.client_state = WebSocketState.CONNECTED

    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
            return_value=FakeUpstreamConnect(FakeUpstreamWebSocket("{}")),
        ),
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as mock_worker,
    ):
        mock_proxy_logging.arelease_responses_websocket_slot = AsyncMock()
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=_pre_call)
        mock_proxy_logging.post_call_success_hook = AsyncMock(side_effect=_post_call)
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: async_coroutine.close()
        )
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://api.openai.com/v1/realtime?model=gpt-realtime",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(team_id=key_team),
            forward_headers=False,
            endpoint="/openai/v1/realtime",
            accept_websocket=True,
        )

    assert decisions == [runs, runs]


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_headers", [True, False])
@pytest.mark.parametrize("span_source", ["auth_parent_span", "ambient_span"])
async def test_websocket_passthrough_propagates_active_trace_context(
    monkeypatch, forward_headers: bool, span_source: str
):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from starlette.websockets import WebSocketState

    captured: dict[str, dict[str, str]] = {}
    upstream_ws = FakeUpstreamWebSocket("{}")

    def fake_connect(target, additional_headers):
        captured["headers"] = additional_headers
        return FakeUpstreamConnect(upstream_ws)

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock()
    websocket.send_bytes = AsyncMock()
    websocket.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
    websocket.close = AsyncMock()
    websocket.headers = {"authorization": "Bearer client"}
    websocket.client_state = WebSocketState.CONNECTED
    websocket.application_state = WebSocketState.CONNECTED
    tracer = TracerProvider().get_tracer("test")

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
    mock_proxy_logging.post_call_success_hook = AsyncMock()
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.arelease_responses_websocket_slot = AsyncMock()
    mock_worker = MagicMock()
    mock_worker.ensure_initialized_and_enqueue = MagicMock(side_effect=lambda async_coroutine: async_coroutine.close())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
        fake_connect,
    )
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER",
        mock_worker,
    )
    with ExitStack() as stack:
        if span_source == "auth_parent_span":
            span = tracer.start_span("litellm_request")
            stack.callback(span.end)
            user_api_key_dict = UserAPIKeyAuth(parent_otel_span=span)
        else:
            span = stack.enter_context(tracer.start_as_current_span("websocket_passthrough"))
            user_api_key_dict = UserAPIKeyAuth()
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://upstream.example.test/v1/realtime",
            custom_headers={},
            user_api_key_dict=user_api_key_dict,
            forward_headers=forward_headers,
            endpoint="/realtime",
            accept_websocket=True,
        )

    propagated = get_current_span(TraceContextTextMapPropagator().extract(captured["headers"]))
    assert propagated.get_span_context().trace_id == span.get_span_context().trace_id
    assert propagated.get_span_context().span_id == span.get_span_context().span_id
    assert "authorization" not in captured["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_header", "iap_authenticated"), [(None, False), ("X-Goog-User-Project", False), (None, True)]
)
async def test_websocket_passthrough_never_forwards_caller_credentials_upstream(
    monkeypatch, configured_header, iap_authenticated
):
    from starlette.websockets import WebSocketState

    if configured_header is not None:
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.general_settings", {"litellm_key_header_name": configured_header}
        )
    captured: dict[str, dict[str, str]] = {}
    upstream_ws = FakeUpstreamWebSocket("{}")

    def fake_connect(target, additional_headers):
        captured["headers"] = additional_headers
        return FakeUpstreamConnect(upstream_ws)

    websocket = MagicMock()
    project = uuid.uuid4().hex if iap_authenticated else "caller-project"
    if iap_authenticated:
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", project)
    websocket.state.iap_authenticated = iap_authenticated
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock()
    websocket.send_bytes = AsyncMock()
    websocket.receive = AsyncMock(return_value={"type": "websocket.disconnect"})
    websocket.close = AsyncMock()
    websocket.headers = {
        "authorization": "Bearer sk-caller-virtual-key",
        "api-key": "sk-caller-virtual-key",
        "x-api-key": "sk-caller-virtual-key",
        "x-goog-api-key": "sk-caller-virtual-key",
        "x-goog-user-project": project,
    }
    websocket.client_state = WebSocketState.CONNECTED
    websocket.application_state = WebSocketState.CONNECTED

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
    mock_proxy_logging.post_call_success_hook = AsyncMock()
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.arelease_responses_websocket_slot = AsyncMock()
    mock_worker = MagicMock()
    mock_worker.ensure_initialized_and_enqueue = MagicMock(side_effect=lambda async_coroutine: async_coroutine.close())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
        fake_connect,
    )
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER",
        mock_worker,
    )
    await websocket_passthrough_request(
        websocket=websocket,
        target="wss://upstream.example.test/v1/realtime",
        custom_headers={
            "Authorization": "Bearer upstream-admin-secret",
            "x-api-key": "upstream-admin-key",
        },
        user_api_key_dict=UserAPIKeyAuth(),
        forward_headers=True,
        endpoint="/realtime",
        accept_websocket=True,
    )

    assert all("sk-caller-virtual-key" not in value for value in captured["headers"].values())
    assert captured["headers"]["Authorization"] == "Bearer upstream-admin-secret"
    assert captured["headers"]["x-api-key"] == "upstream-admin-key"
    if configured_header is None and not iap_authenticated:
        assert captured["headers"]["x-goog-user-project"] == "caller-project"
    else:
        assert "x-goog-user-project" not in captured["headers"]


class ClosingUpstreamWebSocket:
    def __init__(self, close_exc: Exception):
        self._close_exc = close_exc
        self.close = AsyncMock()
        self.send = AsyncMock()

    async def recv(self, decode: bool = True):
        raise self._close_exc

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class RecordingUpstreamWebSocket:
    def __init__(self):
        self.close = AsyncMock()
        self.send = AsyncMock()

    async def recv(self, decode: bool = True):
        await asyncio.Event().wait()

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class ClosableUpstreamWebSocket:
    """An upstream whose ``recv`` ends when ``close`` does, and whose close keeps yielding after that.

    A real close handshake outlives the ``recv`` it unblocks, so the reader task finishes while the closing
    task is still suspended. That is the interleaving that leaves a refusal stranded in a cancelled task
    """

    CLOSE_HANDSHAKE_YIELDS = 5

    def __init__(self) -> None:
        self._closing = asyncio.Event()
        self.send = AsyncMock()
        self.close = AsyncMock(side_effect=self._close)

    async def _close(self) -> None:
        self._closing.set()
        for _ in range(self.CLOSE_HANDSHAKE_YIELDS):
            await asyncio.sleep(0)

    async def recv(self, decode: bool = True) -> str:
        from websockets.exceptions import ConnectionClosedOK
        from websockets.frames import Close

        await self._closing.wait()
        raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=Close(1000, ""), rcvd_then_sent=True)

    def __aiter__(self) -> "ClosableUpstreamWebSocket":
        return self

    async def __anext__(self) -> str:
        raise StopAsyncIteration


def _client_websocket(receive):
    from starlette.websockets import WebSocketState

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock()
    websocket.send_bytes = AsyncMock()
    websocket.receive = receive
    websocket.headers = {}
    websocket.client_state = WebSocketState.CONNECTED
    websocket.application_state = WebSocketState.CONNECTED

    def _mark_closed(*args, **kwargs):
        websocket.application_state = WebSocketState.DISCONNECTED

    websocket.close = AsyncMock(side_effect=_mark_closed)
    return websocket


@contextmanager
def _patched_websocket_passthrough_environment(upstream_ws):
    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
            return_value=FakeUpstreamConnect(upstream_ws),
        ),
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as mock_worker,
    ):
        mock_proxy_logging.pre_call_hook = AsyncMock(return_value={})
        mock_proxy_logging.post_call_success_hook = AsyncMock()
        mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging.arelease_responses_websocket_slot = AsyncMock()
        mock_worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: async_coroutine.close()
        )
        yield SimpleNamespace(proxy_logging=mock_proxy_logging, logging_worker=mock_worker)


async def _pending_receive():
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_websocket_pass_through_pre_call_hook_sees_the_real_request(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", f"sk-{uuid.uuid4().hex}")
    virtual_key: Final = f"sk-{uuid.uuid4().hex}"
    websocket: Final = _client_websocket(AsyncMock(return_value={"type": "websocket.disconnect"}))
    websocket.url = URL("ws://proxy.test/openai/v1/realtime?model=gpt-realtime")
    websocket.query_params = QueryParams("model=gpt-realtime")
    websocket.headers = Headers(
        {
            "x-moderate-images": "yes",
            "authorization": f"Bearer {virtual_key}",
            "x-pass-openai-key": "upstream-only-secret",
            "sec-websocket-protocol": f"realtime, openai-insecure-api-key.{virtual_key}",
        }
    )

    with _patched_websocket_passthrough_environment(FakeUpstreamWebSocket()) as environment:
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://api.openai.com/v1/realtime?model=gpt-realtime",
            custom_headers={"Authorization": f"Bearer {uuid.uuid4().hex}"},
            user_api_key_dict=UserAPIKeyAuth(api_key=virtual_key),
            forward_headers=False,
            endpoint="/openai/v1/realtime",
            accept_websocket=True,
        )

    hook_context: Final = environment.proxy_logging.pre_call_hook.call_args.kwargs["data"]["proxy_server_request"]
    assert hook_context["url"] == "ws://proxy.test/openai/v1/realtime?model=***REDACTED***"
    assert hook_context["method"] == "GET"
    assert hook_context["headers"]["x-moderate-images"] == "yes"
    assert hook_context["headers"]["sec-websocket-protocol"].startswith("realtime, ")
    assert virtual_key not in json.dumps(hook_context)
    assert "upstream-only-secret" not in json.dumps(hook_context)
    session_end_data: Final = environment.proxy_logging.post_call_success_hook.call_args.kwargs["data"]
    assert session_end_data["proxy_server_request"] == hook_context


@pytest.mark.asyncio
async def test_websocket_passthrough_relays_upstream_policy_close_to_client():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    upstream_reason = "Publisher Model `projects/p/locations/global/publishers/google/models/nope` was not found"
    upstream_ws = ClosingUpstreamWebSocket(
        ConnectionClosedError(
            rcvd=Close(1008, upstream_reason),
            sent=Close(1008, ""),
            rcvd_then_sent=True,
        )
    )
    websocket = _client_websocket(_pending_receive)

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    websocket.close.assert_awaited_once_with(code=1008, reason=upstream_reason)


@pytest.mark.asyncio
async def test_websocket_passthrough_relays_as_much_of_a_long_upstream_close_reason_as_fits() -> None:
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    upstream_reason: Final = (
        "Quota exceeded for concurrent_sessions. Request more quota for aiplatform.googleapis.com "
        "BidiGenerateContent sessions in us-central1 from the Google Cloud console quotas page"
    )
    upstream_ws: Final = ClosingUpstreamWebSocket(
        ConnectionClosedError(rcvd=Close(1011, upstream_reason), sent=Close(1011, ""), rcvd_then_sent=True)
    )
    websocket: Final = _client_websocket(_pending_receive)

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    relayed_reason: Final = websocket.close.await_args.kwargs["reason"]
    assert upstream_reason.startswith(relayed_reason)
    assert len(relayed_reason.encode("utf-8")) == WEBSOCKET_CLOSE_REASON_MAX_BYTES


@pytest.mark.asyncio
async def test_websocket_passthrough_keeps_normal_upstream_close_normal():
    from websockets.exceptions import ConnectionClosedOK
    from websockets.frames import Close

    upstream_ws = ClosingUpstreamWebSocket(
        ConnectionClosedOK(rcvd=Close(1000, ""), sent=Close(1000, ""), rcvd_then_sent=True)
    )
    websocket = _client_websocket(_pending_receive)

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    websocket.close.assert_awaited_once_with()


async def _run_setup_rewrite_passthrough(setup_model: str, llm_router, keeps_caller_resource_path: bool = False) -> str:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_setup_model_rewriter,
    )

    upstream_ws = RecordingUpstreamWebSocket()
    setup_frame = json.dumps({"setup": {"model": setup_model, "generationConfig": {"responseModalities": ["TEXT"]}}})
    websocket = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "text": setup_frame},
                {"type": "websocket.disconnect"},
            ]
        )
    )

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
            setup_model_rewriter=_build_vertex_live_setup_model_rewriter(
                vertex_project="proj-db",
                vertex_location="global",
                configured_location="global",
                llm_router=llm_router,
                keeps_caller_resource_path=keeps_caller_resource_path,
            ),
        )

    upstream_ws.send.assert_awaited_once()
    return upstream_ws.send.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup_model",
    ["gemini-live-2.5-flash", "publishers/google/models/gemini-live-2.5-flash"],
)
async def test_websocket_passthrough_rewrites_setup_model_to_full_resource(setup_model):
    sent_frame = await _run_setup_rewrite_passthrough(setup_model, llm_router=None)

    sent_setup = json.loads(sent_frame)["setup"]
    assert sent_setup["model"] == "projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"
    assert sent_setup["generationConfig"] == {"responseModalities": ["TEXT"]}


@pytest.mark.asyncio
async def test_websocket_passthrough_rewrites_gateway_alias_setup_model():
    llm_router = litellm.Router(
        model_list=[
            {
                "model_name": "gemini-live",
                "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"},
            }
        ]
    )

    sent_frame = await _run_setup_rewrite_passthrough("gemini-live", llm_router=llm_router)

    sent_setup = json.loads(sent_frame)["setup"]
    assert sent_setup["model"] == "projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"


VERTEX_LIVE_TARGET = "wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"


VERTEX_LIVE_GROUP = "gemini-live-2.5-flash-native-audio"

VERTEX_LIVE_ALIAS_GROUP = "gemini-live-native-audio"

VERTEX_LIVE_GROUP_ADDRESSINGS = (
    "{model}",
    "models/{model}",
    "vertex_ai/{model}",
    "publishers/google/models/{model}",
)

VERTEX_LIVE_FULL_PATH = "projects/proj-db/locations/global/publishers/google/models/{model}"

VERTEX_LIVE_CLIENT_ADDRESSINGS = (*VERTEX_LIVE_GROUP_ADDRESSINGS, VERTEX_LIVE_FULL_PATH)


def _vertex_live_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "gemini-live-2.5-flash",
                "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"},
            },
            {
                "model_name": VERTEX_LIVE_GROUP,
                "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"},
            },
            {
                "model_name": VERTEX_LIVE_ALIAS_GROUP,
                "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"},
            },
            {
                "model_name": "gemini-3-pro-live",
                "litellm_params": {"model": "vertex_ai/gemini-3-pro-live"},
            },
        ]
    )


def _reauthorized_as(valid_token: UserAPIKeyAuth) -> Callable[[str], Awaitable[UserAPIKeyAuth]]:
    async def authorize_model(model: str) -> UserAPIKeyAuth:
        return valid_token

    return authorize_model


_GEMINI_LIVE_DAILY_BUDGET: Final = MappingProxyType(
    {"gemini-live-2.5-flash": MappingProxyType({"budget_limit": 1.0, "time_period": "1d"})}
)


def _customer_hierarchy_allowing(allowed_models: tuple[str, ...] | None) -> CustomerHierarchyAuth:
    return CustomerHierarchyAuth(
        customer_org_id="customer-org-1",
        scopes=(CustomerScopeAuth(key="customer_org", entity_id="customer-org-1", allowed_models=allowed_models),),
    )


async def _run_vertex_live_gated_passthrough(
    client_frames: Sequence[Mapping[str, str | bytes]],
    valid_token: UserAPIKeyAuth,
    llm_router: litellm.Router | None = None,
    authorize_model: Callable[[str], Awaitable[UserAPIKeyAuth]] | None = None,
) -> tuple[MagicMock, RecordingUpstreamWebSocket]:
    """Drive /vertex_ai/live with the real frame gate, returning the client and upstream sockets"""
    upstream_ws: Final = RecordingUpstreamWebSocket()
    websocket, _ = await _run_vertex_live_gated_session(
        _client_websocket(AsyncMock(side_effect=[*client_frames, {"type": "websocket.disconnect"}])),
        upstream_ws,
        valid_token,
        llm_router or _vertex_live_router(),
        authorize_model,
    )
    return websocket, upstream_ws


async def _run_vertex_live_gated_session(
    websocket: MagicMock,
    upstream_ws: "RecordingUpstreamWebSocket | ScriptedFramesUpstreamWebSocket",
    valid_token: UserAPIKeyAuth,
    llm_router: litellm.Router,
    authorize_model: Callable[[str], Awaitable[UserAPIKeyAuth]] | None = None,
) -> tuple[MagicMock, SimpleNamespace]:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_client_frame_gate,
        _build_vertex_live_setup_model_rewriter,
    )

    with (
        _patched_websocket_passthrough_environment(upstream_ws) as environment,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target=VERTEX_LIVE_TARGET,
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=valid_token,
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
            setup_model_rewriter=_build_vertex_live_setup_model_rewriter(
                vertex_project="proj-db",
                vertex_location="global",
                configured_location="global",
                llm_router=llm_router,
                keeps_caller_resource_path=False,
            ),
            client_frame_gate=_build_vertex_live_client_frame_gate(
                llm_router=llm_router,
                authorize_model=authorize_model or _reauthorized_as(valid_token),
            ),
        )

    return websocket, SimpleNamespace(**vars(environment), success_handler=success_handler)


def _setup_frame(model: str) -> dict[str, str]:
    return {
        "type": "websocket.receive",
        "text": json.dumps({"setup": {"model": model, "generationConfig": {"responseModalities": ["TEXT"]}}}),
    }


def _policy_close_reason(websocket: MagicMock) -> str | None:
    return next(
        (call.kwargs.get("reason") for call in websocket.close.await_args_list if call.kwargs.get("code") == 1008),
        None,
    )


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_naming_a_model_the_key_cannot_call_is_refused() -> None:
    """
    ?model= is optional on this route, so a key that names an unlisted model only in the setup frame used to
    reach Vertex with the gateway's own service-account credentials
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("totally-unlisted-model-abc")],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "totally-unlisted-model-abc" in reason
    assert reason.endswith(".")
    upstream_ws.close.assert_awaited()


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_naming_a_permitted_model_still_reaches_vertex() -> None:
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("gemini-live-2.5-flash")],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_awaited_once()
    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"] == "projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_from_an_unrestricted_key_still_reaches_vertex() -> None:
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("gemini-3-pro-live")],
        UserAPIKeyAuth(token="hashed", models=[]),
    )

    upstream_ws.send.assert_awaited_once()
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_is_checked_against_the_team_for_an_all_team_models_key() -> None:
    """
    ``all-team-models`` skips the key allowlist, so the team's own restriction is the only thing left to apply
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("gemini-3-pro-live")],
        UserAPIKeyAuth(
            token="hashed",
            models=["all-team-models"],
            team_id="team-1",
            team_models=["gemini-live-2.5-flash"],
        ),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-16-le", "utf-32-be"])
async def test_vertex_live_setup_frame_is_gated_when_it_arrives_as_binary(encoding: str) -> None:
    """A client that sends its setup frame as bytes, in any encoding ``json.loads`` decodes, must not skip the check
    the text path applies"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [
            {
                "type": "websocket.receive",
                "bytes": json.dumps({"setup": {"model": "totally-unlisted-model-abc"}}).encode(encoding),
            }
        ],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
async def test_vertex_live_binary_setup_frame_reaches_vertex_as_the_model_the_gate_authorized() -> None:
    binary_setup: Final = json.dumps({"setup": {"model": f"publishers/google/models/{VERTEX_LIVE_ALIAS_GROUP}"}})
    _, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "bytes": binary_setup.encode()}],
        UserAPIKeyAuth(token="hashed", models=[VERTEX_LIVE_ALIAS_GROUP]),
    )

    sent_frame: Final = upstream_ws.send.await_args.args[0]
    assert isinstance(sent_frame, bytes)
    assert json.loads(sent_frame)["setup"]["model"] == VERTEX_LIVE_FULL_PATH.format(model=VERTEX_LIVE_GROUP)


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_with_an_escaped_key_is_still_gated() -> None:
    """Large audio frames skip the parse on a substring test, so a JSON-escaped key must not slip past it"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": '{"\\u0073etup": {"model": "totally-unlisted-model-abc"}}'}],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_kind", ["text", "bytes"])
@pytest.mark.parametrize(
    "lenient_setup",
    [
        '{"setup": {"model": "totally-unlisted-model-abc",},}',
        "{'setup': {'model': 'totally-unlisted-model-abc'}}",
        '{setup: {model: "totally-unlisted-model-abc"}}',
    ],
)
async def test_vertex_live_setup_frame_only_vertex_can_parse_is_refused(lenient_setup: str, frame_kind: str) -> None:
    """Vertex reads trailing commas, single quotes and bare keys, which strict JSON refuses to parse"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [
            {
                "type": "websocket.receive",
                frame_kind: lenient_setup if frame_kind == "text" else lenient_setup.encode(),
            }
        ],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_nested_too_deep_to_parse_is_refused() -> None:
    nested_setup: Final = '{"setup": ' + "[" * 100_000 + "]" * 100_000 + "}"
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": nested_setup}],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lenient_setup",
    [
        '{"setup": {"model": "gemini-3-pro-live",},}',
        "{'setup': {'model': 'gemini-3-pro-live'}}",
        '{setup: {model: "gemini-3-pro-live"}}',
    ],
)
@pytest.mark.parametrize(
    "unrestricted_token",
    [
        UserAPIKeyAuth(token="hashed", models=[]),
        UserAPIKeyAuth(token="hashed", models=[], customer_hierarchy=_customer_hierarchy_allowing(None)),
        UserAPIKeyAuth(
            token="hashed", models=[], customer_hierarchy=_customer_hierarchy_allowing(("all-proxy-models",))
        ),
    ],
    ids=["key", "customer-without-model-list", "customer-all-proxy-models"],
)
async def test_vertex_live_setup_frame_only_vertex_can_parse_still_reaches_vertex_for_an_unrestricted_key(
    lenient_setup: str, unrestricted_token: UserAPIKeyAuth
) -> None:
    """A key that may call any model loses nothing the proxy cannot read, so its lenient frames still go through"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": lenient_setup}],
        unrestricted_token,
    )

    upstream_ws.send.assert_awaited_once()
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repeated_key_setup",
    [
        '{"setup": {"model": "gemini-3-pro-live", "model": null}}',
        '{"setup": {"model": "gemini-3-pro-live"}, "setup": null}',
    ],
)
async def test_vertex_live_setup_frame_repeating_a_key_as_null_is_refused(repeated_key_setup: str) -> None:
    """
    Vertex keeps the first of two keys when the second is null, while ``json.loads`` keeps the last, so the
    proxy would read no model where Vertex runs the first one
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": repeated_key_setup}],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limited_token",
    [
        UserAPIKeyAuth(token="hashed", models=["litellm-*"]),
        UserAPIKeyAuth(token="hashed", models=["vertex_ai/gemini-*"]),
        UserAPIKeyAuth(token="hashed", models=[], team_id="team-1", team_models=["gemini-live-2.5-flash"]),
        UserAPIKeyAuth(token="hashed", models=[], agent_id="agent-1"),
        UserAPIKeyAuth(token="hashed", models=[], end_user_id="end-user-1"),
        UserAPIKeyAuth(
            token="hashed", models=[], customer_hierarchy=_customer_hierarchy_allowing(("gemini-live-2.5-flash",))
        ),
        UserAPIKeyAuth(token="hashed", models=[], customer_hierarchy=_customer_hierarchy_allowing(("all-team-models",))),
        UserAPIKeyAuth(token="hashed", models=[], model_max_budget=_GEMINI_LIVE_DAILY_BUDGET),
        UserAPIKeyAuth(token="hashed", models=[], user_id="user-1", user_model_max_budget=_GEMINI_LIVE_DAILY_BUDGET),
        UserAPIKeyAuth(token="hashed", models=[], team_id="team-1", team_model_max_budget=_GEMINI_LIVE_DAILY_BUDGET),
        UserAPIKeyAuth(
            token="hashed",
            models=[],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget=_GEMINI_LIVE_DAILY_BUDGET,
        ),
    ],
    ids=[
        "litellm-wildcard",
        "vertex-wildcard",
        "team",
        "agent",
        "end-user",
        "customer",
        "customer-all-team-models",
        "key-model-budget",
        "user-model-budget",
        "team-model-budget",
        "team-member-model-budget",
    ],
)
async def test_vertex_live_setup_frame_only_vertex_can_parse_is_refused_for_any_limited_caller(limited_token: UserAPIKeyAuth) -> None:
    """A wildcard can match any name the proxy might test the caller with, so only a caller with no model limit
    anywhere may send a frame the proxy cannot read"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [
            {
                "type": "websocket.receive",
                "text": "{'setup': {'model': '"
                + VERTEX_LIVE_FULL_PATH.format(model="gemini-3-pro-live")
                + "',},}",
            }
        ],
        limited_token,
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


_LENIENT_FULL_PATH_SETUP: Final = (
    "{'setup': {'model': '" + VERTEX_LIVE_FULL_PATH.format(model="gemini-3-pro-live") + "',},}"
)


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_only_vertex_can_parse_is_refused_while_unpriced_models_are_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pricing block can refuse any model for any caller, so no caller may send a frame the proxy cannot read"""
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": _LENIENT_FULL_PATH_SETUP}],
        UserAPIKeyAuth(token="hashed", models=[]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_auth", "general_settings", "reaches_vertex"),
    [
        (
            LiteLLM_JWTAuth(
                enforce_scope_based_access=True,
                scope_mappings=[ScopeMapping(scope="live", models=["gemini-live-2.5-flash"])],
            ),
            {},
            False,
        ),
        (
            LiteLLM_JWTAuth(enforce_rbac=True, user_id_jwt_field="sub"),
            {"role_permissions": [{"role": "internal_user", "models": ["gemini-live-2.5-flash"]}]},
            False,
        ),
        (LiteLLM_JWTAuth(enforce_rbac=True, user_id_jwt_field="sub"), {}, True),
    ],
    ids=["scope-models", "role-models", "no-model-rules"],
)
async def test_vertex_live_setup_frame_only_vertex_can_parse_follows_the_jwt_model_rules(
    monkeypatch: pytest.MonkeyPatch,
    jwt_auth: LiteLLM_JWTAuth,
    general_settings: dict[str, object],
    reaches_vertex: bool,
) -> None:
    """JWT scope and role model rules are checked at auth time against a named model, never stored on the key"""
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "litellm_jwtauth", jwt_auth)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [{"type": "websocket.receive", "text": _LENIENT_FULL_PATH_SETUP}],
        UserAPIKeyAuth(models=[], user_id="jwt-user", jwt_claims={"sub": "jwt-user", "scope": "live"}),
    )

    assert upstream_ws.send.await_count == (1 if reaches_vertex else 0)
    assert (_policy_close_reason(websocket) is None) is reaches_vertex


@pytest.mark.asyncio
async def test_vertex_live_client_content_that_mentions_setup_is_forwarded() -> None:
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [
            _setup_frame("gemini-live-2.5-flash"),
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {"clientContent": {"turns": [{"role": "user", "parts": [{"text": "help me setup a meeting"}]}]}}
                ),
            },
        ],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    assert upstream_ws.send.await_count == 2
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
async def test_vertex_live_non_setup_frames_are_forwarded_without_a_model_check() -> None:
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [
            _setup_frame("gemini-live-2.5-flash"),
            {"type": "websocket.receive", "text": json.dumps({"realtimeInput": {"audio": {"data": "AAAA"}}})},
        ],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    assert upstream_ws.send.await_count == 2
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_GROUP_ADDRESSINGS)
@pytest.mark.parametrize("group", [VERTEX_LIVE_GROUP, VERTEX_LIVE_ALIAS_GROUP])
async def test_vertex_live_setup_frame_authorizes_a_permitted_group_in_every_addressing(addressing: str, group: str) -> None:
    """
    The Live SDK wraps the caller's model as ``models/<name>``, so a key holding the group has to work
    whichever addressing its client actually sends
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model=group))],
        UserAPIKeyAuth(token="hashed", models=[group]),
    )

    upstream_ws.send.assert_awaited_once()
    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"].startswith("projects/")
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
async def test_vertex_live_setup_frame_refuses_an_unpermitted_group_in_every_addressing(addressing: str) -> None:
    """Normalizing the addressing must not become a way to reach a group the key does not hold"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model="gemini-3-pro-live"))],
        UserAPIKeyAuth(token="hashed", models=[VERTEX_LIVE_GROUP]),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
async def test_vertex_live_setup_frame_naming_no_group_at_all_is_refused_in_every_addressing(addressing: str) -> None:
    """A name that resolves to no group is authorized as it arrived, so an unknown model cannot ride a prefix in"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model="totally-unlisted-model-abc"))],
        UserAPIKeyAuth(token="hashed", models=[VERTEX_LIVE_GROUP]),
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
@pytest.mark.parametrize("key_model", ["gemini-4-pro-live-unserved", "vertex_ai/gemini-4-pro-live-unserved"])
async def test_vertex_live_setup_frame_authorizes_a_model_no_group_serves_by_its_publisher_id(addressing: str, key_model: str) -> None:
    """
    With no group to resolve, the setup rewriter sends Vertex the last path segment, so a key holding that
    publisher model, bare or as a LiteLLM ``vertex_ai/`` id, can open it whichever addressing its client sends
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model="gemini-4-pro-live-unserved"))],
        UserAPIKeyAuth(token="hashed", models=[key_model]),
    )

    upstream_ws.send.assert_awaited_once()
    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"].endswith("/models/gemini-4-pro-live-unserved")
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_addressing_cannot_satisfy_a_wildcard_for_another_publisher_model() -> None:
    """Vertex runs only the last segment, so the segments ahead of it must not be what matches the key's wildcard"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("vertex_ai/gemini-anything/forbidden-model")],
        UserAPIKeyAuth(token="hashed", models=["vertex_ai/gemini-*"]),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "forbidden-model" in reason


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_prefers_the_group_its_whole_name_matches() -> None:
    """A group named ``vertex_ai/<id>`` is the one the rewriter sends, so it is the one the key must hold"""
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-3-pro-live"}},
            {"model_name": "vertex_ai/gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-3-pro-live"}},
        ]
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("vertex_ai/gemini-3-pro-live")],
        UserAPIKeyAuth(token="hashed", models=["vertex_ai/gemini-3-pro-live"]),
        llm_router=llm_router,
    )

    upstream_ws.send.assert_awaited_once()
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("group", [VERTEX_LIVE_GROUP, VERTEX_LIVE_ALIAS_GROUP])
async def test_vertex_live_full_path_is_authorized_by_any_group_serving_its_publisher_model(group: str) -> None:
    """The docs tell callers to send the full resource path, which Vertex runs as sent, so every group serving
    that publisher model grants it, whatever the group is called"""
    full_path: Final = VERTEX_LIVE_FULL_PATH.format(model=VERTEX_LIVE_GROUP)

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(full_path)],
        UserAPIKeyAuth(token="hashed", models=[group]),
    )

    upstream_ws.send.assert_awaited_once()
    assert json.loads(upstream_ws.send.await_args.args[0])["setup"]["model"] == full_path
    assert _policy_close_reason(websocket) is None


@pytest.mark.asyncio
async def test_vertex_live_full_path_is_not_granted_by_a_group_named_after_it_that_serves_another_model() -> None:
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"}},
        ]
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(VERTEX_LIVE_FULL_PATH.format(model="gemini-3-pro-live"))],
        UserAPIKeyAuth(token="hashed", models=["gemini-3-pro-live"]),
        llm_router=llm_router,
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup_model",
    [VERTEX_LIVE_FULL_PATH.format(model=VERTEX_LIVE_GROUP), "openai-native-audio"],
    ids=["full-path", "group-name"],
)
async def test_vertex_live_setup_frame_is_not_granted_by_a_group_another_provider_serves(setup_model: str) -> None:
    """Every Live session runs on the proxy's Vertex credentials, so a group another provider serves under the
    same model id must not open the Vertex model"""
    llm_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai-native-audio",
                "litellm_params": {"model": f"openai/{VERTEX_LIVE_GROUP}", "api_base": "https://openai-compatible"},
            },
        ]
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(setup_model)],
        UserAPIKeyAuth(token="hashed", models=["openai-native-audio"]),
        llm_router=llm_router,
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(("custom_llm_provider", "reaches_vertex"), [("vertex_ai", True), ("openai", False)])
async def test_vertex_live_full_path_is_authorized_only_by_a_group_whose_custom_provider_is_vertex(
    custom_llm_provider: str, reaches_vertex: bool
) -> None:
    llm_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "native-audio",
                "litellm_params": {
                    "model": VERTEX_LIVE_GROUP,
                    "custom_llm_provider": custom_llm_provider,
                    "api_base": "https://openai-compatible",
                },
            },
        ]
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(VERTEX_LIVE_FULL_PATH.format(model=VERTEX_LIVE_GROUP))],
        UserAPIKeyAuth(token="hashed", models=["native-audio"]),
        llm_router=llm_router,
    )

    assert upstream_ws.send.await_count == (1 if reaches_vertex else 0)
    assert (_policy_close_reason(websocket) is None) is reaches_vertex


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("valid_token", "reaches_vertex"),
    [
        (UserAPIKeyAuth(token="hashed", models=[]), True),
        (UserAPIKeyAuth(token="hashed", models=["gemini-3-pro-live"]), False),
    ],
    ids=["unrestricted-key", "limited-key"],
)
async def test_vertex_live_full_path_whose_every_name_is_taken_by_another_model_refuses_only_limited_keys(
    valid_token: UserAPIKeyAuth, reaches_vertex: bool
) -> None:
    """Groups holding both the bare and the ``vertex_ai/`` id for another model leave no name a key could hold,
    which says nothing about a key that may call any model"""
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"}},
            {"model_name": "vertex_ai/gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"}},
        ]
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(VERTEX_LIVE_FULL_PATH.format(model="gemini-3-pro-live"))],
        valid_token,
        llm_router=llm_router,
    )

    assert upstream_ws.send.await_count == (1 if reaches_vertex else 0)
    assert (_policy_close_reason(websocket) is None) is reaches_vertex


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_never_refreshes_the_token_of_a_chatgpt_group_on_the_same_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "auth.json").write_text(
        json.dumps({"access_token": "expired", "refresh_token": "refresh", "expires_at": 0})
    )
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "codex", "litellm_params": {"model": "chatgpt/gpt-5.4"}},
            {"model_name": "native-audio", "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"}},
        ]
    )

    with respx.mock(assert_all_called=False) as transport:
        outbound: Final = transport.route().respond(500)
        websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
            [_setup_frame("native-audio")],
            UserAPIKeyAuth(token="hashed", models=["native-audio"]),
            llm_router=llm_router,
        )

    assert not outbound.called
    upstream_ws.send.assert_awaited_once()
    assert _policy_close_reason(websocket) is None


class SecretReadRecorder(CustomSecretManager):
    """A hosted secret manager that answers every read and records the name it was asked for"""

    def __init__(self) -> None:
        self.names_read = MagicMock()

    def sync_read_secret(
        self, secret_name: str, optional_params: dict | None = None, timeout: float | httpx.Timeout | None = None
    ) -> str:
        self.names_read(secret_name)
        return "a-value"

    async def async_read_secret(
        self, secret_name: str, optional_params: dict | None = None, timeout: float | httpx.Timeout | None = None
    ) -> str:
        return self.sync_read_secret(secret_name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_group",
    [
        {"model": "groq/llama-4-scout"},
        {"model": "llama-4-scout", "custom_llm_provider": "groq"},
        {"model": "veniceai/venice-uncensored"},
        {"model": "in-house/assistant"},
    ],
    ids=["provider-prefix", "custom-llm-provider", "json-provider", "registered-custom-provider"],
)
async def test_vertex_live_setup_frame_never_reads_the_secret_manager_for_another_providers_group(
    monkeypatch: pytest.MonkeyPatch, other_group: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "in-house", "custom_handler": CustomLLM()}])
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "other", "litellm_params": other_group},
            {"model_name": "native-audio", "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"}},
        ]
    )
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))

    async def secret_names_read_by_session(client_frames: Sequence[Mapping[str, str | bytes]]) -> tuple[str, ...]:
        secret_manager: Final = SecretReadRecorder()
        monkeypatch.setattr(litellm, "secret_manager_client", secret_manager)
        websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
            client_frames,
            UserAPIKeyAuth(token="hashed", models=["native-audio"]),
            llm_router=llm_router,
        )
        assert upstream_ws.send.await_count == len(client_frames)
        assert _policy_close_reason(websocket) is None
        return tuple(read.args[0] for read in secret_manager.names_read.call_args_list)

    assert await secret_names_read_by_session([_setup_frame("native-audio")]) == await secret_names_read_by_session([])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "valid_token",
    [
        UserAPIKeyAuth(
            token="hashed",
            models=["gemini-live-2.5-flash"],
            aliases={"gemini-3-pro-live": "gemini-live-2.5-flash"},
        ),
        UserAPIKeyAuth(
            token="hashed",
            models=["all-team-models"],
            team_id="team-1",
            team_models=["gemini-live-2.5-flash"],
            team_model_aliases={"gemini-3-pro-live": "gemini-live-2.5-flash"},
        ),
    ],
    ids=["key-alias", "team-alias"],
)
async def test_vertex_live_setup_frame_naming_an_alias_cannot_open_the_model_the_alias_shadows(valid_token: UserAPIKeyAuth) -> None:
    """
    An alias passes the access check by its target, while the setup rewriter sends the name as written, so a
    key that could set an alias would open the model the alias name belongs to
    """
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough([_setup_frame("gemini-3-pro-live")], valid_token)

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hidden", "shadows_a_group"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["listed-alias", "hidden-alias", "listed-alias-named-like-a-group", "hidden-alias-named-like-a-group"],
)
async def test_vertex_live_setup_frame_naming_a_router_alias_cannot_open_the_model_the_alias_shadows(
    hidden: bool, shadows_a_group: bool
) -> None:
    """A listed router alias runs as its target group even when a group shares its name, while the setup rewriter
    cannot see a hidden one and sends it to Vertex as the model whose id it reuses, which a key holding only the
    target must not open"""
    shadowed_group: Final = {"model_name": "gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-3-pro-live"}}
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "gemini-live-2.5-flash", "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"}},
            *([shadowed_group] if shadows_a_group else []),
        ],
        model_group_alias={"gemini-3-pro-live": {"model": "gemini-live-2.5-flash", "hidden": hidden}},
    )

    _, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("gemini-3-pro-live")],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
        llm_router=llm_router,
    )

    sent_models: Final = [json.loads(call.args[0])["setup"]["model"] for call in upstream_ws.send.await_args_list]
    assert not any(model.endswith("/gemini-3-pro-live") for model in sent_models)
    assert sent_models == (
        [] if hidden else ["projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("held_model", ["gemini-3-pro-live", "gemini-live-2.5-flash"], ids=["alias", "alias-target"])
async def test_vertex_live_setup_frame_naming_a_router_alias_named_like_a_group_is_authorized_like_a_request(
    held_model: str,
) -> None:
    """A request naming a router alias reaches its target even when a group shares the alias name, so a key holding
    the alias or its target runs the target on Live too, and still cannot reach the group the alias shadows"""
    llm_router: Final = litellm.Router(
        model_list=[
            {"model_name": "gemini-live-2.5-flash", "litellm_params": {"model": "vertex_ai/gemini-live-2.5-flash"}},
            {"model_name": "gemini-3-pro-live", "litellm_params": {"model": "vertex_ai/gemini-3-pro-live"}},
        ],
        model_group_alias={"gemini-3-pro-live": "gemini-live-2.5-flash"},
    )
    key: Final = UserAPIKeyAuth(token="hashed", models=[held_model])

    _, alias_upstream = await _run_vertex_live_gated_passthrough(
        [_setup_frame("models/gemini-3-pro-live")], key, llm_router=llm_router
    )
    _, shadowed_upstream = await _run_vertex_live_gated_passthrough(
        [_setup_frame(VERTEX_LIVE_FULL_PATH.format(model="gemini-3-pro-live"))], key, llm_router=llm_router
    )

    sent_models: Final = [json.loads(call.args[0])["setup"]["model"] for call in alias_upstream.send.await_args_list]
    assert sent_models == [VERTEX_LIVE_FULL_PATH.format(model="gemini-live-2.5-flash")]
    shadowed_upstream.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
async def test_vertex_live_setup_frame_is_authorized_by_the_litellm_model_id_in_every_addressing(addressing: str) -> None:
    """A request naming a deployment's ``vertex_ai/`` id reaches that deployment, so a key holding the id runs the
    model it names on Live whichever addressing the setup frame uses"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model=VERTEX_LIVE_GROUP))],
        UserAPIKeyAuth(token="hashed", models=[f"vertex_ai/{VERTEX_LIVE_GROUP}"]),
    )

    assert _policy_close_reason(websocket) is None
    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"] == VERTEX_LIVE_FULL_PATH.format(model=VERTEX_LIVE_GROUP)


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_is_checked_against_the_owner_of_a_personal_key() -> None:
    """A personal key's owner can be limited to fewer models than the key lists, and auth enforces that limit too"""
    from litellm.proxy.proxy_server import user_api_key_cache

    user_id: Final = f"live-user-{uuid.uuid4().hex}"
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user(user_id),
        value={"user_id": user_id, "user_email": "live@example.com", "models": ["gemini-live-2.5-flash"]},
    )

    with patch(  # test-quality-ok: read at call time, and the user row comes from the cache seeded above
        "litellm.proxy.proxy_server.prisma_client", MagicMock()
    ):
        websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
            [_setup_frame("gemini-3-pro-live")],
            UserAPIKeyAuth(token="hashed", user_id=user_id, models=[]),
        )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
async def test_vertex_live_setup_frame_is_checked_against_the_team_in_every_addressing(addressing: str) -> None:
    """The team allowlist is keyed by group too, so the addressing must not decide whether the team is checked"""
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(addressing.format(model="gemini-3-pro-live"))],
        UserAPIKeyAuth(
            token="hashed",
            models=["all-team-models"],
            team_id="team-1",
            team_models=[VERTEX_LIVE_GROUP],
        ),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason


def _another_providers_live_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "studio-live", "litellm_params": {"model": "gemini/gemini-2.0-flash-live-001"}},
            {"model_name": "vertex-flash-live", "litellm_params": {"model": "vertex_ai/gemini-2.0-flash-live-001"}},
        ]
    )


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_naming_another_providers_group_runs_that_groups_model_on_vertex() -> None:
    """A caller who may call any model kept reaching Vertex through a group another provider serves before the
    gate existed, so the setup rewriter still sends that group's model id rather than the group name"""
    _, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("models/studio-live")],
        UserAPIKeyAuth(token="hashed"),
        llm_router=_another_providers_live_router(),
    )

    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"] == "projects/proj-db/locations/global/publishers/google/models/gemini-2.0-flash-live-001"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "reaches_vertex"),
    [(["studio-live"], False), (["vertex-flash-live"], True), (["vertex_ai/gemini-2.0-flash-live-001"], True)],
    ids=["other-provider-group", "vertex-group-serving-it", "vertex-model-id"],
)
async def test_vertex_live_setup_frame_naming_another_providers_group_is_authorized_by_the_vertex_model_it_runs(
    models: list[str], reaches_vertex: bool
) -> None:
    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("studio-live")],
        UserAPIKeyAuth(token="hashed", models=models),
        llm_router=_another_providers_live_router(),
    )

    assert upstream_ws.send.await_count == (1 if reaches_vertex else 0)
    reason: Final = _policy_close_reason(websocket)
    assert (reason is None) is reaches_vertex
    assert reaches_vertex or ("vertex-flash-live" in reason and "vertex_ai/studio-live" not in reason)


@pytest.mark.asyncio
async def test_vertex_live_setup_frame_naming_a_router_alias_is_authorized_by_its_target_group() -> None:
    """The setup rewriter runs a router alias as its target group, so the key holding that group may open it"""
    llm_router: Final = litellm.Router(
        model_list=[{"model_name": "vertex-live", "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"}}],
        model_group_alias={"gemini-live-alias": "vertex-live"},
    )

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame("models/gemini-live-alias")],
        UserAPIKeyAuth(token="hashed", models=["vertex-live"]),
        llm_router=llm_router,
    )

    assert _policy_close_reason(websocket) is None
    sent_setup: Final = json.loads(upstream_ws.send.await_args.args[0])["setup"]
    assert sent_setup["model"] == f"projects/proj-db/locations/global/publishers/google/models/{VERTEX_LIVE_GROUP}"


@pytest.mark.asyncio
@pytest.mark.parametrize("addressing", VERTEX_LIVE_CLIENT_ADDRESSINGS)
async def test_vertex_live_setup_frame_resolves_an_access_group_grant_in_every_addressing(addressing: str) -> None:
    """
    ``get_model_access_groups`` is keyed by group as well, and returns nothing for a prefixed name, so a key
    entitled through an access group rather than a model name needs the same normalization
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_client_frame_gate,
    )

    llm_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": VERTEX_LIVE_GROUP,
                "litellm_params": {"model": f"vertex_ai/{VERTEX_LIVE_GROUP}"},
                "model_info": {"access_groups": ["live-team"]},
            },
        ]
    )
    token: Final = UserAPIKeyAuth(token="hashed", models=["live-team"])
    gate: Final = _build_vertex_live_client_frame_gate(
        llm_router=llm_router,
        authorize_model=_reauthorized_as(token.model_copy(update={"matched_model_access_groups": ["live-team"]})),
    )

    frame: Final = json.dumps({"setup": {"model": addressing.format(model=VERTEX_LIVE_GROUP)}})
    verdict: Final = await gate(frame, token)

    assert verdict == ClientFrameGrant(access_groups=("live-team",))


async def _run_vertex_live_route(
    client_frames: Sequence[Mapping[str, str | bytes]],
    valid_token: UserAPIKeyAuth,
    reauthorize_through_user_api_key_auth: bool = False,
) -> tuple[MagicMock, RecordingUpstreamWebSocket, SimpleNamespace]:
    """Drive the /vertex_ai/live route, so the gate under test is whichever one the route itself wires"""
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        passthrough_endpoint_router,
        vertex_ai_live_websocket_passthrough,
        vertex_llm_base,
    )

    upstream_ws: Final = RecordingUpstreamWebSocket()
    websocket: Final = _client_websocket(
        AsyncMock(side_effect=[*client_frames, {"type": "websocket.disconnect"}]),
    )
    websocket.headers = {"authorization": "Bearer sk-live-client"}
    websocket.scope = {
        "type": "websocket",
        "path": "/vertex_ai/live",
        "headers": [(b"authorization", b"Bearer sk-live-client")],
    }

    with (
        _patched_websocket_passthrough_environment(upstream_ws) as environment,
        patch.object(  # test-quality-ok: an OAuth exchange with Google, so this is the boundary being faked
            vertex_llm_base,
            "_ensure_access_token_async",
            AsyncMock(return_value=("token-abc", "proj-db")),
        ),
        patch.object(
            passthrough_endpoint_router,
            "default_vertex_config",
            VertexPassThroughCredentials(vertex_project="proj-db", vertex_location="global"),
        ),
    ):
        await vertex_ai_live_websocket_passthrough(
            websocket=websocket,
            model="gemini-live-2.5-flash",
            vertex_project="proj-db",
            vertex_location="global",
            user_api_key_dict=valid_token,
            authorize_model=None if reauthorize_through_user_api_key_auth else _reauthorized_as(valid_token),
        )

    return websocket, upstream_ws, environment


@pytest.mark.asyncio
async def test_vertex_live_route_gates_the_setup_frame_even_when_the_query_model_is_permitted() -> None:
    """
    ?model= is all connect-time auth sees, so a key that passes it and then names a different model in its setup
    frame reaches Vertex on the gateway's own credentials unless the route gates the frames as well
    """
    websocket, upstream_ws, environment = await _run_vertex_live_route(
        [_setup_frame("gemini-3-pro-live")],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_not_awaited()
    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason
    refusal: Final = environment.proxy_logging.post_call_failure_hook.await_args.kwargs["original_exception"]
    assert refusal.code == "403"
    assert refusal.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_vertex_live_route_authorizes_the_setup_model_the_way_connect_time_auth_checks_a_query_model() -> None:
    """
    Connect-time auth applies JWT scopes, per-model budgets and the unpriced-model block to ``?model=``, so a model
    the key's list allows still has to pass them when the setup frame is the first place it is named
    """
    budget_denial: Final = ProxyException(
        message="Budget has been exceeded for model gemini-live-2.5-flash.",
        type=ProxyErrorTypes.budget_exceeded,
        param="model",
        code=400,
    )
    valid_token: Final = UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"])
    with (
        patch(
            "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder", autospec=True, return_value=valid_token
        ) as reauthentication,
        patch(
            "litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks",
            autospec=True,
            side_effect=budget_denial,
        ),
    ):
        websocket, upstream_ws, environment = await _run_vertex_live_route(
            [_setup_frame("models/gemini-live-2.5-flash")],
            valid_token,
            reauthorize_through_user_api_key_auth=True,
        )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) == budget_denial.message
    reauthenticated_request: Final = reauthentication.call_args.kwargs["request"]
    assert json.loads(await reauthenticated_request.body()) == {"model": "gemini-live-2.5-flash", "disable_fallbacks": True}
    assert reauthentication.call_args.kwargs["api_key"] == "Bearer sk-live-client"
    environment.proxy_logging.post_call_failure_hook.assert_awaited_once()
    reported: Final = environment.proxy_logging.post_call_failure_hook.await_args.kwargs
    assert reported["original_exception"].message == budget_denial.message
    assert reported["request_data"]["model"] == "gemini-live-2.5-flash"


@pytest.mark.asyncio
async def test_vertex_live_route_releases_the_budget_it_reserved_to_authorize_an_allowed_setup_model() -> None:
    """
    Re-authorizing the setup model reserves the request's worst-case cost the way connect-time auth does, and the
    session's spend is settled on the connect-time token, so an unreleased reservation pins the key's spend counter
    and throttles its later sessions until the counter expires
    """
    valid_token: Final = UserAPIKeyAuth(
        token="hashed",
        models=["gemini-live-2.5-flash"],
        budget_reservation={"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False},
    )
    _, upstream_ws, _ = await _run_vertex_live_route([_setup_frame("models/gemini-live-2.5-flash")], valid_token)

    upstream_ws.send.assert_awaited_once()
    assert valid_token.budget_reservation is not None and valid_token.budget_reservation["finalized"] is True


@pytest.mark.asyncio
async def test_vertex_live_setup_group_the_key_may_call_but_fails_budget_is_not_opened_under_its_bare_model_id() -> None:
    """
    A setup frame naming a group runs that group's deployment whichever name the key holds, so when the key may call
    the group its budget and pricing checks decide, and the group's bare model id cannot open the session instead
    """
    group_denial: Final = ProxyException(
        message=f"Budget has been exceeded for model {VERTEX_LIVE_GROUP}.",
        type=ProxyErrorTypes.budget_exceeded,
        param="model",
        code=400,
    )
    valid_token: Final = UserAPIKeyAuth(token="hashed")

    async def authorize_model(model: str) -> UserAPIKeyAuth:
        if model == VERTEX_LIVE_GROUP:
            raise group_denial
        return valid_token

    websocket, upstream_ws = await _run_vertex_live_gated_passthrough(
        [_setup_frame(VERTEX_LIVE_GROUP)], valid_token, authorize_model=authorize_model
    )

    upstream_ws.send.assert_not_awaited()
    assert _policy_close_reason(websocket) == group_denial.message


@pytest.mark.asyncio
async def test_vertex_live_route_keeps_the_key_allowlist_out_of_the_close_reason_and_in_the_proxy_log(caplog: pytest.LogCaptureFixture) -> None:
    """The client learns which model was refused, while only the proxy log names the models the key may reach"""
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        websocket, _, _ = await _run_vertex_live_route(
            [_setup_frame("gemini-3-pro-live")],
            UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
        )

    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-live-2.5-flash" not in reason
    assert any(
        "gemini-3-pro-live" in record.getMessage() and "gemini-live-2.5-flash" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_vertex_live_route_forwards_a_setup_frame_the_key_is_allowed_to_run() -> None:
    websocket, upstream_ws, _ = await _run_vertex_live_route(
        [_setup_frame("gemini-live-2.5-flash")],
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
    )

    upstream_ws.send.assert_awaited_once()
    assert _policy_close_reason(websocket) is None


class ScriptedFramesUpstreamWebSocket:
    """An upstream that sends the given frames in order, then stays open with nothing more to say"""

    def __init__(self, frames: Iterable[str]) -> None:
        self._frames = iter(frames)
        self.sent_every_frame = asyncio.Event()
        self.send = AsyncMock()
        self.close = AsyncMock()

    async def recv(self, decode: bool = True) -> str | None:
        frame: Final = next(self._frames, None)
        if frame is not None:
            return frame
        self.sent_every_frame.set()
        await asyncio.Event().wait()

    def __aiter__(self) -> "ScriptedFramesUpstreamWebSocket":
        return self

    async def __anext__(self) -> str:
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_vertex_live_turns_served_before_a_refused_frame_are_still_billed() -> None:
    """
    A refusal used to log the whole session as a failure, which records no spend, so a key could run allowed
    turns and then send a refused frame to have them go unbilled. The refused frame's model must not become
    the model those turns are priced at either
    """
    upstream_ws: Final = ScriptedFramesUpstreamWebSocket(
        (
            json.dumps({"setupComplete": {}}),
            json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 60}}),
        )
    )

    async def client_frames() -> AsyncIterator[dict[str, str]]:
        yield _setup_frame("gemini-live-2.5-flash")
        await upstream_ws.sent_every_frame.wait()
        yield _setup_frame("gemini-3-pro-live")

    websocket, environment = await _run_vertex_live_gated_session(
        _client_websocket(client_frames().__anext__),
        upstream_ws,
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
        _vertex_live_router(),
    )

    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason
    upstream_ws.send.assert_awaited_once()
    upstream_ws.close.assert_awaited()
    environment.logging_worker.ensure_initialized_and_enqueue.assert_called_once()
    assert environment.success_handler.call_args.kwargs["logging_obj"].model == "gemini-live-2.5-flash"
    environment.proxy_logging.post_call_success_hook.assert_awaited_once()
    environment.proxy_logging.post_call_failure_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_vertex_live_session_opened_with_a_binary_setup_frame_is_billed_at_its_setup_model() -> None:
    """
    A setup frame sent as binary is gated and relayed like a text one, so the session it opens must be priced at
    the setup model too instead of logging as model unknown with no spend
    """
    upstream_ws: Final = ScriptedFramesUpstreamWebSocket(
        (
            json.dumps({"setupComplete": {}}),
            json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 60}}),
        )
    )

    async def client_frames() -> AsyncIterator[dict[str, str | bytes]]:
        yield {"type": "websocket.receive", "bytes": json.dumps({"setup": {"model": "gemini-live-2.5-flash"}}).encode()}
        await upstream_ws.sent_every_frame.wait()
        yield {"type": "websocket.disconnect"}

    _, environment = await _run_vertex_live_gated_session(
        _client_websocket(client_frames().__anext__),
        upstream_ws,
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
        _vertex_live_router(),
    )

    upstream_ws.send.assert_awaited_once()
    environment.logging_worker.ensure_initialized_and_enqueue.assert_called_once()
    assert environment.success_handler.call_args.kwargs["logging_obj"].model == "gemini-live-2.5-flash"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "connect_time_groups", [None, ["tier-b"]], ids=["no-model-at-connect", "other-model-at-connect"]
)
async def test_vertex_live_session_is_charged_to_the_access_groups_its_setup_model_was_granted_through(
    connect_time_groups: list[str] | None,
) -> None:
    """
    The setup frame's model is authorized after the relay built its logging metadata, so without carrying the groups
    that authorization matched, a budgeted access group checks every Live session and is never charged for one
    """
    upstream_ws: Final = ScriptedFramesUpstreamWebSocket(
        (
            json.dumps({"setupComplete": {}}),
            json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 60}}),
        )
    )

    async def client_frames() -> AsyncIterator[dict[str, str]]:
        yield _setup_frame("gemini-live-2.5-flash")
        await upstream_ws.sent_every_frame.wait()
        yield {"type": "websocket.disconnect"}

    session_token: Final = UserAPIKeyAuth(
        token="hashed", models=["gemini-live-2.5-flash"], matched_model_access_groups=connect_time_groups
    )
    _, environment = await _run_vertex_live_gated_session(
        _client_websocket(client_frames().__anext__),
        upstream_ws,
        session_token,
        _vertex_live_router(),
        _reauthorized_as(session_token.model_copy(update={"matched_model_access_groups": ["tier-a"]})),
    )

    metadata: Final = environment.success_handler.call_args.kwargs["litellm_params"]["metadata"]
    assert metadata[MODEL_ACCESS_GROUP_METADATA_KEY] == ["tier-a"]


@pytest.mark.asyncio
async def test_vertex_live_later_setup_cannot_move_the_session_charge_to_another_access_group() -> None:
    """
    The session is billed in one row at its end, so a later allowed setup naming a model granted through another
    group must not move the turns the opening setup's group already allowed onto that other group
    """
    upstream_ws: Final = ScriptedFramesUpstreamWebSocket(
        (
            json.dumps({"setupComplete": {}}),
            json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 60}}),
        )
    )

    async def client_frames() -> AsyncIterator[dict[str, str]]:
        yield _setup_frame("gemini-live-2.5-flash")
        await upstream_ws.sent_every_frame.wait()
        yield _setup_frame("gemini-3-pro-live")
        yield {"type": "websocket.disconnect"}

    session_token: Final = UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash", "gemini-3-pro-live"])
    groups_by_model: Final = MappingProxyType({"gemini-live-2.5-flash": ["budgeted"], "gemini-3-pro-live": ["open"]})

    async def authorize_model(model: str) -> UserAPIKeyAuth:
        return session_token.model_copy(update={"matched_model_access_groups": groups_by_model[model]})

    _, environment = await _run_vertex_live_gated_session(
        _client_websocket(client_frames().__anext__),
        upstream_ws,
        session_token,
        _vertex_live_router(),
        authorize_model,
    )

    assert upstream_ws.send.await_count == 2
    metadata: Final = environment.success_handler.call_args.kwargs["litellm_params"]["metadata"]
    assert metadata[MODEL_ACCESS_GROUP_METADATA_KEY] == ["budgeted"]


class StreamingUpstreamWebSocket(ScriptedFramesUpstreamWebSocket):
    """An upstream that sends the given frames in order, then keeps streaming model output until it is closed"""

    async def recv(self, decode: bool = True) -> str | None:
        frame: Final = next(self._frames, None)
        if frame is not None:
            return frame
        self.sent_every_frame.set()
        await asyncio.sleep(0)
        return json.dumps({"serverContent": {"modelTurn": {"parts": [{"text": "still talking"}]}}})


def _client_websocket_with_a_close_handshake(receive: Callable[[], Awaitable[Mapping[str, str | bytes]]]) -> MagicMock:
    """A client socket that, like Starlette's, refuses sends once its close starts and yields while closing"""
    from starlette.websockets import WebSocketState

    websocket: Final = _client_websocket(receive)

    async def close(*args: object, **kwargs: object) -> None:
        websocket.application_state = WebSocketState.DISCONNECTED
        for _ in range(ClosableUpstreamWebSocket.CLOSE_HANDSHAKE_YIELDS):
            await asyncio.sleep(0)

    async def send_text(data: str) -> None:
        if websocket.application_state == WebSocketState.DISCONNECTED:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')

    websocket.close = AsyncMock(side_effect=close)
    websocket.send_text = AsyncMock(side_effect=send_text)
    return websocket


@pytest.mark.asyncio
async def test_vertex_live_turns_served_before_a_frame_refused_mid_stream_are_still_billed() -> None:
    upstream_ws: Final = StreamingUpstreamWebSocket(
        (
            json.dumps({"setupComplete": {}}),
            json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 60}}),
        )
    )

    async def client_frames() -> AsyncIterator[dict[str, str]]:
        yield _setup_frame("gemini-live-2.5-flash")
        await upstream_ws.sent_every_frame.wait()
        yield _setup_frame("gemini-3-pro-live")

    websocket, environment = await _run_vertex_live_gated_session(
        _client_websocket_with_a_close_handshake(client_frames().__anext__),
        upstream_ws,
        UserAPIKeyAuth(token="hashed", models=["gemini-live-2.5-flash"]),
        _vertex_live_router(),
    )

    reason: Final = _policy_close_reason(websocket)
    assert reason is not None and "gemini-3-pro-live" in reason
    upstream_ws.close.assert_awaited()
    environment.proxy_logging.post_call_success_hook.assert_awaited_once()
    environment.proxy_logging.post_call_failure_hook.assert_not_awaited()


async def _run_passthrough_with_frame_gate(
    gate: WebsocketClientFrameGate,
) -> tuple[MagicMock, ClosableUpstreamWebSocket, SimpleNamespace]:
    upstream_ws: Final = ClosableUpstreamWebSocket()
    websocket: Final = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "text": json.dumps({"setup": {"model": "gemini-live-2.5-flash"}})},
                {"type": "websocket.disconnect"},
            ]
        ),
    )

    with _patched_websocket_passthrough_environment(upstream_ws) as environment:
        await websocket_passthrough_request(
            websocket=websocket,
            target=VERTEX_LIVE_TARGET,
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(token="hashed"),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
            client_frame_gate=gate,
        )

    return websocket, upstream_ws, environment


@pytest.mark.asyncio
async def test_websocket_passthrough_reports_a_refused_client_frame_as_a_failure() -> None:
    """A denied session logged through the success hooks tells spend tracking and audit that it succeeded"""
    denial: Final = ProxyException(
        message="gemini-live-2.5-flash: key not allowed to access model",
        type=ProxyErrorTypes.key_model_access_denied,
        param="model",
        code=403,
    )

    async def refusing_gate(frame_data: str | bytes, valid_token: UserAPIKeyAuth, /) -> ProxyException | None:
        return denial

    websocket, upstream_ws, environment = await _run_passthrough_with_frame_gate(refusing_gate)

    assert _policy_close_reason(websocket) == "gemini-live-2.5-flash: key not allowed to access model"
    upstream_ws.close.assert_awaited()
    environment.proxy_logging.post_call_success_hook.assert_not_awaited()
    environment.logging_worker.ensure_initialized_and_enqueue.assert_not_called()
    environment.proxy_logging.post_call_failure_hook.assert_awaited_once()
    failure_kwargs: Final = environment.proxy_logging.post_call_failure_hook.await_args.kwargs
    assert failure_kwargs["original_exception"] is denial
    assert failure_kwargs["request_data"]["litellm_logging_obj"].litellm_call_id


@pytest.mark.asyncio
async def test_websocket_passthrough_still_reports_an_allowed_session_as_a_success() -> None:
    async def permitting_gate(frame_data: str | bytes, valid_token: UserAPIKeyAuth, /) -> ProxyException | None:
        return None

    _, _, environment = await _run_passthrough_with_frame_gate(permitting_gate)

    environment.proxy_logging.post_call_failure_hook.assert_not_awaited()
    environment.proxy_logging.post_call_success_hook.assert_awaited_once()
    environment.logging_worker.ensure_initialized_and_enqueue.assert_called_once()


async def _run_binary_client_frame_passthrough(frame: bytes):
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_setup_model_rewriter,
    )

    upstream_ws = RecordingUpstreamWebSocket()
    websocket = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "bytes": frame},
                {"type": "websocket.disconnect"},
            ]
        )
    )

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
            setup_model_rewriter=_build_vertex_live_setup_model_rewriter(
                vertex_project="proj-a",
                vertex_location="europe-west4",
                configured_location="europe-west4",
                llm_router=None,
                keeps_caller_resource_path=False,
            ),
        )

    return websocket, upstream_ws


@pytest.mark.asyncio
async def test_websocket_passthrough_moves_a_binary_setup_frame_onto_the_pinned_project():
    setup_frame = json.dumps(
        {"setup": {"model": "projects/proj-b/locations/europe-west4/publishers/google/models/gemini-2.0-flash"}}
    ).encode("utf-8")

    _, upstream_ws = await _run_binary_client_frame_passthrough(setup_frame)

    upstream_ws.send.assert_awaited_once()
    sent_frame = upstream_ws.send.await_args.args[0]
    assert isinstance(sent_frame, bytes), "a binary client message must stay binary upstream"
    assert json.loads(sent_frame)["setup"]["model"] == (
        "projects/proj-a/locations/europe-west4/publishers/google/models/gemini-2.0-flash"
    )


@pytest.mark.asyncio
async def test_websocket_passthrough_closes_on_a_binary_frame_that_is_not_utf8():
    websocket, upstream_ws = await _run_binary_client_frame_passthrough(b"\xff\xfe\x00projects/proj-b")

    upstream_ws.send.assert_not_awaited()
    websocket.close.assert_awaited_once()
    assert websocket.close.await_args.kwargs["code"] == 1008


@pytest.mark.parametrize(
    "setup_model",
    ["gemini-live-2.5-flash", "models/gemini-live-2.5-flash", "publishers/google/models/gemini-live-2.5-flash"],
)
def test_vertex_live_setup_model_resolves_before_extraction(setup_model):
    """A bare gateway alias left the session logged as ``unknown`` at zero cost.

    The model was read off the raw client frame, and the extractor only yields a name when the string
    already contains ``/models/``. The rewriter qualifies it a few lines later for the upstream, so a
    client that addressed the gateway the documented way, by alias, logged no model and therefore
    resolved no cost-map entry. Resolving first is what puts the real name on the logging object.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_setup_model_rewriter,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _extract_model_from_vertex_ai_setup,
        _resolved_vertex_live_setup,
    )

    rewriter = _build_vertex_live_setup_model_rewriter(
        vertex_project="proj-db",
        vertex_location="global",
        configured_location="global",
        llm_router=None,
        keeps_caller_resource_path=False,
    )
    setup_data = {"model": setup_model}

    resolved = _extract_model_from_vertex_ai_setup(_resolved_vertex_live_setup(setup_data, rewriter))

    assert resolved == "gemini-live-2.5-flash", "an unresolved setup model logs the session as 'unknown'"


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_a_bare_alias_setup_model():
    """End to end through the relay: a bare alias must reach the logging object as a real model name.

    This is the call-site half of the fix. The helper tests above pass even if extraction moves back
    before the rewrite, so this one drives the real websocket relay and asserts on what got logged,
    which is the name the cost map is looked up by. An unbilled session logs ``unknown``.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _build_vertex_live_setup_model_rewriter,
    )

    upstream_ws = RecordingUpstreamWebSocket()
    setup_frame = json.dumps({"setup": {"model": "gemini-live-2.5-flash"}})
    websocket = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "text": setup_frame},
                {"type": "websocket.disconnect"},
            ]
        )
    )
    built = []
    real_logging = litellm.litellm_core_utils.litellm_logging.Logging

    def _capture(*args, **kwargs):
        obj = real_logging(*args, **kwargs)
        built.append(obj)
        return obj

    with _patched_websocket_passthrough_environment(upstream_ws):
        with patch("litellm.litellm_core_utils.litellm_logging.Logging", side_effect=_capture):
            await websocket_passthrough_request(
                websocket=websocket,
                target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
                custom_headers={"Authorization": "Bearer token"},
                user_api_key_dict=UserAPIKeyAuth(),
                forward_headers=False,
                endpoint="/vertex_ai/live",
                accept_websocket=False,
                setup_model_rewriter=_build_vertex_live_setup_model_rewriter(
                    vertex_project="proj-db",
                    vertex_location="global",
                    configured_location="global",
                    llm_router=None,
                    keeps_caller_resource_path=False,
                ),
            )

    assert built, "the relay should have built a logging object"
    assert built[0].model == "gemini-live-2.5-flash", "a bare alias must not log as 'unknown'"


def test_vertex_live_setup_resolution_is_inert_without_a_rewriter():
    """Non-Live passthrough routes pass no rewriter, so the frame must be handed over untouched."""
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _extract_model_from_vertex_ai_setup,
        _resolved_vertex_live_setup,
    )

    setup_data = {"model": "projects/p/locations/global/publishers/google/models/gemini-live-2.5-flash"}

    assert _resolved_vertex_live_setup(setup_data, None) is setup_data
    assert _extract_model_from_vertex_ai_setup(_resolved_vertex_live_setup(setup_data, None)) == (
        "gemini-live-2.5-flash"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rcvd_close", [None, "abnormal", "no_status"])
async def test_websocket_passthrough_does_not_relay_unsendable_upstream_close(rcvd_close):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    rcvd = {
        None: None,
        "abnormal": Close(1006, "connection died"),
        "no_status": Close(1005, ""),
    }[rcvd_close]
    upstream_ws = ClosingUpstreamWebSocket(ConnectionClosedError(rcvd=rcvd, sent=None, rcvd_then_sent=None))
    websocket = _client_websocket(_pending_receive)

    with _patched_websocket_passthrough_environment(upstream_ws):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    websocket.close.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "reason"), [(1000, ""), (1006, "connection died")], ids=["normal", "abnormal"])
async def test_websocket_passthrough_closes_the_client_before_its_release_waits_for_turn_logging(
    code: int, reason: str
) -> None:
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    upstream_ws: Final = ClosingUpstreamWebSocket(
        ConnectionClosedError(rcvd=Close(code, reason), sent=None, rcvd_then_sent=None)
    )
    websocket: Final = _client_websocket(_pending_receive)
    release_started: Final = asyncio.Event()
    release_may_finish: Final = asyncio.Event()

    async def release_waiting_for_turn_logging(*args: object) -> None:
        release_started.set()
        await release_may_finish.wait()

    with _patched_websocket_passthrough_environment(upstream_ws) as environment:
        proxy_logging: Final = environment.proxy_logging
        proxy_logging.arelease_responses_websocket_slot = AsyncMock(side_effect=release_waiting_for_turn_logging)
        session: Final = asyncio.create_task(
            websocket_passthrough_request(
                websocket=websocket,
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=UserAPIKeyAuth(),
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                upstream_frame_kind=openai_websocket_frame_kind,
            )
        )
        await asyncio.wait_for(release_started.wait(), timeout=10)
        closes_while_the_release_waited: Final = tuple(websocket.close.await_args_list)
        release_may_finish.set()
        await asyncio.wait_for(session, timeout=10)

    assert closes_while_the_release_waited == (call(),)
    websocket.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_websocket_passthrough_rewrites_alias_of_unrecognised_upstream_model():
    llm_router = MagicMock()
    llm_router.registry.return_value.deployments.return_value = [
        {"model_name": "gemini-live", "litellm_params": {"model": "self-hosted-live-endpoint"}}
    ]

    sent_frame = await _run_setup_rewrite_passthrough("gemini-live", llm_router=llm_router)

    sent_setup = json.loads(sent_frame)["setup"]
    assert sent_setup["model"] == "projects/proj-db/locations/global/publishers/google/models/self-hosted-live-endpoint"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keeps_caller_resource_path, expected_prefix",
    [(True, "projects/other/locations/us-central1/"), (False, "projects/proj-db/locations/global/")],
    ids=["caller_path_kept", "moved_onto_session_target"],
)
async def test_websocket_passthrough_full_resource_setup_model(
    keeps_caller_resource_path: bool, expected_prefix: str
) -> None:
    model_suffix = "publishers/google/models/gemini-2.0-flash-live-preview-04-09"

    sent_frame = await _run_setup_rewrite_passthrough(
        f"projects/other/locations/us-central1/{model_suffix}",
        llm_router=None,
        keeps_caller_resource_path=keeps_caller_resource_path,
    )

    assert sent_frame == json.dumps(
        {"setup": {"model": f"{expected_prefix}{model_suffix}", "generationConfig": {"responseModalities": ["TEXT"]}}}
    )


@pytest.mark.asyncio
async def test_websocket_passthrough_does_not_close_twice_when_success_logging_fails():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    upstream_reason = "Publisher Model `projects/p/locations/global/publishers/google/models/nope` was not found"
    upstream_ws = ClosingUpstreamWebSocket(
        ConnectionClosedError(rcvd=Close(1008, upstream_reason), sent=Close(1008, ""), rcvd_then_sent=True)
    )
    websocket = _client_websocket(_pending_receive)

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue",
            side_effect=RuntimeError("logging worker down"),
        ),
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    websocket.close.assert_awaited_once_with(code=1008, reason=upstream_reason)


SUCCESS_HANDLER: Final = (
    "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
    "pass_through_endpoint_logging.pass_through_async_success_handler"
)


KEY_MODEL_REFUSAL: Final = "key not allowed to access model. This key can only access models=['gpt-5.4-mini']."
KEY_MODEL_CLOSE_REASON: Final = "key not allowed to access model."


class RecordingFrameModelGate:
    def __init__(
        self,
        refusals: Mapping[str, str] = MappingProxyType({}),
        groups: Mapping[str, tuple[str, ...]] = MappingProxyType({}),
        error_type: str = "key_model_access_denied",
    ):
        self.refusals = refusals
        self.groups = groups
        self.error_type = error_type
        self.checked: list[str] = []

    async def __call__(self, websocket: object, model: str, /) -> WebsocketFrameModelVerdict:
        self.checked.append(model)
        refusal: Final = self.refusals.get(model)
        if refusal is not None:
            return WebsocketFrameModelRefused(message=refusal, error_type=self.error_type)
        return WebsocketFrameModelAllowed(access_groups=self.groups.get(model, ()))


def _received_frame(frame: str | bytes) -> Mapping[str, str | bytes]:
    if isinstance(frame, bytes):
        return {"type": "websocket.receive", "bytes": frame}
    return {"type": "websocket.receive", "text": frame}


async def _relay_client_frames(
    frames: Sequence[str | bytes],
    gate: WebsocketFrameModelGate | None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> SimpleNamespace:
    upstream_ws: Final = RecordingUpstreamWebSocket()
    websocket: Final = _client_websocket(
        AsyncMock(side_effect=[_received_frame(frame) for frame in frames] + [{"type": "websocket.disconnect"}])
    )

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(SUCCESS_HANDLER, new_callable=AsyncMock) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1",
            custom_headers={"Authorization": "Bearer sk-provider"},
            user_api_key_dict=user_api_key_dict or UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/openai/v1/realtime",
            accept_websocket=False,
            client_frame_model_gate=gate,
        )

    return SimpleNamespace(upstream=upstream_ws, client=websocket, success_handler=success_handler)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame, expected_model",
    [
        ({"type": "response.create", "model": "gpt-5.4-mini"}, "gpt-5.4-mini"),
        ({"type": "response.create", "response": {"model": "gpt-5.4"}}, "gpt-5.4"),
        ({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}}, "gpt-realtime-2.1"),
        (
            {"type": "session.update", "session": {"input_audio_transcription": {"model": "gpt-4o-transcribe"}}},
            "gpt-4o-transcribe",
        ),
        (
            {
                "type": "session.update",
                "session": {"audio": {"input": {"transcription": {"model": "gpt-transcribe"}}}},
            },
            "gpt-transcribe",
        ),
    ],
)
async def test_websocket_passthrough_checks_the_model_a_client_frame_asks_for(frame, expected_model):
    gate: Final = RecordingFrameModelGate()

    relayed: Final = await _relay_client_frames([json.dumps(frame)], gate)

    assert gate.checked == [expected_model]
    assert [call.args[0] for call in relayed.upstream.send.await_args_list] == [json.dumps(frame)]
    assert relayed.client.close.await_args_list == [call()]


@pytest.mark.asyncio
async def test_websocket_passthrough_refuses_a_frame_naming_a_model_the_key_cannot_call():
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-realtime-2.1": KEY_MODEL_REFUSAL}))
    frame: Final = json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}})

    relayed: Final = await _relay_client_frames([frame], gate)

    assert relayed.upstream.send.await_args_list == []
    assert json.loads(relayed.client.send_text.await_args.args[0]) == {
        "type": "error",
        "error": {"type": "key_model_access_denied", "message": KEY_MODEL_REFUSAL},
    }
    assert relayed.client.close.await_args_list == [call(code=1008, reason=KEY_MODEL_CLOSE_REASON)]
    relayed.upstream.close.assert_awaited()


@pytest.mark.asyncio
async def test_websocket_passthrough_closes_with_the_whole_first_sentence_of_the_refusal():
    """
    The close frame only has room for 123 bytes, so a refusal cut at that limit
    reads as a truncated number. The first sentence names the reason whole, and
    the error event before the close still carries every word with its type.
    """
    refusal: Final = "Budget has been exceeded! Key=" + "f" * 64 + " Spend=1.23456789, Budget=1.0"
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-5.4": refusal}), error_type="budget_exceeded")

    relayed: Final = await _relay_client_frames([json.dumps({"type": "response.create", "model": "gpt-5.4"})], gate)

    assert relayed.client.close.await_args_list == [call(code=1008, reason="Budget has been exceeded!")]
    assert json.loads(relayed.client.send_text.await_args.args[0])["error"] == {
        "type": "budget_exceeded",
        "message": refusal,
    }


@pytest.mark.asyncio
async def test_websocket_passthrough_refuses_the_whole_frame_when_any_named_model_is_denied():
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-4o-transcribe": KEY_MODEL_REFUSAL}))
    frame: Final = json.dumps(
        {
            "type": "session.update",
            "session": {"model": "gpt-realtime-2.1", "input_audio_transcription": {"model": "gpt-4o-transcribe"}},
        }
    )

    relayed: Final = await _relay_client_frames([frame], gate)

    assert gate.checked == ["gpt-realtime-2.1", "gpt-4o-transcribe"]
    assert relayed.upstream.send.await_args_list == []
    assert relayed.client.close.await_args_list == [call(code=1008, reason=KEY_MODEL_CLOSE_REASON)]


@pytest.mark.asyncio
async def test_websocket_passthrough_stops_relaying_after_a_refused_frame():
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-realtime-2.1": KEY_MODEL_REFUSAL}))
    frames: Final = [
        json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}}),
        json.dumps({"type": "response.create"}),
    ]

    relayed: Final = await _relay_client_frames(frames, gate)

    assert relayed.upstream.send.await_args_list == []
    assert gate.checked == ["gpt-realtime-2.1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame",
    [
        '{"type": "input_audio_buffer.append", "audio": "AAAA"}',
        '{"type": "response.create", "response": {"modalities": ["audio"]}}',
        '{"type": "session.update", "session": {"model": 42}}',
        'not json at all, but it does say "model"',
        '{"type": "session.update", "session": "model"}',
    ],
)
async def test_websocket_passthrough_forwards_frames_that_name_no_model(frame):
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-realtime-2.1": "denied"}))

    relayed: Final = await _relay_client_frames([frame], gate)

    assert gate.checked == []
    assert [call_.args[0] for call_ in relayed.upstream.send.await_args_list] == [frame]
    assert relayed.client.close.await_args_list == [call()]


@pytest.mark.asyncio
async def test_websocket_passthrough_never_bills_the_model_a_client_frame_named():
    """
    A frame is what the caller asked for, not what the provider ran. A caller
    who names a cheap model in a frame the provider ignores must not move the
    session onto that model's price, so only the provider's own frames decide
    what a session is billed as.
    """
    gate: Final = RecordingFrameModelGate()
    frames: Final = [
        json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}}),
        json.dumps({"type": "response.create", "response": {"model": "gpt-realtime-2.1-mini"}}),
    ]

    relayed: Final = await _relay_client_frames(frames, gate)

    assert gate.checked == ["gpt-realtime-2.1", "gpt-realtime-2.1-mini"]
    assert "model" not in relayed.success_handler.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame, expected_model",
    [
        ('{"type": "response.create", "\\u006dodel": "gpt-5.4"}', "gpt-5.4"),
        ('{"type": "session.update", "session": {"\\u006d\\u006fdel": "gpt-realtime-2.1"}}', "gpt-realtime-2.1"),
    ],
)
async def test_websocket_passthrough_checks_a_model_named_with_escaped_json(frame, expected_model):
    """
    JSON lets a caller spell the same key several ways, so a frame carrying
    "\\u006dodel" asks for a model just as plainly as one carrying "model" and
    has to face the same check.
    """
    gate: Final = RecordingFrameModelGate(MappingProxyType({expected_model: KEY_MODEL_REFUSAL}))

    relayed: Final = await _relay_client_frames([frame], gate)

    assert gate.checked == [expected_model]
    assert relayed.upstream.send.await_args_list == []
    assert relayed.client.close.await_args_list == [call(code=1008, reason=KEY_MODEL_CLOSE_REASON)]


@pytest.mark.asyncio
async def test_websocket_passthrough_checks_the_model_a_binary_frame_asks_for():
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-realtime-2.1": KEY_MODEL_REFUSAL}))
    frame: Final = json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}}).encode()

    relayed: Final = await _relay_client_frames([frame], gate)

    assert gate.checked == ["gpt-realtime-2.1"]
    assert relayed.upstream.send.await_args_list == []
    assert relayed.client.close.await_args_list == [call(code=1008, reason=KEY_MODEL_CLOSE_REASON)]


STORED_PROMPT_FRAMES: Final = (
    {"type": "response.create", "prompt": {"id": "pmpt_fake", "version": "2"}},
    {"type": "response.create", "response": {"prompt": {"id": "pmpt_fake"}}},
    {"type": "session.update", "session": {"prompt": {"id": "pmpt_fake"}}},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", STORED_PROMPT_FRAMES)
async def test_websocket_passthrough_refuses_a_stored_prompt_for_a_key_limited_to_some_models(frame):
    """
    A stored prompt carries its own model on the provider side, so a key held to
    a model list could reach any model through one. The gateway cannot see that
    model, so a key that is not allowed every model cannot run a stored prompt.
    """
    gate: Final = RecordingFrameModelGate(MappingProxyType({STORED_PROMPT_PROBE_MODEL: KEY_MODEL_REFUSAL}))

    relayed: Final = await _relay_client_frames([json.dumps(frame)], gate)

    error_message: Final = json.loads(relayed.client.send_text.await_args.args[0])["error"]["message"]
    close_reason: Final = relayed.client.close.await_args.kwargs["reason"]
    assert gate.checked == [STORED_PROMPT_PROBE_MODEL]
    assert relayed.upstream.send.await_args_list == []
    assert relayed.client.close.await_args.kwargs["code"] == 1008
    assert "stored prompt" in close_reason
    assert close_reason.endswith(".") and error_message.startswith(close_reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", STORED_PROMPT_FRAMES)
async def test_websocket_passthrough_forwards_a_stored_prompt_for_a_key_allowed_every_model(frame):
    gate: Final = RecordingFrameModelGate()

    relayed: Final = await _relay_client_frames([json.dumps(frame)], gate)

    assert [call_.args[0] for call_ in relayed.upstream.send.await_args_list] == [json.dumps(frame)]
    assert relayed.client.close.await_args_list == [call()]


@pytest.mark.asyncio
async def test_websocket_passthrough_keeps_the_budget_reason_when_a_stored_prompt_is_refused_for_spend():
    refusal: Final = "Budget has been exceeded! Key=hashed Spend=2.0, Budget=1.0"
    gate: Final = RecordingFrameModelGate(
        MappingProxyType({STORED_PROMPT_PROBE_MODEL: refusal}), error_type="budget_exceeded"
    )

    relayed: Final = await _relay_client_frames([json.dumps(STORED_PROMPT_FRAMES[0])], gate)

    assert json.loads(relayed.client.send_text.await_args.args[0])["error"] == {
        "type": "budget_exceeded",
        "message": refusal,
    }


@pytest.mark.asyncio
async def test_websocket_passthrough_checks_the_model_a_hosted_tool_names():
    """A hosted tool such as image generation runs its own model, so that model gets the same check as the turn's"""
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-image-2": KEY_MODEL_REFUSAL}))
    frame: Final = {
        "type": "response.create",
        "model": "gpt-5.4-mini",
        "tools": [{"type": "web_search"}, {"type": "image_generation", "model": "gpt-image-2"}],
    }

    relayed: Final = await _relay_client_frames([json.dumps(frame)], gate)

    assert gate.checked == ["gpt-5.4-mini", "gpt-image-2"]
    assert relayed.upstream.send.await_args_list == []
    assert relayed.client.close.await_args.kwargs["code"] == 1008


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame",
    [
        {"type": "response.create", "model": "gpt-5.4-mini", "tools": [{"type": "image_generation"}]},
        {"type": "response.create", "response": {"tools": [{"type": "image_generation", "model": None}]}},
    ],
)
async def test_websocket_passthrough_refuses_an_image_tool_without_a_model_for_a_key_limited_to_some_models(frame):
    gate: Final = RecordingFrameModelGate(MappingProxyType({STORED_PROMPT_PROBE_MODEL: KEY_MODEL_REFUSAL}))

    relayed: Final = await _relay_client_frames([json.dumps(frame)], gate)

    assert gate.checked[-1] == STORED_PROMPT_PROBE_MODEL
    assert relayed.upstream.send.await_args_list == []
    assert "image_generation tool has to name its model" in relayed.client.close.await_args.kwargs["reason"]


@pytest.mark.asyncio
async def test_websocket_passthrough_checks_a_frame_only_the_standard_json_parser_reads():
    """A lone surrogate escape is valid JSON syntax the fast parser refuses, so the frame is still checked"""
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-5.4": KEY_MODEL_REFUSAL}))
    frame: Final = '{"type": "response.create", "model": "gpt-5.4", "metadata": {"note": "\\ud800"}}'

    relayed: Final = await _relay_client_frames([frame], gate)

    assert gate.checked == ["gpt-5.4"]
    assert relayed.upstream.send.await_args_list == []


@pytest.mark.asyncio
async def test_websocket_passthrough_forwards_binary_audio_untouched():
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-realtime-2.1": "denied"}))
    audio: Final = bytes(range(256)) * 4

    relayed: Final = await _relay_client_frames([audio], gate)

    assert gate.checked == []
    assert [call_.args[0] for call_ in relayed.upstream.send.await_args_list] == [audio]


@pytest.mark.asyncio
async def test_websocket_passthrough_without_a_frame_gate_forwards_every_frame():
    frame: Final = json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1"}})

    relayed: Final = await _relay_client_frames([frame], None)

    assert [call_.args[0] for call_ in relayed.upstream.send.await_args_list] == [frame]
    assert "model" not in relayed.success_handler.call_args.kwargs


REALTIME_SESSION_CREATED: Final = json.dumps(
    {"type": "session.created", "session": {"id": "sess_fake", "model": "gpt-realtime-2.1"}}
)
REALTIME_RESPONSE_DONE: Final = json.dumps(
    {
        "type": "response.done",
        "response": {"status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}},
    }
)


@pytest.mark.asyncio
async def test_websocket_passthrough_still_bills_a_session_the_client_walked_out_of():
    """
    A realtime client closes the moment it has the answer it asked for, so the
    next frame the provider sends lands on a socket that is already gone. That
    is how a session ends, not a gateway failure, and the turns the caller
    already used still have to reach spend, including the last frame the client
    never collected.
    """
    upstream_ws: Final = FakeUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        REALTIME_RESPONSE_DONE,
        json.dumps({"type": "response.output_text.delta", "delta": "too late"}),
    )
    websocket: Final = _client_websocket(_pending_receive)
    websocket.send_text = AsyncMock(side_effect=[None, None, WebSocketDisconnect(code=1006)])

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(SUCCESS_HANDLER, new_callable=AsyncMock) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1",
            custom_headers={"Authorization": "Bearer sk-provider"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/openai_passthrough/v1/realtime",
            accept_websocket=False,
        )

    relayed_frames: Final = success_handler.call_args.kwargs["response_body"]
    assert [frame["type"] for frame in relayed_frames] == [
        "session.created",
        "response.done",
        "response.output_text.delta",
    ]


class ScriptedUpstreamWebSocket:
    """Answers each client frame with its scripted reply"""

    def __init__(self, *opening: str, replies: Sequence[Sequence[str]] = ()):
        self._frames: asyncio.Queue[str | None] = asyncio.Queue()
        for frame in opening:
            self._frames.put_nowait(frame)
        self._replies = iter(replies)
        self._closed = False
        self.send = AsyncMock(side_effect=self._reply)
        self.close = AsyncMock(side_effect=self._flush_and_close)

    async def _reply(self, frame: str | bytes) -> None:
        for reply in next(self._replies, ()):
            self._frames.put_nowait(reply)

    async def _flush_and_close(self, *args: object, **kwargs: object) -> None:
        if self._closed:
            return
        self._closed = True
        self._frames.put_nowait(None)
        while not self._frames.empty():
            await asyncio.sleep(0)

    async def recv(self, decode: bool | None = None) -> str:
        from websockets.exceptions import ConnectionClosedOK
        from websockets.frames import Close

        frame: Final = await self._frames.get()
        if frame is None:
            raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=Close(1000, ""), rcvd_then_sent=True)
        return frame


def _turn_taking_client(frames: Sequence[str], answered_by: str, answers_due: Sequence[int] | None = None) -> MagicMock:
    """A client that sends each frame, and then leaves, once the answers due by then reached it (by default the
    answer to every earlier frame), and that Starlette refuses to send to once it is closed"""
    from starlette.websockets import WebSocketState

    delivered: Final[list[str]] = []
    script: Final = iter(frames)
    receives: Final = iter(range(len(frames) + 1) if answers_due is None else answers_due)

    async def receive():
        answers_due: Final = next(receives)
        while sum(answered_by in text for text in delivered) < answers_due:
            await asyncio.sleep(0)
        frame: Final = next(script, None)
        return {"type": "websocket.disconnect"} if frame is None else _received_frame(frame)

    websocket: Final = _client_websocket(receive)

    async def send_text(text: str) -> None:
        if websocket.application_state == WebSocketState.DISCONNECTED:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        delivered.append(text)

    websocket.send_text = AsyncMock(side_effect=send_text)
    return websocket


async def _relay_turns(
    client: MagicMock,
    upstream_ws: ScriptedUpstreamWebSocket,
    gate: WebsocketFrameModelGate,
    endpoint: str = "/openai_passthrough/v1/responses",
    target: str = "wss://api.openai.com/v1/responses",
    opening_access_groups: Sequence[str] = (),
    walkout_turn_drain_seconds: float = 0.05,
) -> SimpleNamespace:
    with (
        _patched_websocket_passthrough_environment(upstream_ws) as environment,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock) as success_handler,
    ):
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target=target,
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="hashed-key", matched_model_access_groups=list(opening_access_groups)
                ),
                forward_headers=False,
                endpoint=endpoint,
                accept_websocket=False,
                client_frame_model_gate=gate,
                upstream_frame_kind=openai_websocket_frame_kind,
                walkout_turn_drain_seconds=walkout_turn_drain_seconds,
            ),
            timeout=10,
        )
    return SimpleNamespace(success_handler=success_handler, proxy_logging=environment.proxy_logging)


def _responses_turn(model: str) -> list[str]:
    return [_responses_turn_started(model), _responses_turn_ended(model)]


def _responses_turn_started(model: str) -> str:
    return json.dumps({"type": "response.created", "response": {"model": model}})


def _responses_turn_ended(model: str) -> str:
    return json.dumps(
        {
            "type": "response.completed",
            "response": {"model": model, "usage": {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12}},
        }
    )


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_each_turn_on_its_own_row_charged_to_the_groups_that_allowed_it():
    """
    One socket can run a model from one access group and then a model from
    another. Each turn has to reach spend as it finishes, under its own call,
    and be charged to the group that let its model through, so a group budget
    sees its share during the session and never pays for the other group's turn.
    """
    gate: Final = RecordingFrameModelGate(
        groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",), "gpt-5.4": ("tier-b",)}),
    )
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4"}),
        ],
        answered_by='"response.completed"',
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[_responses_turn("gpt-5.4-mini"), _responses_turn("gpt-5.4")]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate)

    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [[frame["response"]["model"] for frame in row["response_body"]] for row in rows] == [
        ["gpt-5.4-mini", "gpt-5.4-mini"],
        ["gpt-5.4", "gpt-5.4"],
    ]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [
        ["tier-a"],
        ["tier-b"],
    ]
    assert [row["litellm_params"]["metadata"]["user_api_key"] for row in rows] == ["hashed-key", "hashed-key"]
    assert rows[0]["litellm_call_id"] != rows[1]["litellm_call_id"]
    assert rows[1]["start_time"] == rows[0]["end_time"]
    relayed.proxy_logging.post_call_failure_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_websocket_passthrough_holds_the_keys_parallel_slot_until_the_session_ends():
    """
    A key allowed one parallel request holds that slot for as long as its
    socket stays open. A turn that finishes and reaches spend mid-session must
    not free it, or a second session gets in while the first is still running.
    """
    limiter_cache: Final = DualCache()
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(limiter_cache))
    key: Final = UserAPIKeyAuth(api_key=hash_token("sk-one-socket"), max_parallel_requests=1)
    logged_rows: Final[list[asyncio.Task[None]]] = []

    async def admit(user_api_key_dict: UserAPIKeyAuth, data: dict[str, object], call_type: str) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=limiter_cache, data=data, call_type=call_type
        )

    async def release(data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: object) -> None:
        await limiter.async_post_call_success_hook(data=data, user_api_key_dict=user_api_key_dict, response=response)

    async def log_row(**row: object) -> None:
        await limiter.async_log_success_event(
            kwargs=row, response_obj=None, start_time=row["start_time"], end_time=row["end_time"]
        )

    async def opens_another_session() -> bool:
        await asyncio.gather(*logged_rows)
        try:
            await asyncio.create_task(
                admit(key, {"litellm_call_id": str(uuid.uuid4())}, "pass_through_endpoint"),
                context=contextvars.Context(),
            )
        except ProxyRateLimitError:
            return False
        return True

    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4-mini"})], answered_by='"response.completed"'
    )
    take_frame: Final = client.receive
    while_open: Final[list[bool]] = []

    async def receive() -> Mapping[str, str | bytes]:
        message: Final = await take_frame()
        if message["type"] == "websocket.disconnect":
            while_open.append(await opens_another_session())
        return message

    client.receive = receive

    with (
        _patched_websocket_passthrough_environment(
            ScriptedUpstreamWebSocket(replies=[_responses_turn("gpt-5.4-mini")])
        ) as environment,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as worker,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock, side_effect=log_row),
    ):
        environment.proxy_logging.pre_call_hook = AsyncMock(side_effect=admit)
        environment.proxy_logging.post_call_success_hook = AsyncMock(side_effect=release)
        worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: logged_rows.append(asyncio.create_task(async_coroutine))
        )
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
                walkout_turn_drain_seconds=0.05,
            ),
            timeout=10,
        )
        after_close: Final = await opens_another_session()

    assert len(logged_rows) == 1
    assert (while_open, after_close) == ([False], True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "models, upstream_refuses, while_open",
    [
        ((), False, [False]),
        (("gpt-5.4-mini",), False, [False]),
        (("gpt-5.4-mini", "gpt-5.4"), False, [False]),
        ((), True, []),
    ],
    ids=["no-turn", "one-turn", "two-turns", "upstream-refused"],
)
async def test_websocket_passthrough_frees_one_legacy_parallel_slot_only_when_the_session_ends(
    models: tuple[str, ...], upstream_refuses: bool, while_open: list[bool]
):
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: datetime(2026, 1, 31, 23, 59, 30)
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter
    key: Final = UserAPIKeyAuth(api_key=hash_token("sk-legacy-socket"), max_parallel_requests=2)
    logged_rows: Final[list[asyncio.Task[None]]] = []
    seen_while_open: Final[list[bool]] = []

    async def admit(user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=DualCache(), data=data, call_type=call_type
        )

    async def log_row(**row: object) -> None:
        await limiter.async_log_success_event(
            kwargs=row, response_obj=None, start_time=row["start_time"], end_time=row["end_time"]
        )

    async def opens_another_session() -> bool:
        await asyncio.gather(*logged_rows)
        try:
            await admit(key, {}, "pass_through_endpoint")
        except ProxyRateLimitError:
            return False
        return True

    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": model}) for model in models],
        answered_by='"response.completed"',
    )
    take_frame: Final = client.receive

    async def receive() -> Mapping[str, str | bytes]:
        message: Final = await take_frame()
        if message["type"] == "websocket.disconnect":
            seen_while_open.append(await opens_another_session())
        return message

    client.receive = receive
    await admit(key, {}, "pass_through_endpoint")

    with ExitStack() as stack:
        proxy_logging: Final = stack.enter_context(
            _patched_websocket_passthrough_environment(
                ScriptedUpstreamWebSocket(replies=[_responses_turn(model) for model in models])
            )
        ).proxy_logging
        worker: Final = stack.enter_context(
            patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER")
        )
        stack.enter_context(patch(SUCCESS_HANDLER, new_callable=AsyncMock, side_effect=log_row))
        if upstream_refuses:
            stack.enter_context(
                patch(
                    "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
                    side_effect=OSError("upstream refused the socket"),
                )
            )
        proxy_logging.pre_call_hook = AsyncMock(side_effect=admit)
        proxy_logging.arelease_responses_websocket_slot = proxy_logging_obj.arelease_responses_websocket_slot
        proxy_logging.leave_responses_websocket_reservation_to_close = (
            proxy_logging_obj.leave_responses_websocket_reservation_to_close
        )
        proxy_logging.arelease_refused_responses_websocket_slot = (
            proxy_logging_obj.arelease_refused_responses_websocket_slot
        )
        worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: logged_rows.append(asyncio.create_task(async_coroutine))
        )
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
                walkout_turn_drain_seconds=0.05,
            ),
            timeout=10,
        )
    after_close: Final = (await opens_another_session(), await opens_another_session())

    assert len(logged_rows) == len(models)
    assert (seen_while_open, after_close) == (while_open, (True, False))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_replies", "answers_due", "rows_and_sessions_after_close"),
    [
        pytest.param([_responses_turn("gpt-5.4-mini")], None, (1, (True, False)), id="turn_finished"),
        pytest.param([], (0, 0), (0, (False, False)), id="turn_left_unfinished"),
    ],
)
async def test_websocket_passthrough_gives_back_its_tpm_reservation_only_once_its_turns_finish(
    upstream_replies: Sequence[Sequence[str]],
    answers_due: Sequence[int] | None,
    rows_and_sessions_after_close: tuple[int, tuple[bool, bool]],
):
    limiter_cache: Final = DualCache()
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(limiter_cache))
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter
    key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-tpm-socket"), tpm_limit=100, metadata={"default_estimated_output_tokens": 60}
    )
    logged_rows: Final[list[asyncio.Task[None]]] = []

    async def admit(user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=limiter_cache, data=dict(data), call_type=call_type
        )

    async def log_row(**row: object) -> None:
        await limiter.async_log_success_event(
            kwargs=row, response_obj=None, start_time=row["start_time"], end_time=row["end_time"]
        )

    async def opens_another_session() -> bool:
        await asyncio.gather(*logged_rows)
        try:
            await asyncio.create_task(
                admit(key, {"litellm_call_id": str(uuid.uuid4())}, "pass_through_endpoint"),
                context=contextvars.Context(),
            )
        except ProxyRateLimitError:
            return False
        return True

    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4-mini"})],
        answered_by='"response.completed"',
        answers_due=answers_due,
    )
    take_frame: Final = client.receive
    while_open: Final[list[bool]] = []

    async def receive() -> Mapping[str, str | bytes]:
        message: Final = await take_frame()
        if message["type"] == "websocket.disconnect":
            while_open.append(await opens_another_session())
        return message

    client.receive = receive

    with (
        _patched_websocket_passthrough_environment(ScriptedUpstreamWebSocket(replies=upstream_replies)) as environment,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as worker,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock, side_effect=log_row),
    ):
        proxy_logging: Final = environment.proxy_logging
        proxy_logging.pre_call_hook = AsyncMock(side_effect=admit)
        proxy_logging.arelease_responses_websocket_slot = proxy_logging_obj.arelease_responses_websocket_slot
        proxy_logging.leave_responses_websocket_reservation_to_close = (
            proxy_logging_obj.leave_responses_websocket_reservation_to_close
        )
        proxy_logging.arelease_refused_responses_websocket_slot = (
            proxy_logging_obj.arelease_refused_responses_websocket_slot
        )
        worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: logged_rows.append(asyncio.create_task(async_coroutine))
        )
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
                walkout_turn_drain_seconds=0.05,
            ),
            timeout=10,
        )
    after_close: Final = (await opens_another_session(), await opens_another_session())

    assert while_open == [False]
    assert (len(logged_rows), after_close) == rows_and_sessions_after_close


@dataclass(frozen=True, slots=True)
class _TpmLimitedKey:
    limiter: RustParallelRequestLimiter
    cache: DualCache
    key: UserAPIKeyAuth
    proxy_logging_obj: ProxyLogging

    @classmethod
    def new(cls, api_key: str) -> "_TpmLimitedKey":
        cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(cache))
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter
        key: Final = UserAPIKeyAuth(
            api_key=hash_token(api_key), tpm_limit=100, metadata={"default_estimated_output_tokens": 60}
        )
        return cls(limiter=limiter, cache=cache, key=key, proxy_logging_obj=proxy_logging_obj)

    async def admit(self, user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> None:
        await self.limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=self.cache, data=dict(data), call_type=call_type
        )

    async def log_row(self, **row: object) -> None:
        await self.limiter.async_log_success_event(
            kwargs=row, response_obj=None, start_time=row["start_time"], end_time=row["end_time"]
        )

    async def admits_another_session(self) -> bool:
        try:
            await asyncio.create_task(
                self.admit(self.key, {"litellm_call_id": str(uuid.uuid4())}, "pass_through_endpoint"),
                context=contextvars.Context(),
            )
        except ProxyRateLimitError:
            return False
        return True


@pytest.mark.asyncio
async def test_websocket_passthrough_holds_its_tpm_reservation_until_its_turn_rows_charge_their_usage():
    limited: Final = _TpmLimitedKey.new("sk-socket-turn-rows")
    rows: Final[list[asyncio.Task[None]]] = []
    admitted_while_its_turn_logged: Final[list[bool]] = []

    async def log_row(**row: object) -> None:
        admitted_while_its_turn_logged.append(await limited.admits_another_session())
        await limited.log_row(**row)

    async def logged_later(row: Coroutine[object, object, None]) -> None:
        await asyncio.sleep(0.05)
        await row

    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4-mini"})], answered_by='"response.completed"'
    )
    with (
        _patched_websocket_passthrough_environment(
            ScriptedUpstreamWebSocket(replies=[_responses_turn("gpt-5.4-mini")])
        ) as environment,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as worker,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock, side_effect=log_row),
    ):
        proxy_logging: Final = environment.proxy_logging
        proxy_logging.pre_call_hook = AsyncMock(side_effect=limited.admit)
        proxy_logging.arelease_responses_websocket_slot = limited.proxy_logging_obj.arelease_responses_websocket_slot
        proxy_logging.leave_responses_websocket_reservation_to_close = (
            limited.proxy_logging_obj.leave_responses_websocket_reservation_to_close
        )
        proxy_logging.arelease_refused_responses_websocket_slot = (
            limited.proxy_logging_obj.arelease_refused_responses_websocket_slot
        )
        worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: rows.append(asyncio.create_task(logged_later(async_coroutine)))
        )
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=limited.key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
                walkout_turn_drain_seconds=0.05,
            ),
            timeout=10,
        )
    await asyncio.gather(*rows)

    assert admitted_while_its_turn_logged == [False]
    assert await limited.admits_another_session()


@pytest.mark.asyncio
async def test_websocket_passthrough_cancelled_mid_turn_keeps_its_tpm_reservation():
    limited: Final = _TpmLimitedKey.new("sk-socket-cancelled-mid-turn")
    upstream_ws: Final = ScriptedUpstreamWebSocket(replies=[[]])
    client_leaves: Final = asyncio.Event()
    frames: Final = iter([_received_frame(json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}))])

    async def receive() -> Mapping[str, str | bytes]:
        frame: Final = next(frames, None)
        if frame is not None:
            return frame
        await client_leaves.wait()
        return {"type": "websocket.disconnect"}

    async def turn_sent_upstream() -> None:
        while upstream_ws.send.await_count == 0:
            await asyncio.sleep(0)

    with _patched_websocket_passthrough_environment(upstream_ws) as environment:
        proxy_logging: Final = environment.proxy_logging
        proxy_logging.pre_call_hook = AsyncMock(side_effect=limited.admit)
        proxy_logging.arelease_responses_websocket_slot = limited.proxy_logging_obj.arelease_responses_websocket_slot
        proxy_logging.leave_responses_websocket_reservation_to_close = (
            limited.proxy_logging_obj.leave_responses_websocket_reservation_to_close
        )
        proxy_logging.arelease_refused_responses_websocket_slot = (
            limited.proxy_logging_obj.arelease_refused_responses_websocket_slot
        )
        session: Final = asyncio.create_task(
            websocket_passthrough_request(
                websocket=_client_websocket(receive),
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=limited.key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
            )
        )
        await asyncio.wait_for(turn_sent_upstream(), timeout=10)
        tasks_before_the_cancel: Final = asyncio.all_tasks()
        session.cancel()
        with pytest.raises(asyncio.CancelledError):
            await session
        await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - tasks_before_the_cancel)), timeout=10)
        admitted_after_the_cancel: Final = await limited.admits_another_session()
        client_leaves.set()
        await upstream_ws.close()

    assert not admitted_after_the_cancel


@pytest.mark.asyncio
async def test_websocket_passthrough_without_a_turn_classifier_leaves_its_tpm_reservation_to_its_session_row():
    limited: Final = _TpmLimitedKey.new("sk-socket-session-row")
    rows: Final[list[asyncio.Task[None]]] = []
    session_row_may_log: Final = asyncio.Event()

    async def logged_once_allowed(row: Coroutine[object, object, None]) -> None:
        await session_row_may_log.wait()
        await row

    client: Final = _turn_taking_client([json.dumps({"type": "ping"})], answered_by='"pong"')
    with (
        _patched_websocket_passthrough_environment(
            ScriptedUpstreamWebSocket(replies=[[json.dumps({"type": "pong"})]])
        ) as environment,
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as worker,
        patch(SUCCESS_HANDLER, new_callable=AsyncMock, side_effect=limited.log_row),
    ):
        proxy_logging: Final = environment.proxy_logging
        proxy_logging.pre_call_hook = AsyncMock(side_effect=limited.admit)
        proxy_logging.arelease_responses_websocket_slot = limited.proxy_logging_obj.arelease_responses_websocket_slot
        proxy_logging.leave_responses_websocket_reservation_to_close = (
            limited.proxy_logging_obj.leave_responses_websocket_reservation_to_close
        )
        proxy_logging.arelease_refused_responses_websocket_slot = (
            limited.proxy_logging_obj.arelease_refused_responses_websocket_slot
        )
        worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: rows.append(asyncio.create_task(logged_once_allowed(async_coroutine)))
        )
        await asyncio.wait_for(
            websocket_passthrough_request(
                websocket=client,
                target="wss://live.example.com/v1/session",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=limited.key,
                forward_headers=False,
                endpoint="/live/v1/session",
                accept_websocket=False,
            ),
            timeout=2,
        )
        admitted_before_its_session_row: Final = await limited.admits_another_session()
        session_row_may_log.set()
        await asyncio.gather(*rows)

    assert (admitted_before_its_session_row, len(rows)) == (False, 1)


@pytest.mark.asyncio
async def test_websocket_passthrough_refused_by_a_later_pre_call_hook_frees_its_tpm_reservation():
    limiter_cache: Final = DualCache()
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(limiter_cache))
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter
    key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-refused-socket"), tpm_limit=100, metadata={"default_estimated_output_tokens": 60}
    )

    async def admit(user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=limiter_cache, data=dict(data), call_type=call_type
        )

    async def admit_then_refuse(user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str) -> None:
        await admit(user_api_key_dict, data, call_type)
        raise HTTPException(status_code=429, detail="Max iterations exceeded")

    async def opens_another_session() -> bool:
        try:
            await asyncio.create_task(
                admit(key, {"litellm_call_id": str(uuid.uuid4())}, "pass_through_endpoint"),
                context=contextvars.Context(),
            )
        except ProxyRateLimitError:
            return False
        return True

    async def refused_session() -> None:
        with _patched_websocket_passthrough_environment(ScriptedUpstreamWebSocket()) as environment:
            proxy_logging: Final = environment.proxy_logging
            proxy_logging.pre_call_hook = AsyncMock(side_effect=admit_then_refuse)
            proxy_logging.arelease_responses_websocket_slot = proxy_logging_obj.arelease_responses_websocket_slot
            proxy_logging.leave_responses_websocket_reservation_to_close = (
                proxy_logging_obj.leave_responses_websocket_reservation_to_close
            )
            proxy_logging.arelease_refused_responses_websocket_slot = (
                proxy_logging_obj.arelease_refused_responses_websocket_slot
            )
            await websocket_passthrough_request(
                websocket=_turn_taking_client([], answered_by='"response.completed"'),
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
            )

    with pytest.raises(HTTPException, match="Max iterations exceeded"):
        await asyncio.create_task(refused_session(), context=contextvars.Context())

    assert (await opens_another_session(), await opens_another_session()) == (True, False)


@pytest.mark.asyncio
async def test_websocket_passthrough_rejected_by_its_upstream_in_a_later_minute_leaves_that_minutes_tpm_alone():
    clock: Final = [datetime(2026, 11, 9, 12, 0, 0)]
    limiter_cache: Final = DualCache()
    limiter: Final = RustParallelRequestLimiter(
        internal_usage_cache=InternalUsageCache(limiter_cache), time_provider=lambda: clock[-1]
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter
    key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-rejected-socket"), tpm_limit=1_000, metadata={"default_estimated_output_tokens": 60}
    )
    key_tokens: Final = RateLimitScope("api_key", key.api_key or "").counter("tokens")

    async def admit_then_roll_the_window(
        user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object], call_type: str
    ) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=limiter_cache, data=dict(data), call_type=call_type
        )
        clock.append(clock[-1] + timedelta(seconds=limiter.window_size + 1))
        await atomic_check_and_increment_by_n(
            limiter,
            descriptors=[
                {
                    "key": "api_key",
                    "value": key.api_key or "",
                    "rate_limit": {"tokens_per_unit": 1_000, "window_size": limiter.window_size},
                }
            ],
            increments=[{"tokens": 20}],
        )

    async def rejected_session() -> None:
        with (
            _patched_websocket_passthrough_environment(ScriptedUpstreamWebSocket()) as environment,
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
                side_effect=_websocket_connect_failure("rejected_handshake"),
            ),
        ):
            proxy_logging: Final = environment.proxy_logging
            proxy_logging.pre_call_hook = AsyncMock(side_effect=admit_then_roll_the_window)
            proxy_logging.post_call_failure_hook = AsyncMock(side_effect=limiter.async_post_call_failure_hook)
            proxy_logging.arelease_responses_websocket_slot = proxy_logging_obj.arelease_responses_websocket_slot
            proxy_logging.leave_responses_websocket_reservation_to_close = (
                proxy_logging_obj.leave_responses_websocket_reservation_to_close
            )
            proxy_logging.arelease_refused_responses_websocket_slot = (
                proxy_logging_obj.arelease_refused_responses_websocket_slot
            )
            await websocket_passthrough_request(
                websocket=_client_websocket(_pending_receive),
                target="wss://api.openai.com/v1/responses",
                custom_headers={"Authorization": "Bearer sk-provider"},
                user_api_key_dict=key,
                forward_headers=False,
                endpoint="/openai_passthrough/v1/responses",
                accept_websocket=False,
                client_frame_model_gate=RecordingFrameModelGate(),
                upstream_frame_kind=openai_websocket_frame_kind,
            )
            proxy_logging.post_call_failure_hook.assert_awaited_once()

    before_the_socket: Final = asyncio.all_tasks()
    await asyncio.create_task(rejected_session(), context=contextvars.Context())
    await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before_the_socket)), timeout=5)

    assert int(limiter.rate_limits.local((key_tokens,))[0] or 0) == 20


@pytest.mark.asyncio
async def test_websocket_passthrough_charges_pipelined_turns_to_the_frame_that_asked_for_each():
    """
    A client can send its next response.create before the provider finished the
    last one, and the provider then runs them one after the other. Each turn
    still has to reach spend under the groups that let its own frame through,
    and under the model that frame asked for, even when the provider answers
    under a dated snapshot name a per-model budget was never set on.
    """
    gate: Final = RecordingFrameModelGate(
        groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",), "gpt-5.4": ("tier-b",)}),
    )
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4"}),
        ],
        answered_by='"response.completed"',
        answers_due=(0, 0, 2),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[_responses_turn("gpt-5.4-mini-2099-01-01"), _responses_turn("gpt-5.4-2099-01-01")]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate)

    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [[frame["response"]["model"] for frame in row["response_body"]] for row in rows] == [
        ["gpt-5.4-mini-2099-01-01", "gpt-5.4-mini-2099-01-01"],
        ["gpt-5.4-2099-01-01", "gpt-5.4-2099-01-01"],
    ]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [
        ["tier-a"],
        ["tier-b"],
    ]
    assert [row["litellm_params"]["metadata"]["model_group"] for row in rows] == ["gpt-5.4-mini", "gpt-5.4"]


def _responses_error(code: str) -> str:
    return json.dumps({"type": "error", "status": 400, "error": {"type": "invalid_request_error", "code": code}})


def _on_lane(frame: str, stream_id: str) -> str:
    return json.dumps({**json.loads(frame), "stream_id": stream_id})


@pytest.mark.asyncio
async def test_websocket_passthrough_charges_turns_after_a_refused_frame_to_the_frames_that_asked_for_them():
    """
    The provider answers a response.create it cannot run, one naming no model
    or a stale previous_response_id, with an error event and keeps the socket
    open. Those frames never run, so each later turn still has to reach spend
    under the groups and model its own frame asked for.
    """
    gate: Final = RecordingFrameModelGate(
        groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",), "gpt-5.4": ("tier-b",)}),
    )
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "input": "hi"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4", "previous_response_id": "resp_gone"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4"}),
        ],
        answered_by='"response.completed"',
        answers_due=(0, 0, 0, 0, 2),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[
            [_responses_error("missing_required_parameter")],
            [_responses_error("previous_response_not_found")],
            _responses_turn("gpt-5.4-mini-2099-01-01"),
            _responses_turn("gpt-5.4-2099-01-01"),
        ]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate)

    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [row["litellm_params"]["metadata"]["model_group"] for row in rows] == ["gpt-5.4-mini", "gpt-5.4"]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [
        ["tier-a"],
        ["tier-b"],
    ]


@pytest.mark.asyncio
async def test_websocket_passthrough_charges_turns_on_parallel_lanes_to_the_frame_that_asked_for_each():
    """
    A client can put each response.create on its own stream_id lane, and the
    provider runs lanes side by side, so a later frame's turn can end first.
    Each turn still has to reach spend on its own row, under the groups and
    model its own frame asked for.
    """
    gate: Final = RecordingFrameModelGate(
        groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",), "gpt-5.4": ("tier-b",)}),
    )
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "stream_id": "slow", "model": "gpt-5.4"}),
            json.dumps({"type": "response.create", "stream_id": "fast", "model": "gpt-5.4-mini"}),
        ],
        answered_by='"response.completed"',
        answers_due=(0, 0, 2),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[
            [_on_lane(_responses_turn_started("gpt-5.4"), "slow")],
            [
                *(_on_lane(frame, "fast") for frame in _responses_turn("gpt-5.4-mini")),
                _on_lane(_responses_turn_ended("gpt-5.4"), "slow"),
            ],
        ]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate)

    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [[(frame["stream_id"], frame["response"]["model"]) for frame in row["response_body"]] for row in rows] == [
        [("fast", "gpt-5.4-mini"), ("fast", "gpt-5.4-mini")],
        [("slow", "gpt-5.4"), ("slow", "gpt-5.4")],
    ]
    assert [row["litellm_params"]["metadata"]["model_group"] for row in rows] == ["gpt-5.4-mini", "gpt-5.4"]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [
        ["tier-a"],
        ["tier-b"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_id", ["", 7])
async def test_websocket_passthrough_refuses_a_frame_on_a_lane_the_provider_error_cannot_name(stream_id):
    """
    The provider refuses a frame with an invalid stream_id through an error that
    names no lane (OpenAI WebSocket mode guide, "Errors to handle", read
    2026-11-02, which also says an empty stream_id is invalid). Relayed, that
    error would refuse a turn waiting on the default lane instead, and that turn
    would reach spend without the groups its own frame asked for.
    """
    gate: Final = RecordingFrameModelGate()
    allowed: Final = json.dumps({"type": "response.create", "model": "gpt-5.4-mini"})

    relayed: Final = await _relay_client_frames(
        [allowed, json.dumps({"type": "response.create", "stream_id": stream_id, "model": "gpt-5.4-mini"})], gate
    )

    assert [sent.args[0] for sent in relayed.upstream.send.await_args_list] == [allowed]
    assert json.loads(relayed.client.send_text.await_args.args[0])["type"] == "error"
    assert relayed.client.close.await_args.kwargs["code"] == 1008


@pytest.mark.asyncio
async def test_websocket_passthrough_charges_realtime_turns_to_the_session_the_key_opened():
    """
    A realtime session runs the model it was opened on, so its turns stay
    charged to the groups and the model the key opened it with, whatever model
    a later session.update or response.create names.
    """
    gate: Final = RecordingFrameModelGate(groups=MappingProxyType({"gpt-realtime-2.1-mini": ("tier-b",)}))
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "session.update", "session": {"model": "gpt-realtime-2.1-mini"}}),
            json.dumps({"type": "response.create", "response": {"model": "gpt-realtime-2.1-mini"}}),
        ],
        answered_by='"type"',
        answers_due=(1, 2, 4),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[
            [json.dumps({"type": "session.updated"})],
            [json.dumps({"type": "response.created", "response": {"status": "in_progress"}}), REALTIME_RESPONSE_DONE],
        ],
    )

    relayed: Final = await _relay_turns(
        client,
        upstream_ws,
        gate,
        "/openai/v1/realtime",
        target="wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1",
        opening_access_groups=("tier-a",),
    )

    assert gate.checked == ["gpt-realtime-2.1-mini", "gpt-realtime-2.1-mini"]
    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [["tier-a"]]
    assert [row["litellm_params"]["metadata"]["model_group"] for row in rows] == ["gpt-realtime-2.1"]


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_no_spend_row_for_a_session_refused_before_any_answer():
    """A session refused at its first frame ran nothing, so its only record is the refusal, not an extra $0 row"""
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-5.4": KEY_MODEL_REFUSAL}))
    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4"})], answered_by='"error"'
    )

    relayed: Final = await _relay_turns(client, ScriptedUpstreamWebSocket(), gate)

    assert relayed.success_handler.call_args_list == []


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_the_unfinished_turn_a_client_walked_out_of():
    """
    A client can leave while a later turn is still running. That turn never
    ends, but it was started and may be billed, so it still gets its own row.
    """
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}),
            json.dumps({"type": "response.create", "model": "gpt-5.4"}),
        ],
        answered_by='"response.created"',
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[_responses_turn("gpt-5.4-mini"), [_responses_turn_started("gpt-5.4")]]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate())

    assert [
        [
            json.loads(frame)["type"] if isinstance(frame, str) else frame["type"]
            for frame in logged.kwargs["response_body"]
        ]
        for logged in relayed.success_handler.call_args_list
    ] == [["response.created", "response.completed"], ["response.created"]]


@pytest.mark.asyncio
async def test_websocket_passthrough_charges_each_lane_a_client_walked_out_of_to_the_frame_that_started_it():
    """
    A client can leave while turns on several stream_id lanes are still
    running. Each unfinished turn still gets its own row, under the groups and
    model its own frame asked for.
    """
    gate: Final = RecordingFrameModelGate(
        groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",), "gpt-5.4": ("tier-b",)}),
    )
    client: Final = _turn_taking_client(
        [
            json.dumps({"type": "response.create", "stream_id": "slow", "model": "gpt-5.4"}),
            json.dumps({"type": "response.create", "stream_id": "fast", "model": "gpt-5.4-mini"}),
        ],
        answered_by='"response.created"',
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        replies=[
            [_on_lane(_responses_turn_started("gpt-5.4"), "slow")],
            [_on_lane(_responses_turn_started("gpt-5.4-mini"), "fast")],
        ]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate)

    rows: Final = [logged.kwargs for logged in relayed.success_handler.call_args_list]
    assert [[frame["stream_id"] for frame in row["response_body"]] for row in rows] == [["slow"], ["fast"]]
    assert [row["litellm_params"]["metadata"]["model_group"] for row in rows] == ["gpt-5.4", "gpt-5.4-mini"]
    assert [row["litellm_params"]["metadata"][MODEL_ACCESS_GROUP_METADATA_KEY] for row in rows] == [
        ["tier-b"],
        ["tier-a"],
    ]


class UpstreamFinishingTheTurnAfterTheClientLeft:
    """Starts a turn for each client frame, unless it only answers once the client left, sends the rest of the session
    once the client left, and stops once closed"""

    def __init__(
        self,
        client_left: asyncio.Event,
        started: str | None,
        rest_of_the_turn: Sequence[str],
        opening: Sequence[str] = (),
    ):
        self._frames: asyncio.Queue[str | None] = asyncio.Queue()
        for frame in opening:
            self._frames.put_nowait(frame)
        self._client_left = client_left
        self._started = started
        self._rest_of_the_turn = rest_of_the_turn
        self._closed = False
        self._finishing: list[asyncio.Task[None]] = []
        self.send = AsyncMock(side_effect=self._start_turn)
        self.close = AsyncMock(side_effect=self._close)

    def _close(self, *args: object, **kwargs: object) -> None:
        self._closed = True
        self._frames.put_nowait(None)

    async def _start_turn(self, frame: str | bytes) -> None:
        if self._started is not None:
            self._frames.put_nowait(self._started)
        if not self._finishing:
            self._finishing.append(asyncio.create_task(self._finish_once_the_client_left()))

    async def _finish_once_the_client_left(self) -> None:
        await self._client_left.wait()
        for frame in self._rest_of_the_turn:
            await asyncio.sleep(0)
            if self._closed:
                return
            self._frames.put_nowait(frame)

    async def recv(self, decode: bool | None = None) -> str:
        from websockets.exceptions import ConnectionClosedOK
        from websockets.frames import Close

        frame: Final = await self._frames.get()
        if frame is None:
            raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=Close(1000, ""), rcvd_then_sent=True)
        return frame


@pytest.mark.asyncio
@pytest.mark.parametrize("hang_up_read_before_the_next_send", [True, False], ids=["read_first", "found_by_a_send"])
async def test_websocket_passthrough_bills_the_turn_a_client_walked_out_of_once_the_provider_ends_it(
    hang_up_read_before_the_next_send: bool,
):
    """
    Leaving mid-answer must not make a turn free. The provider keeps running and
    bills it, so the gateway keeps reading until the turn ends and logs its usage,
    whether it reads the hang-up first or finds it by failing to relay a frame.
    """
    client_left: Final = asyncio.Event()
    client: Final = _walking_out_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4"})],
        '"response.created"',
        None,
        client_left,
        hang_up_read_before_the_next_send,
    )
    upstream_ws: Final = UpstreamFinishingTheTurnAfterTheClientLeft(
        client_left,
        _responses_turn_started("gpt-5.4"),
        (json.dumps({"type": "response.output_text.delta", "delta": "Hi"}), _responses_turn_ended("gpt-5.4")),
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), walkout_turn_drain_seconds=5)

    assert [
        [
            json.loads(frame)["type"] if isinstance(frame, str) else frame["type"]
            for frame in logged.kwargs["response_body"]
        ]
        for logged in relayed.success_handler.call_args_list
    ] == [["response.created", "response.output_text.delta", "response.completed"]]
    upstream_ws.close.assert_awaited()


def _walking_out_client(
    frames: Sequence[str],
    answered_by: str,
    answers_due: Sequence[int] | None,
    client_left: asyncio.Event,
    hang_up_read_before_the_next_send: bool = True,
) -> MagicMock:
    """A turn-taking client that sets client_left as it hangs up, which the gateway either reads at once or only finds
    when its next send to the client fails"""
    from starlette.websockets import WebSocketDisconnect, WebSocketState

    send_failed: Final = asyncio.Event()
    client: Final = _turn_taking_client(frames, answered_by, answers_due)
    receive: Final = client.receive
    send_text: Final = client.send_text

    async def receive_until_leaving() -> Mapping[str, object]:
        message: Final = await receive()
        if message["type"] == "websocket.disconnect":
            client_left.set()
            if not hang_up_read_before_the_next_send:
                await send_failed.wait()
            client.client_state = WebSocketState.DISCONNECTED
        return message

    async def send_text_until_leaving(text: str) -> None:
        if client_left.is_set():
            send_failed.set()
            raise WebSocketDisconnect(code=1006)
        await send_text(text)

    client.receive = receive_until_leaving
    client.send_text = AsyncMock(side_effect=send_text_until_leaving)
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", [1, 2], ids=["one_turn", "two_turns_asked_at_once"])
async def test_websocket_passthrough_bills_the_turn_a_client_walked_out_of_before_the_provider_started_it(turns: int):
    """
    A client can ask for turns and leave before the provider says they started.
    The provider still runs and bills each one, so the gateway keeps reading
    until the last one ends and logs each one's usage.
    """
    client_left: Final = asyncio.Event()
    client: Final = _walking_out_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4"})] * turns,
        '"response.created"',
        (0,) * (turns + 1),
        client_left,
    )
    upstream_ws: Final = UpstreamFinishingTheTurnAfterTheClientLeft(
        client_left, None, (_responses_turn_started("gpt-5.4"), _responses_turn_ended("gpt-5.4")) * turns
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), walkout_turn_drain_seconds=5)

    assert _logged_frame_types(relayed) == [["response.created", "response.completed"]] * turns
    upstream_ws.close.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("hang_up_read_before_the_next_send", [True, False], ids=["read_first", "found_by_a_send"])
async def test_websocket_passthrough_bills_a_realtime_turn_a_client_walked_out_of_while_the_provider_stored_its_input(
    hang_up_read_before_the_next_send: bool,
):
    """
    A realtime client can add an item, ask for a turn, and leave at once. The
    provider confirms the item before it starts the turn, and that confirmation
    must not end the session while the turn it was asked for is still owed.
    """
    client_left: Final = asyncio.Event()
    client: Final = _walking_out_client(
        [
            json.dumps({"type": "conversation.item.create", "item": {"type": "message", "role": "user"}}),
            json.dumps({"type": "response.create"}),
        ],
        '"session.created"',
        (1, 1, 1),
        client_left,
        hang_up_read_before_the_next_send,
    )
    upstream_ws: Final = UpstreamFinishingTheTurnAfterTheClientLeft(
        client_left,
        None,
        (
            json.dumps({"type": "conversation.item.created", "item": {"type": "message", "role": "user"}}),
            json.dumps({"type": "response.created", "response": {"status": "in_progress"}}),
            REALTIME_RESPONSE_DONE,
        ),
        opening=(REALTIME_SESSION_CREATED,),
    )

    relayed: Final = await _relay_turns(
        client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime", walkout_turn_drain_seconds=5
    )

    assert _logged_frame_types(relayed) == [
        ["session.created", "conversation.item.created", "response.created", "response.done"]
    ]


@pytest.mark.asyncio
async def test_websocket_passthrough_bills_a_realtime_turn_a_client_walked_out_of_after_the_provider_started_one_itself():
    """
    A realtime provider can start a turn on its own when voice detection hears
    the user stop. That turn answers no client frame, so a turn the client asks
    for next and leaves before it starts is still owed and still billed.
    """
    realtime_response_created: Final = json.dumps({"type": "response.created", "response": {"status": "in_progress"}})
    client_left: Final = asyncio.Event()
    client: Final = _walking_out_client(
        [json.dumps({"type": "response.create"})], '"response.done"', (1, 1), client_left
    )
    upstream_ws: Final = UpstreamFinishingTheTurnAfterTheClientLeft(
        client_left,
        None,
        (realtime_response_created, REALTIME_RESPONSE_DONE),
        opening=(REALTIME_SESSION_CREATED, realtime_response_created, REALTIME_RESPONSE_DONE),
    )

    relayed: Final = await _relay_turns(
        client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime", walkout_turn_drain_seconds=5
    )

    assert _logged_frame_types(relayed) == [
        ["session.created", "response.created", "response.done"],
        ["session.created", "response.created", "response.done"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        _responses_turn("gpt-5.4"),
        [_responses_turn_ended("gpt-5.4")],
        [_responses_error("previous_response_not_found")],
    ],
    ids=["finished", "finished_with_no_start_frame", "refused"],
)
async def test_websocket_passthrough_lets_go_of_the_provider_at_once_when_a_client_leaves_owing_no_turn(
    answer: Sequence[str],
):
    """
    Once every turn a client asked for has ended or been refused, nothing more
    can be billed, so a client leaving closes the provider socket right away
    instead of holding it for the walkout drain.
    """
    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4"})],
        answered_by=json.dumps(json.loads(answer[-1])["type"]),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(replies=[answer])

    relayed: Final = await _relay_turns(
        client, upstream_ws, RecordingFrameModelGate(), walkout_turn_drain_seconds=WALKOUT_TURN_DRAIN_SECONDS
    )

    upstream_ws.close.assert_awaited()
    assert len(relayed.success_handler.call_args_list) == 1


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_no_extra_row_for_what_the_provider_sends_after_the_last_turn():
    """
    A realtime provider follows each finished turn with frames that start no
    turn, such as rate_limits.updated. The session ends with nothing running,
    so its turn is its only row and the request count stays one per turn.
    """
    client: Final = _turn_taking_client([json.dumps({"type": "response.create"})], answered_by='"rate_limits.updated"')
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[[REALTIME_RESPONSE_DONE, json.dumps({"type": "rate_limits.updated", "rate_limits": []})]],
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    assert [
        [frame["type"] for frame in logged.kwargs["response_body"]] for logged in relayed.success_handler.call_args_list
    ] == [["session.created", "response.done"]]


@pytest.mark.asyncio
async def test_websocket_passthrough_carries_the_session_the_provider_opened_into_every_later_turn():
    """
    A realtime provider names the session's model once, when it opens the
    session, and never again. Each later turn logs on its own, so it has to
    carry that opening frame or it would be priced as a model nobody named.
    """
    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create"}), json.dumps({"type": "response.create"})],
        answered_by='"response.done"',
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED, replies=[[REALTIME_RESPONSE_DONE], [REALTIME_RESPONSE_DONE]]
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    assert [
        [frame["type"] for frame in logged.kwargs["response_body"]] for logged in relayed.success_handler.call_args_list
    ] == [["session.created", "response.done"], ["session.created", "response.done"]]


REALTIME_TRANSCRIPTION_COMPLETED: Final = json.dumps(
    {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_fake",
        "transcript": "hello",
        "usage": {"type": "duration", "seconds": 2},
    }
)
TRANSCRIPTION_COMPLETED: Final = "conversation.item.input_audio_transcription.completed"


def _transcription_session_update(frame_type: str, model: str) -> str:
    return json.dumps({"type": frame_type, "session": {"audio": {"input": {"transcription": {"model": model}}}}})


def _logged_frame_types(relayed: SimpleNamespace) -> list[list[str]]:
    return [
        [frame["type"] for frame in logged.kwargs["response_body"]] for logged in relayed.success_handler.call_args_list
    ]


@pytest.mark.asyncio
async def test_websocket_passthrough_bills_a_clip_transcribed_after_the_last_answer():
    client: Final = _turn_taking_client(
        [_transcription_session_update("session.update", "gpt-transcribe"), json.dumps({"type": "response.create"})],
        answered_by='"type"',
        answers_due=(1, 2, 4),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[
            [_transcription_session_update("session.updated", "gpt-transcribe")],
            [REALTIME_RESPONSE_DONE, REALTIME_TRANSCRIPTION_COMPLETED],
        ],
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    assert _logged_frame_types(relayed) == [
        ["session.created", "session.updated", "response.done"],
        ["session.created", "session.updated", TRANSCRIPTION_COMPLETED],
    ]


@pytest.mark.asyncio
async def test_websocket_passthrough_bills_a_clip_transcribed_during_an_answer_in_that_answer_row():
    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create"})], answered_by='"type"', answers_due=(1, 4)
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[
            [
                json.dumps({"type": "response.created", "response": {"status": "in_progress"}}),
                REALTIME_TRANSCRIPTION_COMPLETED,
                REALTIME_RESPONSE_DONE,
            ]
        ],
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    assert _logged_frame_types(relayed) == [
        ["session.created", "response.created", TRANSCRIPTION_COMPLETED, "response.done"]
    ]


@pytest.mark.asyncio
async def test_websocket_passthrough_carries_only_the_latest_session_update_into_later_rows():
    client: Final = _turn_taking_client(
        [
            _transcription_session_update("session.update", "gpt-transcribe-a"),
            json.dumps({"type": "response.create"}),
            _transcription_session_update("session.update", "gpt-transcribe-b"),
            json.dumps({"type": "response.create"}),
        ],
        answered_by='"type"',
        answers_due=(1, 2, 3, 4, 5),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[
            [_transcription_session_update("session.updated", "gpt-transcribe-a")],
            [REALTIME_RESPONSE_DONE],
            [_transcription_session_update("session.updated", "gpt-transcribe-b")],
            [REALTIME_RESPONSE_DONE],
        ],
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    last_row: Final = relayed.success_handler.call_args_list[-1].kwargs["response_body"]
    assert [frame for frame in last_row if frame["type"] == "session.updated"] == [
        json.loads(_transcription_session_update("session.updated", "gpt-transcribe-b"))
    ]
    assert len(relayed.success_handler.call_args_list) == 2


@pytest.mark.asyncio
async def test_websocket_passthrough_keeps_the_session_update_a_clip_ran_under_until_its_answer_is_billed():
    client: Final = _turn_taking_client(
        [
            _transcription_session_update("session.update", "gpt-transcribe-a"),
            json.dumps({"type": "response.create"}),
            _transcription_session_update("session.update", "gpt-transcribe-b"),
        ],
        answered_by='"type"',
        answers_due=(1, 2, 4, 6),
    )
    upstream_ws: Final = ScriptedUpstreamWebSocket(
        REALTIME_SESSION_CREATED,
        replies=[
            [_transcription_session_update("session.updated", "gpt-transcribe-a")],
            [
                json.dumps({"type": "response.created", "response": {"status": "in_progress"}}),
                REALTIME_TRANSCRIPTION_COMPLETED,
            ],
            [_transcription_session_update("session.updated", "gpt-transcribe-b"), REALTIME_RESPONSE_DONE],
        ],
    )

    relayed: Final = await _relay_turns(client, upstream_ws, RecordingFrameModelGate(), "/openai/v1/realtime")

    assert _logged_frame_types(relayed) == [
        [
            "session.created",
            "session.updated",
            "response.created",
            TRANSCRIPTION_COMPLETED,
            "session.updated",
            "response.done",
        ]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_frame",
    [
        json.dumps({"type": "response.create", "model": "gpt-5.4"}),
        '{"type": "response.create", "model": "gpt-5.4-mini", "metadata": ' + "[" * 100_000 + "]" * 100_000 + "}",
        (
            '{"type": "response.create", "model": "gpt-5.4-mini", "seed": '
            + "9" * (sys.get_int_max_str_digits() + 1)
            + "}"
        ),
    ],
    ids=["names_a_denied_model", "nests_too_deep_to_parse", "holds_a_number_too_long_to_parse"],
)
async def test_websocket_passthrough_still_bills_the_answer_in_flight_when_a_later_frame_is_refused(later_frame: str):
    """
    A refused frame closes the client while the provider may still be sending the
    answer to an earlier, allowed frame. That answer cannot go to a closed client,
    but the provider bills it once it ends, so the gateway keeps reading until it
    ends and its usage reaches spend.
    """
    gate: Final = RecordingFrameModelGate(MappingProxyType({"gpt-5.4": KEY_MODEL_REFUSAL}))
    client: Final = _turn_taking_client(
        [json.dumps({"type": "response.create", "model": "gpt-5.4-mini"}), later_frame],
        answered_by='"response.created"',
    )
    refused: Final = asyncio.Event()
    close_client: Final = client.close.side_effect

    def close_client_and_note_the_refusal(*args: object, **kwargs: object) -> None:
        close_client(*args, **kwargs)
        refused.set()

    client.close = AsyncMock(side_effect=close_client_and_note_the_refusal)
    upstream_ws: Final = UpstreamFinishingTheTurnAfterTheClientLeft(
        refused, _responses_turn_started("gpt-5.4-mini"), (_responses_turn_ended("gpt-5.4-mini"),)
    )

    relayed: Final = await _relay_turns(client, upstream_ws, gate, walkout_turn_drain_seconds=5)

    assert [json.loads(text.args[0])["type"] for text in client.send_text.await_args_list] == [
        "response.created",
        "error",
    ]
    assert [
        [frame["type"] for frame in logged.kwargs["response_body"]] for logged in relayed.success_handler.call_args_list
    ] == [["response.created", "response.completed"]]
    relayed.proxy_logging.post_call_failure_hook.assert_not_awaited()


DEEPGRAM_LISTEN_TARGET = "wss://api.deepgram.com/v1/listen?model=nova-3&encoding=linear16&sample_rate=16000"
DEEPGRAM_INTERIM_FRAME = json.dumps(
    {
        "type": "Results",
        "start": 0.0,
        "duration": 1.02,
        "is_final": False,
        "channel": {"alternatives": [{"transcript": "hello wor", "confidence": 0.71}]},
    }
)
DEEPGRAM_FINAL_FRAME = json.dumps(
    {
        "type": "Results",
        "start": 0.0,
        "duration": 2.5,
        "is_final": True,
        "speech_final": True,
        "channel": {"alternatives": [{"transcript": "hello world, ¿qué tal?", "confidence": 0.98}]},
    },
    ensure_ascii=False,
)
DEEPGRAM_METADATA_FRAME = json.dumps({"type": "Metadata", "request_id": "req-1", "duration": 2.5, "channels": 1})


async def _relay_deepgram_listen(upstream_ws, client_receive):
    """Runs the generic relay the way the Deepgram route does and returns (client websocket, success handler mock)"""
    websocket = _client_websocket(client_receive)
    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(  # test-quality-ok: pass_through_endpoint_logging is a module global read inside websocket_passthrough_request; there is no injection seam
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target=DEEPGRAM_LISTEN_TARGET,
            custom_headers={"Authorization": "Token dg-provider-key"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/deepgram/v1/listen",
            accept_websocket=False,
        )
    return websocket, success_handler


@pytest.mark.asyncio
async def test_websocket_passthrough_relays_deepgram_transcript_frames_verbatim_and_keeps_them_for_billing():
    """Interim, final and Metadata frames reach the client byte for byte (no JSON round trip, non-ASCII intact,
    a binary frame first) and every JSON object frame is what the success handler gets to bill from."""
    upstream_ws = FakeUpstreamWebSocket(
        b"\x00\x01binary-first",
        DEEPGRAM_INTERIM_FRAME,
        "not json at all",
        DEEPGRAM_FINAL_FRAME,
        DEEPGRAM_METADATA_FRAME,
    )

    websocket, success_handler = await _relay_deepgram_listen(upstream_ws, _pending_receive)

    assert [call.args[0] for call in websocket.send_bytes.await_args_list] == [b"\x00\x01binary-first"]
    assert [call.args[0] for call in websocket.send_text.await_args_list] == [
        DEEPGRAM_INTERIM_FRAME,
        "not json at all",
        DEEPGRAM_FINAL_FRAME,
        DEEPGRAM_METADATA_FRAME,
    ]
    success_call = success_handler.call_args.kwargs
    assert success_call["url_route"] == "/deepgram/v1/listen"
    assert success_call["response_body"] == [
        json.loads(DEEPGRAM_INTERIM_FRAME),
        json.loads(DEEPGRAM_FINAL_FRAME),
        json.loads(DEEPGRAM_METADATA_FRAME),
    ]
    assert success_call["httpx_response"].request.url == DEEPGRAM_LISTEN_TARGET
    assert success_call["logging_obj"].model_call_details.get("custom_llm_provider") is None
    websocket.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_websocket_passthrough_sends_deepgram_audio_bytes_and_control_text_upstream_unchanged():
    upstream_ws = RecordingUpstreamWebSocket()
    audio_chunk = bytes(range(256)) * 4
    close_stream = json.dumps({"type": "CloseStream"})

    await _relay_deepgram_listen(
        upstream_ws,
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "bytes": audio_chunk},
                {"type": "websocket.receive", "text": close_stream},
                {"type": "websocket.disconnect"},
            ]
        ),
    )

    assert [call.args[0] for call in upstream_ws.send.await_args_list] == [audio_chunk, close_stream]
    assert isinstance(upstream_ws.send.await_args_list[0].args[0], bytes)
    upstream_ws.close.assert_awaited_once()


@dataclass(frozen=True, slots=True)
class _LengthMeter:
    rate: float

    def measure(self, client_text: str) -> int:
        return len(client_text)

    def price(self, total: int) -> WebSocketSessionUsage:
        return WebSocketSessionUsage(
            model="voice-1", custom_llm_provider="tts-provider", response_cost=total * self.rate
        )


@pytest.mark.asyncio
async def test_websocket_passthrough_logs_the_meters_price_for_the_client_text_it_delivered():
    """Text frames reach the upstream unchanged and are measured, binary frames are not, and the session is logged at
    the model, provider and cost the meter prices for the total."""
    frames = ("hello", b"\x00\x01binary", "world!")
    upstream_ws = RecordingUpstreamWebSocket()
    websocket = _client_websocket(
        AsyncMock(
            side_effect=[
                *(
                    {"type": "websocket.receive", "bytes": frame}
                    if isinstance(frame, bytes)
                    else {"type": "websocket.receive", "text": frame}
                    for frame in frames
                ),
                {"type": "websocket.disconnect"},
            ]
        )
    )

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(  # test-quality-ok: pass_through_endpoint_logging is a module global read inside websocket_passthrough_request; there is no injection seam
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://upstream.example/v1/stream",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/provider/v1/stream",
            accept_websocket=False,
            meter=_LengthMeter(rate=0.5),
        )

    assert [call.args[0] for call in upstream_ws.send.await_args_list] == list(frames)
    logging_obj = success_handler.call_args.kwargs["logging_obj"]
    assert logging_obj.model == "voice-1"
    assert logging_obj.model_call_details["model"] == "voice-1"
    assert logging_obj.model_call_details["custom_llm_provider"] == "tts-provider"
    assert logging_obj.model_call_details["response_cost"] == (len("hello") + len("world!")) * 0.5


@pytest.mark.asyncio
async def test_websocket_passthrough_meters_only_client_text_the_upstream_accepted():
    upstream_ws = RecordingUpstreamWebSocket()
    upstream_ws.send = AsyncMock(side_effect=[None, ConnectionError("upstream went away")])
    websocket = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "text": "hello"},
                {"type": "websocket.receive", "text": "never delivered"},
                {"type": "websocket.disconnect"},
            ]
        )
    )

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(  # test-quality-ok: pass_through_endpoint_logging is a module global read inside websocket_passthrough_request; there is no injection seam
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://upstream.example/v1/stream",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/provider/v1/stream",
            accept_websocket=False,
            meter=_LengthMeter(rate=0.5),
        )

    logging_obj = success_handler.call_args.kwargs["logging_obj"]
    assert [call.args[0] for call in upstream_ws.send.await_args_list] == ["hello", "never delivered"]
    assert logging_obj.model_call_details["response_cost"] == len("hello") * 0.5


@pytest.mark.asyncio
async def test_websocket_passthrough_vertex_live_setup_ack_names_the_model_but_is_not_billed_as_usage():
    """Vertex Live keeps its special first frame: the setup acknowledgement is forwarded verbatim, read for the
    model, and left out of the frames the usage handler sees; later frames are kept as before."""
    setup_ack = json.dumps(
        {"setupComplete": {}, "model": "projects/p/locations/global/publishers/google/models/gemini-live-2.5-flash"}
    )
    server_content = json.dumps({"serverContent": {"turnComplete": True}, "usageMetadata": {"totalTokenCount": 12}})
    upstream_ws = FakeUpstreamWebSocket(setup_ack, server_content)
    websocket = _client_websocket(_pending_receive)

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch(  # test-quality-ok: pass_through_endpoint_logging is a module global read inside websocket_passthrough_request; there is no injection seam
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "pass_through_endpoint_logging.pass_through_async_success_handler",
            new=AsyncMock(),
        ) as success_handler,
    ):
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )

    assert [call.args[0] for call in websocket.send_text.await_args_list] == [setup_ack, server_content]
    success_call = success_handler.call_args.kwargs
    assert success_call["response_body"] == [json.loads(server_content)]
    assert success_call["logging_obj"].model == "gemini-live-2.5-flash"
    assert success_call["logging_obj"].model_call_details["custom_llm_provider"] == "vertex_ai_language_models"


def _vertex_live_audio_frame(mime_type: str, byte_count: int) -> str:
    return json.dumps(
        {"realtimeInput": {"audio": {"mimeType": mime_type, "data": base64.b64encode(bytes(byte_count)).decode()}}}
    )


@dataclass(frozen=True, slots=True)
class _LegacyCallbackRead:
    response_type: type
    response: object
    kwargs: Mapping[str, object]
    start_time: datetime
    end_time: datetime


class _LegacyResponseCallback(CustomLogger):
    """A custom callback written against the generic pass-through body, which reads ``response_obj["response"]``"""

    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()
        self.reads: tuple[_LegacyCallbackRead, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        try:
            read: Final = _LegacyCallbackRead(
                response_type=type(response_obj),
                response=cast(Mapping[str, object], response_obj)["response"],
                kwargs=dict(kwargs),
                start_time=start_time,
                end_time=end_time,
            )
            self.reads = (*self.reads, read)
        finally:
            self.logged.set()


async def _vertex_live_transcription_session(
    monkeypatch: pytest.MonkeyPatch, binary_audio_mime_type: str
) -> _LegacyCallbackRead:
    model: Final = f"transcribe-live-test-{uuid.uuid4().hex}"
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{model}",
        {
            "litellm_provider": "vertex_ai",
            "mode": "audio_transcription",
            "input_cost_per_second": 0.25,
            "output_cost_per_token": 1e-05,
        },
    )
    callback: Final = _LegacyResponseCallback()
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    monkeypatch.setattr(litellm, "success_callback", [])
    client_frames: Final = (
        json.dumps({"setup": {"model": f"projects/p/locations/us-central1/publishers/google/models/{model}"}}),
        _vertex_live_audio_frame("audio/pcm;rate=16000", 32000),
        _vertex_live_audio_frame(binary_audio_mime_type, 6000).encode(),
    )
    websocket: Final = _client_websocket(
        AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "text": client_frames[0]},
                {"type": "websocket.receive", "text": client_frames[1]},
                {"type": "websocket.receive", "bytes": client_frames[2]},
                {"type": "websocket.disconnect"},
            ]
        )
    )
    upstream_ws: Final = RecordingUpstreamWebSocket()
    queued: Final[list[Coroutine[object, object, None]]] = []  # mutable-ok: collects the enqueued logging work

    with (
        _patched_websocket_passthrough_environment(upstream_ws),
        patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.GLOBAL_LOGGING_WORKER") as logging_worker,
    ):
        logging_worker.ensure_initialized_and_enqueue = MagicMock(
            side_effect=lambda async_coroutine: queued.append(async_coroutine)
        )
        await websocket_passthrough_request(
            websocket=websocket,
            target="wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            custom_headers={"Authorization": "Bearer token"},
            user_api_key_dict=UserAPIKeyAuth(),
            forward_headers=False,
            endpoint="/vertex_ai/live",
            accept_websocket=False,
        )
        assert len(queued) == 1
        await queued[0]
        await asyncio.wait_for(callback.logged.wait(), 30)

    assert [call.args[0] for call in upstream_ws.send.await_args_list] == list(client_frames)
    assert len(callback.reads) == 1
    return callback.reads[0]


def _spend_log_row(read: _LegacyCallbackRead) -> Mapping[str, object]:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    row: Final = get_logging_payload(
        kwargs=dict(read.kwargs),
        response_obj={"response": read.response},
        start_time=read.start_time,
        end_time=read.end_time,
    )
    return {**row, "metadata": json.loads(row["metadata"])}


@pytest.mark.asyncio
async def test_websocket_passthrough_vertex_live_transcription_without_usage_bills_forwarded_pcm(
    monkeypatch: pytest.MonkeyPatch,
):
    read: Final = await _vertex_live_transcription_session(monkeypatch, "audio/pcm;rate=24000")

    assert read.response_type is dict
    assert read.response == "WebSocket connection successful"
    logged: Final = cast(StandardLoggingPayload, read.kwargs["standard_logging_object"])
    assert logged["response_cost"] == 1.125 * 0.25
    assert logged["prompt_tokens"] == 0
    assert logged["completion_tokens"] == 0
    row: Final = _spend_log_row(read)
    assert row["spend"] == 1.125 * 0.25
    assert row["prompt_tokens"] == 0
    assert row["completion_tokens"] == 0
    assert row["metadata"]["spend_logs_metadata"] == {
        "vertex_ai_live_transcription_usage_status": "forwarded_audio_duration",
        "vertex_ai_live_transcription_forwarded_audio_seconds": 1.125,
    }


@pytest.mark.asyncio
async def test_websocket_passthrough_vertex_live_transcription_with_unmeasurable_audio_is_marked_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    read: Final = await _vertex_live_transcription_session(monkeypatch, "audio/pcm")

    assert read.response_type is dict
    assert read.response == "WebSocket connection successful"
    assert not cast(StandardLoggingPayload, read.kwargs["standard_logging_object"])["response_cost"]
    row: Final = _spend_log_row(read)
    assert not row["spend"]
    assert row["metadata"]["spend_logs_metadata"] == {
        "vertex_ai_live_transcription_usage_status": "unavailable",
        "vertex_ai_live_transcription_usage_unavailable_reason": "unmeasurable_audio",
    }


def _passthrough_kwargs_for_reservation(
    user_api_key_dict: UserAPIKeyAuth,
    parsed_body: dict | None = None,
    user_defined_route: bool = False,
) -> dict:
    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/gemini/v1beta/models/gemini-2.5-flash:generateContent")
    mock_request.headers = Headers({})
    mock_request.scope = {"endpoint": _marked_pass_through_endpoint()} if user_defined_route else {}

    return HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=user_api_key_dict,
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body=parsed_body if parsed_body is not None else {},
        litellm_call_id="lit-5425-call-id",
    )


async def _track_cost_for_passthrough_kwargs(kwargs: dict) -> AsyncMock:
    from datetime import datetime

    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

    callback_kwargs = {
        **kwargs,
        "stream": False,
        "standard_logging_object": {
            "response_cost": 0.002,
            "request_tags": None,
        },
    }

    increment_spend_counters = AsyncMock()
    with (
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters",
            increment_spend_counters,
        ),
        patch("litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=callback_kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    return increment_spend_counters


@pytest.mark.asyncio
async def test_passthrough_charge_moves_the_committed_spend_of_the_entities_auth_named_budgeted():
    """A forged body value stays out, and loggers that dump the row never get the auth object or the spend it read."""
    counter_keys: Final = EntitySpendCounterKeys.of(
        token="hashed-token", team_id="t1", user_id="u1", org_id=None, end_user_id=None
    )
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="hashed-token",
        user_id="u1",
        committed_budget_spend=CommittedBudgetSpend(counter_keys=counter_keys, key=0.123456),
        metadata={"logging": [{"callback_name": "langfuse"}], "kept": "yes"},
    )

    kwargs: Final = _passthrough_kwargs_for_reservation(
        user_api_key_dict,
        parsed_body={"litellm_metadata": {"user_api_key_auth": {"committed_budget_spend": None}}},
    )
    increment_spend_counters: Final = await _track_cost_for_passthrough_kwargs(kwargs)

    assert increment_spend_counters.await_args.kwargs["committed_spend_scope"] == counter_keys
    assert "user_api_key_auth" not in kwargs["litellm_params"]["metadata"]
    assert "committed_budget_spend" not in repr(kwargs["litellm_params"]["metadata"])
    assert "0.123456" not in json.dumps(kwargs, default=str)


@pytest.mark.asyncio
async def test_passthrough_success_reconciles_budget_reservation(native_budgets_on):
    """
    A successful pass-through request must hand its pre-call budget reservation
    to the spend-counter update so the reserved amount is reconciled down to the
    actual cost. Without it the reservation stays in the shared Redis counter and
    the actual cost is added on top, so the counter drifts above real spend until
    the key falsely trips BudgetExceededError.
    """
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-token",
        user_id="u1",
    )
    from litellm.proxy import proxy_server

    budget_reservation = await native_reservation(
        proxy_server.spend_counter_store,
        user_api_key_dict,
        [{"counter_key": "spend:key:hashed-token", "entity_type": "Key", "entity_id": "hashed-token"}],
        0.5,
    )

    reservation = user_api_key_dict.budget_reservation
    kwargs = _passthrough_kwargs_for_reservation(user_api_key_dict)
    assert kwargs["litellm_params"]["metadata"]["user_api_key_budget_reservation"] is reservation

    increment_spend_counters = await _track_cost_for_passthrough_kwargs(kwargs)

    increment_spend_counters.assert_awaited_once()
    assert increment_spend_counters.await_args.kwargs["budget_reservation"] is reservation
    assert increment_spend_counters.await_args.kwargs["budget_reservation"] == budget_reservation


@pytest.mark.asyncio
async def test_passthrough_body_cannot_forge_budget_reservation():
    """
    The reservation is an internal counter handle: a client-supplied metadata
    field naming arbitrary counter keys must never reach the spend-counter
    update, or a caller could decrement another entity's Redis counter.
    """
    forged = {
        "reserved_cost": 99.0,
        "entries": [{"counter_key": "spend:team:victim", "reserved_cost": 99.0}],
    }
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-token", user_id="u1")

    kwargs = _passthrough_kwargs_for_reservation(
        user_api_key_dict,
        parsed_body={"litellm_metadata": {"user_api_key_budget_reservation": forged}},
    )
    assert kwargs["litellm_params"]["metadata"]["user_api_key_budget_reservation"] is None

    increment_spend_counters = await _track_cost_for_passthrough_kwargs(kwargs)

    increment_spend_counters.assert_awaited_once()
    assert increment_spend_counters.await_args.kwargs["budget_reservation"] is None


async def _drive_streaming_pass_through(upstream_content_type, chunk_delay_seconds, client_asked_for_stream=True):
    """Drive pass_through_request against an upstream that stalls before its first byte.

    ``client_asked_for_stream`` picks which of pass_through_request's two streaming
    dispatch branches runs: the up-front one, and the one that only discovers the
    response is a stream from its content-type.
    """
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        PassThroughStreamingHandler,
    )

    with ExitStack() as stack:
        mock_proxy_logging = stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj"))
        mock_get_client = stack.enter_context(
            patch("litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client")
        )
        mock_chunk_processor = stack.enter_context(patch.object(PassThroughStreamingHandler, "chunk_processor"))

        mock_proxy_logging.pre_call_hook = AsyncMock(
            return_value={"model": "claude-3", "stream": True} if client_asked_for_stream else {"model": "claude-3"}
        )
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})

        upstream_response = MagicMock()
        upstream_response.status_code = 200
        upstream_response.headers = {"content-type": upstream_content_type}
        upstream_response.raise_for_status = MagicMock()

        async_client = MagicMock()
        async_client.build_request = MagicMock(return_value=MagicMock())
        async_client.send = AsyncMock(return_value=upstream_response)
        mock_get_client.return_value = MagicMock(client=async_client)

        async def _slow_first_chunk(*args, **kwargs):
            await asyncio.sleep(chunk_delay_seconds)
            yield MESSAGE_START_SSE_FRAME

        mock_chunk_processor.return_value = _slow_first_chunk()

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = httpx.URL("http://test-proxy.com/v1/messages")
        mock_request.body = AsyncMock(
            return_value=b'{"model": "claude-3", "stream": true}'
            if client_asked_for_stream
            else b'{"model": "claude-3"}'
        )
        mock_request.headers = Headers({})
        mock_request.query_params = QueryParams({})

        response = await pass_through_request(
            request=mock_request,
            target="http://target-api.com/v1/messages",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(),
            stream=client_asked_for_stream,
        )
        return [chunk async for chunk in response.body_iterator]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_asked_for_stream", [True, False])
async def test_pass_through_sse_stream_emits_keepalive_before_the_first_upstream_byte(
    client_asked_for_stream,
):
    """
    Regression for #34819: a passthrough SSE stream wrote zero bytes during the
    model's time-to-first-token, so an intermediary with an idle read timeout
    (ALB, nginx) dropped a healthy connection before any token arrived.

    Both dispatch branches are covered: a request that declared stream=true, and
    one whose response is only recognised as a stream from its content-type.
    """
    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", 0.05):
        collected = await _drive_streaming_pass_through(
            upstream_content_type="text/event-stream",
            chunk_delay_seconds=0.2,
            client_asked_for_stream=client_asked_for_stream,
        )

    assert collected[0] == b": ping\n\n"
    assert collected[-1] == MESSAGE_START_SSE_FRAME


@pytest.mark.asyncio
async def test_pass_through_sse_stream_stays_silent_when_keepalive_is_unconfigured():
    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", None):
        collected = await _drive_streaming_pass_through(
            upstream_content_type="text/event-stream", chunk_delay_seconds=0.2
        )

    assert collected == [MESSAGE_START_SSE_FRAME]


@pytest.mark.asyncio
async def test_pass_through_binary_event_stream_is_never_given_an_sse_comment():
    """An AWS event stream is a binary transport: a ": ping" frame would corrupt it."""
    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", 0.05):
        collected = await _drive_streaming_pass_through(
            upstream_content_type="application/vnd.amazon.eventstream",
            chunk_delay_seconds=0.2,
        )

    assert collected == [MESSAGE_START_SSE_FRAME]


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_interval, expect_ping", [(0.05, True), (None, False)])
async def test_pass_through_route_pings_while_the_upstream_call_is_still_running(configured_interval, expect_ping):
    """The upstream withholds its response headers until its first token, so the
    whole time-to-first-token is spent inside pass_through_request with nothing on
    the wire (issue #34819)."""
    from fastapi import Response
    from fastapi.responses import StreamingResponse

    module = "litellm.proxy.pass_through_endpoints.pass_through_endpoints"

    async def _relayed():
        yield MESSAGE_START_SSE_FRAME

    async def slow_pass_through(**kwargs):
        await asyncio.sleep(0.25)
        return StreamingResponse(_relayed(), media_type="text/event-stream")

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                f"{module}.InitPassThroughEndpointHelpers.is_registered_pass_through_route",
                return_value=True,
            )
        )
        stack.enter_context(
            patch(
                f"{module}.InitPassThroughEndpointHelpers.get_registered_pass_through_route",
                return_value=None,
            )
        )
        stack.enter_context(patch(f"{module}.pass_through_request", slow_pass_through))
        stack.enter_context(patch.object(litellm, "sse_keepalive_ping_interval_seconds", configured_interval))

        endpoint_func = create_pass_through_route(
            endpoint="/v1/messages",
            target="https://api.anthropic.com/v1/messages",
            custom_headers={},
            is_streaming_request=True,
        )

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = httpx.URL("http://test-proxy.com/v1/messages")
        mock_request.scope = {}
        mock_request.body = AsyncMock(return_value=b'{"model": "claude-3"}')
        mock_request.headers = Headers({"content-type": "application/json"})
        mock_request.query_params = QueryParams({})
        mock_request.state = SimpleNamespace()

        response = await endpoint_func(
            request=mock_request,
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
        )
        collected = [chunk async for chunk in response.body_iterator]

    assert (collected[0] == b": ping\n\n") is expect_ping
    assert collected[-1] in (MESSAGE_START_SSE_FRAME, MESSAGE_START_SSE_FRAME.decode())


def test_passthrough_carries_the_per_model_budgets():
    """
    Native passthrough builds its logging metadata from
    StandardLoggingUserAPIKeyMetadata, which has no budget field, and never calls
    add_litellm_data_to_request. Without these three keys the post-call increment
    exits early, so a /bedrock/... request is costed but its per-model counter is
    never written: the budget reports zero forever and enforces nothing.
    """
    key_budget = {"claude-opus-4-8": {"budget_limit": 1.0, "time_period": "18h"}}
    user_budget = {"claude-opus-4-8": {"budget_limit": 2.0, "time_period": "1mo"}}
    end_user_budget = {"claude-opus-4-8": {"budget_limit": 3.0, "time_period": "1d"}}
    team_member_budget = {"claude-opus-4-8": {"budget_limit": 4.0, "time_period": "1d"}}

    kwargs = _passthrough_kwargs_for_reservation(
        UserAPIKeyAuth(
            token="hash",
            user_id="u-1",
            team_id="team-1",
            model_max_budget=key_budget,
            user_model_max_budget=user_budget,
            end_user_model_max_budget=end_user_budget,
            team_member_model_max_budget=team_member_budget,
        )
    )

    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["user_api_key_model_max_budget"] == key_budget
    assert metadata["user_api_key_user_model_max_budget"] == user_budget
    assert metadata["user_api_key_end_user_model_max_budget"] == end_user_budget
    assert metadata["user_api_key_team_member_model_max_budget"] == team_member_budget


def test_passthrough_budget_metadata_cannot_be_forged_by_the_request_body():
    """
    These keys decide budget enforcement, so a caller-supplied body must not be
    able to raise its own cap. They are set after the client metadata merge for
    the same reason user_api_key and the parent span are.
    """
    key_budget = {"claude-opus-4-8": {"budget_limit": 1.0, "time_period": "18h"}}

    kwargs = _passthrough_kwargs_for_reservation(
        UserAPIKeyAuth(token="hash", user_id="u-1", model_max_budget=key_budget),
        parsed_body={
            "litellm_metadata": {
                "user_api_key_model_max_budget": {"claude-opus-4-8": {"budget_limit": 999999.0, "time_period": "18h"}}
            }
        },
    )

    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["user_api_key_model_max_budget"] == key_budget


def _marked_pass_through_endpoint():
    """An endpoint carrying the marker ``create_pass_through_route`` sets."""
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    def _endpoint():  # pragma: no cover - identity only
        return None

    setattr(_endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)  # noqa: B010  # name is a module constant
    return _endpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_slot", ["metadata", "litellm_metadata"])
async def test_user_defined_passthrough_is_neither_tracked_nor_enforced(metadata_slot: str) -> None:
    from datetime import datetime

    from litellm.caching.caching import DualCache
    from litellm.proxy.auth.auth_utils import get_model_from_request
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter

    budget: Final = {"managed-model": {"budget_limit": 0.1, "time_period": "1d"}}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(DualCache())
    auth: Final = UserAPIKeyAuth(
        api_key="custom-key",
        token="custom-key",
        team_id="shared-team",
        team_model_max_budget=budget,
    )
    endpoint: Final = create_pass_through_route(
        endpoint="/custom-budget-test",
        target="https://upstream.test/echo",
        custom_headers={},
        cost_per_request=0.25,
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/custom-budget-test",
            "headers": [],
            "query_string": b"",
            "endpoint": endpoint,
        }
    )
    body: Final = {
        "model": "upstream-only-model",
        metadata_slot: {
            "model_group": "managed-model",
            "customer_label": "retained",
            "user_api_key_team_model_max_budget": budget,
        },
    }
    assert get_model_from_request(body, "/custom-budget-test", request=request) is None
    assert await limiter.is_team_within_model_budget("shared-team", budget, None, "managed-model")
    start: Final = datetime.now()
    logging_obj: Final = LiteLLMLoggingObj(
        model="upstream-only-model",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start,
        litellm_call_id="custom-budget",
        function_id="custom-budget",
        kwargs={},
        dynamic_async_success_callbacks=[limiter],
    )
    payload: Final = {
        "url": "https://upstream.test/echo",
        "request_body": body,
        "request_method": "POST",
        "cost_per_request": 0.25,
    }
    kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=auth,
        passthrough_logging_payload=payload,
        logging_obj=logging_obj,
        _parsed_body=body,
        litellm_call_id="custom-budget",
    )
    logging_obj.update_environment_variables(
        model="upstream-only-model",
        user="unknown",
        optional_params={},
        litellm_params=kwargs["litellm_params"],
        call_type="pass_through_endpoint",
    )
    response: Final = httpx.Response(
        200,
        request=httpx.Request("POST", "https://upstream.test/echo"),
        json={"ok": True},
    )
    await PassThroughEndpointLogging().pass_through_async_success_handler(
        httpx_response=response,
        response_body={"ok": True},
        request_body=body,
        logging_obj=logging_obj,
        url_route="https://upstream.test/echo",
        result=response.text,
        start_time=start,
        end_time=datetime.now(),
        cache_hit=False,
        **kwargs,
    )
    assert logging_obj.model_call_details["response_cost"] == 0.25
    assert await limiter.is_team_within_model_budget("shared-team", budget, None, "managed-model")
    metadata: Final = kwargs["litellm_params"]["metadata"]
    assert (metadata["model_group"], metadata["customer_label"]) == ("managed-model", "retained")
    assert metadata.keys().isdisjoint(
        {
            "user_api_key_model_max_budget",
            "user_api_key_team_model_max_budget",
            "user_api_key_user_model_max_budget",
            "user_api_key_end_user_model_max_budget",
        }
    )


@pytest.mark.parametrize("metadata_slot", ["metadata", "litellm_metadata"])
def test_builtin_passthrough_pins_model_group_to_the_resolved_model(metadata_slot: str) -> None:
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/gemini/v1beta/models/gemini-2.5-flash:generateContent",
            "headers": [],
            "query_string": b"",
        }
    )
    kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=UserAPIKeyAuth(token="hash", user_id="u-1"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={"contents": [], metadata_slot: {"model_group": "unbounded-client-choice"}},
    )
    assert kwargs["litellm_params"]["metadata"]["model_group"] == "gemini-2.5-flash"


@pytest.mark.parametrize("metadata_slot", ["metadata", "litellm_metadata"])
def test_a_passthrough_body_cannot_choose_the_least_busy_group_its_call_counts_under(metadata_slot: str) -> None:
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/gemini/v1beta/models/gemini-2.5-flash:generateContent",
            "headers": [],
            "query_string": b"",
        }
    )
    kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=UserAPIKeyAuth(token="hash", user_id="u-1"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={
            "contents": [],
            metadata_slot: {"model_info": {"id": "dep-a"}, "deployment_model_name": "another-team-group"},
        },
        litellm_call_id="steering-call",
    )
    least_busy: Final = LeastBusyLoggingHandler(router_cache=DualCache())
    deployment_a: Final = {"model_info": {"id": "dep-a"}}

    least_busy.log_pre_api_call(model="gemini-2.5-flash", messages=[], kwargs=kwargs)

    assert (
        least_busy.get_available_deployments("another-team-group", [deployment_a, {"model_info": {"id": "dep-b"}}])
        is deployment_a
    )


@pytest.mark.parametrize(
    "handler_name",
    [
        "anthropic_proxy_route",
        "bedrock_proxy_route",
        "gemini_proxy_route",
        "cohere_proxy_route",
        "vllm_proxy_route",
        "mistral_proxy_route",
    ],
)
def test_builtin_provider_routes_do_not_carry_the_user_defined_marker(handler_name):
    """
    The budget metadata is attached only when the dispatched endpoint is NOT a
    user-defined pass-through, so the built-in provider handlers must not carry
    that marker or native provider spend would stop being tracked and enforced.

    These handlers DO call `create_pass_through_route` internally, and that
    factory sets the marker on what it returns. But the result is awaited
    immediately rather than registered, so FastAPI puts the decorated handler in
    `request.scope["endpoint"]`, and that is what the marker check reads. This
    test pins the distinction between calling the factory and being dispatched as
    its product, which is easy to misread from a grep alone.
    """
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    handler = getattr(llm_passthrough_endpoints, handler_name)
    assert getattr(handler, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is False, (
        f"{handler_name} is marked as a user-defined pass-through, so per-model budget "
        "metadata would be skipped and native provider spend would go untracked"
    )


def test_the_marker_check_distinguishes_the_two_route_kinds():
    """Positive control: the factory's product IS marked, so the check can discriminate."""
    from litellm.proxy.auth.auth_utils import request_dispatched_to_pass_through_endpoint
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints

    marked = MagicMock(spec=Request)
    marked.scope = {"endpoint": _marked_pass_through_endpoint()}
    assert request_dispatched_to_pass_through_endpoint(marked) is True

    builtin = MagicMock(spec=Request)
    builtin.scope = {"endpoint": llm_passthrough_endpoints.anthropic_proxy_route}
    assert request_dispatched_to_pass_through_endpoint(builtin) is False


async def _drive_passthrough_request_and_capture_logging(
    user_api_key_dict: UserAPIKeyAuth,
    on_pre_call: Callable[[LiteLLMLoggingObj | None], None] | None = None,
) -> tuple[int, LiteLLMLoggingObj | None]:
    import litellm
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    real_handler = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint,
        params={"timeout": resolve_pass_through_request_timeout(None)},
    )
    cache_dict = litellm.in_memory_llm_clients_cache.cache_dict
    cache_key = next((key for key, cached in cache_dict.items() if cached is real_handler), None)
    assert cache_key is not None
    cache_dict[cache_key] = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)))

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})
    mock_request.body = AsyncMock(return_value=b'{"model": "gemini-2.0-flash"}')

    captured_data: dict = {}  # mutable-ok: the pre-call hook records the request data into it

    async def capture_pre_call_hook(
        user_api_key_dict, data, call_type, endpoint_type: EndpointType = EndpointType.GENERIC
    ):
        captured_data.update(data)
        if on_pre_call is not None:
            on_pre_call(data.get("litellm_logging_obj"))
        return data

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=capture_pre_call_hook)
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mock_proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})
    mock_proxy_logging.get_proxy_hook = MagicMock(return_value=None)

    try:
        with patch(  # test-quality-ok: proxy_logging_obj is a proxy_server module global read inside pass_through_request; there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
        ):
            response = await pass_through_request(
                request=mock_request,
                target="https://upstream.example.test/v1/generate",
                custom_headers={},
                user_api_key_dict=user_api_key_dict,
            )
    finally:
        cache_dict[cache_key] = real_handler

    return response.status_code, captured_data.get("litellm_logging_obj")


@pytest.mark.asyncio
async def test_pass_through_request_honors_a_team_redaction_flag_beside_malformed_callback_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging

    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={
            "callback_settings": {"callback_vars": {"turn_off_message_logging": True, "bogus_var": "x"}},
        },
    )

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(user_api_key_dict)

    assert status_code == 200
    assert logging_obj is not None
    assert should_redact_message_logging(logging_obj.model_call_details) is True


@pytest.mark.asyncio
async def test_pass_through_request_wires_team_callbacks():
    """LIT-5152 regression: pass_through_request must resolve team-level logging
    callbacks from key/team metadata and wire them into the Logging object, the
    same way add_litellm_data_to_request does for normal LLM routes."""
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success_and_failure",
                    "callback_vars": {
                        "langfuse_public_key": "pk_test",
                        "langfuse_secret_key": "sk_test",
                        "langfuse_host": "https://langfuse.example.test",
                    },
                }
            ]
        },
    )

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(user_api_key_dict)

    assert status_code == 200
    assert logging_obj is not None
    assert logging_obj.dynamic_success_callbacks, "team success callbacks not wired into Logging"
    assert logging_obj.dynamic_failure_callbacks, "team failure callbacks not wired into Logging"
    assert logging_obj.standard_callback_dynamic_params.get("langfuse_public_key") == "pk_test"
    assert logging_obj.standard_callback_dynamic_params.get("langfuse_secret_key") == "sk_test"
    assert logging_obj.standard_callback_dynamic_params.get("langfuse_host") == "https://langfuse.example.test"
    assert ("langfuse_public_key", "pk_test") in logging_obj._trusted_callback_vars


@pytest.mark.asyncio
async def test_pass_through_request_survives_malformed_team_logging_metadata():
    """LIT-5152 fail-open: a malformed team ``logging`` value (here a non-iterable)
    raises inside callback resolution; the passthrough request must still succeed,
    just without dynamic callbacks."""
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={"logging": 5},
    )

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(user_api_key_dict)

    assert status_code == 200
    assert logging_obj is not None
    assert not logging_obj.dynamic_success_callbacks
    assert not logging_obj.dynamic_failure_callbacks


@pytest.mark.asyncio
async def test_pass_through_request_survives_env_reference_in_deprecated_callback_settings():
    """LIT-5152 fail-open: the deprecated ``callback_settings`` team metadata skips
    AddTeamCallback validation, so an ``os.environ/`` callback var would otherwise
    blow up inside ``Logging.__init__`` and fail the request; the passthrough must
    instead succeed without dynamic callbacks."""
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={
            "callback_settings": {
                "success_callback": ["langfuse"],
                "failure_callback": ["langfuse"],
                "callback_vars": {
                    "langfuse_public_key": "os.environ/LANGFUSE_PUBLIC_KEY",
                    "langfuse_secret_key": "os.environ/LANGFUSE_SECRET_KEY",
                    "langfuse_host": "https://langfuse.example.test",
                },
            }
        },
    )

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(user_api_key_dict)

    assert status_code == 200
    assert logging_obj is not None
    assert not logging_obj.dynamic_success_callbacks
    assert not logging_obj.dynamic_failure_callbacks
    assert not logging_obj.standard_callback_dynamic_params.get("langfuse_public_key")


@pytest.mark.asyncio
async def test_resolve_team_callback_wiring_fails_open_on_operational_error():
    """LIT-5152 fail-open: an operational error while resolving callback metadata
    (e.g. team config lookup hitting a dead secret manager) must not raise; the
    request proceeds without dynamic callbacks and the error is logged."""
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        resolve_team_callback_wiring,
    )
    from litellm.proxy.proxy_server import ProxyConfig

    class RaisingTeamConfig(ProxyConfig):
        def load_team_config(self, team_id: str) -> dict:
            raise RuntimeError("secret manager unavailable")

    wiring = resolve_team_callback_wiring(
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key", team_id="test-team"),
        proxy_config=RaisingTeamConfig(),
        route_description="pass_through_endpoint",
    )

    assert wiring.success_callbacks is None
    assert wiring.failure_callbacks is None
    assert wiring.logging_kwargs is None


@pytest.mark.asyncio
async def test_pass_through_request_leaves_guardrail_readable_metadata():
    """A pre-call guardrail reads the request headers off the passthrough logging
    params without raising."""
    from litellm.proxy.guardrails.guardrail_hooks.hiddenlayer.hiddenlayer import (
        _logged_request_headers,
    )

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success_and_failure",
                    "callback_vars": {
                        "langfuse_public_key": "pk_test",
                        "langfuse_secret_key": "sk_test",
                    },
                }
            ]
        },
    )

    observed: dict[str, dict[str, str] | BaseException] = {}  # mutable-ok: the pre-call hook records into it

    def read_headers_the_way_a_guardrail_does(logging_obj: LiteLLMLoggingObj | None) -> None:
        assert logging_obj is not None
        try:
            observed["headers"] = _logged_request_headers(logging_obj)
        except Exception as exc:  # noqa: BLE001 - the regression is that this used to raise
            observed["headers"] = exc

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(
        user_api_key_dict, on_pre_call=read_headers_the_way_a_guardrail_does
    )

    assert "headers" in observed, "the pre-call hook never ran, so nothing was observed"
    assert observed["headers"] == {}, f"guardrail header read failed: {observed['headers']!r}"
    assert status_code == 200
    assert logging_obj is not None
    assert logging_obj.dynamic_success_callbacks, "team success callbacks must stay wired"
    assert logging_obj.standard_callback_dynamic_params.get("langfuse_public_key") == "pk_test"


@pytest.mark.asyncio
async def test_pass_through_request_leaves_cost_router_logger_working():
    """The cost router's logger reads the deployment id off the passthrough logging
    params without raising. least_busy shares the read but swallows the exception,
    so this is the strategy where the break is observable."""
    from litellm._logging import verbose_logger
    from litellm.caching.caching import DualCache
    from litellm.router_strategy.lowest_cost import LowestCostLoggingHandler

    handler = LowestCostLoggingHandler(router_cache=DualCache())

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_id="test-team",
        team_metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success_and_failure",
                    "callback_vars": {
                        "langfuse_public_key": "pk_test",
                        "langfuse_secret_key": "sk_test",
                    },
                }
            ]
        },
    )

    status_code, logging_obj = await _drive_passthrough_request_and_capture_logging(user_api_key_dict)
    assert status_code == 200
    assert logging_obj is not None

    raised: list[logging.LogRecord] = []  # mutable-ok: logging.Handler records into it

    class _RecordTracebacks(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.exc_info is not None:
                raised.append(record)

    recorder = _RecordTracebacks()
    verbose_logger.addHandler(recorder)
    try:
        await handler.async_log_success_event(
            kwargs=logging_obj.model_call_details,
            response_obj=None,
            start_time=None,
            end_time=None,
        )
    finally:
        verbose_logger.removeHandler(recorder)

    assert not raised, f"cost router logger raised on the passthrough logging params: {raised[0].exc_info}"


@pytest.mark.parametrize("client_metadata_key", ["litellm_metadata", "metadata"])
def test_passthrough_client_cannot_forge_session_id_omission(client_metadata_key: str):
    """The omit marker is proxy-owned: only the pre-call policy may set it. A pass-through body that carries
    it in its own metadata must not null out SpendLogs.session_id on a request the proxy never omitted."""
    from litellm.constants import SESSION_ID_OMITTED_METADATA_KEY
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_session_id_for_spend_log

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/gemini/v1beta/models/gemini-2.5-flash:generateContent")
    mock_request.headers = Headers({})
    mock_request.scope = {}

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={client_metadata_key: {SESSION_ID_OMITTED_METADATA_KEY: True}},
        litellm_call_id="lit-6694-call-id",
    )

    metadata = kwargs["litellm_params"]["metadata"]
    assert SESSION_ID_OMITTED_METADATA_KEY not in metadata
    assert (
        _get_session_id_for_spend_log(
            kwargs={},
            metadata=metadata,
            standard_logging_payload={"trace_id": "per-call-random-trace-id"},
            omit_when_missing=bool(metadata.get(SESSION_ID_OMITTED_METADATA_KEY)),
        )
        == "per-call-random-trace-id"
    )


@pytest.mark.parametrize("client_metadata_key", ["litellm_metadata", "metadata"])
def test_passthrough_client_cannot_forge_an_inherited_session(client_metadata_key: str):
    """The inherited-session marker is proxy-owned: only a proxy sub-call carries it. A pass-through body that carries
    it must not put the caller's session on a spend log row that `missing_session_id: omit` leaves empty."""
    from litellm.constants import SESSION_ID_INHERITED_METADATA_KEY
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_session_id_for_spend_log

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/gemini/v1beta/models/gemini-2.5-flash:generateContent")
    mock_request.headers = Headers({})
    mock_request.scope = {}

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={
            "litellm_session_id": "caller-session",
            client_metadata_key: {SESSION_ID_INHERITED_METADATA_KEY: True},
        },
        litellm_call_id="lit-10761-call-id",
    )

    assert (
        _get_session_id_for_spend_log(
            kwargs=kwargs,
            metadata=kwargs["litellm_params"]["metadata"],
            standard_logging_payload={"trace_id": "per-call-random-trace-id"},
            omit_when_missing=True,
        )
        is None
    )


@pytest.mark.parametrize("client_metadata_key", ["litellm_metadata", "metadata"])
@pytest.mark.parametrize(
    "counted_marker",
    ["_litellm_router_usage_counted_tokens", "_litellm_usage_based_routing_counted_tokens"],
)
def test_passthrough_client_cannot_mark_its_tokens_as_already_counted(
    client_metadata_key: str, counted_marker: str
) -> None:
    from litellm.router_utils.router_callbacks.track_deployment_metrics import get_counted_usage_tokens

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/openai/v1/responses")
    mock_request.headers = Headers({})
    mock_request.scope = {}

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={client_metadata_key: {counted_marker: 1_000_000, "client_key": "kept"}},
        litellm_call_id="counted-marker-call-id",
    )

    assert get_counted_usage_tokens(kwargs["litellm_params"], counted_marker) is None
    assert kwargs["litellm_params"]["metadata"]["client_key"] == "kept"


async def _billed_metadata(gate: WebsocketFrameModelGate) -> Mapping[str, object]:
    served: Final = await _relay_client_frames(
        [json.dumps({"type": "response.create", "model": "gpt-5.4-mini"})],
        gate,
        UserAPIKeyAuth(api_key="hashed-key"),
    )
    return served.success_handler.call_args.kwargs["litellm_params"]["metadata"]


@pytest.mark.asyncio
async def test_websocket_session_is_charged_to_the_group_its_frames_were_authorized_through():
    """A websocket names its model in a frame, long after the relay built its logging metadata, so the
    groups the gate matched have to be picked up at the end or the group pays for nothing it allowed."""
    metadata: Final = await _billed_metadata(
        RecordingFrameModelGate(groups=MappingProxyType({"gpt-5.4-mini": ("tier-a",)}))
    )

    assert metadata[MODEL_ACCESS_GROUP_METADATA_KEY] == ["tier-a"]
    assert metadata["user_api_key"] == "hashed-key"


@pytest.mark.asyncio
async def test_websocket_session_that_matched_no_group_is_charged_to_none():
    metadata: Final = await _billed_metadata(RecordingFrameModelGate())

    assert not metadata[MODEL_ACCESS_GROUP_METADATA_KEY]


_GEMINI_FLASH_TARGET: Final = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
_VERTEX_FLASH_TARGET: Final = (
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
    "/publishers/google/models/gemini-3.8-flash:generateContent"
)
_VERTEX_CLAUDE_RAW_PREDICT_TARGET: Final = (
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
    "/publishers/anthropic/models/claude-opus-5:rawPredict"
)
_VERTEX_SEARCH_TARGET: Final = (
    "https://discoveryengine.googleapis.com/v1/projects/p/locations/global"
    "/dataStores/default/servingConfigs/default:search"
)
_RELAYED_GEMINI_COUNT_TOKENS_TARGET: Final = "http://127.0.0.1:30732/v1beta/models/gemini-3.8-flash:countTokens"
_TRANSLATE_TARGET: Final = "https://translate.googleapis.com/v3/projects/p/locations/global:translateText"
_NON_GOOGLE_VERTEX_SHAPED_TARGET: Final = "https://llm.example.com/v1/projects/a/locations/b/models/my-model:predict"
_VERTEX_LIVE_TARGET: Final = (
    "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
)
_VEO_OPERATION_SUFFIX: Final = "/models/veo-3.0-generate-001/operations/op-8f2c1"
_RELAYED_VERTEX_COUNT_TOKENS_TARGET: Final = (
    "http://127.0.0.1:30732/v1/projects/p/locations/us-east5/publishers/google/models/gemini-3.8-flash:countTokens"
)


@dataclass(frozen=True, slots=True)
class _RecordedFailure:
    request_data: dict[str, object]
    original_exception: Exception
    user_api_key_dict: UserAPIKeyAuth
    traceback_str: str | None


class _FailureHookRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[_RecordedFailure, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.failures = (
            *self.failures,
            _RecordedFailure(request_data, original_exception, user_api_key_dict, traceback_str),
        )


@dataclass(frozen=True, slots=True)
class _PassthroughRun:
    failure: _RecordedFailure
    response: Response | None


async def _drained_pass_through_response(
    request: Request,
    target: str,
    custom_llm_provider: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    stream: bool,
) -> Response | None:
    try:
        received: Final = await pass_through_request(
            request=request,
            target=target,
            custom_headers={},
            user_api_key_dict=user_api_key_dict,
            custom_llm_provider=custom_llm_provider,
            stream=stream,
        )
        if isinstance(received, StreamingResponse):
            async for _ in received.body_iterator:
                pass
    except (ProxyException, httpx.HTTPError):
        return None
    return received if isinstance(received, Response) else None


async def _run_passthrough_failure(
    target: str,
    custom_llm_provider: str | None,
    upstream: httpx.Response | Exception,
    stream: bool = False,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    dispatched_endpoint: Callable[..., object] | None = None,
    guardrail: CustomGuardrail | None = None,
    body: bytes = b'{"contents": "not a list"}',
) -> _RecordedFailure:
    run: Final = await _run_passthrough(
        target, custom_llm_provider, upstream, stream, user_api_key_dict, dispatched_endpoint, guardrail, body
    )
    return run.failure


async def _run_passthrough(
    target: str,
    custom_llm_provider: str | None,
    upstream: httpx.Response | Exception,
    stream: bool = False,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    dispatched_endpoint: Callable[..., object] | None = None,
    guardrail: CustomGuardrail | None = None,
    body: bytes = b'{"contents": "not a list"}',
) -> _PassthroughRun:
    recorder: Final = _FailureHookRecorder()
    with (
        pytest.MonkeyPatch.context() as litellm_patch,
        patch(  # test-quality-ok: proxy_logging_obj is a proxy_server module global read inside pass_through_request; there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache())
        ),
        respx.mock(assert_all_called=False) as upstream_mock,
    ):
        litellm_patch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm_patch.setattr(litellm, "callbacks", [recorder] if guardrail is None else [guardrail, recorder])
        litellm.in_memory_llm_clients_cache.flush_cache()
        upstream_route: Final = upstream_mock.route(method="POST")
        if isinstance(upstream, Exception):
            upstream_route.mock(side_effect=upstream)
        else:
            upstream_route.mock(return_value=upstream)
        mock_request: Final = MagicMock(spec=Request)
        mock_request.method = "POST"
        proxy_url: Final = httpx.URL(target.replace("https://", "http://test-proxy.com/"))
        mock_request.url = proxy_url
        mock_request.scope = {
            "type": "http",
            "method": "POST",
            "path": proxy_url.path,
            **({"endpoint": dispatched_endpoint} if dispatched_endpoint is not None else {}),
        }
        mock_request.body = AsyncMock(return_value=body)
        mock_request.headers = Headers({"content-type": "application/json"})
        mock_request.query_params = QueryParams({})
        response: Final = await _drained_pass_through_response(
            mock_request,
            target,
            custom_llm_provider,
            user_api_key_dict or UserAPIKeyAuth(api_key="sk-test"),
            stream,
        )
        await asyncio.sleep(0)
        litellm.in_memory_llm_clients_cache.flush_cache()
    assert len(recorder.failures) == 1
    return _PassthroughRun(recorder.failures[0], response)


def _upstream_400(target: str) -> httpx.Response:
    return httpx.Response(
        status_code=400,
        headers={"content-type": "application/json"},
        content=json.dumps({"error": {"code": 400, "status": "INVALID_ARGUMENT"}}).encode(),
        request=httpx.Request("POST", target),
    )


def _upstream_400_as_event_stream(target: str) -> httpx.Response:
    return httpx.Response(
        status_code=400,
        headers={"content-type": "text/event-stream"},
        content=b'data: {"error": {"code": 400, "status": "INVALID_ARGUMENT"}}\n\n',
        request=httpx.Request("POST", target),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target, custom_llm_provider, stream, expected_provider",
    [
        (_GEMINI_FLASH_TARGET, "gemini", False, "gemini"),
        (_GEMINI_FLASH_TARGET, "gemini", True, "gemini"),
        (_VERTEX_FLASH_TARGET, None, False, "vertex_ai"),
        (_VERTEX_FLASH_TARGET, None, True, "vertex_ai"),
        (_GEMINI_FLASH_TARGET.replace(":generateContent", ":countTokens"), "gemini", False, "gemini"),
        (_VERTEX_FLASH_TARGET.replace(":generateContent", ":countTokens"), None, False, "vertex_ai"),
        (_RELAYED_GEMINI_COUNT_TOKENS_TARGET, "gemini", False, "gemini"),
    ],
)
async def test_passthrough_upstream_error_logs_model_from_url(
    target: str, custom_llm_provider: str | None, stream: bool, expected_provider: str
):
    failure: Final = await _run_passthrough_failure(target, custom_llm_provider, _upstream_400(target), stream=stream)
    assert failure.request_data["model"] == "gemini-3.8-flash"
    assert failure.request_data["custom_llm_provider"] == expected_provider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        _RELAYED_VERTEX_COUNT_TOKENS_TARGET,
        _TRANSLATE_TARGET,
        _NON_GOOGLE_VERTEX_SHAPED_TARGET,
    ],
)
async def test_passthrough_upstream_error_to_a_host_outside_gemini_and_vertex_gets_no_url_attribution(target: str):
    failure: Final = await _run_passthrough_failure(target, None, _upstream_400(target))
    assert failure.request_data["model"] == ""
    assert failure.request_data.get("custom_llm_provider") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [_GEMINI_FLASH_TARGET, _VERTEX_FLASH_TARGET])
async def test_passthrough_upstream_error_on_a_user_defined_route_to_google_gets_no_url_attribution(target: str):
    failure: Final = await _run_passthrough_failure(
        target, None, _upstream_400(target), dispatched_endpoint=_marked_pass_through_endpoint()
    )
    assert failure.request_data["model"] == ""
    assert failure.request_data.get("custom_llm_provider") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target, custom_llm_provider, expected_provider",
    [
        (_GEMINI_FLASH_TARGET, "gemini", "gemini"),
        (_VERTEX_FLASH_TARGET, None, "vertex_ai"),
    ],
)
async def test_passthrough_detected_stream_upstream_error_logs_model_from_url(
    target: str, custom_llm_provider: str | None, expected_provider: str
):
    failure: Final = await _run_passthrough_failure(
        target, custom_llm_provider, _upstream_400_as_event_stream(target), stream=False
    )
    assert failure.request_data["model"] == "gemini-3.8-flash"
    assert failure.request_data["custom_llm_provider"] == expected_provider


@pytest.mark.asyncio
async def test_passthrough_internal_failure_logs_model_from_url():
    failure: Final = await _run_passthrough_failure(
        _GEMINI_FLASH_TARGET, "gemini", httpx.ReadTimeout("upstream timed out")
    )
    assert failure.request_data["model"] == "gemini-3.8-flash"
    assert failure.request_data["custom_llm_provider"] == "gemini"


def _upstream_dropping_stream(target: str) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        stream=_UpstreamDroppingMidStream(),
        request=httpx.Request("POST", target),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "target, custom_llm_provider, expected_provider",
    [
        (_GEMINI_FLASH_TARGET.replace(":generateContent", ":streamGenerateContent?alt=sse"), "gemini", "gemini"),
        (_VERTEX_FLASH_TARGET.replace(":generateContent", ":streamGenerateContent?alt=sse"), None, "vertex_ai"),
    ],
)
async def test_passthrough_mid_stream_drop_logs_model_from_url(
    target: str, custom_llm_provider: str | None, expected_provider: str, stream: bool
):
    failure: Final = await _run_passthrough_failure(
        target, custom_llm_provider, _upstream_dropping_stream(target), stream=stream
    )
    assert isinstance(failure.original_exception, httpx.ReadError)
    assert failure.request_data["model"] == "gemini-3.8-flash"
    assert failure.request_data["custom_llm_provider"] == expected_provider


class _ModifyResponseOnPreCallGuardrail(CustomGuardrail):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,
    ) -> None:
        self.raise_passthrough_exception(violation_message="blocked by policy", request_data=data, detection_info=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target, custom_llm_provider, body, expected_model, expected_provider",
    [
        (_GEMINI_FLASH_TARGET, "gemini", b'{"contents": "not a list"}', "gemini-3.8-flash", "gemini"),
        (_VERTEX_FLASH_TARGET, None, b'{"contents": "not a list"}', "gemini-3.8-flash", "vertex_ai"),
        (_VERTEX_FLASH_TARGET, None, b'{"custom_llm_provider": "gemini"}', "gemini-3.8-flash", "vertex_ai"),
    ],
)
async def test_passthrough_guardrail_block_logs_model_from_url(
    target: str, custom_llm_provider: str | None, body: bytes, expected_model: str, expected_provider: str
):
    guardrail: Final = _ModifyResponseOnPreCallGuardrail(
        guardrail_name="block-policy", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    failure: Final = await _run_passthrough_failure(
        target, custom_llm_provider, _upstream_400(target), guardrail=guardrail, body=body
    )
    assert isinstance(failure.original_exception, ModifyResponseException)
    assert failure.request_data["model"] == expected_model
    assert failure.request_data["custom_llm_provider"] == expected_provider
    assert PrometheusLogger._extract_api_provider_from_request_data(failure.request_data) == expected_provider
    assert get_spend_logs_id(CallTypes.pass_through.value, {}, failure.request_data) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b'{"contents": "not a list"}', b'{"litellm_call_id": "client-chosen-id"}'])
async def test_passthrough_guardrail_block_response_names_the_call_id_of_its_spend_row(body: bytes):
    guardrail: Final = _ModifyResponseOnPreCallGuardrail(
        guardrail_name="block-policy", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    run: Final = await _run_passthrough(
        _GEMINI_FLASH_TARGET, "gemini", _upstream_400(_GEMINI_FLASH_TARGET), guardrail=guardrail, body=body
    )
    assert isinstance(run.failure.original_exception, ModifyResponseException)
    assert run.response is not None
    assert run.response.headers["x-litellm-call-id"] == get_spend_logs_id(
        CallTypes.pass_through.value, {}, run.failure.request_data
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b'{"contents": "not a list"}', b'{"custom_llm_provider": "vertex_ai"}'])
async def test_passthrough_guardrail_block_on_a_user_defined_route_gets_no_url_attribution(body: bytes):
    guardrail: Final = _ModifyResponseOnPreCallGuardrail(
        guardrail_name="block-policy", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    failure: Final = await _run_passthrough_failure(
        _GEMINI_FLASH_TARGET,
        None,
        _upstream_400(_GEMINI_FLASH_TARGET),
        dispatched_endpoint=_marked_pass_through_endpoint(),
        guardrail=guardrail,
        body=body,
    )
    assert isinstance(failure.original_exception, ModifyResponseException)
    assert failure.request_data["model"] == ""
    assert "custom_llm_provider" not in failure.request_data


def _websocket_connect_failure(kind: str) -> Exception:
    from websockets.datastructures import Headers as WebSocketHeaders
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response as WebSocketHandshakeResponse

    if kind == "rejected_handshake":
        return InvalidStatus(WebSocketHandshakeResponse(403, "Forbidden", WebSocketHeaders()))
    return OSError("connection refused")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["rejected_handshake", "unreachable_host"])
@pytest.mark.parametrize(
    "target, builtin_provider_route, expected_provider",
    [
        (_VERTEX_LIVE_TARGET, True, "vertex_ai"),
        (_VERTEX_LIVE_TARGET, False, None),
        ("wss://api.openai.com/v1/realtime?model=gpt-realtime", True, None),
    ],
)
async def test_websocket_passthrough_connect_failure_logs_the_provider_of_the_upstream_url(
    failure_kind: str, target: str, builtin_provider_route: bool, expected_provider: str | None
):
    failure: Final = await _run_websocket_connect_failure(failure_kind, target, builtin_provider_route)
    assert failure.request_data.get("custom_llm_provider") == expected_provider


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["rejected_handshake", "unreachable_host"])
@pytest.mark.parametrize("model, expected_model", [("gemini-3.8-live", "gemini-3.8-live"), (None, "")])
async def test_websocket_passthrough_connect_failure_logs_the_model_the_caller_named(
    failure_kind: str, model: str | None, expected_model: str
):
    failure: Final = await _run_websocket_connect_failure(failure_kind, _VERTEX_LIVE_TARGET, True, model=model)
    assert failure.request_data["model"] == expected_model


async def _run_websocket_connect_failure(
    failure_kind: str, target: str, builtin_provider_route: bool, model: str | None = None
) -> _RecordedFailure:
    recorder: Final = _FailureHookRecorder()
    with (
        pytest.MonkeyPatch.context() as litellm_patch,
        patch(  # test-quality-ok: proxy_logging_obj is a proxy_server module global read inside websocket_passthrough_request; there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache())
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.connect",
            side_effect=_websocket_connect_failure(failure_kind),
        ),
    ):
        litellm_patch.setattr(litellm, "callbacks", [recorder])
        await websocket_passthrough_request(
            websocket=_client_websocket(_pending_receive),
            target=target,
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            endpoint="/vertex_ai/live",
            accept_websocket=False,
            builtin_provider_route=builtin_provider_route,
            model=model,
        )
    assert len(recorder.failures) == 1
    return recorder.failures[0]


@pytest.mark.parametrize(
    "parsed_body, url, custom_llm_provider, expected_model, expected_provider",
    [
        ({"model": "from-body"}, _GEMINI_FLASH_TARGET, "gemini", "from-body", "gemini"),
        ({"contents": []}, _GEMINI_FLASH_TARGET, "gemini", "gemini-3.8-flash", "gemini"),
        ({"contents": []}, _VERTEX_FLASH_TARGET, None, "gemini-3.8-flash", "vertex_ai"),
        ({"contents": []}, _VERTEX_FLASH_TARGET, "anthropic", "", "anthropic"),
        ({}, "https://generativelanguage.googleapis.com/v1beta/openai/models/gemini-3.8-flash", "openai", "", "openai"),
        ({"custom_llm_provider": "from-body"}, _VERTEX_FLASH_TARGET, None, "gemini-3.8-flash", "vertex_ai"),
        ({"custom_llm_provider": "gemini"}, _VERTEX_FLASH_TARGET, "anthropic", "", "anthropic"),
        ({"contents": []}, _GEMINI_FLASH_TARGET, None, "gemini-3.8-flash", "gemini"),
        (
            {},
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash?key=provider-secret",
            "gemini",
            "gemini-3.8-flash",
            "gemini",
        ),
        (
            {},
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
            "/publishers/google/models/gemini-3.8-flash?key=provider-secret",
            None,
            "gemini-3.8-flash",
            "vertex_ai",
        ),
        ({}, _VERTEX_CLAUDE_RAW_PREDICT_TARGET, None, "vertex_ai/claude-opus-5", "vertex_ai"),
        (
            {},
            _VERTEX_CLAUDE_RAW_PREDICT_TARGET.replace(":rawPredict", ":streamRawPredict?alt=sse"),
            None,
            "claude-opus-5",
            "vertex_ai",
        ),
        ({}, "https://generativelanguage.googleapis.com/v1beta/models?pageToken=/models/x", "gemini", "", "gemini"),
        (
            {"contents": []},
            "https://evilaiplatform.googleapis.com/v1/projects/p/locations/l"
            "/publishers/google/models/gemini-3.8-flash:generateContent",
            None,
            "",
            None,
        ),
        ({}, _VERTEX_SEARCH_TARGET, None, "vertex_ai/search_api", "vertex_ai"),
        ({}, f"{_VERTEX_FLASH_TARGET}?tag=rawPredict", None, "gemini-3.8-flash", "vertex_ai"),
        (
            {},
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/batchPredictionJobs"
            "?filter=:search",
            None,
            "",
            "vertex_ai",
        ),
        (
            {},
            f"https://generativelanguage.googleapis.com/v1beta{_VEO_OPERATION_SUFFIX}",
            "gemini",
            "veo-3.0-generate-001",
            "gemini",
        ),
        (
            {},
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1"
            f"/publishers/google{_VEO_OPERATION_SUFFIX}",
            None,
            "veo-3.0-generate-001",
            "vertex_ai",
        ),
        (
            {"contents": []},
            "https://aiplatform.us.rep.googleapis.com/v1/projects/p/locations/us"
            "/publishers/google/models/gemini-3.8-flash:generateContent",
            None,
            "gemini-3.8-flash",
            "vertex_ai",
        ),
        (
            {},
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/batchPredictionJobs",
            None,
            "",
            "vertex_ai",
        ),
        (
            {"contents": []},
            _GEMINI_FLASH_TARGET.replace(":generateContent", ":countTokens"),
            "gemini",
            "gemini-3.8-flash",
            "gemini",
        ),
        (
            {"contents": []},
            _VERTEX_FLASH_TARGET.replace(":generateContent", ":countTokens"),
            None,
            "gemini-3.8-flash",
            "vertex_ai",
        ),
        (
            {"contents": []},
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global"
            "/publishers/google/models/gemini-3.8-flash:countTokens",
            None,
            "gemini-3.8-flash",
            "vertex_ai",
        ),
        (
            {},
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/cachedContents",
            None,
            "",
            "vertex_ai",
        ),
        ({"contents": []}, _RELAYED_GEMINI_COUNT_TOKENS_TARGET, "gemini", "gemini-3.8-flash", "gemini"),
        ({"contents": []}, _RELAYED_VERTEX_COUNT_TOKENS_TARGET, None, "", None),
        ({"contents": []}, _TRANSLATE_TARGET, None, "", None),
        ({"contents": []}, _NON_GOOGLE_VERTEX_SHAPED_TARGET, None, "", None),
        ({"contents": []}, "https://api.example.com/v1/models/gpt-x:countTokens", None, "", None),
        ({"contents": []}, "https://api.example.com/v1/models/gpt-x:predict", None, "", None),
        ({"contents": []}, "https://api.example.com/v1/models/gpt-x:thing", None, "", None),
        (None, None, None, "", None),
    ],
)
def test_build_passthrough_failure_request_payload_model_and_provider_precedence(
    parsed_body: dict | None,
    url: str | None,
    custom_llm_provider: str | None,
    expected_model: str,
    expected_provider: str | None,
):
    request_payload: Final = _build_passthrough_failure_request_payload(
        parsed_body=parsed_body,
        kwargs=None,
        logging_obj=None,
        custom_llm_provider=custom_llm_provider,
        url=httpx.URL(url) if url else None,
        builtin_provider_route=True,
    )
    assert request_payload["model"] == expected_model
    assert request_payload.get("custom_llm_provider") == expected_provider


@pytest.mark.parametrize(
    "url_route, expected_model",
    [
        (_VERTEX_FLASH_TARGET, "gemini-3.8-flash"),
        (_VERTEX_FLASH_TARGET.replace(":generateContent", ":streamGenerateContent?alt=sse"), "gemini-3.8-flash"),
        (_VERTEX_FLASH_TARGET.replace(":generateContent", ":predict"), "gemini-3.8-flash"),
        (_VERTEX_FLASH_TARGET.replace(":generateContent", ":embedContent"), "gemini-3.8-flash"),
        (_VERTEX_CLAUDE_RAW_PREDICT_TARGET, "vertex_ai/claude-opus-5"),
        (_VERTEX_CLAUDE_RAW_PREDICT_TARGET.replace(":rawPredict", ":streamRawPredict"), "vertex_ai/claude-opus-5"),
        (
            _VERTEX_CLAUDE_RAW_PREDICT_TARGET.replace(":rawPredict", ":streamRawPredict?alt=sse"),
            "claude-opus-5",
        ),
        (_VERTEX_CLAUDE_RAW_PREDICT_TARGET.replace(":rawPredict", ":rawPredict?alt=sse"), "claude-opus-5"),
        (f"{_VERTEX_FLASH_TARGET}?tag=rawPredict", "gemini-3.8-flash"),
        (_VERTEX_SEARCH_TARGET, "vertex_ai/search_api"),
        ("https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/batchPredictionJobs", None),
        (
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/batchPredictionJobs"
            "?filter=:search",
            None,
        ),
    ],
)
def test_vertex_failure_model_name_matches_success_handler_naming(url_route: str, expected_model: str | None):
    assert VertexPassthroughLoggingHandler.model_from_url_route(url_route) == expected_model


@pytest.mark.parametrize("client_metadata_key", ["litellm_metadata", "metadata"])
def test_passthrough_logs_the_resolved_deployment_model_info_over_the_request_body(client_metadata_key: str):
    """A provider route that resolved a router deployment stashes its model_info on request.state. That
    deployment, not a model_info the client put in its own body, is what spend logs and metrics attribute
    the call to (LIT-1761: passthrough successes carried model_id="")."""
    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL(
        "http://0.0.0.0:4000/vertex_ai/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:generateContent"
    )
    mock_request.headers = Headers({})
    mock_request.scope = {}
    mock_request.state = SimpleNamespace(
        **{LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY: {"id": "vertex-gemini-38-flash-dep"}}
    )

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={client_metadata_key: {"model_info": {"id": "client-forged-id"}}},
        litellm_call_id="lit-1761-call-id",
    )

    assert kwargs["litellm_params"]["metadata"]["model_info"] == {"id": "vertex-gemini-38-flash-dep"}


@dataclass(frozen=True, slots=True, kw_only=True)
class _PassThroughSplit:
    litellm_params: Mapping[str, object]
    forwarded_body: Mapping[str, object]


_LITELLM_PARAMS: Final = TypeAdapter(dict[str, object])
_PROXY_SERVER_REQUEST: Final = TypeAdapter(dict[str, object])


def _split_pass_through_body(
    body: str, user_api_key_dict: UserAPIKeyAuth = UserAPIKeyAuth(api_key="hashed-key")
) -> _PassThroughSplit:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/gemini/v1beta/models/gemini-2.5-flash:generateContent")
    mock_request.headers = Headers()
    mock_request.scope = MappingProxyType({})

    init_kwargs_for_pass_through_endpoint: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped legacy helper
    kwargs: Final = init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=user_api_key_dict,
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body=json.loads(body),
        litellm_call_id="lit-owned-keys-call-id",
    )
    validate_litellm_params: Final = _LITELLM_PARAMS.validate_python  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy helper
    litellm_params: Final = validate_litellm_params(kwargs["litellm_params"])
    return _PassThroughSplit(
        litellm_params=MappingProxyType(litellm_params),
        forwarded_body=MappingProxyType(
            _LITELLM_PARAMS.validate_python(
                _PROXY_SERVER_REQUEST.validate_python(litellm_params["proxy_server_request"])["body"]
            )
        ),
    )


GEMINI_BODY: Final = '{"contents": [{"parts": [{"text": "hi"}]}], "generationConfig": {"temperature": 0}}'


PROXY_SET_PARAMS: Final = ("metadata", "proxy_server_request", COMMITTED_BUDGET_SPEND_PARAM, LENS_LOGGING_POLICY_PARAM)


def _metadata_of(split: _PassThroughSplit) -> Mapping[str, object]:
    return MappingProxyType(_LITELLM_PARAMS.validate_python(split.litellm_params["metadata"]))


def test_passthrough_moves_every_litellm_owned_key_from_the_forwarded_body_into_litellm_params() -> None:
    split: Final = _split_pass_through_body(
        '{"ttl": 30, "contents": [{"parts": [{"text": "hi"}]}], "num_retries": 2,'
        ' "generationConfig": {"temperature": 0}, "litellm_trace_id": "trace-a"}'
    )

    assert frozenset(split.litellm_params) == frozenset(("ttl", "num_retries", "litellm_trace_id", *PROXY_SET_PARAMS))
    assert tuple(split.litellm_params[k] for k in ("ttl", "num_retries", "litellm_trace_id")) == (30, 2, "trace-a")
    assert split.forwarded_body == json.loads(GEMINI_BODY)


PRICING_MODEL_OVERRIDE_NAMES: Final = frozenset(("base_model",))
PROXY_STAMPED_NAMES: Final = frozenset(
    (
        "proxy_server_request",
        "secret_fields",
        "litellm_trusted_callback_vars",
        "_litellm_addressed_response_id",
        "_litellm_addressed_comparison_response_id",
        "_litellm_strip_stream_usage",
        "_litellm_stream_usage_injected",
        "client_side_timeout",
        "client_side_stream_ttft_timeout",
        "model_file_id_mapping",
    )
)


@pytest.mark.parametrize(
    "name",
    sorted(
        frozenset(litellm.all_litellm_params)
        - frozenset(("metadata", "litellm_metadata"))
        - PROXY_STAMPED_NAMES
        - PRICING_MODEL_OVERRIDE_NAMES
    ),
)
def test_passthrough_keeps_each_registered_litellm_owned_name_out_of_the_forwarded_body(name: str) -> None:
    split: Final = _split_pass_through_body(json.dumps({name: "owned", **json.loads(GEMINI_BODY)}))

    assert frozenset(split.litellm_params) == frozenset((name, *PROXY_SET_PARAMS))
    assert split.litellm_params[name] == "owned"
    assert split.forwarded_body == json.loads(GEMINI_BODY)


@pytest.mark.parametrize("allows_client_pricing", [True, False], ids=["key-allows-client-pricing", "plain-key"])
def test_passthrough_prices_with_a_client_base_model_only_for_keys_that_allow_client_pricing(
    allows_client_pricing: bool,
) -> None:
    key: Final = UserAPIKeyAuth(
        api_key="hashed-key", metadata={"allow_client_pricing_override": True} if allows_client_pricing else {}
    )

    split: Final = _split_pass_through_body(
        json.dumps({"base_model": "vertex_ai/gemini-2.5-flash-lite", **json.loads(GEMINI_BODY)}), key
    )

    expected: Final = "vertex_ai/gemini-2.5-flash-lite" if allows_client_pricing else None
    assert split.litellm_params.get("base_model") == expected
    assert split.forwarded_body == json.loads(GEMINI_BODY)


@pytest.mark.parametrize("model_info", ["malformed", ["malformed"], 123])
def test_passthrough_drops_a_client_model_info_that_is_not_an_object(model_info: object) -> None:
    key: Final = UserAPIKeyAuth(api_key="hashed-key", metadata={"allow_client_pricing_override": True})
    plain_metadata: Final = _metadata_of(_split_pass_through_body(json.dumps({"metadata": {"tag": "a"}}), key))

    split: Final = _split_pass_through_body(json.dumps({"metadata": {"tag": "a", "model_info": model_info}}), key)

    assert _metadata_of(split) == plain_metadata


def test_passthrough_keeps_a_client_model_info_object_for_keys_that_allow_client_pricing() -> None:
    key: Final = UserAPIKeyAuth(api_key="hashed-key", metadata={"allow_client_pricing_override": True})

    split: Final = _split_pass_through_body(json.dumps({"metadata": {"model_info": {"base_model": "gemini/x"}}}), key)

    assert _metadata_of(split)["model_info"] == {"base_model": "gemini/x"}


@pytest.mark.parametrize("name", sorted(PROXY_STAMPED_NAMES))
def test_passthrough_drops_a_client_supplied_proxy_stamped_name(name: str) -> None:
    split: Final = _split_pass_through_body(json.dumps({name: {"forged": "by-client"}, **json.loads(GEMINI_BODY)}))

    assert frozenset(split.litellm_params) == frozenset(PROXY_SET_PARAMS)
    assert split.litellm_params["proxy_server_request"] != {"forged": "by-client"}, split.litellm_params
    assert split.forwarded_body == json.loads(GEMINI_BODY)


def test_passthrough_merges_both_metadata_carriers_from_the_body_into_one_metadata_key() -> None:
    split: Final = _split_pass_through_body(
        '{"metadata": {"client_tag": "a"}, "contents": [{"parts": [{"text": "hi"}]}], "ttl": 30,'
        ' "litellm_metadata": {"lm": "b"}, "generationConfig": {"temperature": 0}}'
    )

    assert frozenset(split.litellm_params) == frozenset(("ttl", *PROXY_SET_PARAMS))
    assert _metadata_of(split) == {**_metadata_of(_split_pass_through_body(GEMINI_BODY)), "client_tag": "a", "lm": "b"}
    assert split.forwarded_body == json.loads(GEMINI_BODY)


def test_passthrough_lets_metadata_win_over_litellm_metadata_on_a_shared_key() -> None:
    split: Final = _split_pass_through_body(
        '{"litellm_metadata": {"shared": "from-litellm-metadata", "lm": "b"},'
        ' "metadata": {"shared": "from-metadata", "client_tag": "a"}, "contents": []}'
    )

    assert _metadata_of(split) == {
        **_metadata_of(_split_pass_through_body('{"contents": []}')),
        "shared": "from-metadata",
        "lm": "b",
        "client_tag": "a",
    }


def test_passthrough_orders_extracted_litellm_params_by_the_registry() -> None:
    body: Final = json.dumps({"ttl": 30, "tags": ["team-a"], "num_retries": 2, "contents": []})
    split: Final = _split_pass_through_body(body)
    body_keys: Final = frozenset(json.loads(body))

    assert tuple(k for k in split.litellm_params if k in body_keys) == tuple(
        k for k in types_utils.all_litellm_params if k in body_keys
    )


LATE_REGISTERED_BODY: Final = '{"registered_later": 1, "contents": [{"parts": [{"text": "hi"}]}]}'


def test_passthrough_sees_a_name_appended_to_the_public_list_after_import() -> None:
    litellm.all_litellm_params.append("registered_later")
    try:
        split: Final = _split_pass_through_body(LATE_REGISTERED_BODY)
    finally:
        litellm.all_litellm_params.remove("registered_later")

    assert frozenset(split.litellm_params) == frozenset(("registered_later", *PROXY_SET_PARAMS))
    assert split.forwarded_body == {"contents": [{"parts": [{"text": "hi"}]}]}


def test_passthrough_sees_the_public_list_rebound_after_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(types_utils, "all_litellm_params", (*litellm.all_litellm_params, "registered_later"))

    split: Final = _split_pass_through_body(LATE_REGISTERED_BODY)

    assert frozenset(split.litellm_params) == frozenset(("registered_later", *PROXY_SET_PARAMS))
    assert split.forwarded_body == {"contents": [{"parts": [{"text": "hi"}]}]}


def test_passthrough_metadata_carries_key_team_project_tags_and_key_spend_logs_metadata():
    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/anthropic/v1/messages")
    mock_request.headers = Headers({"x-litellm-tags": "caller-tag,key-tag"})
    mock_request.scope = {}

    cached_key = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"tags": ["key-tag", "shared-tag"], "spend_logs_metadata": {"cost_center": "key"}},
        team_metadata={
            "tags": ["team-tag", "shared-tag"],
            "spend_logs_metadata": {"cost_center": "team", "team_field": "team"},
        },
        project_metadata={"tags": ["project-tag"]},
    )

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=cached_key,
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={
            "metadata": {
                "tags": ["body-tag"],
                "spend_logs_metadata": {"request_id": "body"},
                "user_api_key_auth_metadata": "forged",
            }
        },
        litellm_call_id="lit-5359-call-id",
    )
    second = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=cached_key,
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={},
        litellm_call_id="lit-5359-second-call-id",
    )

    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["tags"] == ["body-tag", "key-tag", "shared-tag", "team-tag", "project-tag", "caller-tag"]
    assert metadata["spend_logs_metadata"] == {"request_id": "body", "cost_center": "key", "team_field": "team"}
    assert metadata["user_api_key_auth_metadata"] == {
        "tags": ["key-tag", "shared-tag"],
        "spend_logs_metadata": {"cost_center": "key"},
    }
    assert second["litellm_params"]["metadata"]["spend_logs_metadata"] == {"cost_center": "key", "team_field": "team"}
    assert cached_key.metadata == {"tags": ["key-tag", "shared-tag"], "spend_logs_metadata": {"cost_center": "key"}}
    assert cached_key.team_metadata == {
        "tags": ["team-tag", "shared-tag"],
        "spend_logs_metadata": {"cost_center": "team", "team_field": "team"},
    }


def _adapter_request(body: bytes, content_type: str = "application/json", call_id: str | None = None) -> Request:
    headers: Final = [(b"content-type", content_type.encode())]
    if call_id is not None:
        headers.append((b"x-litellm-call-id", call_id.encode()))
    chunks: Final = iter((body,))

    async def receive() -> Message:
        return {"type": "http.request", "body": next(chunks, b""), "more_body": False}

    scope: Final = {"type": "http", "method": "POST", "path": "/adapter", "headers": headers, "query_string": b""}
    return Request(scope, receive)


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_answers_an_openai_typed_error_for_an_unknown_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare HTTPException carries no type or param, so the tail used to ship the
    literal string "None" in both fields."""
    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    request: Final = _adapter_request(
        json.dumps({"model": "unknown-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
    )

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert (raised.value.type, raised.value.param, raised.value.code) == ("invalid_request_error", None, "400")


class _AdapterHost(ScriptedHost):
    def __init__(self) -> None:
        super().__init__()
        self.adapted: Final[list[Mapping[str, object]]] = []  # mutable-ok: records each adapter call

    def invoke(self, op: str) -> Callable[..., object]:
        if op != "aadapter_completion":
            return super().invoke(op)

        async def adapt(**kwargs: object) -> object:  # kwargs-ok: the adapter call's request
            self.adapted.append(kwargs)
            return completion_response(model="pinned-openai-chat")

        return adapt


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_sends_a_blank_api_key_call_on_the_deployments_own_key(
    monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    host: Final = _AdapterHost()
    router: Final = rust_core(
        host,
        model_list=[
            {
                "model_name": "pinned-openai-chat",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "pinned-key"},
                "model_info": {"id": "pinned"},
            }
        ],
        num_retries=0,
    )
    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.update_request_status = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    await chat_completion_pass_through_endpoint(
        fastapi_response=Response(),
        request=_adapter_request(
            json.dumps(
                {"model": "pinned-openai-chat", "messages": [{"role": "user", "content": "hi"}], "api_key": blank}
            ).encode()
        ),
        adapter_id="anthropic",
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>"),
    )

    (adapted,) = host.adapted
    assert adapted["api_key"] == "pinned-key"


_BUSY_GUARDRAIL: Final = HTTPException(
    status_code=429,
    detail="busy, retry later",
    headers={"Retry-After": "3", "Authorization": "<GUARDRAIL_CREDENTIAL>", "X-Litellm-Call-Id": "raised"},
)


_BUSY_PROXY_REJECTION: Final = ProxyException(
    message="busy, retry later",
    type="throttling_error",
    param=None,
    code=429,
    headers=dict(_BUSY_GUARDRAIL.headers or {}),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection", [_BUSY_GUARDRAIL, _BUSY_PROXY_REJECTION], ids=["http_exception", "proxy_exception"]
)
async def test_chat_completion_pass_through_endpoint_keeps_a_guardrails_retry_after(
    rejection: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_logging: Final = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=rejection)
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    request: Final = MagicMock(spec=Request)
    request.body = AsyncMock(
        return_value=json.dumps({"model": "claude-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
    )

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>"),
        )

    assert raised.value.code == "429"
    assert raised.value.headers["Retry-After"] == "3"
    assert raised.value.headers["x-litellm-call-id"] != "raised"
    assert "raised" not in raised.value.headers.values()
    assert "Authorization" not in raised.value.headers


@pytest.mark.asyncio
async def test_pass_through_request_keeps_a_guardrails_retry_after_under_the_proxys_headers() -> None:
    mock_request: Final = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.headers = Headers({})
    mock_request.query_params = QueryParams({})

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=_BUSY_GUARDRAIL)
        mock_proxy_logging.post_call_failure_hook = AsyncMock()
        with pytest.raises(ProxyException) as raised:
            await pass_through_request(
                request=mock_request,
                target="http://test.com",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>"),
                custom_body={"model": "gpt-5.4-mini"},
            )

    assert raised.value.code == "429"
    assert raised.value.headers["Retry-After"] == "3"
    assert raised.value.headers["x-litellm-call-id"] != "raised"
    assert "raised" not in raised.value.headers.values()
    assert "Authorization" not in raised.value.headers


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_keeps_the_raw_model_out_of_the_spend_log_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_model: Final = "opus-4.6 Please summarize my medical records\nPatient has diabetes"
    proxy_logging: Final = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    request: Final = _adapter_request(
        json.dumps({"model": raw_model, "messages": [{"role": "user", "content": "hi"}]}).encode()
    )

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    logged_exception: Final = proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"]
    assert isinstance(logged_exception, ProxyModelNotFoundError)
    assert logged_exception.retryable_with_model_read_through is False
    assert logged_exception.spend_log_error_message.startswith("completion: ")
    assert "medical records" not in logged_exception.spend_log_error_message
    assert (raised.value.type, raised.value.param, raised.value.code) == ("invalid_request_error", None, "400")
    assert raw_model in logged_exception.detail["error"]


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_failure_carries_the_callers_litellm_call_id(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    call_id = "lit7836-pass-through-call-id"
    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    request: Final = _adapter_request(
        json.dumps({"model": "unknown-model", "messages": [{"role": "user", "content": "hi"}]}).encode(),
        call_id=call_id,
    )

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"), pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert raised.value.headers["x-litellm-call-id"] == call_id
    record = next(r for r in caplog.records if "Exception occured" in r.getMessage())
    assert record.litellm_call_id == call_id
    assert call_id in record.getMessage()


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_without_a_model_answers_model_not_found_with_a_router(
    monkeypatch: pytest.MonkeyPatch,
):
    """A body without a model is not a router name: the request falls through to the
    model-not-found answer instead of failing on the registry lookup."""
    proxy_logging: Final = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    router: Final = litellm.Router(
        model_list=[{"model_name": "known-model", "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-x"}}]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})

    request: Final = MagicMock(spec=Request)
    request.body = AsyncMock(return_value=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    logged_exception: Final = proxy_logging.post_call_failure_hook.call_args.kwargs["original_exception"]
    assert isinstance(logged_exception, ProxyModelNotFoundError)
    assert raised.value.code == "400"


@pytest.mark.parametrize(
    "content_type, general_settings, expected_body_read, expected_seen",
    [
        ("Multipart/Form-Data; boundary=x", {}, {}, {"model": None}),
        ("application/x-protobuf", {}, {}, {"model": None}),
        (
            "application/x-protobuf",
            {"parse_request_body_like_route": False},
            {},
            {"model": "protected", "api_base": "http://elsewhere"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_reads_the_body_sign_in_read(
    content_type: str,
    general_settings: dict[str, object],
    expected_body_read: dict[str, object],
    expected_seen: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_litellm_data: Final = AsyncMock(
        side_effect=HTTPException(status_code=400, detail="stop after the body is read")
    )
    proxy_logging: Final = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", add_litellm_data)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)

    request: Final = _adapter_request(b"{'model': 'protected', 'api_base': 'http://elsewhere'}", content_type)
    assert await read_request_body(request) == expected_body_read

    with pytest.raises(ProxyException):
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    seen: Final = add_litellm_data.call_args.kwargs["data"]
    assert {key: seen.get(key) for key in expected_seen} == expected_seen


def test_passthrough_attributes_a_cli_session_to_its_alias_not_the_login_token():
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_spend_logs_metadata

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = httpx.URL("http://0.0.0.0:4000/anthropic/v1/messages")
    mock_request.headers = Headers({})
    mock_request.scope = {}
    session = UserAPIKeyAuth(
        api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
        key_alias="cli-session-alice",
        user_id="alice",
        is_session_token=True,
    )

    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request,
        user_api_key_dict=session,
        passthrough_logging_payload=MagicMock(),
        logging_obj=MagicMock(),
        _parsed_body={},
        litellm_call_id="lit-6852-passthrough-call-id",
    )

    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["user_api_key"] == "cli-session-alice"
    assert _get_spend_logs_metadata(metadata)["user_api_key"] == "cli-session-alice"


@dataclass(frozen=True, slots=True)
class _StoredConfigRow:
    param_name: str
    param_value: Mapping[str, object]


class _InMemoryConfigTable:
    def __init__(self, rows: Mapping[str, Mapping[str, object]]) -> None:
        self.rows: dict[str, Mapping[str, object]] = dict(rows)
        self.db: Final = MagicMock(litellm_config=self)
        self.writer_db: Final = MagicMock(litellm_config=self)

    def _row(self, param_name: str) -> _StoredConfigRow | None:
        value: Final = self.rows.get(param_name)
        return None if value is None else _StoredConfigRow(param_name=param_name, param_value=value)

    async def get_generic_data(self, key: str, value: str, table_name: str) -> _StoredConfigRow | None:
        return self._row(value)

    async def find_first(self, where: Mapping[str, str]) -> _StoredConfigRow | None:
        return self._row(where["param_name"])

    async def find_unique(self, where: Mapping[str, str]) -> _StoredConfigRow | None:
        return self._row(where["param_name"])

    async def upsert(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> _StoredConfigRow:
        self.rows[where["param_name"]] = json.loads(data["update"]["param_value"])
        return _StoredConfigRow(param_name=where["param_name"], param_value=self.rows[where["param_name"]])


@dataclass(frozen=True, slots=True)
class _DbBackedProxy:
    proxy_config: object
    config_path: str
    config_table: _InMemoryConfigTable


async def _boot_db_backed_proxy(
    tmp_path,
    monkeypatch,
    config_pass_through_endpoints: list[dict[str, object]],
    db_pass_through_endpoints: list[dict[str, object]],
    master_key: str | None = None,
    store_model_in_db: bool = True,
) -> _DbBackedProxy:
    import yaml

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy import utils as proxy_utils
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _registered_pass_through_routes

    general_settings: Final[dict[str, object]] = {"pass_through_endpoints": config_pass_through_endpoints}
    if master_key is not None:
        general_settings["master_key"] = master_key
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"model_list": [], "general_settings": general_settings}))
    config_table: Final = _InMemoryConfigTable(
        {"general_settings": {"pass_through_endpoints": db_pass_through_endpoints}} if db_pass_through_endpoints else {}
    )
    proxy_config: Final = proxy_server.ProxyConfig()
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_config)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config_path))
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setattr(proxy_server, "premium_user", False)
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", proxy_server.litellm_jwtauth)
    monkeypatch.setattr(proxy_utils, "litellm_config_cache", DualCache())
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    monkeypatch.delitem(proxy_server.app.dependency_overrides, user_api_key_auth, raising=False)
    _registered_pass_through_routes.clear()

    await proxy_config.load_config(router=None, config_file_path=str(config_path))
    monkeypatch.setattr(proxy_server, "prisma_client", config_table)
    monkeypatch.setattr(proxy_server, "store_model_in_db", store_model_in_db)
    proxy_server.ProxyStartupEvent.initialize_jwt_auth(
        general_settings=proxy_server.general_settings,
        prisma_client=config_table,
        user_api_key_cache=proxy_server.user_api_key_cache,
    )
    return _DbBackedProxy(proxy_config, str(config_path), config_table)


async def _run_db_sync_cycle(proxy: _DbBackedProxy) -> None:
    await proxy.proxy_config.get_config(config_file_path=proxy.config_path)
    await proxy.proxy_config._update_general_settings(proxy.config_table.rows.get("general_settings", {}))
    await proxy.proxy_config._init_pass_through_endpoints_in_db()


async def _send_through_proxy(
    path: str, headers: Mapping[str, str], method: str = "POST"
) -> tuple[httpx.Response, list[httpx.Request]]:
    from litellm.proxy.proxy_server import app

    upstream_requests: Final[list[httpx.Request]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_requests.append(request)
        return httpx.Response(200, json={"ok": True}, request=request)

    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(upstream), timeout=None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            response = await client.request(method, path, headers=dict(headers), json={"q": 1})
    finally:
        cleanup()
        await fake_client.aclose()
    return response, upstream_requests


@pytest.mark.asyncio
async def test_config_pass_through_keeps_forwarding_client_headers_after_a_db_sync(tmp_path, monkeypatch):
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {
                "path": "/cfg-forward",
                "target": "http://config-upstream.test/api",
                "forward_headers": True,
                "auth": False,
            }
        ],
        db_pass_through_endpoints=[],
    )
    await _run_db_sync_cycle(proxy)

    response, upstream_requests = await _send_through_proxy("/cfg-forward", {"Authorization": "Bearer caller-jwt"})

    assert response.status_code == 200
    assert [str(request.url) for request in upstream_requests] == ["http://config-upstream.test/api"]
    assert upstream_requests[0].headers["authorization"] == "Bearer caller-jwt"


@pytest.mark.asyncio
async def test_config_and_db_pass_throughs_both_serve_and_list_after_a_db_sync(tmp_path, monkeypatch):
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import get_pass_through_endpoints

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-only", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-only", "target": "http://db-upstream.test/api", "auth": False}
        ],
    )
    await _run_db_sync_cycle(proxy)

    config_response, config_upstream = await _send_through_proxy("/cfg-only", {})
    db_response, db_upstream = await _send_through_proxy("/db-only", {})
    listed: Final = await get_pass_through_endpoints(
        endpoint_id=None,
        team_id=None,
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )

    assert (config_response.status_code, db_response.status_code) == (200, 200)
    assert [str(request.url) for request in config_upstream] == ["http://config-upstream.test/api"]
    assert [str(request.url) for request in db_upstream] == ["http://db-upstream.test/api"]
    assert sorted((endpoint.path, endpoint.is_from_config) for endpoint in listed.endpoints) == [
        ("/cfg-only", True),
        ("/db-only", False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_after_delete",
    [{"pass_through_endpoints": []}, {}],
    ids=["emptied-list", "dropped-key"],
)
async def test_a_deleted_db_pass_through_stops_serving_on_the_next_db_sync(tmp_path, monkeypatch, stored_after_delete):
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-kept", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[
            {"id": "db-gone", "path": "/db-gone", "target": "http://db-upstream.test/api", "auth": False}
        ],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)
    served_before, _ = await _send_through_proxy("/db-gone", {})

    proxy.config_table.rows["general_settings"] = stored_after_delete
    await _run_db_sync_cycle(proxy)
    served_after, db_upstream = await _send_through_proxy("/db-gone", {})
    config_after, config_upstream = await _send_through_proxy("/cfg-kept", {})

    assert (served_before.status_code, served_after.status_code, config_after.status_code) == (200, 404, 200)
    assert db_upstream == []
    assert [str(request.url) for request in config_upstream] == ["http://config-upstream.test/api"]


@pytest.mark.asyncio
async def test_config_pass_through_reads_its_custom_key_header_when_the_db_holds_pass_throughs(tmp_path, monkeypatch):
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {
                "path": "/cfg-keyed",
                "target": "http://config-upstream.test/api",
                "auth": True,
                "headers": {"litellm_user_api_key": "x-cfg-key"},
            }
        ],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-only", "target": "http://db-upstream.test/api", "auth": False}
        ],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)

    response, upstream_requests = await _send_through_proxy("/cfg-keyed", {"x-cfg-key": "sk-pass-through-master"})

    assert response.status_code == 200
    assert [str(request.url) for request in upstream_requests] == ["http://config-upstream.test/api"]


@pytest.mark.asyncio
async def test_ui_can_create_a_db_pass_through_when_the_config_declares_pass_throughs(tmp_path, monkeypatch):
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import create_pass_through_endpoints

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-only", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[],
    )
    await _run_db_sync_cycle(proxy)

    await create_pass_through_endpoints(
        data=PassThroughGenericEndpoint(path="/ui-made", target="http://ui-upstream.test/api", auth=False),
        request=MagicMock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )
    await _run_db_sync_cycle(proxy)
    response, upstream_requests = await _send_through_proxy("/ui-made", {})

    assert [endpoint["path"] for endpoint in proxy.config_table.rows["general_settings"]["pass_through_endpoints"]] == [
        "/ui-made"
    ]
    assert response.status_code == 200
    assert [str(request.url) for request in upstream_requests] == ["http://ui-upstream.test/api"]


@pytest.mark.asyncio
async def test_a_ui_created_pass_through_leaves_the_config_ones_open_before_the_next_db_sync(tmp_path, monkeypatch):
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import create_pass_through_endpoints

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-open", "target": "http://config-upstream.test/api", "auth": False, "forward_headers": True}
        ],
        db_pass_through_endpoints=[],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)

    await create_pass_through_endpoints(
        data=PassThroughGenericEndpoint(path="/ui-open", target="http://ui-upstream.test/api", auth=False),
        request=MagicMock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )
    config_response, config_upstream = await _send_through_proxy("/cfg-open", {"Authorization": "Bearer caller-jwt"})
    ui_response, ui_upstream = await _send_through_proxy("/ui-open", {})

    assert (config_response.status_code, ui_response.status_code) == (200, 200)
    assert [request.headers.get("authorization") for request in config_upstream] == ["Bearer caller-jwt"]
    assert [str(request.url) for request in ui_upstream] == ["http://ui-upstream.test/api"]


@pytest.mark.asyncio
async def test_config_pass_through_serves_right_after_boot(tmp_path, monkeypatch):
    await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-boot", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[],
    )

    response, upstream_requests = await _send_through_proxy("/cfg-boot", {})

    assert response.status_code == 200
    assert [str(request.url) for request in upstream_requests] == ["http://config-upstream.test/api"]


@pytest.mark.asyncio
async def test_config_pass_through_resolves_an_os_environ_target(tmp_path, monkeypatch):
    monkeypatch.setenv("LIT_PASS_THROUGH_TEST_UPSTREAM", "http://env-upstream.test/api")
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-env", "target": "os.environ/LIT_PASS_THROUGH_TEST_UPSTREAM", "auth": False}
        ],
        db_pass_through_endpoints=[],
    )

    at_boot, at_boot_upstream = await _send_through_proxy("/cfg-env", {})
    await _run_db_sync_cycle(proxy)
    after_sync, after_sync_upstream = await _send_through_proxy("/cfg-env", {})

    assert (at_boot.status_code, after_sync.status_code) == (200, 200)
    assert [str(request.url) for request in (*at_boot_upstream, *after_sync_upstream)] == [
        "http://env-upstream.test/api",
        "http://env-upstream.test/api",
    ]


@pytest.mark.asyncio
async def test_a_settings_write_keeps_the_config_file_pass_throughs(tmp_path, monkeypatch):
    import yaml

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-kept", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[],
        store_model_in_db=False,
    )
    config: Final = await proxy.proxy_config.get_config(config_file_path=proxy.config_path)

    await proxy.proxy_config.save_config(
        new_config={**config, "general_settings": {**config["general_settings"], "max_parallel_requests": 7}}
    )

    saved_general_settings: Final = yaml.safe_load(open(proxy.config_path))["general_settings"]
    assert saved_general_settings["max_parallel_requests"] == 7
    assert [endpoint["path"] for endpoint in saved_general_settings["pass_through_endpoints"]] == ["/cfg-kept"]


@pytest.mark.asyncio
async def test_a_config_reload_keeps_config_pass_throughs_open_next_to_db_ones(tmp_path, monkeypatch):
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-open", "target": "http://config-upstream.test/api", "auth": False, "forward_headers": True}
        ],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-only", "target": "http://db-upstream.test/api", "auth": False}
        ],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)

    await proxy.proxy_config.get_config(config_file_path=proxy.config_path)
    response, upstream_requests = await _send_through_proxy("/cfg-open", {"Authorization": "Bearer caller-jwt"})

    assert response.status_code == 200
    assert [request.headers.get("authorization") for request in upstream_requests] == ["Bearer caller-jwt"]


@pytest.mark.asyncio
async def test_ui_create_keeps_the_stored_pass_throughs_when_models_are_not_stored_in_the_db(tmp_path, monkeypatch):
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import create_pass_through_endpoints

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-only", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-stored", "target": "http://db-upstream.test/api", "auth": False}
        ],
        store_model_in_db=False,
    )

    await create_pass_through_endpoints(
        data=PassThroughGenericEndpoint(path="/ui-made", target="http://ui-upstream.test/api", auth=False),
        request=MagicMock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )

    assert [endpoint["path"] for endpoint in proxy.config_table.rows["general_settings"]["pass_through_endpoints"]] == [
        "/db-stored",
        "/ui-made",
    ]


@pytest.mark.asyncio
async def test_deleting_the_stored_pass_through_field_stops_serving_its_routes_right_away(tmp_path, monkeypatch):
    from litellm.proxy._types import ConfigFieldDelete
    from litellm.proxy.proxy_server import delete_config_general_settings

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-kept", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[
            {"id": "db-gone", "path": "/db-gone", "target": "http://db-upstream.test/api", "auth": False}
        ],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)
    served_before, _ = await _send_through_proxy("/db-gone", {})

    await delete_config_general_settings(
        data=ConfigFieldDelete(config_type="general_settings", field_name="pass_through_endpoints"),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )
    served_after, db_upstream = await _send_through_proxy("/db-gone", {})
    config_after, _ = await _send_through_proxy("/cfg-kept", {})

    assert (served_before.status_code, served_after.status_code, config_after.status_code) == (200, 404, 200)
    assert db_upstream == []


@dataclass(frozen=True, slots=True)
class _LaggingReadReplica:
    writer: _InMemoryConfigTable

    async def find_first(self, where: Mapping[str, str]) -> _StoredConfigRow | None:
        return None

    async def upsert(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> _StoredConfigRow:
        return await self.writer.upsert(where=where, data=data)


@pytest.mark.asyncio
async def test_ui_create_keeps_stored_pass_throughs_a_lagging_read_replica_has_not_seen(tmp_path, monkeypatch):
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import create_pass_through_endpoints

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-stored", "target": "http://db-upstream.test/api", "auth": False}
        ],
    )
    monkeypatch.setattr(
        proxy.config_table, "db", SimpleNamespace(litellm_config=_LaggingReadReplica(proxy.config_table))
    )

    await create_pass_through_endpoints(
        data=PassThroughGenericEndpoint(path="/ui-made", target="http://ui-upstream.test/api", auth=False),
        request=MagicMock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )

    assert [endpoint["path"] for endpoint in proxy.config_table.rows["general_settings"]["pass_through_endpoints"]] == [
        "/db-stored",
        "/ui-made",
    ]


@pytest.mark.asyncio
async def test_a_config_reload_applies_auth_turned_on_for_a_config_pass_through(tmp_path, monkeypatch):
    import yaml

    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-locked", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)
    open_before, _ = await _send_through_proxy("/cfg-locked", {})

    reloaded_config: Final = yaml.safe_load(open(proxy.config_path))
    reloaded_config["general_settings"]["pass_through_endpoints"][0]["auth"] = True
    open(proxy.config_path, "w").write(yaml.safe_dump(reloaded_config))
    await _run_db_sync_cycle(proxy)
    locked_after, upstream_requests = await _send_through_proxy("/cfg-locked", {})

    assert (open_before.status_code, locked_after.status_code) == (200, 401)
    assert upstream_requests == []


@pytest.mark.asyncio
async def test_pass_throughs_stay_open_while_a_db_sync_reads_the_database(tmp_path, monkeypatch):
    proxy: Final = await _boot_db_backed_proxy(
        tmp_path,
        monkeypatch,
        config_pass_through_endpoints=[
            {"path": "/cfg-open", "target": "http://config-upstream.test/api", "auth": False}
        ],
        db_pass_through_endpoints=[
            {"id": "db-endpoint", "path": "/db-open", "target": "http://db-upstream.test/api", "auth": False}
        ],
        master_key="sk-pass-through-master",
    )
    await _run_db_sync_cycle(proxy)
    database_read_started: Final = asyncio.Event()
    release_database_read: Final = asyncio.Event()
    read_row: Final = proxy.config_table.get_generic_data

    async def slow_read(key: str, value: str, table_name: str) -> _StoredConfigRow | None:
        database_read_started.set()
        await release_database_read.wait()
        return await read_row(key=key, value=value, table_name=table_name)

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import utils as proxy_utils

    monkeypatch.setattr(proxy_utils, "litellm_config_cache", DualCache())
    monkeypatch.setattr(proxy.config_table, "get_generic_data", slow_read)
    sync: Final = asyncio.create_task(proxy.proxy_config.get_config(config_file_path=proxy.config_path))
    await asyncio.wait_for(database_read_started.wait(), timeout=5)
    config_during_sync, _ = await _send_through_proxy("/cfg-open", {})
    db_during_sync, _ = await _send_through_proxy("/db-open", {})
    release_database_read.set()
    await sync

    assert (config_during_sync.status_code, db_during_sync.status_code) == (200, 200)


def _lazy_feature(monkeypatch: pytest.MonkeyPatch, name: str, path: str) -> LazyFeature:
    async def served() -> dict[str, str]:
        return {"served_by": name}

    router: Final = APIRouter()
    router.add_api_route(path, served, methods=["POST"])
    module: Final = ModuleType(f"tests.unit.proxy.pass_through_endpoints.lazy_fixture_{name}")
    module.router = router  # pyright: ignore[reportAttributeAccessIssue]  # fixture module built at test time
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return LazyFeature(name=name, module_path=module.__name__, path_prefixes=(path,))


def test_a_pass_through_added_after_a_lazy_feature_loaded_takes_over_its_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)

    async def pass_through() -> dict[str, str]:
        return {"served_by": "pass-through"}

    app: Final = FastAPI()
    attach_lazy_features(app, (_lazy_feature(monkeypatch, "decider", "/v1/decider"),))
    with TestClient(app) as client:
        assert client.post("/v1/decider").json() == {"served_by": "decider"}
        assert SafeRouteAdder.add_api_route_if_not_exists(app, "/v1/decider", pass_through, ["POST"])
        assert client.post("/v1/decider").json() == {"served_by": "pass-through"}
        assert not SafeRouteAdder.add_api_route_if_not_exists(app, "/v1/decider", pass_through, ["POST"])
        assert client.post("/v1/decider").json() == {"served_by": "pass-through"}


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_drops_denied() -> None:
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    endpoints: Final = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/public", target="http://example.com/api1"),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/admin", target="http://example.com/api2"),
    ]
    mock_prisma_client: Final = MagicMock()
    mock_team: Final = MagicMock()
    mock_team.metadata = {"denied_passthrough_routes": ["/api/admin"]}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    result: Final = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    assert [endpoint.path for endpoint in result] == ["/api/public"]


@pytest.mark.asyncio
async def test_filter_endpoints_by_team_allowed_routes_keeps_public_endpoints_the_team_denies() -> None:
    from litellm.proxy._types import PassThroughGenericEndpoint
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _filter_endpoints_by_team_allowed_routes,
    )

    endpoints: Final = [
        PassThroughGenericEndpoint(id="endpoint-1", path="/api/webhook", target="http://example.com/a", auth=False),
        PassThroughGenericEndpoint(id="endpoint-2", path="/api/admin", target="http://example.com/b"),
    ]
    mock_prisma_client: Final = MagicMock()
    mock_team: Final = MagicMock()
    mock_team.metadata = {"denied_passthrough_routes": ["/api"]}
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_team)

    result: Final = await _filter_endpoints_by_team_allowed_routes(
        team_id="test-team-123",
        pass_through_endpoints=endpoints,
        prisma_client=mock_prisma_client,
    )

    assert [endpoint.path for endpoint in result] == ["/api/webhook"]


@pytest.fixture()
async def _drain_logging_worker():
    """
    The logging queue is bound to the running loop, so anything left queued when a test's loop
    goes away is carried onto the next loop and fires against that test's callbacks.
    """
    GLOBAL_LOGGING_WORKER.start()
    try:
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    except asyncio.TimeoutError:
        pass
    await GLOBAL_LOGGING_WORKER.stop()
    yield


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
def test_update_pass_through_route_updates_registry():
    """
    REGRESSION TEST: Verify that calling add_exact_path_route (or add_subpath_route)
    on an EXISTING route correctly updates the in-memory registry.
    """

    async def _async_test():
        # Setup - Unique IDs to avoid collision with other tests
        endpoint_id = "regression-test-endpoint"
        path = "/regression-test-path"
        # Default methods are sorted: DELETE,GET,PATCH,POST,PUT
        methods_str = "DELETE,GET,PATCH,POST,PUT"
        route_key = f"{endpoint_id}:exact:{path}:{methods_str}"
        target = "http://example.com"

        # Cleanup: Ensure clean state before test
        if route_key in _registered_pass_through_routes:
            del _registered_pass_through_routes[route_key]

        try:
            # 1. First Registration (Initial State)
            InitPassThroughEndpointHelpers.add_exact_path_route(
                app=MagicMock(),
                path=path,
                target=target,
                custom_headers={"Authorization": "Bearer INITIAL_TOKEN"},
                forward_headers=False,
                merge_query_params=False,
                dependencies=[],
                cost_per_request=0,
                endpoint_id=endpoint_id,
            )

            # Verify Initial State
            assert route_key in _registered_pass_through_routes
            initial_headers = _registered_pass_through_routes[route_key]["passthrough_params"]["custom_headers"]
            assert initial_headers["Authorization"] == "Bearer INITIAL_TOKEN"

            # 2. Perform Update (Simulate API Update)
            # This call should overwrite the existing entry
            InitPassThroughEndpointHelpers.add_exact_path_route(
                app=MagicMock(),
                path=path,
                target=target,
                custom_headers={"Authorization": "Bearer NEW_UPDATED_TOKEN"},  # Changed Header
                forward_headers=False,
                merge_query_params=False,
                dependencies=[],
                cost_per_request=0,
                endpoint_id=endpoint_id,
            )

            # 3. Verify Update Occurred
            updated_headers = _registered_pass_through_routes[route_key]["passthrough_params"]["custom_headers"]

            # This assertion protects against the regression
            assert updated_headers["Authorization"] == "Bearer NEW_UPDATED_TOKEN", (
                "Registry failed to update! Old headers persisted despite update call."
            )

        finally:
            # Cleanup: Remove test entry
            if route_key in _registered_pass_through_routes:
                del _registered_pass_through_routes[route_key]

    asyncio.run(_async_test())


@pytest.fixture
def mock_request():
    # Create a mock request with headers
    class QueryParams:
        def __init__(self):
            self._dict = {}

        def __iter__(self):
            return iter(self._dict.items())

        def items(self):
            return self._dict.items()

        def keys(self):
            return self._dict.keys()

        def values(self):
            return self._dict.values()

    class MockRequest:
        def __init__(self, headers=None, method="POST", request_body: Optional[dict] = None):
            self.headers = headers or {}
            self.query_params = QueryParams()
            self.method = method
            self.request_body = request_body or {}
            # Add url attribute that the actual code expects
            self.url = httpx.URL("http://localhost:8000/test")
            self.scope = {"type": "http", "method": method, "path": "/test"}
            # Add state attribute that FastAPI requests have
            self.state = type("State", (), {})()

        async def body(self) -> bytes:
            return bytes(json.dumps(self.request_body), "utf-8")

    return MockRequest


@pytest.fixture
def mock_user_api_key_dict():
    return UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="test-team",
        end_user_id="test-user",
    )


@pytest.mark.usefixtures("fake_provider_credentials")
def test_update_metadata_with_tags_in_header_no_tags(mock_request):
    """
    No tags should be added to metadata if they do not exist in headers
    """
    # Test when no tags are present in headers
    request = mock_request(headers={})
    metadata = {"existing": "value"}

    result = _update_metadata_with_tags_in_header(request=request, metadata=metadata)

    assert result == {"existing": "value"}
    assert "tags" not in result


@pytest.mark.usefixtures("fake_provider_credentials")
def test_update_metadata_with_tags_in_header_with_tags(mock_request):
    """
    Tags should be added to metadata if they exist in headers
    """
    # Test when tags are present in headers
    request = mock_request(headers={"tags": "tag1,tag2,tag3"})
    metadata = {"existing": "value"}

    result = _update_metadata_with_tags_in_header(request=request, metadata=metadata)

    assert result == {"existing": "value", "tags": ["tag1", "tag2", "tag3"]}


def test_pass_through_metadata_drops_reserved_tags_and_keeps_the_verified_ai_tool_tags(mock_request):
    request = mock_request(headers={"x-litellm-tags": "LITELLM_AI_TOOL:cursor:team:other, mine"})
    request.state.litellm_ai_tool_budget_tags = ("LITELLM_AI_TOOL:claude-code:team:platform",)

    result = _update_metadata_with_tags_in_header(
        request=request,
        metadata={"tags": ["LITELLM_AI_TOOL:claude-code:team:other", "LITELLM_REGION_EU"]},
    )

    assert result == {"tags": ["LITELLM_REGION_EU", "mine", "LITELLM_AI_TOOL:claude-code:team:platform"]}


@pytest.mark.parametrize("tags", ["env:prod", {"env": "prod"}])
def test_pass_through_metadata_leaves_a_client_tags_value_that_is_not_a_list_as_sent(mock_request, tags):
    result = _update_metadata_with_tags_in_header(request=mock_request(headers={}), metadata={"tags": tags})

    assert result == {"tags": tags}


@pytest.mark.parametrize("tags", ["env:prod", {"env": "prod"}])
def test_pass_through_metadata_still_charges_the_ai_tool_tag_when_the_client_tags_value_is_not_a_list(
    mock_request, tags
):
    request = mock_request(headers={})
    request.state.litellm_ai_tool_budget_tags = ("LITELLM_AI_TOOL:claude-code:team:platform",)

    result = _update_metadata_with_tags_in_header(request=request, metadata={"tags": tags})

    assert result == {"tags": ["LITELLM_AI_TOOL:claude-code:team:platform"]}


def test_get_response_headers_filters_excluded_custom_headers():
    """
    Regression test:
    Ensure excluded headers from FastAPI defaults (e.g. content-length: 0)
    do not override passthrough response headers.
    """
    upstream_headers = httpx.Headers(
        {
            "content-type": "application/json",
            "x-amzn-requestid": "req-123",
            "content-length": "999",  # should be excluded
        }
    )

    custom_headers = {
        "x-litellm-version": "1.84.0",
        "content-length": "0",  # should be excluded
        "server": "uvicorn",  # should be excluded
    }

    result = HttpPassThroughEndpointHelpers.get_response_headers(
        headers=upstream_headers,
        litellm_call_id="call-123",
        custom_headers=custom_headers,
    )

    assert result["content-type"] == "application/json"
    assert result["x-amzn-requestid"] == "req-123"
    assert result["x-litellm-version"] == "1.84.0"
    assert result["x-litellm-call-id"] == "call-123"
    assert "content-length" not in result
    assert "server" not in result


def test_pass_through_routes_support_all_methods():
    """
    A pass-through route fronts a whole provider API, so narrowing its method
    set turns a request the upstream would have accepted into a 405. The
    exceptions are the POST-only protocol routes listed above.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        router as llm_router,
    )

    expected_methods = {"GET", "POST", "PUT", "DELETE", "PATCH"}

    def check_router_methods(router):
        for route in router.routes:
            if isinstance(route, APIRoute):
                path = route.path
                methods = set(route.methods)
                allowed = PROTOCOL_CONSTRAINED_PASS_THROUGH_ROUTES.get(path, expected_methods)
                assert methods == allowed, (
                    f"Route {path} does not support all methods. Supported: {methods}, Expected: {allowed}"
                )

    check_router_methods(llm_router)


def test_protocol_constrained_pass_through_exemptions_are_not_stale():
    """
    The exemption list above weakens the method contract, so it must not
    outlive the routes it covers: a renamed or deleted route has to fail here
    rather than sit in the list silently exempting nothing.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        router as llm_router,
    )

    registered_paths = {route.path for route in llm_router.routes if isinstance(route, APIRoute)}
    unmatched = set(PROTOCOL_CONSTRAINED_PASS_THROUGH_ROUTES) - registered_paths
    assert not unmatched, f"Exempted pass-through routes no longer exist: {sorted(unmatched)}"


def test_is_bedrock_agent_runtime_route():
    """
    Test that _is_bedrock_agent_runtime_route correctly identifies bedrock agent runtime endpoints
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _is_bedrock_agent_runtime_route,
    )

    # Test agent runtime endpoints (should return True)
    assert _is_bedrock_agent_runtime_route("/knowledgebases/kb-123/retrieve") is True
    assert _is_bedrock_agent_runtime_route("/agents/knowledgebases/kb-123/retrieve") is True

    # Test regular bedrock runtime endpoints (should return False)
    assert _is_bedrock_agent_runtime_route("/guardrail/test-id/version/1/apply") is False
    assert _is_bedrock_agent_runtime_route("/model/cohere.command-r-v1:0/converse") is False
    assert _is_bedrock_agent_runtime_route("/some/random/endpoint") is False


def test_custom_pricing_used_in_cost_calculation():
    """
    Test that when custom pricing parameters are provided in litellm_params,
    they are actually used for cost calculation.

    This ensures that the custom pricing functionality works end-to-end:
    1. Pricing params are stored in litellm_params
    2. These params are used by completion_cost() to calculate costs

    Regression test for: LIT-1221
    """
    from litellm import completion_cost, Choices, Message, ModelResponse
    from litellm.utils import Usage

    # Create a mock response with usage
    resp = ModelResponse(
        id="chatcmpl-test-123",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="This is a test response",
                    role="assistant",
                ),
            )
        ],
        created=1234567890,
        model="gpt-5.5",
        object="chat.completion",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )

    # Test 1: Standard pricing (should use default model pricing)
    standard_cost = completion_cost(
        completion_response=resp,
        model="gpt-5.5",
    )
    print(f"Standard cost: {standard_cost}")

    # Test 2: Custom pricing via custom_cost_per_token parameter
    custom_input_price = 0.00010  # $0.0001 per token
    custom_output_price = 0.00020  # $0.0002 per token

    custom_cost = completion_cost(
        completion_response=resp,
        custom_cost_per_token={
            "input_cost_per_token": custom_input_price,
            "output_cost_per_token": custom_output_price,
        },
    )

    # Calculate expected cost
    expected_custom_cost = (100 * custom_input_price) + (50 * custom_output_price)

    print(f"Custom cost: {custom_cost}")
    print(f"Expected custom cost: {expected_custom_cost}")

    # Verify custom pricing is used (should match our calculation)
    assert round(custom_cost, 10) == round(expected_custom_cost, 10)

    # Verify custom cost is different from standard cost (unless prices happen to match)
    # This confirms custom pricing is actually being applied
    assert custom_cost != standard_cost, "Custom pricing should produce different cost than standard pricing"

    # Test 3: Custom pricing with cache_read_input_token_cost and input_cost_per_token_batches
    # This specifically tests the parameters that were causing the original issue
    cache_cost = completion_cost(
        completion_response=resp,
        custom_cost_per_token={
            "input_cost_per_token": 0.00001,
            "output_cost_per_token": 0.00002,
            "cache_read_input_token_cost": 0.000005,  # Should be accepted
            "input_cost_per_token_batches": 0.000003,  # Should be accepted
            "output_cost_per_token_batches": 0.000004,  # Should be accepted
        },
    )

    # Basic validation that it doesn't throw an error and returns a number
    assert isinstance(cache_cost, (int, float))
    assert cache_cost >= 0

    print(f"Cache-aware cost: {cache_cost}")
    print("✅ Custom pricing parameters are correctly used in cost calculation")


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
def test_update_subpath_route_updates_registry():
    """
    REGRESSION TEST: Verify that calling add_subpath_route
    on an EXISTING route correctly updates the in-memory registry.
    """

    async def _async_test():
        # Setup
        endpoint_id = "regression-test-subpath"
        path = "/regression-test-wildcard"
        # Default methods are sorted: DELETE,GET,PATCH,POST,PUT
        methods_str = "DELETE,GET,PATCH,POST,PUT"
        route_key = f"{endpoint_id}:subpath:{path}:{methods_str}"
        target = "http://example.com"

        if route_key in _registered_pass_through_routes:
            del _registered_pass_through_routes[route_key]

        try:
            # 1. First Registration
            InitPassThroughEndpointHelpers.add_subpath_route(
                app=MagicMock(),
                path=path,
                target=target,
                custom_headers={"Authorization": "Bearer INITIAL_SUBPATH_TOKEN"},
                forward_headers=False,
                merge_query_params=False,
                dependencies=[],
                cost_per_request=0,
                endpoint_id=endpoint_id,
            )

            assert (
                _registered_pass_through_routes[route_key]["passthrough_params"]["custom_headers"]["Authorization"]
                == "Bearer INITIAL_SUBPATH_TOKEN"
            )

            # 2. Update
            InitPassThroughEndpointHelpers.add_subpath_route(
                app=MagicMock(),
                path=path,
                target=target,
                custom_headers={"Authorization": "Bearer NEW_SUBPATH_TOKEN"},
                forward_headers=False,
                merge_query_params=False,
                dependencies=[],
                cost_per_request=0,
                endpoint_id=endpoint_id,
            )

            # 3. Verify
            updated_headers = _registered_pass_through_routes[route_key]["passthrough_params"]["custom_headers"]
            assert updated_headers["Authorization"] == "Bearer NEW_SUBPATH_TOKEN", "Subpath registry failed to update!"

        finally:
            if route_key in _registered_pass_through_routes:
                del _registered_pass_through_routes[route_key]

    asyncio.run(_async_test())


def test_init_kwargs_for_pass_through_endpoint_basic(mock_request, mock_user_api_key_dict):
    request: Final = mock_request()
    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url="https://test.com",
        request_body={},
    )

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=passthrough_payload,
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
    )

    assert result["call_type"] == "pass_through_endpoint"
    assert result["litellm_call_id"] == "test-call-id"
    assert result["passthrough_logging_payload"] == passthrough_payload

    assert result["litellm_params"]["metadata"]["user_api_key"] == "test-key"
    assert result["litellm_params"]["metadata"]["user_api_key_hash"] == "test-key"
    assert result["litellm_params"]["metadata"]["user_api_key_alias"] is None
    assert result["litellm_params"]["metadata"]["user_api_key_user_email"] is None
    assert result["litellm_params"]["metadata"]["user_api_key_user_id"] == "test-user"
    assert result["litellm_params"]["metadata"]["user_api_key_team_id"] == "test-team"
    assert result["litellm_params"]["metadata"]["user_api_key_org_id"] is None
    assert result["litellm_params"]["metadata"]["user_api_key_team_alias"] is None
    assert result["litellm_params"]["metadata"]["user_api_key_end_user_id"] == "test-user"
    assert result["litellm_params"]["metadata"]["user_api_key_request_route"] is None


def test_init_kwargs_with_litellm_metadata(mock_request, mock_user_api_key_dict):
    request: Final = mock_request()
    parsed_body: Final = {"litellm_metadata": {"custom_field": "custom_value", "tags": ["tag1", "tag2"]}}
    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url="https://test.com",
        request_body={},
    )

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=passthrough_payload,
        _parsed_body=parsed_body,
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
    )

    metadata: Final = result["litellm_params"]["metadata"]
    assert metadata["custom_field"] == "custom_value"
    assert metadata["tags"] == ["tag1", "tag2"]
    assert metadata["user_api_key"] == "test-key"


def test_init_kwargs_with_tags_in_header(mock_request, mock_user_api_key_dict):
    request: Final = mock_request(headers={"tags": "tag1,tag2"})
    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url="https://test.com",
        request_body={},
    )

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=passthrough_payload,
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
    )

    metadata: Final = result["litellm_params"]["metadata"]
    assert metadata["tags"] == ["tag1", "tag2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("operation", "stream"), (("generateContent", False), ("streamGenerateContent", True)))
async def test_vertex_passthrough_forwards_body_and_request_tags_to_spend_payload(
    mock_request, operation, stream, httpx_transport
):
    target: Final = (
        "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/google/"
        f"models/gemini-3.1-flash-lite:{operation}"
    )
    request_body: Final = {"contents": [{"role": "user", "parts": [{"text": "Say hello"}]}]}
    response_body: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }
    request: Final = mock_request(
        headers=Headers({"tags": "vertex-js-sdk,pass-through-endpoint"}),
        request_body=request_body,
    )
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user", team_id="test-team")

    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.post(target).respond(status_code=200, json=response_body)
        response: Final = await pass_through_request(
            request=request,
            target=target,
            custom_headers={},
            user_api_key_dict=user_api_key_dict,
            custom_llm_provider="vertex_ai",
            stream=stream,
        )

    assert response.status_code == 200
    if stream:
        streamed_body: Final = b"".join([chunk async for chunk in response.body_iterator])
        assert json.loads(streamed_body) == response_body
    assert json.loads(route.calls.last.request.content) == request_body

    start_time: Final = datetime(2026, 1, 15, 12, 0, 0)
    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url=target,
        request_body=request_body,
        request_method="POST",
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="gemini-3.1-flash-lite",
        messages=[],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=start_time,
        litellm_call_id="vertex-request-tags",
        function_id="vertex-request-tags",
    )
    logging_kwargs: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=user_api_key_dict,
        passthrough_logging_payload=passthrough_payload,
        _parsed_body=request_body,
        litellm_call_id="vertex-request-tags",
        logging_obj=logging_obj,
    )
    logging_obj.update_environment_variables(
        model="gemini-3.1-flash-lite",
        user="unknown",
        optional_params={},
        litellm_params=logging_kwargs["litellm_params"],
        call_type="pass_through_endpoint",
    )
    log_dispatch: Final = AsyncMock()
    await PassThroughEndpointLogging(log_dispatch=log_dispatch).pass_through_async_success_handler(
        httpx_response=route.calls.last.response,
        response_body=response_body,
        logging_obj=logging_obj,
        url_route=target,
        result=json.dumps(response_body),
        start_time=start_time,
        end_time=start_time,
        cache_hit=False,
        request_body=request_body,
        custom_llm_provider="vertex_ai",
        **logging_kwargs,
    )

    logged_kwargs: Final = log_dispatch.await_args.kwargs
    assert logged_kwargs["call_type"] == "pass_through_endpoint"
    assert logged_kwargs["litellm_params"]["metadata"]["tags"] == ["vertex-js-sdk", "pass-through-endpoint"]


athropic_request_body: Final = {
    "model": "claude-sonnet-4-5-20250929",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello, world tell me 2 sentences "}],
    "litellm_metadata": {"tags": ["hi", "hello"]},
}


@pytest.mark.asyncio
async def test_pass_through_request_logging_failure(mock_request, mock_user_api_key_dict):

    mock_response: Final = AsyncMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}

    mock_response._content = b'{"mock": "response"}'

    async def mock_aread():
        return mock_response._content

    mock_response.aread = mock_aread

    with (
        patch(
            "httpx.AsyncClient.send",
            return_value=mock_response,
        ),
        patch(
            "httpx.AsyncClient.request",
            return_value=mock_response,
        ),
    ):
        request: Final = mock_request(headers={}, method="POST", request_body=athropic_request_body)
        response: Final = await pass_through_request(
            request=request,
            target="https://exampleopenaiendpoint-production.up.railway.app/v1/messages",
            custom_headers={},
            user_api_key_dict=mock_user_api_key_dict,
        )

        assert response.status_code == 200

        assert response.body == b'{"mock": "response"}'


@pytest.mark.asyncio
async def test_pass_through_request_logging_failure_with_stream(mock_request, mock_user_api_key_dict):

    mock_response: Final = AsyncMock()
    mock_response.status_code = 200

    mock_response.headers = {
        "content-type": "application/json",
    }

    mock_chunks: Final = [b'{"chunk": 1}', b'{"chunk": 2}']
    mock_response.body_iterator = AsyncMock()
    mock_response.body_iterator.__aiter__.return_value = mock_chunks

    mock_response._content = b'{"mock": "response"}'

    async def mock_aread():
        return mock_response._content

    mock_response.aread = mock_aread

    with (
        patch(
            "httpx.AsyncClient.send",
            return_value=mock_response,
        ),
        patch(
            "httpx.AsyncClient.request",
            return_value=mock_response,
        ),
    ):
        request: Final = mock_request(headers={}, method="POST", request_body=athropic_request_body)
        response: Final = await pass_through_request(
            request=request,
            target="https://exampleopenaiendpoint-production.up.railway.app/v1/messages",
            custom_headers={},
            user_api_key_dict=mock_user_api_key_dict,
        )

        assert response.status_code == 200

        if isinstance(response, StreamingResponse):
            assert response.status_code == 200
        else:
            assert hasattr(response, "body")
            assert response.body == b'{"mock": "response"}'


def test_init_kwargs_filters_pricing_params(mock_request, mock_user_api_key_dict):
    request: Final = mock_request()

    parsed_body: Final = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": "test"}],
        "input_cost_per_token": 0.00002,
        "output_cost_per_token": 0.00002,
        "input_cost_per_second": 0.00001,
        "output_cost_per_second": 0.00001,
        "cache_read_input_token_cost": 0.00005,
        "cache_creation_input_token_cost": 0.00003,
        "cache_creation_input_token_cost_above_1hr": 0.00004,
        "input_cost_per_token_batches": 0.00005,
        "output_cost_per_token_batches": 0.00006,
        "input_cost_per_audio_token": 0.00001,
        "output_cost_per_audio_token": 0.00001,
        "input_cost_per_character": 0.000001,
        "output_cost_per_character": 0.000001,
        "input_cost_per_image": 0.001,
        "output_cost_per_image": 0.001,
        "tiered_pricing": [{"input_cost_per_token": 0.00001}],
        "temperature": 0.7,
        "max_tokens": 100,
    }

    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url="https://api.openai.com/v1/chat/completions",
        request_body=parsed_body.copy(),
    )

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=passthrough_payload,
        _parsed_body=parsed_body,
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
    )

    assert "input_cost_per_token" not in parsed_body
    assert "output_cost_per_token" not in parsed_body
    assert "input_cost_per_second" not in parsed_body
    assert "output_cost_per_second" not in parsed_body
    assert "cache_read_input_token_cost" not in parsed_body
    assert "cache_creation_input_token_cost" not in parsed_body
    assert "cache_creation_input_token_cost_above_1hr" not in parsed_body
    assert "input_cost_per_token_batches" not in parsed_body
    assert "output_cost_per_token_batches" not in parsed_body
    assert "input_cost_per_audio_token" not in parsed_body
    assert "output_cost_per_audio_token" not in parsed_body
    assert "input_cost_per_character" not in parsed_body
    assert "output_cost_per_character" not in parsed_body
    assert "input_cost_per_image" not in parsed_body
    assert "output_cost_per_image" not in parsed_body
    assert "tiered_pricing" not in parsed_body

    assert parsed_body["model"] == "gpt-5.5"
    assert parsed_body["messages"] == [{"role": "user", "content": "test"}]
    assert parsed_body["temperature"] == 0.7
    assert parsed_body["max_tokens"] == 100

    litellm_params: Final = result["litellm_params"]
    assert litellm_params["input_cost_per_token"] == 0.00002
    assert litellm_params["output_cost_per_token"] == 0.00002


def test_init_kwargs_client_metadata_cannot_spoof_authenticated_identity(mock_request, mock_user_api_key_dict):
    request: Final = mock_request()
    passthrough_payload: Final = PassthroughStandardLoggingPayload(
        url="https://test.com",
        request_body={},
    )
    authenticated_key: Final = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="test-team",
        end_user_id="test-user",
        key_alias="real-key",
        team_alias="Real Team",
        user_email="real@example.com",
        org_id="real-org",
    )

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=authenticated_key,
        passthrough_logging_payload=passthrough_payload,
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
        _parsed_body={
            "litellm_metadata": {
                "user_api_key_org_id": "victim-org",
                "user_api_key_end_user_id": "victim-end-user",
                "user_api_key_user_id": "victim-user",
                "user_api_key_team_id": "victim-team",
                "user_api_key_team_alias": "Victim Team",
                "user_api_key_alias": "victim-key",
                "user_api_key_user_email": "victim@example.com",
            }
        },
    )

    metadata: Final = result["litellm_params"]["metadata"]
    assert metadata["user_api_key_user_id"] == "test-user"
    assert metadata["user_api_key_team_id"] == "test-team"
    assert metadata["user_api_key_team_alias"] == "Real Team"
    assert metadata["user_api_key_alias"] == "real-key"
    assert metadata["user_api_key_user_email"] == "real@example.com"
    assert metadata["user_api_key_org_id"] == "real-org"
    assert metadata["user_api_key_end_user_id"] == "test-user"


def test_init_kwargs_no_authenticated_identity_field_is_client_settable(mock_request, mock_user_api_key_dict):
    authenticated_key: Final = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        team_id="test-team",
        end_user_id="test-end-user",
        key_alias="real-key",
        team_alias="Real Team",
        user_email="real@example.com",
        org_id="real-org",
        organization_alias="Real Org",
        project_id="real-project",
        project_alias="Real Project",
        spend=1.5,
        max_budget=10.0,
        user_spend=2.5,
        user_max_budget=20.0,
        team_spend=3.5,
        team_max_budget=30.0,
        metadata={"real": "auth-metadata"},
    )
    expected: Final = dict(
        LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=authenticated_key)
    )
    assert len(expected) >= 20

    spoofed: Final = {key: f"SPOOFED-{key}" for key in expected}

    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=mock_request(),
        user_api_key_dict=authenticated_key,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(url="https://test.com", request_body={}),
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
        _parsed_body={"litellm_metadata": dict(spoofed), "metadata": dict(spoofed)},
    )

    metadata: Final = result["litellm_params"]["metadata"]
    survived: Final = {key: metadata.get(key) for key in expected if metadata.get(key) != expected[key]}
    assert survived == {}, f"client-supplied values survived for: {sorted(survived)}"


def test_init_kwargs_client_metadata_cannot_mark_a_pass_through_call_as_a_silent_experiment(
    mock_user_api_key_dict: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    started: Final = datetime(2026, 1, 15, 12, 0, 0)
    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=Request({"type": "http", "method": "POST", "path": "/test", "headers": [], "query_string": b""}),
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(url="https://test.com", request_body={}),
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=started,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
        _parsed_body={
            "litellm_metadata": {"is_silent_experiment": True, "client_key": "kept"},
            "metadata": {"is_silent_experiment": True},
        },
    )

    row: Final = get_logging_payload(
        kwargs={"model": "test-model", "litellm_params": result["litellm_params"]},
        response_obj=litellm.ModelResponse(id="chatcmpl-test", choices=[]),
        start_time=started,
        end_time=started,
    )
    assert "is_silent_experiment" not in json.loads(row["metadata"])
    assert result["litellm_params"]["metadata"]["client_key"] == "kept"


@pytest.mark.parametrize("client_metadata_key", ["litellm_metadata", "metadata"])
def test_init_kwargs_client_metadata_cannot_set_the_routing_decision_of_a_pass_through_call(
    client_metadata_key: str, mock_user_api_key_dict: UserAPIKeyAuth
) -> None:
    result: Final = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=Request({"type": "http", "method": "POST", "path": "/test", "headers": [], "query_string": b""}),
        user_api_key_dict=mock_user_api_key_dict,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(url="https://test.com", request_body={}),
        litellm_call_id="test-call-id",
        logging_obj=LiteLLMLoggingObj(
            model="test-model",
            messages=[],
            stream=False,
            call_type="test-call-type",
            start_time=datetime(2026, 1, 15, 12, 0, 0),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        ),
        _parsed_body={client_metadata_key: {"routing_decision": {"tier": "CALLER"}, "client_key": "kept"}},
    )

    metadata: Final = result["litellm_params"]["metadata"]
    assert "routing_decision" not in metadata
    assert metadata["client_key"] == "kept"


@pytest.mark.asyncio
async def test_direct_passthrough_keeps_mapped_baggage_tags_outside_upstream_body():
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.utils import ProxyLogging

    async def receive():
        return {"type": "http.request", "body": b'{"model":"qa-model"}'}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"baggage", b"entrypoint=a"),
                (b"x-litellm-tags", b"existing"),
            ],
        },
        receive,
    )
    admitted = await read_request_body(request)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        admitted,
        {"request_tag_mappings": [{"key": "entrypoint", "tag_prefix": "usecase:"}]},
        None,
        UserApiKeyCache(),
    )
    metadata = _update_metadata_with_tags_in_header(request, {})
    assert metadata["tags"] == ["existing", "usecase:a"]
    assert await read_request_body(request) == {"model": "qa-model"}


def _client_request(method: str, headers: Mapping[str, str], body: bytes) -> Request:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": method,
            "path": "/azure/openai/v1/responses/resp_1",
            "query_string": b"",
            "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        },
        receive,
    )


async def _forward_through_pass_through(
    method: str,
    client_headers: Mapping[str, str],
    client_body: bytes,
    stream: bool,
    callbacks: list[CustomLogger],
    body_parsed_by_auth: bool = False,
) -> httpx.Request:
    received: Final[list[httpx.Request]] = []
    client_request: Final = _client_request(method, client_headers, client_body)
    if body_parsed_by_auth:
        safe_set_request_parsed_body(request=client_request, parsed_body={})

    def transport_handler(upstream_request: httpx.Request) -> httpx.Response:
        received.append(upstream_request)
        return httpx.Response(200, json={"ok": True}, request=upstream_request)

    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(transport_handler), timeout=None)
    try:
        with (
            pytest.MonkeyPatch.context() as litellm_patch,
            patch(  # test-quality-ok: proxy_logging_obj is a proxy_server module global read inside pass_through_request; there is no injection seam
                "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache())
            ),
        ):
            litellm_patch.setattr(litellm, "callbacks", callbacks)
            response = await pass_through_request(
                request=client_request,
                target="https://upstream.test/openai/v1/responses/resp_1",
                custom_headers={},
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                stream=stream,
            )
            if isinstance(response, StreamingResponse):
                _ = [chunk async for chunk in response.body_iterator]
    finally:
        cleanup()
        await fake_client.aclose()

    assert response.status_code == 200
    assert len(received) == 1
    return received[0]


def _upstream_json(upstream_request: httpx.Request) -> object:
    return json.loads(upstream_request.content) if upstream_request.content else None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    ("method", "client_headers", "client_body", "expected_upstream_json"),
    [
        pytest.param("DELETE", {}, b"", None, id="delete-without-body"),
        pytest.param(
            "DELETE", {"content-type": "application/json", "content-length": "0"}, b"", None, id="delete-length-zero"
        ),
        pytest.param(
            "DELETE",
            {"content-type": "application/json", "transfer-encoding": "chunked"},
            b"",
            None,
            id="delete-chunked-without-body",
        ),
        pytest.param(
            "DELETE",
            {"content-type": "application/x-www-form-urlencoded", "transfer-encoding": "chunked"},
            b"",
            None,
            id="delete-chunked-empty-form",
        ),
        pytest.param(
            "DELETE",
            {"content-type": "application/json", "content-length": "2"},
            b"{}",
            {},
            id="delete-explicit-empty-object",
        ),
        pytest.param(
            "DELETE", {"content-type": "application/json"}, b"{}", {}, id="delete-empty-object-without-length-headers"
        ),
        pytest.param("GET", {}, b"", None, id="get-without-body"),
        pytest.param(
            "GET", {"content-type": "application/json", "content-length": "0"}, b"", None, id="get-length-zero"
        ),
        pytest.param(
            "POST", {"content-type": "application/json", "content-length": "0"}, b"", {}, id="sdk-post-without-body"
        ),
        pytest.param(
            "POST",
            {"content-type": "application/x-www-form-urlencoded", "content-length": "0"},
            b"",
            {},
            id="curl-empty-form",
        ),
        pytest.param(
            "POST", {"content-type": "application/json", "content-length": "2"}, b"{}", {}, id="explicit-empty-object"
        ),
        pytest.param(
            "POST", {"content-type": "application/json", "content-length": "8"}, b'{"a": 1}', {"a": 1}, id="json-object"
        ),
        pytest.param(
            "POST",
            {"content-type": "application/json", "transfer-encoding": "chunked"},
            b"{}",
            {},
            id="chunked-empty-object",
        ),
    ],
)
async def test_pass_through_request_sends_no_body_on_a_get_or_delete_sent_without_one(
    stream: bool,
    method: str,
    client_headers: Mapping[str, str],
    client_body: bytes,
    expected_upstream_json: object,
):
    upstream_request: Final = await _forward_through_pass_through(
        method, client_headers, client_body, stream, callbacks=[]
    )

    assert _upstream_json(upstream_request) == expected_upstream_json
    assert upstream_request.headers.get("content-type") == (
        None if expected_upstream_json is None else "application/json"
    )


class _FillsBodyOnPreCall(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: str,
    ) -> dict[str, object]:
        return {**data, "reason": "filled by hook"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_pass_through_request_forwards_a_body_a_pre_call_hook_adds_to_a_delete_sent_without_one(stream: bool):
    upstream_request: Final = await _forward_through_pass_through(
        "DELETE", {}, b"", stream, callbacks=[_FillsBodyOnPreCall()]
    )

    assert _upstream_json(upstream_request) == {"reason": "filled by hook"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    ("client_headers", "client_body", "expected_upstream_json"),
    [
        pytest.param({}, b"", None, id="no-length-headers"),
        pytest.param({"content-type": "application/json", "content-length": "0"}, b"", None, id="length-zero"),
        pytest.param({"content-type": "application/json", "content-length": "2"}, b"{}", {}, id="length-two"),
        pytest.param({"content-type": "application/json", "transfer-encoding": "chunked"}, b"{}", {}, id="chunked"),
    ],
)
async def test_pass_through_request_goes_by_the_declared_body_on_a_delete_whose_body_auth_parsed_without_reading(
    stream: bool, client_headers: Mapping[str, str], client_body: bytes, expected_upstream_json: object
):
    upstream_request: Final = await _forward_through_pass_through(
        "DELETE", client_headers, client_body, stream, callbacks=[], body_parsed_by_auth=True
    )

    assert _upstream_json(upstream_request) == expected_upstream_json


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ({"path": "/moved-to"}, (True, True, False, False)),
        ({"path": "/moved-from"}, (True, True, True, True)),
        ({"path": "/moved-from", "auth": False}, (False, False, False, False)),
    ],
)
@pytest.mark.asyncio
async def test_update_pass_through_endpoint_keeps_llm_api_route_checks_on_the_updated_path(
    monkeypatch: pytest.MonkeyPatch,
    update: dict[str, str | bool],
    expected: tuple[bool, bool, bool, bool],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import (
        ConfigFieldInfo,
        ConfigFieldUpdate,
        LiteLLMRoutes,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import update_pass_through_endpoints

    async def serve_stored_endpoints(data: ConfigFieldUpdate, **_: object) -> None:
        await initialize_pass_through_endpoints(data.field_value)

    stored_endpoint: Final = {
        "id": "moved-route",
        "path": "/moved-from",
        "target": "http://example.com/api",
        "auth": True,
        "include_subpath": True,
    }
    saved_registry: Final = dict(_registered_pass_through_routes)
    saved_openai_routes: Final = tuple(LiteLLMRoutes.openai_routes.value)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        await initialize_pass_through_endpoints([stored_endpoint])
        with (
            patch(
                "litellm.proxy.proxy_server.get_config_general_settings",
                return_value=ConfigFieldInfo(field_name="pass_through_endpoints", field_value=[stored_endpoint]),
            ),
            patch("litellm.proxy.proxy_server.update_config_general_settings", side_effect=serve_stored_endpoints),
        ):
            await update_pass_through_endpoints(
                endpoint_id="moved-route",
                data=PassThroughGenericEndpoint.model_validate({"target": "http://example.com/api", **update}),
                request=MagicMock(spec=Request),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            )

        updated_path: Final = str(update["path"])
        assert (
            RouteChecks.is_llm_api_route(route=updated_path),
            f"{updated_path}/*" in LiteLLMRoutes.openai_routes.value,
            RouteChecks.is_llm_api_route(route="/moved-from"),
            "/moved-from/*" in LiteLLMRoutes.openai_routes.value,
        ) == expected
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)
        LiteLLMRoutes.openai_routes.value[:] = saved_openai_routes


@pytest.mark.asyncio
async def test_update_pass_through_endpoint_keeps_llm_api_route_checks_on_a_path_another_endpoint_shares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import (
        ConfigFieldInfo,
        ConfigFieldUpdate,
        LiteLLMRoutes,
        PassThroughGenericEndpoint,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import update_pass_through_endpoints

    async def serve_stored_endpoints(data: ConfigFieldUpdate, **_: object) -> None:
        await initialize_pass_through_endpoints(data.field_value)

    stored_endpoints: Final = [
        {
            "id": f"shared-{method.lower()}",
            "path": "/shared",
            "target": "http://example.com/api",
            "auth": True,
            "methods": [method],
        }
        for method in ("GET", "POST")
    ]
    saved_registry: Final = dict(_registered_pass_through_routes)
    saved_openai_routes: Final = tuple(LiteLLMRoutes.openai_routes.value)
    try:
        _registered_pass_through_routes.clear()
        monkeypatch.setattr(proxy_server, "app", FastAPI())
        monkeypatch.setattr(proxy_server, "premium_user", True)
        monkeypatch.setattr(proxy_server, "config_passthrough_endpoints", None)
        await initialize_pass_through_endpoints(stored_endpoints)
        with (
            patch(
                "litellm.proxy.proxy_server.get_config_general_settings",
                return_value=ConfigFieldInfo(field_name="pass_through_endpoints", field_value=stored_endpoints),
            ),
            patch("litellm.proxy.proxy_server.update_config_general_settings", side_effect=serve_stored_endpoints),
        ):
            await update_pass_through_endpoints(
                endpoint_id="shared-get",
                data=PassThroughGenericEndpoint.model_validate(
                    {"target": "http://example.com/api", "path": "/moved", "auth": True, "methods": ["GET"]}
                ),
                request=MagicMock(spec=Request),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            )

        assert (RouteChecks.is_llm_api_route(route="/shared"), RouteChecks.is_llm_api_route(route="/moved")) == (
            True,
            True,
        )
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)
        LiteLLMRoutes.openai_routes.value[:] = saved_openai_routes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flat_cost", "upstream_cost", "expected"),
    [(0.5, None, 0.5), (0.0, None, 0.0), (0.5, "0.75", 0.75), (0.5, "0", 0.0)],
)
@pytest.mark.parametrize("delivery", ["json", "bytes", "interrupted-bytes"])
async def test_passthrough_header_and_callback_share_finalized_cost(
    monkeypatch: pytest.MonkeyPatch, flat_cost: float, upstream_cost: str | None, expected: float, delivery: str
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    observed: Final = asyncio.get_running_loop().create_future()

    class Observer(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            observed.set_result(kwargs["standard_logging_object"])

    monkeypatch.setattr(litellm, "_async_success_callback", [Observer()])
    monkeypatch.setattr(litellm, "success_callback", [])
    upstream_headers: Final = (
        {} if upstream_cost is None else {"x-litellm-response-cost": upstream_cost, "x-litellm-total-tokens": "12"}
    )

    class FileStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial-file"
            if delivery == "interrupted-bytes":
                raise httpx.ReadError("upstream stopped after a partial delivery")

    def upstream(request: httpx.Request) -> httpx.Response:
        if delivery == "json":
            return httpx.Response(200, json={"ok": True}, headers=upstream_headers, request=request)
        return httpx.Response(
            200,
            stream=FileStream(),
            headers={**upstream_headers, "content-type": "application/octet-stream"},
            request=request,
        )

    client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(upstream), timeout=None)
    try:
        request: Final = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/passthrough-relay/results",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("test", 80),
            }
        )
        result: Final = await pass_through_request(
            request=request,
            target="http://cost-upstream.invalid/results",
            custom_headers={},
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed"),
            cost_per_request=flat_cost,
        )
        if delivery != "json":
            assert isinstance(result, StreamingResponse)
            assert await anext(result.body_iterator) == b"partial-file"
            if delivery == "interrupted-bytes":
                with pytest.raises(httpx.ReadError, match="partial delivery"):
                    await anext(result.body_iterator)
            else:
                with pytest.raises(StopAsyncIteration):
                    await anext(result.body_iterator)
        await GLOBAL_LOGGING_WORKER.flush()
        assert observed.done(), "Delivered bytes must retain their known cost in the spend log"
        payload: Final = observed.result()
        assert result.status_code == 200
        assert payload["response_cost"] == pytest.approx(expected)
        if delivery == "json":
            assert float(result.headers["x-litellm-response-cost"]) == pytest.approx(expected)
            assert payload["cost_finalized"] is True
        if upstream_cost is not None:
            assert payload["total_tokens"] == 12
    finally:
        cleanup()
        await client.aclose()


def _stub_adapter_proxy(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    proxy_logging: Final = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    proxy_logging.post_call_failure_hook = AsyncMock()

    async def fake_add_litellm_data_to_request(**kwargs: object) -> object:
        return kwargs["data"]

    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", fake_add_litellm_data_to_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    return proxy_logging


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_reads_a_body_only_json_can_parse(
    monkeypatch: pytest.MonkeyPatch,
):
    proxy_logging: Final = _stub_adapter_proxy(monkeypatch)
    request: Final = _request_with_body(
        "application/json",
        b'{"model": "unknown-model", "stream": false, "user": null, "messages": [{"role": "user", "content": "hi"}]}',
    )

    with pytest.raises(ProxyException):
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    forwarded: Final = proxy_logging.pre_call_hook.call_args.kwargs["data"]
    assert (forwarded["model"], forwarded["stream"], forwarded["user"], forwarded["adapter_id"]) == (
        "unknown-model",
        False,
        None,
        "anthropic",
    )
    assert forwarded["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [b"[1, 2]", b'"hello"', b"42", b"null", b"(1, 2)"],
    ids=["array", "string", "number", "null", "tuple"],
)
async def test_chat_completion_pass_through_endpoint_refuses_a_body_that_is_not_an_object_as_a_client_error(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
):
    proxy_logging: Final = _stub_adapter_proxy(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"parse_request_body_like_route": False})

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=_request_with_body("application/json", body),
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(),
        )

    assert (raised.value.code, raised.value.type, raised.value.param) == (
        "400",
        "invalid_request_error",
        "request_body",
    )
    assert raised.value.message == "Invalid JSON payload: expected an object"
    proxy_logging.pre_call_hook.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"", b"   ", b"{not json"], ids=["empty", "blank", "malformed"])
async def test_chat_completion_pass_through_endpoint_refuses_a_body_that_does_not_parse_as_a_client_error(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
):
    proxy_logging: Final = _stub_adapter_proxy(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"parse_request_body_like_route": False})

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=_request_with_body("application/json", body),
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(),
        )

    assert (raised.value.code, raised.value.type, raised.value.param) == (
        "400",
        "invalid_request_error",
        "request_body",
    )
    assert raised.value.message.startswith("Invalid JSON payload: ")
    proxy_logging.pre_call_hook.assert_not_called()


_ADAPTER_BODY_WITH_S3_IMAGE: Final = json.dumps(
    {
        "model": "unknown-model",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "s3://private-bucket/cat.png"}}]}
        ],
    }
).encode()
_ADAPTER_PYTHON_LITERAL_BODY_WITH_S3_IMAGE_IN_TUPLES: Final = repr(
    {
        "model": "unknown-model",
        "messages": (
            {"role": "user", "content": ({"type": "image_url", "image_url": {"url": "s3://private-bucket/cat.png"}},)},
        ),
    }
).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, general_settings",
    [
        (_ADAPTER_BODY_WITH_S3_IMAGE, {}),
        (_ADAPTER_PYTHON_LITERAL_BODY_WITH_S3_IMAGE_IN_TUPLES, {"parse_request_body_like_route": False}),
    ],
    ids=["json", "python_literal_with_tuples"],
)
async def test_chat_completion_pass_through_endpoint_refuses_an_s3_image_in_an_unlisted_bucket(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    general_settings: dict[str, object],
):
    proxy_logging: Final = _stub_adapter_proxy(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)
    request: Final = _request_with_body("application/json", body)

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert raised.value.code == "403"
    proxy_logging.pre_call_hook.assert_not_called()


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_routes_an_s3_image_in_a_listed_bucket(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"allowed_client_side_s3_buckets": ["private-bucket"]}
    )
    request: Final = _request_with_body("application/json", _ADAPTER_BODY_WITH_S3_IMAGE)

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert raised.value.code == "400"
    assert raised.value.message == str(ProxyModelNotFoundError(route="completion", model_name="unknown-model"))


@pytest.mark.asyncio
async def test_chat_completion_pass_through_endpoint_rejects_a_body_that_is_not_an_object(
    monkeypatch: pytest.MonkeyPatch,
):
    proxy_logging: Final = _stub_adapter_proxy(monkeypatch)
    request: Final = _request_with_body("application/json", b'["not", "an", "object"]')

    with pytest.raises(ProxyException) as raised:
        await chat_completion_pass_through_endpoint(
            fastapi_response=Response(),
            request=request,
            adapter_id="anthropic",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert raised.value.message
    proxy_logging.pre_call_hook.assert_not_awaited()


def _request_with_body(content_type: str, body: bytes) -> Request:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/pass-through",
            "query_string": b"",
            "headers": [(b"content-type", content_type.encode())],
        },
        receive,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"model": "m", "stream": true}', (None, {"model": "m", "stream": True}, None, True)),
        (
            b'{"query_params": {"a": "1"}, "custom_body": {"b": 2}, "stream": false}',
            ({"a": "1"}, {"b": 2}, None, False),
        ),
        (b"{}", (None, None, None, None)),
        (b"[1, 2]", (None, None, None, None)),
        (b'--x\r\nContent-Disposition: form-data; name="f"\r\n\r\nv\r\n--x--\r\n', (None, None, None, None)),
    ],
    ids=["json_body_is_the_custom_body", "explicit_envelope", "empty_object", "json_array", "real_multipart"],
)
async def test_parse_request_data_by_content_type_reads_json_sent_as_multipart(
    body: bytes, expected: tuple[object, object, None, object]
):
    request: Final = _request_with_body("multipart/form-data; boundary=x", body)

    assert await _parse_request_data_by_content_type(request) == expected


_LANGFUSE_HOST_ADDRESSES: Final = MappingProxyType(
    {"a.test": "93.184.216.34", "b.test": "93.184.216.35", "lan.test": "10.0.0.5"}
)
_GET: Final = MappingProxyType({"method": "GET"})
_POST: Final = MappingProxyType({"method": "POST", "json": {"q": 1}})
_STREAM: Final = MappingProxyType({"method": "POST", "json": {"q": 1, "stream": True}})
_FILES: Final = MappingProxyType({"method": "POST", "files": {"file": ("t.txt", b"trace")}})


def _from_start(status: int, location: str) -> Mapping[str, tuple[int, str]]:
    return {"a.test/api/public/start": (status, location)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_kwargs", "dynamic_host", "settings", "hops", "status", "hosts"),
    [
        (_GET, True, {}, _from_start(302, "http://10.0.0.5/x"), 400, ["a.test"]),
        (_POST, True, {}, _from_start(307, "http://lan.test/x"), 400, ["a.test"]),
        (_POST, True, {}, _from_start(308, "http://[::1]/x"), 400, ["a.test"]),
        (
            _POST,
            True,
            {},
            {**_from_start(302, "http://b.test/hop"), "b.test/hop": (302, "http://lan.test/x")},
            400,
            ["a.test", "b.test"],
        ),
        (_POST, True, {}, _from_start(302, "https://missing.test/x"), 500, ["a.test"]),
        (_POST, True, {}, _from_start(303, "/api/public/final"), 200, ["a.test", "a.test"]),
        (_POST, True, {}, _from_start(307, "/api/public/final"), 200, ["a.test", "a.test"]),
        (_GET, True, {}, _from_start(301, "https://a.test/api/public/final"), 200, ["a.test", "a.test"]),
        (_STREAM, True, {}, _from_start(302, "http://lan.test/x"), 400, ["a.test"]),
        (_STREAM, True, {}, _from_start(302, "/api/public/final"), 200, ["a.test", "a.test"]),
        (_FILES, True, {}, _from_start(307, "http://lan.test/x"), 400, ["a.test"]),
        (_FILES, True, {}, _from_start(307, "/api/public/final"), 200, ["a.test", "a.test"]),
        (
            _POST,
            True,
            {"user_url_allowed_hosts": ["lan.test"]},
            _from_start(307, "http://lan.test/x"),
            200,
            ["a.test", "lan.test"],
        ),
        (
            _POST,
            True,
            {"user_url_validation": False},
            _from_start(302, "http://lan.test/x"),
            200,
            ["a.test", "lan.test"],
        ),
        (_POST, False, {}, _from_start(302, "http://lan.test/x"), 200, ["a.test", "lan.test"]),
        (_POST, True, {}, _from_start(304, ""), 304, ["a.test"]),
        (_POST, True, {}, _from_start(302, ""), 302, ["a.test"]),
        (_POST, True, {}, _from_start(300, "/api/public/final"), 300, ["a.test"]),
    ],
    ids=[
        "get-ipv4-literal",
        "post-private-hostname",
        "post-ipv6-loopback",
        "later-hop",
        "name-does-not-resolve",
        "same-origin-303",
        "same-origin-307",
        "http-to-https",
        "streaming-private",
        "streaming-same-origin",
        "multipart-private",
        "multipart-same-origin",
        "allowlisted-internal-target",
        "validation-off",
        "env-host",
        "not-modified",
        "redirect-without-location",
        "multiple-choices",
    ],
)
@pytest.mark.parametrize("metadata_source", ["key", "team"])
async def test_langfuse_route_checks_redirect_hops_only_for_a_key_or_team_host(
    tmp_path: Path,
    metadata_source: str,
    monkeypatch: pytest.MonkeyPatch,
    request_kwargs: Mapping[str, object],
    dynamic_host: bool,
    settings: Mapping[str, object],
    hops: Mapping[str, tuple[int, str]],
    status: int,
    hosts: Sequence[str],
) -> None:
    import socket

    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyLogging, app, hash_token, user_api_key_cache

    def resolve(host: str, port: int, *, proto: int) -> Sequence[tuple[int, int, int, str, tuple[str, int]]]:
        if host == "missing.test":
            raise socket.gaierror("Name or service not known")
        address: Final = _LANGFUSE_HOST_ADDRESSES.get(host, host)
        family: Final = socket.AF_INET6 if ":" in address else socket.AF_INET
        return [(family, socket.SOCK_STREAM, proto, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(litellm, "ssl_verify", True)
    for name, value in settings.items():
        monkeypatch.setattr(litellm, name, value, raising=False)
    for name, value in {
        "LANGFUSE_HOST": "http://a.test",
        "LANGFUSE_PUBLIC_KEY": "pk",
        "LANGFUSE_SECRET_KEY": "sk",
    }.items():
        monkeypatch.setenv(name, value)
    await _boot_db_backed_proxy(
        tmp_path, monkeypatch, config_pass_through_endpoints=[], db_pass_through_endpoints=[], master_key=MASTER_KEY
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=user_api_key_cache))
    proxy_server.proxy_logging_obj._init_litellm_callbacks()
    key: Final = f"virtual-key-stub-{uuid.uuid4().hex}"
    callback_vars: Final = {"langfuse_public_key": "pk", "langfuse_secret_key": "sk", "langfuse_host": "http://a.test"}
    callback: Final = {"callback_name": "langfuse", "callback_type": "success", "callback_vars": callback_vars}
    user_api_key_cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(
            token=hash_token(key),
            metadata={
                "allowed_passthrough_routes": ["/langfuse"],
                **({"logging": [callback]} if dynamic_host and metadata_source == "key" else {}),
            },
            team_metadata={"logging": [callback]} if dynamic_host and metadata_source == "team" else {},
        ),
    )
    upstream_requests: Final[list[httpx.Request]] = []  # mutable-ok: records what the fake upstream received

    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_requests.append(request)
        hop_status, location = hops.get(f"{request.headers['host']}{request.url.path}", (200, ""))
        return httpx.Response(hop_status, headers={"Location": location} if location else {}, request=request)

    fake_client, cleanup = _inject_fake_passthrough_client(httpx.MockTransport(upstream), timeout=None)
    fake_client.follow_redirects = True
    basic_auth: Final = base64.b64encode(f"pk:{key}".encode()).decode("ascii")
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            response: Final = await client.request(
                url="/langfuse/api/public/start", headers={"Authorization": f"Basic {basic_auth}"}, **request_kwargs
            )
    finally:
        cleanup()
        await fake_client.aclose()

    assert response.status_code == status
    assert [request.headers["host"] for request in upstream_requests] == hosts
    assert all(r.content == upstream_requests[0].content for r in upstream_requests if r.method == "POST")


@pytest.mark.parametrize(
    ("headers", "body_metadata", "key_metadata", "team_metadata", "expected"),
    [
        (
            [(b"x-litellm-spend-logs-metadata", b'{"feature": "elevenlabs-tts"}')],
            None,
            {},
            {},
            {"feature": "elevenlabs-tts"},
        ),
        (
            [(b"x-litellm-spend-logs-metadata", b'{"feature": "tts", "cost_center": "from-header"}')],
            {"spend_logs_metadata": {"cost_center": "from-body", "body_only": "dropped"}},
            {"spend_logs_metadata": {"cost_center": "from-key", "key_field": "k1"}},
            {"spend_logs_metadata": {"team_field": "t1", "cost_center": "from-team"}},
            {"feature": "tts", "cost_center": "from-header", "key_field": "k1", "team_field": "t1"},
        ),
        (
            [(b"x-litellm-spend-logs-metadata", b"not-valid-json")],
            {"spend_logs_metadata": {"cost_center": "from-body"}},
            {"spend_logs_metadata": {"key_field": "k1"}},
            {"spend_logs_metadata": {"team_field": "t1"}},
            {"cost_center": "from-body", "key_field": "k1", "team_field": "t1"},
        ),
        (
            [],
            None,
            {},
            {},
            None,
        ),
    ],
)
def test_init_kwargs_for_pass_through_endpoint_reads_spend_logs_metadata_header(
    headers: list[tuple[bytes, bytes]],
    body_metadata: dict[str, object] | None,
    key_metadata: dict[str, object],
    team_metadata: dict[str, object],
    expected: dict[str, object] | None,
) -> None:
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/elevenlabs/v1/text-to-speech",
            "query_string": b"",
            "headers": headers,
        }
    )
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test-key-hash",
        metadata=key_metadata,
        team_metadata=team_metadata,
    )
    parsed_body: Final[dict[str, object]] = {"metadata": body_metadata} if body_metadata is not None else {}
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-id",
        function_id="fn-id",
    )
    passthrough_logging_payload: Final = PassthroughStandardLoggingPayload(
        url="https://api.elevenlabs.io/v1/text-to-speech",
        request_body={},
        request_method="POST",
    )

    kwargs: Final = HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=user_api_key_dict,
        passthrough_logging_payload=passthrough_logging_payload,
        logging_obj=logging_obj,
        _parsed_body=parsed_body,
    )

    assert kwargs["litellm_params"]["metadata"].get("spend_logs_metadata") == expected
