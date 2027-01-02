import asyncio
import collections.abc
import contextvars
import copy
import datetime
import gc
import gzip
import json
import queue
import threading
import time
import traceback
import weakref
from base64 import urlsafe_b64encode
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from functools import partial
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal, TypeAlias, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import unquote_plus

import anthropic
import httpx
import openai
import pytest
import respx
from fastapi import HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

import litellm
from litellm._uuid import uuid
from litellm.anthropic_interface.exceptions import AnthropicErrorSseFrame, anthropic_error_sse_frame
from litellm.caching.caching import DualCache
from litellm.constants import (
    CLIENT_REQUESTED_MODEL_SCOPE_KEY,
    MAX_LITELLM_CALL_ID_LENGTH,
    RETURN_RAW_MODEL_NAME_METADATA_KEY,
    STREAM_SSE_KEEPALIVE_PING_BYTES,
)
from litellm.exceptions import APIError, InternalServerError, MidStreamFallbackError
from litellm.integrations.custom_guardrail import CustomGuardrail, ModifyResponseException
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.opentelemetry import UserAPIKeyAuth
from litellm.litellm_core_utils.add_retry_fallback_headers import prepare_response_for_header_attachment
from litellm.litellm_core_utils.bug_report import (
    DISABLE_ENV_VAR,
    ISSUE_URL_BASE,
    bug_report_notice,
    build_bug_report,
)
from litellm.litellm_core_utils.core_helpers import FinishEvidence, get_litellm_metadata_from_kwargs
from litellm.litellm_core_utils.exception_mapping_utils import _get_response_headers
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.total_deadline import current_total_deadline
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import AnthropicResponsesStreamWrapper
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, MaskedHTTPStatusError
from litellm.llms.openai.common_utils import CreatedButUnreadable, read_create_answer
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.vertex_ai.gemini.long_decode import AsyncStreamResume
from litellm.proxy._types import Litellm_EntityType, LitellmUserRoles, ProxyErrorTypes, ProxyException
from litellm.proxy._types import UserAPIKeyAuth as ProxyUserAPIKeyAuth
from litellm.proxy.auth.fallback_budget import RouterFallbackBudgetCheck
from litellm.proxy.common_request_processing import (
    ANTHROPIC_LATE_SSE_FRAMING,
    OPENAI_FIRST_CHUNK_FRAMING,
    RESPONSES_FIRST_CHUNK_FRAMING,
    RESPONSES_LATE_SSE_FRAMING,
    CostBreakdownHeaderValues,
    FirstChunkSseFraming,
    ProxyBaseLLMRequestProcessing,
    ProxyConfig,
    ProxyRouteType,
    _anthropic_messages_cache_key_header,
    _bill_partial_streamed_spend_on_disconnect,
    _buffer_first_chunk_honoring_disconnect,
    _cancel_llm_call_on_client_disconnect,
    _ClientDisconnectedBeforeFirstChunk,
    _extract_error_from_sse_chunk,
    _get_cost_breakdown_from_logging_obj,
    _has_attribute_error_in_chain,
    _override_openai_response_model,
    _parse_event_data_for_error,
    _sse_error_frames,
    _UpstreamClosingStreamingResponse,
    attach_guardrail_information,
    await_llm_call_cancelling_on_disconnect,
    create_response,
    include_guardrail_response_requested,
    is_azure_model_router_request,
    open_sse_before_first_byte,
    proxy_exception_from_http_exception,
    resolve_litellm_call_id,
    resolve_per_request_model_group_alias,
    serialize_http_exception_detail,
    should_return_raw_model_name,
    sse_error_payload,
    ttft_keepalive_interval,
)
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header
from litellm.proxy.common_utils.openai_error_payload import ProxyHeadersHTTPException
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.sse_keepalive import ANTHROPIC_PING_SSE_CHUNK
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.dd_span_tagger import DDSpanTagger
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    model_budget_spend_cache_key,
    team_member_budget_entity_id,
)
from litellm.proxy.litellm_pre_call_utils import reject_url_valued_destination
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.utils import ProxyLogging
from litellm.responses.mcp.parked_stream_dispatch import IN_FLIGHT_ROUND
from litellm.responses.streaming_iterator import (
    ResponsesAPIStreamingIterator,
    settle_responses_stream_after_consumer_left,
)
from litellm.router import Router
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import (
    FallbackAwareAnthropicMessagesStream,
    StreamAttempt,
    open_attempt_stream,
)
from litellm.types.router import RouterRateLimitError, RouterRateLimitErrorBasic
from litellm.types.utils import (
    CachingDetails,
    CredentialItem,
    Delta,
    GenericStreamingChunk,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    SpecialEnums,
    StreamingChoices,
)
from litellm.utils import ModelResponseListIterator
from tests._support.clock_loops import AutojumpClockLoop
from tests.unit.proxy.container_owner_store import ContainerOwners
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.asyncio
async def test_failed_router_request_releases_body_without_cyclic_gc() -> None:
    class Body(str):
        pass

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "judge",
                "litellm_params": {
                    "model": "openai/judge",
                    "api_base": "https://failure.example/v1",
                    "api_key": "fake",
                },
            }
        ],
        num_retries=0,
    )

    async def failed_request() -> tuple[Exception, weakref.ReferenceType[Body]]:
        body: Final = Body("x" * (1024 * 1024))
        reference: Final = weakref.ref(body)
        processor: Final = ProxyBaseLLMRequestProcessing(
            data={"model": "judge", "messages": [{"role": "user", "content": body}]}
        )
        try:
            await router.acompletion(**processor.data)
        except Exception as error:
            return error, reference
        pytest.fail("provider failure was not raised")

    gc.disable()
    try:
        with respx.mock as upstream:
            upstream.post("https://failure.example/v1/chat/completions").respond(
                500, json={"error": {"message": "server failed", "type": "server_error"}}
            )
            error, reference = await failed_request()
            with pytest.raises(ProxyException) as response:
                await ProxyBaseLLMRequestProcessing(data={}).handle_llm_api_exception(
                    e=error,
                    user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
                )
            assert response.value.code == "500"
            assert "server failed" in str(response.value)
            assert "acompletion" in "".join(traceback.format_exception(error))
            del error, response
        assert reference() is None
    finally:
        gc.enable()
        router.reset()


@pytest.mark.asyncio
async def test_a_raw_provider_error_reads_its_body_by_the_declared_charset() -> None:
    body: Final = '{"error":{"code":429,"message":"Café quota"}}'
    request: Final = httpx.Request("POST", "https://example.com/v1/models")
    response: Final = httpx.Response(
        429,
        request=request,
        content=body.encode("utf-8"),
        headers={"content-type": "application/json; charset=utf-32-le"},
    )
    error: Final = MaskedHTTPStatusError(
        httpx.HTTPStatusError(message="Too many requests", request=request, response=response), text=body
    )

    with pytest.raises(ProxyHeadersHTTPException) as raised:
        await ProxyBaseLLMRequestProcessing(data={}).handle_llm_api_exception(
            e=error,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

    assert raised.value.status_code == 429
    assert raised.value.detail == {"error": body}


def test_attach_guardrail_information_copies_recorded_entries_onto_model_response():
    recorded = [
        {"guardrail_name": "first", "guardrail_status": "success"},
        {"guardrail_name": "second", "guardrail_status": "success"},
    ]
    response = litellm.ModelResponse()

    result = attach_guardrail_information(
        response=response,
        request_data={"metadata": {"standard_logging_guardrail_information": recorded}},
    )

    assert isinstance(result, litellm.ModelResponse)
    assert result.model_dump()["guardrail_information"] == recorded
    assert "guardrail_information" not in response.model_dump()


def test_attach_guardrail_information_reports_empty_list_when_nothing_ran():
    response = litellm.ModelResponse()

    result = attach_guardrail_information(response=response, request_data={})

    assert isinstance(result, litellm.ModelResponse)
    assert result.model_dump()["guardrail_information"] == []
    assert "guardrail_information" not in response.model_dump()


def test_attach_guardrail_information_sets_key_on_dict_response():
    recorded = [{"guardrail_name": "first", "guardrail_status": "success"}]
    response = {"id": "x"}

    result = attach_guardrail_information(
        response=response,
        request_data={"metadata": {"standard_logging_guardrail_information": recorded}},
    )

    assert isinstance(result, dict)
    assert result == {"id": "x", "guardrail_information": recorded}
    assert response == {"id": "x"}


def test_attach_guardrail_information_redacts_matched_content():
    recorded = [
        {
            "guardrail_name": "cf",
            "guardrail_status": "success",
            "guardrail_response": [{"type": "blocked_word", "keyword": "secret-word", "action": "MASK"}],
            "match_details": [{"snippet": "secret-word", "detection_method": "keyword"}],
        }
    ]

    result = attach_guardrail_information(
        response={"id": "x"},
        request_data={"metadata": {"standard_logging_guardrail_information": recorded}},
    )

    assert isinstance(result, dict)
    guardrail_information = result["guardrail_information"]
    assert isinstance(guardrail_information, list)
    assert guardrail_information[0]["guardrail_response"][0]["keyword"] == "[REDACTED]"
    assert guardrail_information[0]["match_details"][0]["snippet"] == "[REDACTED]"
    assert guardrail_information[0]["match_details"][0]["detection_method"] == "keyword"
    assert "secret-word" not in json.dumps(result)


def test_attach_guardrail_information_leaves_cached_dict_response_untouched():
    recorded = [{"guardrail_name": "cf", "guardrail_status": "success"}]
    cached = {"id": "x", "content": []}

    result = attach_guardrail_information(
        response=cached,
        request_data={
            "metadata": {
                "include_guardrail_response": True,
                "standard_logging_guardrail_information": recorded,
            }
        },
    )

    assert "guardrail_information" not in cached
    assert result is not cached
    assert isinstance(result, dict)
    assert result["guardrail_information"] == recorded

    original = litellm.ModelResponse()
    copied = attach_guardrail_information(
        response=original,
        request_data={"metadata": {"standard_logging_guardrail_information": recorded}},
    )

    assert "guardrail_information" not in original.model_dump()
    assert isinstance(copied, litellm.ModelResponse)
    assert copied.model_dump()["guardrail_information"] == recorded


def test_include_guardrail_response_requested_reads_flag_from_metadata_when_router_seeded_litellm_metadata():
    recorded = [
        {"guardrail_name": "first", "guardrail_status": "success"},
        {"guardrail_name": "second", "guardrail_status": "success"},
    ]
    request_data = {
        "metadata": {
            "include_guardrail_response": True,
            "standard_logging_guardrail_information": recorded,
        },
        "litellm_metadata": {},
    }

    assert include_guardrail_response_requested(request_data) is True

    response = litellm.ModelResponse()
    result = attach_guardrail_information(response=response, request_data=request_data)

    assert isinstance(result, litellm.ModelResponse)
    assert result.model_dump()["guardrail_information"] == recorded


def test_include_guardrail_response_requested_is_false_without_exact_true():
    assert (
        include_guardrail_response_requested(
            {"metadata": {"include_guardrail_response": "true"}, "litellm_metadata": {}}
        )
        is False
    )
    assert include_guardrail_response_requested({}) is False


def _chat_image(uri: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]}


def _chat_image_after_numbers(uri: str) -> dict[str, object]:
    image_part: Final = {"type": "image_url", "image_url": {"url": uri}}
    return {"messages": [{"role": "user", "content": [1, 2.5, True, None, image_part]}]}


def _responses_image(uri: str) -> dict[str, object]:
    return {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": uri}]}]}


def _anthropic_image(uri: str) -> dict[str, object]:
    return {
        "max_tokens": 16,
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": uri}}]}],
    }


def _gemini_snake_case_image(uri: str) -> dict[str, object]:
    return {"contents": [{"role": "user", "parts": [{"file_data": {"mime_type": "image/png", "file_uri": uri}}]}]}


def _gemini_camel_case_image(uri: str) -> dict[str, object]:
    return {"contents": [{"role": "user", "parts": [{"fileData": {"mimeType": "image/png", "fileUri": uri}}]}]}


_S3MediaRoute: TypeAlias = Literal["acompletion", "aresponses", "anthropic_messages", "agenerate_content"]
_GEMINI_GENERATE_CONTENT_PATH: Final = "/v1beta/models/nova:generateContent"
_S3_MEDIA_SURFACES: Final = (
    pytest.param("acompletion", "/v1/chat/completions", _chat_image, id="chat-completions"),
    pytest.param("acompletion", "/v1/chat/completions", _chat_image_after_numbers, id="chat-completions-numbers-first"),
    pytest.param("aresponses", "/v1/responses", _responses_image, id="responses"),
    pytest.param("anthropic_messages", "/v1/messages", _anthropic_image, id="anthropic-messages"),
    pytest.param("agenerate_content", _GEMINI_GENERATE_CONTENT_PATH, _gemini_snake_case_image, id="gemini-snake-case"),
    pytest.param("agenerate_content", _GEMINI_GENERATE_CONTENT_PATH, _gemini_camel_case_image, id="gemini-camel-case"),
)


def _chat_file(file_id: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": [{"type": "file", "file": {"file_id": file_id}}]}]}


def _responses_file(file_id: str) -> dict[str, object]:
    return {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": file_id}]}]}


def _responses_file_url(file_id: str) -> dict[str, object]:
    return {"input": [{"role": "user", "content": [{"type": "input_file", "file_url": file_id}]}]}


def _gemini_file_uri(file_id: str) -> dict[str, object]:
    return {
        "contents": [{"role": "user", "parts": [{"file_data": {"mime_type": "application/pdf", "file_uri": file_id}}]}]
    }


_S3_FILE_ID_SURFACES: Final = (
    pytest.param("acompletion", "/v1/chat/completions", _chat_file, id="chat-completions"),
    pytest.param("aresponses", "/v1/responses", _responses_file, id="responses"),
    pytest.param("aresponses", "/v1/responses", _responses_file_url, id="responses-file-url"),
    pytest.param("agenerate_content", _GEMINI_GENERATE_CONTENT_PATH, _gemini_file_uri, id="gemini-file-uri"),
)
_UPLOADED_OBJECT: Final = "s3://media-bucket/litellm-bedrock-files/upload.pdf"
_UPLOADED_FILE_ID: Final = (
    urlsafe_b64encode(
        SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
            "application/pdf", "u1", "nova", _UPLOADED_OBJECT, "deployment-1"
        ).encode()
    )
    .decode()
    .rstrip("=")
)


class _ManagedFilesCreatedBy(CustomLogger):
    def __init__(self, creators: Mapping[str, str]) -> None:
        super().__init__()
        self.creators: Final = creators

    async def can_user_call_unified_file_id(self, unified_file_id: str, user_api_key_dict: ProxyUserAPIKeyAuth) -> bool:
        if unified_file_id not in self.creators:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"File not found: {unified_file_id}")
        return self.creators[unified_file_id] == user_api_key_dict.user_id

    async def can_user_call_unified_object_id(
        self, unified_object_id: str, user_api_key_dict: ProxyUserAPIKeyAuth
    ) -> bool:
        return False


class _ManagedFilesCountingLookups(_ManagedFilesCreatedBy):
    def __init__(self, creators: Mapping[str, str]) -> None:
        super().__init__(creators)
        self.looked_up: Final[list[str]] = []  # mutable-ok: the fake records the lookups the gate makes

    async def can_user_call_unified_file_id(self, unified_file_id: str, user_api_key_dict: ProxyUserAPIKeyAuth) -> bool:
        self.looked_up.append(unified_file_id)
        return await super().can_user_call_unified_file_id(unified_file_id, user_api_key_dict)


def _unified_file_id_for(s3_uri: str) -> str:
    managed_id: Final = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/pdf", "u1", "nova", s3_uri, "deployment-1"
    )
    return urlsafe_b64encode(managed_id.encode()).decode().rstrip("=")


def _chat_files(file_ids: Sequence[str]) -> dict[str, object]:
    parts: Final = [{"type": "file", "file": {"file_id": file_id}} for file_id in file_ids]
    return {"messages": [{"role": "user", "content": parts}]}


_S3_OBJECT: Final = "s3://media-bucket/dir/cat.png"
_HELLO: Final = {"role": "user", "content": "hello"}
_S3_VALUES_OUTSIDE_MEDIA_PARTS: Final = (
    pytest.param(
        "acompletion",
        "/v1/chat/completions",
        {"messages": [_HELLO], "metadata": {"url": _S3_OBJECT}},
        id="chat-metadata-url",
    ),
    pytest.param(
        "acompletion",
        "/v1/chat/completions",
        {"messages": [_HELLO], "extra_body": {"url": _S3_OBJECT}},
        id="chat-extra-body-url",
    ),
    pytest.param(
        "acompletion",
        "/v1/chat/completions",
        {
            "messages": [
                _HELLO,
                {
                    "role": "assistant",
                    "content": "See the source.",
                    "annotations": [{"type": "url_citation", "url_citation": {"url": _S3_OBJECT}}],
                },
                _HELLO,
            ]
        },
        id="chat-url-citation",
    ),
    pytest.param(
        "acompletion",
        "/v1/chat/completions",
        {
            "messages": [_HELLO],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "fetch",
                        "parameters": {
                            "type": "object",
                            "properties": {"url": {"type": "string", "enum": [_S3_OBJECT]}},
                            "default": {"url": _S3_OBJECT},
                        },
                    },
                }
            ],
        },
        id="chat-tool-schema",
    ),
    pytest.param(
        "aresponses",
        "/v1/responses",
        {
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "See the file.",
                            "annotations": [{"type": "file_citation", "file_id": _S3_OBJECT, "index": 0}],
                        }
                    ],
                },
                _HELLO,
            ]
        },
        id="responses-file-citation",
    ),
    pytest.param(
        "agenerate_content",
        _GEMINI_GENERATE_CONTENT_PATH,
        {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "fetch", "args": {"url": _S3_OBJECT}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "fetch", "response": {"ok": True}}}]},
            ]
        },
        id="gemini-function-call-camel-case",
    ),
    pytest.param(
        "agenerate_content",
        _GEMINI_GENERATE_CONTENT_PATH,
        {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"function_call": {"name": "fetch", "args": {"url": _S3_OBJECT}}}]},
                {"role": "user", "parts": [{"function_response": {"name": "fetch", "response": {"ok": True}}}]},
            ]
        },
        id="gemini-function-call-snake-case",
    ),
)
_S3_VALUES_ON_NON_MEDIA_ROUTES: Final = (
    pytest.param(
        "call_mcp_tool",
        "/mcp-rest/tools/call",
        {"name": "fetch", "arguments": {"url": _S3_OBJECT}},
        id="mcp-tool-arguments",
    ),
    pytest.param("afile_retrieve", "/v1/files/s3-object", {"file_id": _S3_OBJECT}, id="file-retrieve"),
    pytest.param("afile_content", "/v1/files/s3-object/content", {"file_id": _S3_OBJECT}, id="file-content"),
    pytest.param(
        "avector_store_file_create",
        "/v1/vector_stores/vs_1/files",
        {"vector_store_id": "vs_1", "file_id": _S3_OBJECT},
        id="vector-store-file-create",
    ),
    pytest.param(
        "asend_message",
        "/a2a/agent-1/message/send",
        {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": "m1",
                    "parts": [
                        {"kind": "data", "data": {"file_url": _S3_OBJECT}},
                        {"kind": "file", "file": {"uri": _S3_OBJECT, "mimeType": "image/png"}},
                    ],
                }
            },
        },
        id="a2a-data-and-file-parts",
    ),
)


async def _send_s3_media(
    route_type: _S3MediaRoute,
    path: str,
    body: dict[str, object],
    user_role: LitellmUserRoles,
    general_settings: dict[str, object],
    managed_files: CustomLogger | None = None,
    client_auth_params: tuple[str, ...] = (),
    deployment_aws_params: Mapping[str, str] = MappingProxyType({}),
) -> object:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    if managed_files is not None:
        proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files

    router: Final = Router(
        model_list=[
            {
                "model_name": "nova",
                "litellm_params": {
                    "model": "bedrock/us.amazon.nova-2-lite-v1:0",
                    "mock_response": "a cat",
                    "configurable_clientside_auth_params": list(client_auth_params),
                    **deployment_aws_params,
                },
            }
        ]
    )
    return await ProxyBaseLLMRequestProcessing(data={"model": "nova", **body}).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", user_id="user-a", user_role=user_role),
        route_type=route_type,
        proxy_logging_obj=proxy_logging_obj,
        general_settings=general_settings,
        proxy_config=RealProxyConfig(),
        llm_router=router,
    )


class TestProxyBaseLLMRequestProcessing:
    @pytest.mark.asyncio
    async def test_base_passthrough_process_llm_request_preserves_litellm_headers_for_non_streaming_response(
        self, monkeypatch
    ):
        processing_obj = ProxyBaseLLMRequestProcessing(data={})

        async def fake_base_process_llm_request(**kwargs):
            passthrough_response = kwargs["fastapi_response"]
            passthrough_response.headers["x-litellm-call-id"] = "test-call-id"
            passthrough_response.headers["x-litellm-version"] = "test-version"
            return httpx.Response(
                status_code=200,
                content=b'{"ok":true}',
                headers={
                    "content-type": "application/json",
                    "x-amzn-requestid": "bedrock-request-id",
                },
            )

        monkeypatch.setattr(
            processing_obj,
            "base_process_llm_request",
            fake_base_process_llm_request,
        )

        result = await processing_obj.base_passthrough_process_llm_request(
            request=MagicMock(spec=Request),
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            proxy_logging_obj=MagicMock(spec=ProxyLogging),
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=MagicMock(),
            model="bedrock-test-model",
        )

        assert result.status_code == 200
        assert result.body == b'{"ok":true}'
        assert result.headers["x-amzn-requestid"] == "bedrock-request-id"
        assert result.headers["x-litellm-call-id"] == "test-call-id"
        assert result.headers["x-litellm-version"] == "test-version"

    @pytest.mark.asyncio
    async def test_base_passthrough_process_llm_request_returns_fastapi_response_from_guardrails(self, monkeypatch):
        """Post-call guardrails return a FastAPI Response; must not call httpx aread()."""
        import json

        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        guardrailed_body = {
            "output": {"message": {"content": [{"text": "masked"}]}},
            "stopReason": "end_turn",
        }

        async def fake_base_process_llm_request(**kwargs):
            return Response(
                content=json.dumps(guardrailed_body).encode(),
                status_code=200,
                media_type="application/json",
            )

        monkeypatch.setattr(
            processing_obj,
            "base_process_llm_request",
            fake_base_process_llm_request,
        )

        result = await processing_obj.base_passthrough_process_llm_request(
            request=MagicMock(spec=Request),
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            proxy_logging_obj=MagicMock(spec=ProxyLogging),
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=MagicMock(),
            model="bedrock-test-model",
        )

        assert isinstance(result, Response)
        assert json.loads(result.body) == guardrailed_body

    @pytest.mark.asyncio
    async def test_handle_non_streaming_allm_passthrough_route_forwards_upstream_headers(self, monkeypatch):
        """The guardrail JSON path must forward upstream response headers (e.g.
        x-amzn-requestid) alongside the x-litellm-* headers, matching the
        non-guardrail passthrough path, while dropping length headers that no
        longer match the rewritten body."""
        processing_obj = ProxyBaseLLMRequestProcessing(data={"custom_llm_provider": "bedrock"})
        monkeypatch.setattr(
            processing_obj,
            "_has_post_call_guardrails_for_passthrough",
            lambda: True,
        )

        upstream = httpx.Response(
            status_code=200,
            content=b'{"output": {"message": {"content": [{"text": "hi"}]}}}',
            headers={
                "content-type": "application/json",
                "x-amzn-requestid": "bedrock-request-id",
                "content-length": "999",
            },
        )

        proxy_logging_obj = MagicMock(spec=ProxyLogging)

        async def fake_post_call_success_hook(**kwargs):
            return kwargs["response"]

        proxy_logging_obj.post_call_success_hook = fake_post_call_success_hook
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        result = await processing_obj._handle_non_streaming_allm_passthrough_route(
            response=upstream,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            custom_headers={"x-litellm-call-id": "test-call-id"},
            request_headers={},
        )

        assert isinstance(result, Response)
        assert result.status_code == 200
        assert result.headers["x-amzn-requestid"] == "bedrock-request-id"
        assert result.headers["x-litellm-call-id"] == "test-call-id"
        assert result.headers["content-length"] == str(len(result.body))

    @pytest.mark.asyncio
    async def test_handle_event_stream_allm_passthrough_route_forwards_upstream_headers(self, monkeypatch):
        """The guardrail event-stream branch must also forward upstream response
        headers alongside the x-litellm-* headers."""
        processing_obj = ProxyBaseLLMRequestProcessing(data={"custom_llm_provider": "bedrock"})
        monkeypatch.setattr(
            processing_obj,
            "_has_post_call_guardrails_for_passthrough",
            lambda: True,
        )

        async def fake_event_stream(**kwargs):
            return b"rewritten-frames"

        monkeypatch.setattr(
            processing_obj,
            "_handle_event_stream_allm_passthrough_route",
            fake_event_stream,
        )

        upstream = httpx.Response(
            status_code=200,
            content=b"original-frames",
            headers={
                "content-type": "application/vnd.amazon.eventstream",
                "x-amzn-requestid": "bedrock-request-id",
            },
        )

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        result = await processing_obj._handle_non_streaming_allm_passthrough_route(
            response=upstream,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            custom_headers={"x-litellm-call-id": "test-call-id"},
            request_headers={},
        )

        assert isinstance(result, Response)
        assert result.body == b"rewritten-frames"
        assert result.headers["x-amzn-requestid"] == "bedrock-request-id"
        assert result.headers["x-litellm-call-id"] == "test-call-id"

    @pytest.mark.asyncio
    async def test_handle_non_streaming_allm_passthrough_route_applies_response_headers_hook(self, monkeypatch):
        """Guardrailed non-streaming passthrough responses must include headers
        injected by post_call_response_headers_hook, matching the headers a
        non-guardrailed passthrough response would carry."""
        processing_obj = ProxyBaseLLMRequestProcessing(data={"custom_llm_provider": "bedrock"})
        monkeypatch.setattr(
            processing_obj,
            "_has_post_call_guardrails_for_passthrough",
            lambda: True,
        )

        upstream = httpx.Response(
            status_code=200,
            content=b'{"output": {"message": {"content": [{"text": "hi"}]}}}',
            headers={"content-type": "application/json"},
        )

        proxy_logging_obj = MagicMock(spec=ProxyLogging)

        async def fake_post_call_success_hook(**kwargs):
            return kwargs["response"]

        proxy_logging_obj.post_call_success_hook = fake_post_call_success_hook
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={"x-litellm-custom": "from-hook"})

        result = await processing_obj._handle_non_streaming_allm_passthrough_route(
            response=upstream,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            custom_headers={"x-litellm-call-id": "test-call-id"},
            request_headers={"authorization": "Bearer sk-test"},
        )

        assert isinstance(result, Response)
        assert result.headers["x-litellm-custom"] == "from-hook"
        assert result.headers["x-litellm-call-id"] == "test-call-id"
        proxy_logging_obj.post_call_response_headers_hook.assert_awaited_once()
        _, kwargs = proxy_logging_obj.post_call_response_headers_hook.call_args
        assert kwargs["request_headers"] == {"authorization": "Bearer sk-test"}

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_pre_call_hook_receives_litellm_call_id(self, monkeypatch):
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return {}

        async def mock_common_processing_pre_call_logic(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            data_copy = copy.deepcopy(data)
            return data_copy

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_common_processing_pre_call_logic)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        mock_general_settings = {}
        mock_user_api_key_dict = ProxyUserAPIKeyAuth()
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        route_type = "acompletion"

        # Call the actual method.
        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
        )

        mock_proxy_logging_obj.pre_call_hook.assert_called_once()

        _, call_kwargs = mock_proxy_logging_obj.pre_call_hook.call_args
        data_passed = call_kwargs.get("data", {})

        assert "litellm_call_id" in data_passed
        try:
            uuid.UUID(data_passed["litellm_call_id"])
        except ValueError:
            pytest.fail("litellm_call_id is not a valid UUID")
        assert data_passed["litellm_call_id"] == returned_data["litellm_call_id"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route_type", "refused"), [("call_mcp_tool", False), ("acompletion", True)], ids=["mcp-tool", "chat"]
    )
    async def test_s3_media_check_covers_model_requests_and_leaves_mcp_tool_arguments_alone(
        self, route_type: Literal["call_mcp_tool", "acompletion"], refused: bool
    ):
        tool_argument: Final = {"type": "image_url", "image_url": {"url": "s3://other-bucket/cat.png"}}
        processing_obj: Final = ProxyBaseLLMRequestProcessing(data={"name": "describe", "arguments": tool_argument})
        mock_request: Final = MagicMock(spec=Request)
        mock_request.headers = {}

        pre_call: Final = processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(
                api_key="sk-test", user_id="user-a", user_role=LitellmUserRoles.INTERNAL_USER
            ),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            proxy_config=MagicMock(spec=ProxyConfig),
            route_type=route_type,
        )

        if not refused:
            await pre_call
            return
        with pytest.raises(HTTPException) as refusal:
            await pre_call
        assert refusal.value.status_code == 403
        assert "s3://other-bucket/cat.png" in str(refusal.value.detail)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested_model", [{"bad": "value"}, ["gpt-5.2"], 1])
    async def test_common_processing_pre_call_logic_rejects_a_non_string_model_with_400(
        self, monkeypatch, requested_model: dict[str, str] | list[str] | int
    ):
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": requested_model, "messages": [{"role": "user", "content": "hi"}]}
        )
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}
        add_litellm_data_to_request = AsyncMock()
        monkeypatch.setattr(
            litellm.proxy.common_request_processing, "add_litellm_data_to_request", add_litellm_data_to_request
        )

        with pytest.raises(ProxyException) as exc_info:
            await processing_obj.common_processing_pre_call_logic(
                request=mock_request,
                general_settings={},
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                proxy_logging_obj=MagicMock(spec=ProxyLogging),
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="acompletion",
            )

        assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
        assert exc_info.value.param == "model"
        add_litellm_data_to_request.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body_for"), _S3_MEDIA_SURFACES)
    @pytest.mark.parametrize(
        ("uri", "general_settings", "named_in_refusal"),
        [
            pytest.param(
                "s3://other-bucket/cat.png",
                {"allowed_client_side_s3_buckets": ["media-bucket"]},
                "general_settings.allowed_client_side_s3_buckets",
                id="unlisted-bucket",
            ),
            pytest.param(
                "s3://media-bucket/cat.png",
                {},
                "general_settings.allowed_client_side_s3_buckets",
                id="no-bucket-listed",
            ),
            pytest.param(
                "s3://media-bucket/litellm-bedrock-files/other-team.png",
                {"allowed_client_side_s3_buckets": ["media-bucket"], "allow_client_side_credentials": True},
                "LiteLLM-managed storage",
                id="managed-key-in-a-listed-bucket",
            ),
        ],
    )
    async def test_non_admin_s3_media_is_refused_while_a_proxy_admin_key_passes(
        self,
        route_type: _S3MediaRoute,
        path: str,
        body_for: Callable[[str], dict[str, object]],
        uri: str,
        general_settings: dict[str, object],
        named_in_refusal: str,
    ) -> None:
        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(route_type, path, body_for(uri), LitellmUserRoles.INTERNAL_USER, general_settings)
        admin_response: Final = await _send_s3_media(route_type, path, body_for(uri), LitellmUserRoles.PROXY_ADMIN, {})

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN, refused.value.detail
        assert uri in refused.value.detail
        assert named_in_refusal in refused.value.detail
        assert "a cat" in str(admin_response)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body_for"), _S3_MEDIA_SURFACES)
    @pytest.mark.parametrize(
        "general_settings",
        [
            pytest.param({"allowed_client_side_s3_buckets": ["media-bucket"]}, id="listed-bucket"),
            pytest.param({"allow_client_side_credentials": True}, id="client-side-credentials-allowed"),
        ],
    )
    async def test_non_admin_s3_media_passes_in_a_bucket_the_admin_allowed(
        self,
        route_type: _S3MediaRoute,
        path: str,
        body_for: Callable[[str], dict[str, object]],
        general_settings: dict[str, object],
    ) -> None:
        response: Final = await _send_s3_media(
            route_type,
            path,
            body_for("s3://media-bucket/dir/cat.png"),
            LitellmUserRoles.INTERNAL_USER,
            general_settings,
        )

        assert "a cat" in str(response)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("identity", "deployment_aws_params"),
        [
            pytest.param({"aws_role_name": "arn:aws:iam::111122223333:role/reader"}, {}, id="role"),
            pytest.param(
                {"aws_web_identity_token": "oidc-token"},
                {"aws_role_name": "arn:aws:iam::111122223333:role/web", "aws_session_name": "proxy"},
                id="web-identity-token-with-the-deployment-role-and-session",
            ),
            pytest.param({"aws_profile_name": "reader"}, {}, id="profile"),
        ],
    )
    async def test_non_admin_s3_media_needs_a_listed_bucket_even_with_a_client_aws_identity_the_deployment_admits(
        self, identity: dict[str, str], deployment_aws_params: dict[str, str]
    ) -> None:
        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(
                "acompletion",
                "/v1/chat/completions",
                {**_chat_image("s3://media-bucket/dir/cat.png"), **identity},
                LitellmUserRoles.INTERNAL_USER,
                {},
                client_auth_params=tuple(identity),
                deployment_aws_params=deployment_aws_params,
            )

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN, refused.value.detail
        assert "general_settings.allowed_client_side_s3_buckets" in str(refused.value.detail)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body"), _S3_VALUES_OUTSIDE_MEDIA_PARTS)
    async def test_non_admin_s3_values_outside_media_parts_pass_with_no_bucket_listed(
        self, route_type: _S3MediaRoute, path: str, body: dict[str, object]
    ) -> None:
        response: Final = await _send_s3_media(route_type, path, body, LitellmUserRoles.INTERNAL_USER, {})

        assert "a cat" in str(response)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body"), _S3_VALUES_ON_NON_MEDIA_ROUTES)
    async def test_non_admin_s3_values_on_routes_without_media_parts_reach_the_route(
        self, route_type: str, path: str, body: dict[str, object]
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

        data, _ = await ProxyBaseLLMRequestProcessing(data=copy.deepcopy(body)).common_processing_pre_call_logic(
            request=Request({"type": "http", "method": "POST", "path": path, "query_string": b"", "headers": []}),
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            proxy_config=RealProxyConfig(),
            route_type=route_type,
        )

        assert {key: data[key] for key in body} == body

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body_for"), _S3_FILE_ID_SURFACES)
    async def test_non_admin_managed_file_id_its_user_created_passes(
        self, route_type: _S3MediaRoute, path: str, body_for: Callable[[str], dict[str, object]]
    ) -> None:
        response: Final = await _send_s3_media(
            route_type,
            path,
            body_for(_UPLOADED_FILE_ID),
            LitellmUserRoles.INTERNAL_USER,
            {},
            _ManagedFilesCreatedBy({_UPLOADED_FILE_ID: "user-a"}),
        )

        assert "a cat" in str(response)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route_type", "path", "body_for"), _S3_FILE_ID_SURFACES)
    @pytest.mark.parametrize(
        "managed_files",
        [
            pytest.param(_ManagedFilesCreatedBy({_UPLOADED_FILE_ID: "user-b"}), id="another-user-created-it"),
            pytest.param(_ManagedFilesCreatedBy({}), id="forged-id"),
            pytest.param(None, id="no-managed-files-hook"),
        ],
    )
    async def test_non_admin_managed_file_id_the_key_may_not_read_is_refused(
        self,
        route_type: _S3MediaRoute,
        path: str,
        body_for: Callable[[str], dict[str, object]],
        managed_files: CustomLogger | None,
    ) -> None:
        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(
                route_type, path, body_for(_UPLOADED_FILE_ID), LitellmUserRoles.INTERNAL_USER, {}, managed_files
            )

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN, refused.value.detail
        assert _UPLOADED_OBJECT in refused.value.detail
        assert "LiteLLM-managed storage" in refused.value.detail

    @pytest.mark.asyncio
    async def test_non_admin_forged_managed_file_ids_stop_at_the_first_failed_lookup(self) -> None:
        forged_ids: Final = tuple(
            _unified_file_id_for(f"s3://media-bucket/litellm-bedrock-files/forged-{index}.pdf") for index in range(2000)
        )
        managed_files: Final = _ManagedFilesCountingLookups({})

        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(
                "acompletion",
                "/v1/chat/completions",
                _chat_files(forged_ids),
                LitellmUserRoles.INTERNAL_USER,
                {},
                managed_files,
            )

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN, refused.value.detail
        assert managed_files.looked_up == [forged_ids[0]]

    @pytest.mark.asyncio
    async def test_non_admin_file_ids_that_cannot_change_the_outcome_cost_no_lookup(self) -> None:
        listed_object_id: Final = _unified_file_id_for("s3://media-bucket/dir/report.pdf")
        id_without_s3_uri: Final = _unified_file_id_for("gs://other/report.pdf")
        managed_files: Final = _ManagedFilesCountingLookups({_UPLOADED_FILE_ID: "user-a"})

        response: Final = await _send_s3_media(
            "acompletion",
            "/v1/chat/completions",
            _chat_files((listed_object_id, id_without_s3_uri, _UPLOADED_FILE_ID)),
            LitellmUserRoles.INTERNAL_USER,
            {"allowed_client_side_s3_buckets": ["media-bucket"]},
            managed_files,
        )

        assert "a cat" in str(response)
        assert managed_files.looked_up == [_UPLOADED_FILE_ID]

    @pytest.mark.asyncio
    async def test_non_admin_managed_file_id_its_user_created_passes_from_an_unlisted_bucket(self) -> None:
        owned_id: Final = _unified_file_id_for("s3://other-bucket/report.pdf")

        response: Final = await _send_s3_media(
            "acompletion",
            "/v1/chat/completions",
            _chat_files((owned_id,)),
            LitellmUserRoles.INTERNAL_USER,
            {},
            _ManagedFilesCreatedBy({owned_id: "user-a"}),
        )

        assert "a cat" in str(response)

    @pytest.mark.asyncio
    async def test_non_admin_unlisted_file_id_costs_no_lookup_when_client_side_credentials_are_allowed(self) -> None:
        unlisted_object_id: Final = _unified_file_id_for("s3://other-bucket/report.pdf")
        managed_files: Final = _ManagedFilesCountingLookups({})

        response: Final = await _send_s3_media(
            "acompletion",
            "/v1/chat/completions",
            _chat_files((unlisted_object_id,)),
            LitellmUserRoles.INTERNAL_USER,
            {"allow_client_side_credentials": True},
            managed_files,
        )

        assert "a cat" in str(response)
        assert managed_files.looked_up == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mapped_source", "named_in_refusal"),
        [
            pytest.param(
                "s3://other-bucket/private.pdf",
                "general_settings.allowed_client_side_s3_buckets",
                id="unlisted-bucket",
            ),
            pytest.param(
                "s3://media-bucket/litellm-bedrock-files/other-team.pdf", "LiteLLM-managed storage", id="managed-key"
            ),
        ],
    )
    async def test_non_admin_s3_source_behind_a_model_file_id_mapping_is_refused_while_a_proxy_admin_key_passes(
        self, mapped_source: str, named_in_refusal: str
    ) -> None:
        body: Final = {**_chat_file("alias"), "model_file_id_mapping": {"alias": {"deployment-1": mapped_source}}}

        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(
                "acompletion",
                "/v1/chat/completions",
                body,
                LitellmUserRoles.INTERNAL_USER,
                {"allowed_client_side_s3_buckets": ["media-bucket"]},
            )
        admin_response: Final = await _send_s3_media(
            "acompletion", "/v1/chat/completions", body, LitellmUserRoles.PROXY_ADMIN, {}
        )

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN, refused.value.detail
        assert mapped_source in refused.value.detail
        assert named_in_refusal in refused.value.detail
        assert "a cat" in str(admin_response)

    @pytest.mark.asyncio
    async def test_non_admin_s3_media_refusal_names_a_repeated_object_once(self) -> None:
        with pytest.raises(HTTPException) as refused:
            await _send_s3_media(
                "acompletion",
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": _S3_OBJECT}},
                                {"type": "image_url", "image_url": {"url": _S3_OBJECT}},
                            ],
                        }
                    ]
                },
                LitellmUserRoles.INTERNAL_USER,
                {},
            )

        assert refused.value.status_code == status.HTTP_403_FORBIDDEN
        assert refused.value.detail.count(_S3_OBJECT) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "route_type", "has_router", "priority_header", "body_priority", "expected_priority"),
        [
            ("/v1/chat/completions", "acompletion", True, "0", 5, 0),
            ("/v1/completions", "atext_completion", True, "0", 5, 0),
            ("/v1/chat/completions", "acompletion", True, "1", None, 1),
            ("/v1/completions", "atext_completion", True, "1", None, 1),
            ("/v1/chat/completions", "acompletion", True, None, 5, 5),
            ("/v1/chat/completions", "acompletion", True, "", 5, 5),
            ("/cursor/chat/completions", "aresponses", True, "0", None, None),
            ("/v1/responses", "aresponses", True, "0", 5, 5),
            ("/v1/embeddings", "aembedding", True, "0", None, None),
            ("/v1/chat/completions", "acompletion", False, "0", None, None),
            ("/v1/chat/completions", "acompletion", False, "0", 5, 5),
        ],
        ids=(
            "chat-header-beats-body",
            "text-completion-header-beats-body",
            "chat-header-only",
            "text-completion-header-only",
            "chat-body-only",
            "chat-empty-header-keeps-body",
            "cursor-responses-route-ignores-header",
            "responses-keeps-body",
            "embeddings-ignores-header",
            "routerless-ignores-header",
            "routerless-keeps-body",
        ),
    )
    async def test_common_processing_pre_call_logic_applies_priority_header_only_where_the_router_schedules(
        self,
        path: str,
        route_type: Literal["acompletion", "atext_completion", "aresponses", "aembedding"],
        has_router: bool,
        priority_header: str | None,
        body_priority: int | None,
        expected_priority: str | int | None,
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

        header_entries: Final[tuple[tuple[bytes, bytes], ...]] = (
            () if priority_header is None else ((b"x-litellm-priority", priority_header.encode()),)
        )
        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "scheme": "http",
                "server": ("localhost", 4000),
                "client": ("127.0.0.1", 12345),
                "query_string": b"",
                "headers": ((b"content-type", b"application/json"), *header_entries),
            }
        )
        router: Final = (
            Router(
                model_list=[
                    {
                        "model_name": "qa-model",
                        "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test", "mock_response": "hi"},
                    }
                ]
            )
            if has_router
            else None
        )
        processing_obj: Final = ProxyBaseLLMRequestProcessing(
            data={
                "model": "qa-model",
                "messages": [{"role": "user", "content": "hi"}],
                **({"priority": body_priority} if body_priority is not None else {}),
            }
        )
        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            proxy_config=RealProxyConfig(),
            route_type=route_type,
            llm_router=router,
        )

        assert ("priority" in returned_data, returned_data.get("priority")) == (
            expected_priority is not None,
            expected_priority,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("requested_model", "deployment_drops_params", "body_priority", "expected_priority"),
        [
            ("qa-model", True, 5, 5),
            ("qa-model", True, None, None),
            ("key-alias", True, 5, 5),
            ("qa-model", False, 5, "high"),
        ],
        ids=(
            "drop-params-keeps-body",
            "drop-params-without-body-leaves-default",
            "drop-params-read-from-the-aliased-deployment",
            "no-drop-params-passes-header-on-to-400",
        ),
    )
    async def test_common_processing_pre_call_logic_drops_only_a_malformed_priority_header_under_drop_params(
        self,
        requested_model: str,
        deployment_drops_params: bool,
        body_priority: int | None,
        expected_priority: str | int | None,
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "scheme": "http",
                "server": ("localhost", 4000),
                "client": ("127.0.0.1", 12345),
                "query_string": b"",
                "headers": ((b"content-type", b"application/json"), (b"x-litellm-priority", b"high")),
            }
        )
        router: Final = Router(
            model_list=[
                {
                    "model_name": "qa-model",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "api_key": "sk-test",
                        "mock_response": "hi",
                        "drop_params": deployment_drops_params,
                    },
                }
            ]
        )
        processing_obj: Final = ProxyBaseLLMRequestProcessing(
            data={
                "model": requested_model,
                "messages": [{"role": "user", "content": "hi"}],
                **({"priority": body_priority} if body_priority is not None else {}),
            }
        )
        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", aliases={"key-alias": "qa-model"}),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            proxy_config=RealProxyConfig(),
            route_type="acompletion",
            llm_router=router,
        )

        assert ("priority" in returned_data, returned_data.get("priority")) == (
            expected_priority is not None,
            expected_priority,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("safe_memory_mode", [False, True])
    @pytest.mark.parametrize(
        "route_type,input_key,system_key,token_key",
        [
            ("acompletion", "messages", "system", "max_tokens"),
            ("anthropic_messages", "messages", "system", "max_tokens"),
            ("aresponses", "input", "instructions", "max_output_tokens"),
        ],
    )
    async def test_common_processing_pre_call_logic_refreshes_proxy_server_request_body_after_guardrails(
        self,
        monkeypatch: pytest.MonkeyPatch,
        safe_memory_mode: bool,
        route_type: Literal["acompletion", "anthropic_messages", "aresponses"],
        input_key: str,
        system_key: str,
        token_key: str,
    ) -> None:
        from litellm.integrations.shadow_eval_logger import request_guardrail_fingerprint

        monkeypatch.setattr(litellm, "safe_memory_mode", safe_memory_mode)
        processing_obj: Final = ProxyBaseLLMRequestProcessing(data={})
        mock_request: Final = MagicMock(spec=Request)
        mock_request.headers = {}
        metadata_key: Final = "metadata" if route_type == "acompletion" else "litellm_metadata"
        raw_body: Final = {
            input_key: [{"role": "user", "content": "private input"}],
            system_key: "private system",
            "tools": [{"name": "private", "description": "private tool"}],
            "tool_choice": {"type": "tool", "name": "private"},
            token_key: 100,
        }
        approved_messages: Final = [{"role": "user", "content": "<MASKED>"}]
        approved_tools: Final = [{"name": "allowed", "description": "<MASKED>"}]
        approved_body: Final = {input_key: approved_messages, "tools": approved_tools, token_key: 64}
        recorded: Final = [{"guardrail_name": "mask", "guardrail_mode": "pre_call", "guardrail_status": "success"}]

        async def mock_pre_call_hook(
            user_api_key_dict: UserAPIKeyAuth,
            data: dict[str, object],
            call_type: str,
            guardrails_only: bool = False,
            skip_guardrails: bool = False,
        ) -> dict[str, object]:
            logging_obj: Final = data["litellm_logging_obj"]
            assert isinstance(logging_obj, LiteLLMLoggingObj)
            assert logging_obj.shadow_eval_request_snapshot is None
            return {
                **{key: value for key, value in data.items() if key not in (system_key, "tool_choice")},
                **approved_body,
                metadata_key: {"standard_logging_guardrail_information": recorded},
            }

        mock_proxy_logging_obj: Final = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            AsyncMock(return_value={**raw_body, metadata_key: {}, "proxy_server_request": {"body": raw_body}}),
        )

        returned_data, logging_obj = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=MagicMock(spec=ProxyConfig),
            route_type=route_type,
        )

        proxy_request: Final = returned_data["proxy_server_request"]
        persisted_body: Final = proxy_request["body"]
        snapshot: Final = logging_obj.shadow_eval_request_snapshot
        expected_content: Final = copy.deepcopy(approved_body)
        assert snapshot is not None
        assert {key: persisted_body[key] for key in raw_body if key in persisted_body} == expected_content
        assert {key: snapshot.body[key] for key in raw_body if key in snapshot.body} == expected_content
        assert snapshot.fingerprint == request_guardrail_fingerprint(
            {"standard_logging_guardrail_information": recorded}
        )
        assert "litellm_logging_obj" not in persisted_body
        assert "private" not in json.dumps(persisted_body)
        approved_messages[0]["content"] = "later input mutation"
        approved_tools[0]["description"] = "later tool mutation"
        assert {key: snapshot.body[key] for key in raw_body if key in snapshot.body} == expected_content
        assert persisted_body[input_key][0]["content"] == "later input mutation"
        assert persisted_body["tools"][0]["description"] == "later tool mutation"

    @staticmethod
    def _guardrail_tag_budget_harness(
        monkeypatch,
        request_body: dict,
        guardrail_tags: Sequence[str],
        route: str = "/v1/chat/completions",
    ) -> tuple[ProxyBaseLLMRequestProcessing, MagicMock, MagicMock, MagicMock, AsyncMock]:
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}
        mock_request.scope = {"path": route}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return copy.deepcopy(request_body)

        async def mock_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            data.setdefault("metadata", {}).setdefault("tags", []).extend(guardrail_tags)
            return data

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(return_value=None)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        tag_budget_check = AsyncMock()
        monkeypatch.setattr(litellm.proxy.common_request_processing, "tag_max_budget_check_for_tags", tag_budget_check)
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
        return processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check

    @staticmethod
    def _router_with_free_and_paid_models() -> Router:
        return Router(
            model_list=[
                {
                    "model_name": "free-model",
                    "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "sk-test"},
                    "model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0},
                },
                {
                    "model_name": "paid-model",
                    "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "sk-test"},
                },
            ]
        )

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_enforces_tag_budget_for_guardrail_added_tags(self, monkeypatch):
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={
                    "model": "paid-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"tags": ["existing-tag"]},
                },
                guardrail_tags=["guardrail-tag"],
            )
        )
        tag_budget_check.side_effect = litellm.BudgetExceededError(current_cost=10.0, max_budget=5.0)
        user_api_key_dict = ProxyUserAPIKeyAuth(api_key="sk-test")

        with pytest.raises(ProxyException) as exc_info:
            await processing_obj.common_processing_pre_call_logic(
                request=mock_request,
                general_settings={},
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=mock_proxy_logging_obj,
                proxy_config=mock_proxy_config,
                route_type="acompletion",
                llm_router=self._router_with_free_and_paid_models(),
            )

        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        assert exc_info.value.code == "422"
        tag_budget_check.assert_awaited_once()
        _, call_kwargs = tag_budget_check.call_args
        assert call_kwargs["tags"] == ("guardrail-tag",)
        assert call_kwargs["valid_token"] is user_api_key_dict

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_skips_tag_budget_check_when_guardrails_add_no_tags(
        self, monkeypatch
    ):
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={
                    "model": "paid-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"tags": ["existing-tag"]},
                },
                guardrail_tags=[],
            )
        )

        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router_with_free_and_paid_models(),
        )

        assert returned_data["metadata"]["tags"] == ["existing-tag"]
        tag_budget_check.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_skips_guardrail_tag_budget_check_for_zero_cost_model(
        self, monkeypatch
    ):
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={"model": "free-model", "messages": [{"role": "user", "content": "hello"}]},
                guardrail_tags=["guardrail-tag"],
            )
        )

        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router_with_free_and_paid_models(),
        )

        assert returned_data["metadata"]["tags"] == ["guardrail-tag"]
        tag_budget_check.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_skips_guardrail_tag_budget_check_on_budget_exempt_route(
        self, monkeypatch
    ):
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={"model": "paid-model", "text": "hello"},
                guardrail_tags=["guardrail-tag"],
                route="/guardrails/apply_guardrail",
            )
        )

        await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router_with_free_and_paid_models(),
        )

        tag_budget_check.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_rechecks_guardrail_added_tag_on_fallback_retry(self, monkeypatch):
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={
                    "model": "paid-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"tags": ["existing-tag"]},
                },
                guardrail_tags=["guardrail-tag"],
            )
        )
        first_pass_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router_with_free_and_paid_models(),
        )
        assert first_pass_data["metadata"]["tags"] == ["existing-tag", "guardrail-tag"]
        tag_budget_check.reset_mock()

        async def retry_add_litellm_data_to_request(*args, **kwargs):
            return first_pass_data

        async def idempotent_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            return data

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            retry_add_litellm_data_to_request,
        )
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=idempotent_pre_call_hook)

        await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router_with_free_and_paid_models(),
        )

        tag_budget_check.assert_awaited_once()
        _, call_kwargs = tag_budget_check.call_args
        assert call_kwargs["tags"] == ("guardrail-tag",)

    @pytest.mark.asyncio
    async def test_enforce_guardrail_added_tag_budgets_checks_only_added_tags(self, monkeypatch):
        from litellm.proxy.common_request_processing import _enforce_guardrail_added_tag_budgets

        tag_budget_check = AsyncMock()
        monkeypatch.setattr(litellm.proxy.common_request_processing, "tag_max_budget_check_for_tags", tag_budget_check)
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())

        user_api_key_dict = ProxyUserAPIKeyAuth(api_key="sk-test")
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)

        await _enforce_guardrail_added_tag_budgets(
            data={"metadata": {"tags": ["existing-tag", "guardrail-tag"]}},
            tags_before_guardrails=frozenset({"existing-tag"}),
            route="/v1/chat/completions",
            llm_router=None,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
        )

        tag_budget_check.assert_awaited_once()
        _, call_kwargs = tag_budget_check.call_args
        assert call_kwargs["tags"] == ("guardrail-tag",)
        assert call_kwargs["valid_token"] is user_api_key_dict

        tag_budget_check.reset_mock()
        await _enforce_guardrail_added_tag_budgets(
            data={"metadata": {"tags": ["existing-tag"]}},
            tags_before_guardrails=frozenset({"existing-tag"}),
            route="/v1/chat/completions",
            llm_router=None,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
        )
        tag_budget_check.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "http_method, route, route_type, expect_rejected",
        [
            ("GET", "/v1/videos/video_abc", "avideo_status", False),
            ("GET", "/videos/video_abc/content", "avideo_content", False),
            ("POST", "/v1/videos", "avideo_generation", True),
            ("POST", "/v1/videos/video_abc/remix", "avideo_remix", True),
            ("GET", "/v1/videos", "avideo_list", True),
        ],
    )
    async def test_common_processing_pre_call_logic_spares_only_video_retrieval_from_exhausted_guardrail_tags(
        self, monkeypatch: pytest.MonkeyPatch, http_method: str, route: str, route_type: str, expect_rejected: bool
    ) -> None:
        processing_obj, mock_request, mock_proxy_logging_obj, mock_proxy_config, tag_budget_check = (
            self._guardrail_tag_budget_harness(
                monkeypatch,
                request_body={"model": "paid-model", "metadata": {"tags": ["existing-tag"]}},
                guardrail_tags=["guardrail-tag"],
                route=route,
            )
        )
        tag_budget_check.side_effect = litellm.BudgetExceededError(current_cost=0.4, max_budget=0.3)
        mock_request.method = http_method

        async def pre_call() -> None:
            await processing_obj.common_processing_pre_call_logic(
                request=mock_request,
                general_settings={},
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=mock_proxy_logging_obj,
                proxy_config=mock_proxy_config,
                route_type=route_type,
                llm_router=self._router_with_free_and_paid_models(),
            )

        if not expect_rejected:
            await pre_call()
            return
        with pytest.raises(ProxyException) as exc_info:
            await pre_call()
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded

    @pytest.mark.asyncio
    async def test_enforce_guardrail_added_tag_budgets_raises_budget_exceeded_proxy_exception(self, monkeypatch):
        from litellm.proxy.common_request_processing import _enforce_guardrail_added_tag_budgets

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "tag_max_budget_check_for_tags",
            AsyncMock(
                side_effect=litellm.BudgetExceededError(
                    current_cost=2.0,
                    max_budget=1.0,
                    message="Budget has been exceeded! Tag=guardrail-tag Current cost: 2.0, Max budget: 1.0",
                    entity_type="tag",
                    entity_id="guardrail-tag",
                )
            ),
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())

        with pytest.raises(ProxyException) as exc_info:
            await _enforce_guardrail_added_tag_budgets(
                data={"metadata": {"tags": ["guardrail-tag"]}},
                tags_before_guardrails=frozenset(),
                route="/v1/chat/completions",
                llm_router=None,
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=MagicMock(spec=ProxyLogging),
            )

        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        assert exc_info.value.code == "422"
        assert "guardrail-tag" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_enforce_guardrail_added_tag_budgets_still_checks_when_model_is_unparseable(self, monkeypatch):
        from litellm.proxy.common_request_processing import _enforce_guardrail_added_tag_budgets

        tag_budget_check = AsyncMock()
        monkeypatch.setattr(litellm.proxy.common_request_processing, "tag_max_budget_check_for_tags", tag_budget_check)
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())

        await _enforce_guardrail_added_tag_budgets(
            data={"model": 5, "metadata": {"tags": ["guardrail-tag"]}},
            tags_before_guardrails=frozenset(),
            route="/v1/chat/completions",
            llm_router=None,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=MagicMock(spec=ProxyLogging),
        )

        tag_budget_check.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_arms_auto_router_compression_before_guardrails(self, monkeypatch):
        """arm_pre_call must run before pre_call_hook: an auto router's own compression
        policy has to be in `data["metadata"]` (naming the model-side guardrail so it
        runs even if it isn't default_on) by the time guardrails see the request."""
        from litellm.integrations.custom_guardrail import CustomGuardrail
        from litellm.proxy.guardrails import guardrail_registry

        # The model hop is only armed for a name that resolves to an active compression
        # guardrail, so arming it has to have a real one to resolve to.
        class _FakeCompressionGuardrail(CustomGuardrail):
            pass

        monkeypatch.setitem(guardrail_registry.guardrail_class_registry, "headroom", _FakeCompressionGuardrail)
        active_guardrail = _FakeCompressionGuardrail(guardrail_name="headroom-model")
        litellm.logging_callback_manager.add_litellm_callback(active_guardrail)

        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return {"model": "smart-router", "messages": [{"role": "user", "content": "hi"}]}

        seen_metadata: dict = {}

        async def mock_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            seen_metadata.update(data.get("metadata") or {})
            return data

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )

        fake_llm_router = route_entry_points_to_stubs(MagicMock())
        fake_llm_router.deployments_for_request.return_value = [
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "auto_router_routing_compression": "none",
                    "auto_router_model_compression": "headroom-model",
                },
            }
        ]
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(return_value=None)

        try:
            await processing_obj.common_processing_pre_call_logic(
                request=mock_request,
                general_settings={},
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=mock_proxy_logging_obj,
                proxy_config=mock_proxy_config,
                route_type="acompletion",
                llm_router=fake_llm_router,
            )
        finally:
            litellm.logging_callback_manager.remove_callback_from_all_lists(active_guardrail)

        assert seen_metadata.get("guardrails") == ["headroom-model"]

    def test_add_dd_apm_tags_for_litellm_call_id_uses_dd_tracing_helper(self, monkeypatch):
        mock_set_active_span_tag = MagicMock(return_value=True)
        import litellm.proxy.dd_span_tagger

        monkeypatch.setattr(
            litellm.proxy.dd_span_tagger,
            "set_active_span_tag",
            mock_set_active_span_tag,
        )

        DDSpanTagger.tag_call_id("test-call-id")

        mock_set_active_span_tag.assert_called_once_with("litellm.call_id", "test-call-id")

    @pytest.mark.asyncio
    async def test_should_apply_hierarchical_router_settings_as_override(self, monkeypatch):
        """
        Test that hierarchical router settings are stored as router_settings_override
        instead of creating a full user_config with model_list.

        This approach avoids expensive per-request Router instantiation by passing
        settings as kwargs overrides to the main router.
        """
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return {}

        async def mock_common_processing_pre_call_logic(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            data_copy = copy.deepcopy(data)
            return data_copy

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_common_processing_pre_call_logic)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )

        mock_general_settings = {}
        mock_user_api_key_dict = ProxyUserAPIKeyAuth()
        mock_proxy_config = MagicMock(spec=ProxyConfig)

        mock_router_settings = {
            "routing_strategy": "least-busy",
            "timeout": 30.0,
            "num_retries": 3,
        }
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(return_value=mock_router_settings)

        mock_llm_router = route_entry_points_to_stubs(MagicMock())

        mock_prisma_client = MagicMock()
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.prisma_client",
            mock_prisma_client,
        )

        route_type = "acompletion"

        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
            llm_router=mock_llm_router,
        )

        mock_proxy_config._get_hierarchical_router_settings.assert_called_once_with(
            user_api_key_dict=mock_user_api_key_dict,
            prisma_client=mock_prisma_client,
            proxy_logging_obj=mock_proxy_logging_obj,
        )
        # get_model_list should NOT be called - we no longer copy model list for per-request routers
        mock_llm_router.get_model_list.assert_not_called()

        # Settings should be stored as router_settings_override (not user_config)
        # This allows passing them as kwargs to the main router instead of creating a new one
        assert "router_settings_override" in returned_data
        assert "user_config" not in returned_data

        router_settings_override = returned_data["router_settings_override"]
        assert router_settings_override["routing_strategy"] == "least-busy"
        assert router_settings_override["timeout"] == 30.0
        assert router_settings_override["num_retries"] == 3
        # model_list should NOT be in the override settings
        assert "model_list" not in router_settings_override

    @pytest.mark.asyncio
    async def test_stream_timeout_header_processing(self):
        """
        Test that x-litellm-stream-timeout header gets processed and added to request data as stream_timeout.
        """
        from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

        # Test with stream timeout header
        headers_with_timeout = {"x-litellm-stream-timeout": "30.5"}
        result = LiteLLMProxyRequestSetup._get_stream_timeout_from_request(headers_with_timeout)
        assert result == 30.5

        # Test without stream timeout header
        headers_without_timeout = {}
        result = LiteLLMProxyRequestSetup._get_stream_timeout_from_request(headers_without_timeout)
        assert result is None

        # Test with invalid header value (should raise ValueError when converting to float)
        headers_with_invalid = {"x-litellm-stream-timeout": "invalid"}
        with pytest.raises(ValueError, match="could not convert string to float: 'invalid"):
            LiteLLMProxyRequestSetup._get_stream_timeout_from_request(headers_with_invalid)




    @pytest.mark.asyncio
    async def test_add_litellm_data_to_request_with_stream_timeout_header(self):
        """
        Test that x-litellm-stream-timeout header gets processed and added to request data
        when calling add_litellm_data_to_request.
        """
        from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

        # Create test data with a basic completion request
        test_data = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "Hello"}],
        }

        # Mock request with stream timeout header
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {"x-litellm-stream-timeout": "45.0"}
        mock_request.url.path = "/v1/chat/completions"
        mock_request.method = "POST"
        mock_request.query_params = {}
        mock_request.client = None

        # Create a minimal mock with just the required attributes
        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test_api_key_hash"
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0
        mock_user_api_key_dict.allowed_model_region = None
        mock_user_api_key_dict.key_alias = None
        mock_user_api_key_dict.user_id = None
        mock_user_api_key_dict.team_id = None
        mock_user_api_key_dict.metadata = {}  # Prevent enterprise feature check
        mock_user_api_key_dict.team_metadata = None
        mock_user_api_key_dict.org_id = None
        mock_user_api_key_dict.team_alias = None
        mock_user_api_key_dict.end_user_id = None
        mock_user_api_key_dict.user_email = None
        mock_user_api_key_dict.request_route = None
        mock_user_api_key_dict.team_max_budget = None
        mock_user_api_key_dict.team_spend = None
        mock_user_api_key_dict.model_max_budget = None
        mock_user_api_key_dict.parent_otel_span = None
        mock_user_api_key_dict.team_model_aliases = None

        general_settings = {}
        mock_proxy_config = MagicMock()

        # Call the actual function that processes headers and adds data
        result_data = await add_litellm_data_to_request(
            data=test_data,
            request=mock_request,
            general_settings=general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            version=None,
            proxy_config=mock_proxy_config,
        )

        # Verify that stream_timeout was extracted from header and added to request data
        assert "stream_timeout" in result_data
        assert result_data["stream_timeout"] == 45.0

        # Verify that the original test data is preserved
        assert result_data["model"] == "gpt-3.5-turbo"
        assert result_data["messages"] == [{"role": "user", "content": "Hello"}]

    def test_get_custom_headers_with_discount_info(self):
        """
        Test that discount information is correctly extracted from logging object
        and included in response headers.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object with cost breakdown including discount
        logging_obj = LiteLLMLoggingObj(
            model="vertex_ai/gemini-pro",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )

        # Set cost breakdown with discount information
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.000095,  # After 5% discount
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            discount_percent=0.05,
            discount_amount=0.000005,
        )

        # Call get_custom_headers with discount info
        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            response_cost=0.000095,
            litellm_logging_obj=logging_obj,
        )

        # Verify discount headers are present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.000095

        assert "x-litellm-response-cost-original" in headers
        assert float(headers["x-litellm-response-cost-original"]) == 0.0001

        assert "x-litellm-response-cost-discount-amount" in headers
        assert float(headers["x-litellm-response-cost-discount-amount"]) == 0.000005

    def test_get_custom_headers_without_discount_info(self):
        """
        Test that when no discount is applied, discount headers are not included.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object without discount
        logging_obj = LiteLLMLoggingObj(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )

        # Set cost breakdown without discount information
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        # Call get_custom_headers
        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            response_cost=0.0001,
            litellm_logging_obj=logging_obj,
        )

        # Verify discount headers are NOT present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.0001

        # Discount headers should not be in the final dict
        assert "x-litellm-response-cost-original" not in headers
        assert "x-litellm-response-cost-discount-amount" not in headers

    def test_get_custom_headers_with_margin_info(self):
        """
        Test that margin headers are included when margin is applied.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object with margin
        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-margin",
            function_id="test-function",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.00011,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            margin_percent=0.10,
            margin_total_amount=0.00001,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.00011,
            litellm_logging_obj=logging_obj,
        )

        # Verify margin headers are present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.00011

        assert "x-litellm-response-cost-margin-amount" in headers
        assert float(headers["x-litellm-response-cost-margin-amount"]) == 0.00001

        assert "x-litellm-response-cost-margin-percent" in headers
        assert float(headers["x-litellm-response-cost-margin-percent"]) == 0.10

    def test_get_custom_headers_without_margin_info(self):
        """
        Test that when no margin is applied, margin headers are not included.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object without margin
        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-no-margin",
            function_id="test-function",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.0001,
            litellm_logging_obj=logging_obj,
        )

        # Verify margin headers are not present
        assert "x-litellm-response-cost-margin-amount" not in headers
        assert "x-litellm-response-cost-margin-percent" not in headers

    def test_get_custom_headers_per_component_cost_breakdown(self):
        """Test per-component cost headers against the stored production breakdown.

        cost_calculator stores full prompt cost (cache pricing included) as input_cost
        and full completion cost (reasoning included) as output_cost. The input header
        subtracts the cache components so the emitted contract is additive:
        input + cache_read + cache_creation + output + tool_usage == total, with
        reasoning remaining a subset of output.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        logging_obj = LiteLLMLoggingObj(
            model="gpt-5.4-nano",
            messages=[{"role": "user", "content": "hello"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-components",
            function_id="test-function",
        )

        input_cost: Final = 0.00002
        output_cost: Final = 0.00004
        cache_read_cost: Final = 0.000005
        cache_creation_cost: Final = 0.00001
        reasoning_cost: Final = 0.000015
        tool_usage_cost: Final = 0.00003
        total_cost: Final = input_cost + output_cost + tool_usage_cost
        uncached_input_cost: Final = input_cost - cache_read_cost - cache_creation_cost

        logging_obj.set_cost_breakdown(
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=total_cost,
            cost_for_built_in_tools_cost_usd_dollar=tool_usage_cost,
            cache_read_cost=cache_read_cost,
            cache_creation_cost=cache_creation_cost,
            reasoning_cost=reasoning_cost,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-components",
            response_cost=total_cost,
            litellm_logging_obj=logging_obj,
        )

        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == pytest.approx(total_cost)

        assert "x-litellm-response-cost-input" in headers
        assert float(headers["x-litellm-response-cost-input"]) == pytest.approx(uncached_input_cost)

        assert "x-litellm-response-cost-output" in headers
        assert float(headers["x-litellm-response-cost-output"]) == pytest.approx(output_cost)

        assert "x-litellm-response-cost-cache-read" in headers
        assert float(headers["x-litellm-response-cost-cache-read"]) == pytest.approx(cache_read_cost)

        assert "x-litellm-response-cost-cache-creation" in headers
        assert float(headers["x-litellm-response-cost-cache-creation"]) == pytest.approx(cache_creation_cost)

        assert "x-litellm-response-cost-reasoning" in headers
        assert float(headers["x-litellm-response-cost-reasoning"]) == pytest.approx(reasoning_cost)

        assert "x-litellm-response-cost-tool-usage" in headers
        assert float(headers["x-litellm-response-cost-tool-usage"]) == pytest.approx(tool_usage_cost)

        component_sum: Final = (
            float(headers["x-litellm-response-cost-input"])
            + float(headers["x-litellm-response-cost-cache-read"])
            + float(headers["x-litellm-response-cost-cache-creation"])
            + float(headers["x-litellm-response-cost-output"])
            + float(headers["x-litellm-response-cost-tool-usage"])
        )
        assert component_sum == pytest.approx(float(headers["x-litellm-response-cost"]))
        assert float(headers["x-litellm-response-cost-reasoning"]) <= float(headers["x-litellm-response-cost-output"])

    def test_get_custom_headers_without_cost_breakdown_omits_component_headers(self):
        """Test that when litellm_logging_obj has no cost_breakdown, component headers are omitted."""
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-no-breakdown",
            function_id="test-function",
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.0001,
            litellm_logging_obj=logging_obj,
        )

        assert "x-litellm-response-cost" in headers
        assert "x-litellm-response-cost-input" not in headers
        assert "x-litellm-response-cost-output" not in headers
        assert "x-litellm-response-cost-cache-read" not in headers
        assert "x-litellm-response-cost-cache-creation" not in headers
        assert "x-litellm-response-cost-reasoning" not in headers
        assert "x-litellm-response-cost-tool-usage" not in headers

    def test_get_custom_headers_per_component_with_discount_and_margin(self):
        """Test that component headers co-exist accurately with discount and margin headers."""
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-combined",
            function_id="test-function",
        )

        logging_obj.set_cost_breakdown(
            input_cost=0.00006,
            output_cost=0.00004,
            total_cost=0.000105,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            discount_percent=0.05,
            discount_amount=0.000005,
            margin_percent=0.10,
            margin_total_amount=0.00001,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.000105,
            litellm_logging_obj=logging_obj,
        )

        assert float(headers["x-litellm-response-cost"]) == pytest.approx(0.000105)
        assert float(headers["x-litellm-response-cost-original"]) == pytest.approx(0.0001)
        assert float(headers["x-litellm-response-cost-discount-amount"]) == pytest.approx(0.000005)
        assert float(headers["x-litellm-response-cost-margin-amount"]) == pytest.approx(0.00001)
        assert float(headers["x-litellm-response-cost-margin-percent"]) == pytest.approx(0.10)
        assert float(headers["x-litellm-response-cost-input"]) == pytest.approx(0.00006)
        assert float(headers["x-litellm-response-cost-output"]) == pytest.approx(0.00004)
        assert "x-litellm-response-cost-cache-read" not in headers
        assert "x-litellm-response-cost-cache-creation" not in headers
        assert "x-litellm-response-cost-reasoning" not in headers
        assert float(headers["x-litellm-response-cost-tool-usage"]) == pytest.approx(0.0)

    @pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
    def test_get_custom_headers_classifier_cost_from_routing_decision(self, metadata_key):
        """The auto-router's LLM classifier cost must surface as its own header.

        x-litellm-response-cost stays the final routed call's cost (it feeds the
        margin/discount family and chargeback); the classifier's cost is read from the
        routing_decision the pre-routing hook recorded in the request metadata. The
        bucket is metadata on chat-style routes and litellm_metadata on messages-style
        routes, so both must work.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.00023,
            request_data={
                metadata_key: {
                    "routing_decision": {"cause": "llm_classifier", "classifier_cost": 8.1e-05},
                }
            },
        )

        assert headers["x-litellm-classifier-cost"] == "8.1e-05"
        assert float(headers["x-litellm-response-cost"]) == 0.00023

    @pytest.mark.parametrize(
        "request_data",
        [
            None,
            {},
            {"metadata": {}},
            {"metadata": {"routing_decision": {"cause": "heuristic_scorer"}}},
            {"metadata": {"routing_decision": {"cause": "llm_classifier", "classifier_cost": "bogus"}}},
            {"metadata": {"routing_decision": {"cause": "llm_classifier", "classifier_cost": True}}},
        ],
    )
    def test_get_custom_headers_omits_classifier_cost_without_a_priced_decision(self, request_data):
        """No routing decision, a decision without a classifier call, or a malformed cost
        must all omit the header entirely rather than emit 0 or a junk value."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.00023,
            request_data=request_data,
        )

        assert "x-litellm-classifier-cost" not in headers

    def test_get_custom_headers_drops_a_provider_header_http_cannot_carry(self):
        user_api_key_dict: Final = MagicMock(spec=UserAPIKeyAuth)
        user_api_key_dict.tpm_limit = None
        user_api_key_dict.rpm_limit = None
        user_api_key_dict.max_budget = None
        user_api_key_dict.spend = 0

        headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id="call-1",
            **{
                "llm_provider-x-amzn-requestid": "req-1",
                "llm_provider-x-provider-region": "東京リージョン",
                "llm_provider-x-provider-city": "Zürich",
                "llm_provider-x-provider-note": "a\tb",
                "x-litellm-model-group": "openai/gpt-5.4-mini\nfoo",
                "llm_provider-x-provider-split": "a\r\nX-Injected: 1",
                "llm_provider-x-provider-nul": "a\x00b",
                "llm_provider-x-provider-del": "a\x7fb",
                "llm_provider-x-provider-padded": " a b\t",
            },
        )
        response: Final = Response()
        response.headers.update(headers)

        assert response.headers["llm_provider-x-amzn-requestid"] == "req-1"
        assert response.headers["llm_provider-x-provider-city"] == "Zürich"
        assert response.headers["llm_provider-x-provider-note"] == "a\tb"
        assert response.headers["llm_provider-x-provider-del"] == "a\x7fb"
        assert response.headers["llm_provider-x-provider-padded"] == "a b"
        assert {
            "llm_provider-x-provider-region",
            "x-litellm-model-group",
            "llm_provider-x-provider-split",
            "x-injected",
            "llm_provider-x-provider-nul",
        }.isdisjoint(response.headers.keys())

    def test_get_cost_breakdown_from_logging_obj_prefers_finalized_cost_on_cache_hit(self):
        from litellm.cost.shared.finalization import finalize_cost
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
        from litellm.types.utils import CostBreakdown

        logging_obj = LiteLLMLoggingObj(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        logging_obj.caching_details = {"cache_hit": True}
        logging_obj.finalized_cost = finalize_cost(
            0.2, CostBreakdown(total_cost=0.2, original_cost=0.2, guardrail_cost=0.2)
        )

        breakdown = _get_cost_breakdown_from_logging_obj(logging_obj, response_cost=0.2)
        assert breakdown.original_cost == 0.2

    def test_get_cost_breakdown_from_logging_obj_helper(self):
        """
        Test the helper function that extracts cost breakdown information.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Test with discount info
        logging_obj = LiteLLMLoggingObj(
            model="vertex_ai/gemini-pro",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.000095,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            discount_percent=0.05,
            discount_amount=0.000005,
        )

        breakdown = _get_cost_breakdown_from_logging_obj(logging_obj)
        assert breakdown.original_cost == 0.0001
        assert breakdown.discount_amount == 0.000005
        assert breakdown.margin_total_amount is None
        assert breakdown.margin_percent is None
        assert breakdown.input_cost == 0.00005
        assert breakdown.output_cost == 0.00005
        assert breakdown.tool_usage_cost == 0.0

        # Test with margin info
        logging_obj_with_margin = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-margin",
            function_id="test-function-id-margin",
        )
        logging_obj_with_margin.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.00011,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            margin_percent=0.10,
            margin_total_amount=0.00001,
        )

        breakdown_with_margin = _get_cost_breakdown_from_logging_obj(logging_obj_with_margin)
        assert breakdown_with_margin.original_cost == 0.0001
        assert breakdown_with_margin.discount_amount is None
        assert breakdown_with_margin.margin_total_amount == 0.00001
        assert breakdown_with_margin.margin_percent == 0.10

        # Test with no discount or margin info
        logging_obj_no_discount = LiteLLMLoggingObj(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-2",
            function_id="test-function-id-2",
        )
        logging_obj_no_discount.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        breakdown_no_discount = _get_cost_breakdown_from_logging_obj(logging_obj_no_discount)
        assert breakdown_no_discount.original_cost is None
        assert breakdown_no_discount.discount_amount is None
        assert breakdown_no_discount.margin_total_amount is None
        assert breakdown_no_discount.margin_percent is None
        assert breakdown_no_discount.input_cost == 0.00005
        assert breakdown_no_discount.output_cost == 0.00005

        # Test that cache components stored nested inside input_cost are subtracted out
        logging_obj_with_cache = LiteLLMLoggingObj(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-cache",
            function_id="test-function-id-cache",
        )
        logging_obj_with_cache.set_cost_breakdown(
            input_cost=0.00008,
            output_cost=0.00002,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            cache_read_cost=0.00003,
            cache_creation_cost=0.00004,
        )

        breakdown_with_cache = _get_cost_breakdown_from_logging_obj(logging_obj_with_cache)
        assert breakdown_with_cache.input_cost == pytest.approx(0.00001)
        assert breakdown_with_cache.cache_read_cost == 0.00003
        assert breakdown_with_cache.cache_creation_cost == 0.00004
        assert breakdown_with_cache.output_cost == 0.00002

        # Test with None logging object
        breakdown_none = _get_cost_breakdown_from_logging_obj(None)
        assert all(value is None for value in breakdown_none)

    def test_get_custom_headers_key_spend_includes_response_cost(self):
        """
        Test that x-litellm-key-spend header includes the current request's response_cost.

        This ensures that the spend header reflects the updated spend including the current
        request, even though spend tracking updates happen asynchronously after the response.
        """
        # Create mock user API key dict with initial spend
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.001  # Initial spend: $0.001

        # Test case 1: response_cost is provided as float
        response_cost_1 = 0.0005  # Current request cost: $0.0005
        headers_1 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-1",
            response_cost=response_cost_1,
        )

        assert "x-litellm-key-spend" in headers_1
        expected_spend_1 = 0.001 + 0.0005  # Initial spend + current request cost
        assert float(headers_1["x-litellm-key-spend"]) == pytest.approx(expected_spend_1, abs=1e-10)
        assert float(headers_1["x-litellm-response-cost"]) == response_cost_1

        # Test case 2: response_cost is provided as string
        response_cost_2 = "0.0003"  # Current request cost as string
        headers_2 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-2",
            response_cost=response_cost_2,
        )

        assert "x-litellm-key-spend" in headers_2
        expected_spend_2 = 0.001 + 0.0003  # Initial spend + current request cost
        assert float(headers_2["x-litellm-key-spend"]) == pytest.approx(expected_spend_2, abs=1e-10)

        # Test case 3: response_cost is None (should use original spend)
        headers_3 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-3",
            response_cost=None,
        )

        assert "x-litellm-key-spend" in headers_3
        assert float(headers_3["x-litellm-key-spend"]) == 0.001  # Should use original spend

        # Test case 4: response_cost is 0 (should not change spend)
        headers_4 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-4",
            response_cost=0.0,
        )

        assert "x-litellm-key-spend" in headers_4
        assert float(headers_4["x-litellm-key-spend"]) == 0.001  # Should remain unchanged for 0 cost

        # Test case 5: user_api_key_dict.spend is None (should default to 0.0)
        mock_user_api_key_dict.spend = None
        headers_5 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-5",
            response_cost=0.0002,
        )

        assert "x-litellm-key-spend" in headers_5
        assert float(headers_5["x-litellm-key-spend"]) == 0.0002  # 0.0 + 0.0002

        # Test case 6: response_cost is negative (should not be added, use original spend)
        mock_user_api_key_dict.spend = 0.001
        headers_6 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-6",
            response_cost=-0.0001,  # Negative cost (should not be added)
        )

        assert "x-litellm-key-spend" in headers_6
        assert float(headers_6["x-litellm-key-spend"]) == 0.001  # Should use original spend

        # Test case 7: response_cost is invalid string (should fallback to original spend)
        headers_7 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-7",
            response_cost="invalid",  # Invalid string
        )

        assert "x-litellm-key-spend" in headers_7
        assert float(headers_7["x-litellm-key-spend"]) == 0.001  # Should use original spend on error

    @pytest.mark.parametrize(
        ("hidden_params", "request_data", "expected_call_id"),
        [
            (
                {"litellm_call_id": "call-from-hidden-params"},
                {"litellm_call_id": "call-from-request"},
                "call-from-hidden-params",
            ),
            ({}, {"litellm_call_id": "call-from-request"}, "call-from-request"),
            ({"model_id": "m-1"}, {"litellm_call_id": "call-from-request"}, "call-from-request"),
        ],
    )
    def test_get_custom_headers_call_id_falls_back_to_hidden_params_then_request_data(
        self, hidden_params, request_data, expected_call_id
    ):
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            hidden_params=hidden_params,
            request_data=request_data,
        )

        assert headers["x-litellm-call-id"] == expected_call_id

    def test_get_custom_headers_explicit_call_id_wins_over_fallbacks(self):
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="explicit-call-id",
            hidden_params={"litellm_call_id": "call-from-hidden-params"},
            request_data={"litellm_call_id": "call-from-request"},
        )

        assert headers["x-litellm-call-id"] == "explicit-call-id"

    @pytest.mark.asyncio
    async def test_queue_time_seconds_is_set_in_metadata(self, monkeypatch):
        """
        Test that queue_time_seconds is correctly calculated and stored in metadata
        after add_litellm_data_to_request populates arrival_time.

        This verifies the fix for the bug where queue_time_seconds was always None
        because arrival_time was read BEFORE add_litellm_data_to_request set it.
        """
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}
        mock_request.url = MagicMock()
        mock_request.url.path = "/v1/chat/completions"

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            data = kwargs.get("data", args[0] if args else {})
            # Simulate what add_litellm_data_to_request does: set arrival_time
            import time

            data["proxy_server_request"] = {
                "url": "/v1/chat/completions",
                "method": "POST",
                "headers": {},
                "body": {},
                "arrival_time": time.time() - 0.5,  # Simulate request arrived 0.5s ago
            }
            data["metadata"] = data.get("metadata", {})
            return data

        async def mock_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            return copy.deepcopy(data)

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        mock_general_settings = {}
        mock_user_api_key_dict = ProxyUserAPIKeyAuth()
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        route_type = "acompletion"

        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
        )

        # Verify queue_time_seconds is set and non-negative. Ends at start_time
        # (captured before this mock runs, so it can precede the mock's own
        # time.time() by a handful of microseconds) rather than a freshly
        # captured time.time(), so a tiny tolerance below 0.5 is expected and
        # correct -- see LIT-6012.
        metadata = returned_data.get("metadata", {})
        assert "queue_time_seconds" in metadata, "queue_time_seconds should be set in metadata"
        assert metadata["queue_time_seconds"] >= 0.49, (
            f"queue_time_seconds should be at least ~0.5, got {metadata['queue_time_seconds']}"
        )

        # queue_time_seconds must end exactly where logging_obj.start_time begins
        # (the same start_time litellm_request_total_latency_metric's window
        # starts from) so the two windows share a boundary, not an overlap.
        # A mutant that reintroduces a separately-captured processing_start_time
        # would make this assertion fail.
        arrival_time = returned_data["proxy_server_request"]["arrival_time"]
        assert arrival_time + metadata["queue_time_seconds"] == pytest.approx(
            logging_obj.start_time.timestamp(), abs=1e-6
        )


def _fail_stream_setup() -> str:
    raise RuntimeError("stream setup failed")


async def _stream_failing_before_its_first_chunk() -> AsyncGenerator[str, None]:
    yield _fail_stream_setup()


@pytest.mark.asyncio
class TestCommonRequestProcessingHelpers:
    async def consume_stream(self, streaming_response: StreamingResponse) -> list:
        content = []
        async for chunk_bytes in streaming_response.body_iterator:
            content.append(chunk_bytes)
        return content

    @pytest.mark.parametrize(
        "event_line, expected_code",
        [
            (
                'data: {"error": {"code": 400, "message": "bad request"}}',
                400,
            ),  # Valid integer code
            (
                'data: {"error": {"code": "401", "message": "unauthorized"}}',
                401,
            ),  # Valid string-integer code
            (
                'data: {"error": {"code": "invalid_code", "message": "error"}}',
                None,
            ),  # Invalid string code
            (
                'data: {"error": {"code": 99, "message": "too low"}}',
                None,
            ),  # Integer code too low
            (
                'data: {"error": {"code": 600, "message": "too high"}}',
                None,
            ),  # Integer code too high
            (
                'data: {"id": "123", "content": "hello"}',
                None,
            ),  # Non-error SSE event
            ("data: [DONE]", None),  # SSE [DONE] event
            ("data: ", None),  # SSE empty data event
            (
                'data: {"error": {"code": 400',
                None,
            ),  # Malformed JSON
            ("id: 123", None),  # Non-SSE event line
            (
                'data: {"error": {"message": "some error"}}',
                None,
            ),  # Error event without 'code' field
            (
                'data: {"error": {"code": null, "message": "code is null"}}',
                None,
            ),  # Error with null code
        ],
    )
    async def test_parse_event_data_for_error(self, event_line, expected_code):
        assert await _parse_event_data_for_error(event_line) == expected_code

    async def test_create_streaming_response_first_chunk_is_error(self):
        """
        Test that when the first chunk is an error, a JSON error response is returned
        instead of an SSE streaming response
        """

        async def mock_generator():
            yield 'data: {"error": {"code": 403, "message": "forbidden"}}\n\n'
            yield 'data: {"content": "more data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        # Should return JSONResponse instead of StreamingResponse
        assert isinstance(response, JSONResponse)
        assert response.status_code == status.HTTP_403_FORBIDDEN
        # Verify the response is in standard JSON error format
        import json

        body = json.loads(response.body.decode())
        assert "error" in body
        assert body["error"]["code"] == 403
        assert body["error"]["message"] == "forbidden"

    @pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
    async def test_a_responses_stream_whose_first_event_is_a_named_error_answers_as_json(self, newline: str):
        error: Final = {"type": "guardrail_error", "code": "400", "message": "blocked", "param": None}
        event: Final = json.dumps({"type": "error", "sequence_number": 0, "error": error})

        async def responses_stream():
            yield f"event: error{newline}data: {event}{newline}{newline}"

        response: Final = await create_response(
            responses_stream(), "text/event-stream", {}, framing=RESPONSES_FIRST_CHUNK_FRAMING
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 400
        assert json.loads(response.body) == {"error": error}

    async def test_a_first_event_error_with_a_unicode_line_separator_in_its_message_answers_as_json(self):
        error: Final = {"type": "guardrail_error", "code": "400", "message": "blocked\u2028by policy", "param": None}

        async def responses_stream():
            event: Final = json.dumps({"type": "error", "sequence_number": 0, "error": error}, ensure_ascii=False)
            yield f"event: error\ndata: {event}\n\n"

        response: Final = await create_response(
            responses_stream(), "text/event-stream", {}, framing=RESPONSES_FIRST_CHUNK_FRAMING
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 400
        assert json.loads(response.body) == {"error": error}

    @pytest.mark.parametrize(
        "framing,frame_starts",
        [
            (OPENAI_FIRST_CHUNK_FRAMING, ('data: {"error": ', "data: [DONE]")),
            (RESPONSES_FIRST_CHUNK_FRAMING, ('event: error\ndata: {"type": "error", "code": "server_error"',)),
        ],
    )
    async def test_a_stream_that_fails_before_its_first_chunk_ends_in_its_own_api_shape(
        self, framing: FirstChunkSseFraming, frame_starts: tuple[str, ...]
    ) -> None:
        response: Final = await create_response(
            _stream_failing_before_its_first_chunk(), "text/event-stream", {}, framing=framing
        )
        frames: Final = await self.consume_stream(response)

        assert response.status_code == 500
        assert len(frames) == len(frame_starts)
        assert all(frame.startswith(start) for frame, start in zip(frames, frame_starts, strict=True))

    async def test_a_responses_stream_whose_first_frame_names_a_success_code_streams_on(self):
        frames: Final = (
            'data: {"error": {"message": "note", "type": "guardrail_scan_error", "code": 200}}\n\n',
            'event: response.completed\ndata: {"type": "response.completed", "sequence_number": 1}\n\n',
        )

        async def responses_stream():
            for frame in frames:
                yield frame

        response: Final = await create_response(
            responses_stream(), "text/event-stream", {}, framing=RESPONSES_FIRST_CHUNK_FRAMING
        )

        assert isinstance(response, StreamingResponse)
        assert response.status_code == status.HTTP_200_OK
        assert tuple(await self.consume_stream(response)) == frames

    async def test_create_streaming_response_first_chunk_not_error(self):
        async def mock_generator():
            yield 'data: {"content": "first part"}\n\n'
            yield 'data: {"content": "second part"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == [
            'data: {"content": "first part"}\n\n',
            'data: {"content": "second part"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_empty_generator(self):
        async def mock_generator():
            if False:  # Never yields
                yield
            # Implicitly raises StopAsyncIteration

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == []

    async def test_create_streaming_response_generator_raises_stop_async_iteration_immediately(
        self,
    ):
        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = StopAsyncIteration

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == []

    async def test_create_streaming_response_generator_raises_unexpected_exception(
        self,
    ):
        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = ValueError("Test error from generator")

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        content = await self.consume_stream(response)
        # Streaming SSE error frame now mirrors ProxyException.to_dict() shape
        # so streaming and non-streaming surfaces emit byte-identical errors.
        expected_error_data = {
            "error": {
                "message": "Error processing stream start",
                "type": "internal_server_error",
                "param": None,
                "code": str(status.HTTP_500_INTERNAL_SERVER_ERROR),
            }
        }
        assert len(content) == 2
        import json

        assert content[0] == f"data: {json.dumps(expected_error_data)}\n\n"
        assert content[1] == "data: [DONE]\n\n"

    async def test_create_streaming_response_generator_raises_http_exception(
        self,
    ):
        """
        Test that when a generator raises HTTPException, the response preserves
        the original status code instead of hardcoding 500.
        """
        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = HTTPException(status_code=400, detail="Content blocked by guardrail")

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == 400
        content = await self.consume_stream(response)
        import json

        expected_error_data = {
            "error": {
                "message": "Content blocked by guardrail",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        }
        assert len(content) == 2
        assert content[0] == f"data: {json.dumps(expected_error_data)}\n\n"
        assert content[1] == "data: [DONE]\n\n"

    async def test_create_streaming_response_http_exception_dict_detail_bedrock_shape(
        self,
    ):
        """
        Bedrock-style dict detail (with the post-L3 shape) must be preserved as
        structured `provider_specific_fields` in the SSE error frame, not stringified
        into a Python-repr blob inside `error.message`. Regression for case
        2026-04-10-internal-bedrock-guardrail-streaming-error.
        """
        import json

        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = HTTPException(
            status_code=400,
            detail={
                "error": "Violated guardrail policy",
                "bedrock_guardrail_response": "Sorry, the model cannot answer this question. Prompt is blocked",
                "guardrailIdentifier": "amgllac6xf3r",
                "guardrailVersion": "1",
                "assessments": [
                    {
                        "policy": "sensitiveInformationPolicy",
                        "matches": [
                            {
                                "category": "piiEntities",
                                "type": "NAME",
                                "action": "BLOCKED",
                                "match": "Jack",
                            }
                        ],
                    }
                ],
                "guardrail_name": "bedrock-pii-guard",
                "guardrail_mode": "post_call",
            },
        )

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == 400
        content = await self.consume_stream(response)
        assert len(content) == 2
        assert content[1] == "data: [DONE]\n\n"

        payload = json.loads(content[0][len("data: ") :].strip())
        assert payload["error"]["message"] == "Violated guardrail policy"
        assert payload["error"]["code"] == "400"
        psf = payload["error"]["provider_specific_fields"]
        assert psf["guardrail_name"] == "bedrock-pii-guard"
        assert psf["guardrail_mode"] == "post_call"
        assert psf["guardrailIdentifier"] == "amgllac6xf3r"
        assert psf["assessments"][0]["policy"] == "sensitiveInformationPolicy"
        assert psf["assessments"][0]["matches"][0]["type"] == "NAME"

    async def test_create_streaming_response_http_exception_dict_detail_nested_error_shape(
        self,
    ):
        """PANW Prisma AIRS-style nested `{"error": {"message": ...}}` detail must
        extract `error.message` as the human-readable summary while preserving the
        full payload."""
        import json

        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "MCP request blocked: no rewritable argument field present",
                    "type": "guardrail_violation",
                    "code": "panw_prisma_airs_blocked",
                }
            },
        )
        response = await create_response(mock_gen, "text/event-stream", {})
        content = await self.consume_stream(response)
        payload = json.loads(content[0][len("data: ") :].strip())
        assert payload["error"]["message"] == "MCP request blocked: no rewritable argument field present"
        assert payload["error"]["provider_specific_fields"]["error"]["code"] == "panw_prisma_airs_blocked"

    async def test_serialize_http_exception_detail_helper(self):
        """Direct unit coverage for the L1 helper across all branches."""
        import json as _json

        from litellm.proxy.common_request_processing import (
            serialize_http_exception_detail,
        )

        assert serialize_http_exception_detail("plain") == ("plain", None)

        msg, fields = serialize_http_exception_detail({"error": "Violated", "extra": "x"})
        assert msg == "Violated"
        assert fields == {"error": "Violated", "extra": "x"}

        msg, fields = serialize_http_exception_detail({"error": {"message": "blocked", "code": "x"}})
        assert msg == "blocked"
        assert fields == {"error": {"message": "blocked", "code": "x"}}

        msg, fields = serialize_http_exception_detail({"message": "top-level"})
        assert msg == "top-level"
        assert fields == {"message": "top-level"}

        msg, fields = serialize_http_exception_detail({"weird": ["a", "b"]})
        assert msg == _json.dumps({"weird": ["a", "b"]})
        assert fields == {"weird": ["a", "b"]}

        assert serialize_http_exception_detail(42) == ("42", None)

    async def test_proxy_exception_from_http_exception_helper(self):
        """The shared HTTPException -> ProxyException conversion keeps a clean
        message, merges structured detail over existing provider_specific_fields,
        and passes headers through."""
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_http_exception,
        )

        exc = HTTPException(
            status_code=400,
            detail={"error": "Content blocked", "guardrail": "keyword-block"},
        )
        exc.provider_specific_fields = {"existing": "field", "guardrail": "stale"}
        result = proxy_exception_from_http_exception(exc, {"x-litellm-call-id": "abc"})
        assert result.message == "Content blocked"
        assert result.code == "400"
        assert result.provider_specific_fields == {
            "existing": "field",
            "error": "Content blocked",
            "guardrail": "keyword-block",
        }
        assert result.headers == {"x-litellm-call-id": "abc"}

        plain = proxy_exception_from_http_exception(HTTPException(status_code=429, detail="slow down"), {})
        assert plain.message == "slow down"
        assert plain.code == "429"
        assert plain.provider_specific_fields is None

    async def test_url_valued_model_rejection_answers_its_readable_message_and_param(self) -> None:
        with pytest.raises(HTTPException) as rejected:
            reject_url_valued_destination("model", "https://internal.example/v1")

        answered: Final = proxy_exception_from_http_exception(rejected.value, {})
        assert answered.message.startswith("URL-valued 'model' is not allowed")
        assert (answered.type, answered.param, answered.code) == ("invalid_request_error", "model", "400")
        assert answered.provider_specific_fields == rejected.value.detail

        streamed_status, streamed = sse_error_payload(rejected.value)
        assert (streamed_status, streamed["message"], streamed["param"]) == (400, answered.message, "model")

    @pytest.mark.parametrize(
        ("detail", "message"),
        [
            ({"error": "invalid_request", "message": "Use api_base instead"}, "Use api_base instead"),
            ({"error": "Violated tool policy", "message": "Tool(s) x are blocked by policy."}, "Violated tool policy"),
            ({"error": "invalid_request"}, "invalid_request"),
            ({"error": "invalid_request", "message": " "}, "invalid_request"),
        ],
    )
    async def test_serialize_http_exception_detail_answers_message_only_beside_an_error_kind(
        self, detail: dict[str, str], message: str
    ) -> None:
        assert serialize_http_exception_detail(detail) == (message, detail)

    @pytest.mark.parametrize(("param", "answered_param"), [(" model ", "model"), ("None", None), ("", None)])
    async def test_http_exception_detail_param_answers_trimmed_or_null(
        self, param: str, answered_param: str | None
    ) -> None:
        rejected: Final = HTTPException(
            status_code=400, detail={"error": "invalid_request", "message": "Bad field", "param": param}
        )

        assert proxy_exception_from_http_exception(rejected, {}).param == answered_param
        assert sse_error_payload(rejected)[1]["param"] == answered_param

    @pytest.mark.parametrize(
        ("detail", "raised_status", "answered_status"),
        [
            ({"error": "capacity_exhausted", "message": "No deployments available for your team"}, 503, "503"),
            ({"error": "tag_blocked", "message": "Not allowed to access model due to tags configuration"}, 403, "403"),
            ({"error": "No deployments available for selected model"}, 503, "429"),
        ],
    )
    async def test_http_exception_keeps_its_status_when_a_kind_carries_the_message(
        self, detail: dict[str, str], raised_status: int, answered_status: str
    ) -> None:
        rejected: Final = HTTPException(status_code=raised_status, detail=detail)

        assert proxy_exception_from_http_exception(rejected, {}).code == answered_status

    async def test_proxy_exception_from_route_error_helper(self) -> None:
        """The shared route error -> ProxyException conversion keeps the status an exception
        carries, never the OpenAI SDK's ``code`` field (``None`` on most litellm exceptions)."""
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_route_error,
        )

        own: Final = ProxyException(message="already shaped", type="invalid_request_error", param=None, code=429)
        assert proxy_exception_from_route_error(own) is own

        http: Final = proxy_exception_from_route_error(HTTPException(status_code=403, detail="forbidden"))
        assert (http.code, http.type, http.message) == ("403", "permission_error", "forbidden")

        not_found: Final = litellm.NotFoundError(
            message="no such assistant", model="gpt-5.4-mini", llm_provider="openai", num_retries=2
        )
        not_found.provider_specific_fields = {"request_id": "req_123"}
        assert not_found.code is None
        assert str(not_found) != not_found.message
        mapped: Final = proxy_exception_from_route_error(not_found)
        assert (mapped.code, mapped.type, mapped.param) == ("404", "invalid_request_error", None)
        assert mapped.message == not_found.message
        assert mapped.provider_specific_fields == {"request_id": "req_123"}

        plain: Final = proxy_exception_from_route_error(ValueError("boom"))
        assert (plain.code, plain.type, plain.message) == ("500", "internal_server_error", "boom")

    async def test_proxy_exception_from_route_error_redacts_carried_provider_fields(self) -> None:
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_route_error,
        )

        failure: Final = litellm.NotFoundError(message="no such assistant", model="gpt-5.4-mini", llm_provider="openai")
        failure.provider_specific_fields = {
            "request_id": "req_123",
            "debug": {"token_value": "opaque-upstream-credential"},
        }

        shaped: Final = proxy_exception_from_route_error(failure)

        assert shaped.provider_specific_fields is not None
        assert shaped.provider_specific_fields["request_id"] == "req_123"
        assert "opaque-upstream-credential" not in json.dumps(shaped.provider_specific_fields)

    async def test_proxy_exception_from_route_error_redacts_internal_details(self) -> None:
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_route_error,
        )

        notice: Final = bug_report_notice(build_bug_report(RuntimeError("boom"), surface="sdk"))
        exc: Final = litellm.APIConnectionError(
            message=(
                "OpenAIException - postgresql://litellm_internal:S3cr3tPGPass@10.20.30.40:5432/litellm_prod "
                f"(config file /etc/litellm/secrets/db.yaml)\n{notice}"
            ),
            model="gpt-5.4-mini",
            llm_provider="openai",
        )
        mapped: Final = proxy_exception_from_route_error(exc)
        assert mapped.code == "500"
        assert "OpenAIException" in mapped.message
        assert "REDACTED" in mapped.message
        leaked: Final = ("S3cr3tPGPass", "litellm_internal", "10.20.30.40", "/etc/litellm/secrets/db.yaml")
        assert [value for value in leaked if value in mapped.message] == []
        assert ISSUE_URL_BASE not in mapped.message

    async def test_create_streaming_response_first_chunk_error_string_code(self):
        """
        Test that when the first chunk contains a string error code, a JSON error response is returned
        """

        async def mock_generator():
            yield 'data: {"error": {"code": "429", "message": "too many requests"}}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert isinstance(response, JSONResponse)
        assert response.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        # Verify the response is in standard JSON error format
        import json

        body = json.loads(response.body.decode())
        assert "error" in body
        assert body["error"]["code"] == "429"
        assert body["error"]["message"] == "too many requests"

    async def test_create_streaming_response_custom_headers(self):
        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        custom_headers = {"X-Custom-Header": "TestValue"}
        response = await create_response(mock_generator(), "text/event-stream", custom_headers)
        assert response.headers["x-custom-header"] == "TestValue"

    async def test_create_streaming_response_refresh_headers_after_first_chunk(self):
        """LIT-6767: headers a caller can only resolve once the first chunk exists.

        A pre-first-chunk fallback replaces the deployment while the response
        headers are still uncommitted, so ``refresh_headers`` is consulted after
        the first chunk is buffered and its result wins.
        """

        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        refresh_headers: Final = AsyncMock(
            return_value={"x-litellm-model-id": "fallback-deployment", "llm_provider-x-request-id": "req-FALLBACK"}
        )

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment", "llm_provider-x-request-id": "req-FAILED"},
            refresh_headers=refresh_headers,
        )
        assert isinstance(response, StreamingResponse)
        assert refresh_headers.await_count == 1
        assert response.headers["x-litellm-model-id"] == "fallback-deployment"
        assert response.headers["llm_provider-x-request-id"] == "req-FALLBACK"
        # the buffering headers are still applied on top of the refreshed set
        assert response.headers["x-accel-buffering"] == "no"
        assert response.headers["cache-control"] == "no-cache"

    async def test_create_streaming_response_refreshes_only_after_the_first_chunk(self):
        """LIT-6767: the refresh has to be consulted after the generator produced a chunk.

        A pre-first-chunk fallback only repoints the response while that first chunk is
        being produced, so a refresh consulted any earlier still describes the attempt
        that failed and the headers go out wrong.
        """
        first_chunk_produced: Final = asyncio.Event()

        async def mock_generator():
            first_chunk_produced.set()
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        async def refresh_headers():
            served = "fallback-deployment" if first_chunk_produced.is_set() else "failed-deployment"
            return {"x-litellm-model-id": served}

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment"},
            refresh_headers=refresh_headers,
        )
        assert response.headers["x-litellm-model-id"] == "fallback-deployment"

    async def test_create_streaming_response_empty_stream_uses_refreshed_headers(self):
        """LIT-6767: a fallback that served nothing still gets to name itself.

        The empty-generator branch returns its own StreamingResponse, so it needs the
        refreshed headers too or the client is told the failed deployment answered.
        """

        async def mock_generator():
            return
            yield  # make it an async generator

        async def refresh_headers():
            return {"x-litellm-model-id": "fallback-deployment"}

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment"},
            refresh_headers=refresh_headers,
        )
        assert isinstance(response, StreamingResponse)
        assert response.headers["x-litellm-model-id"] == "fallback-deployment"
        assert response.headers["x-accel-buffering"] == "no"

    async def test_create_streaming_response_without_refresh_headers_is_unchanged(self):
        """LIT-6767: the default keeps the caller-supplied headers verbatim."""

        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment"},
        )
        assert response.headers["x-litellm-model-id"] == "failed-deployment"

    async def test_create_streaming_response_refresh_headers_failure_keeps_stream(self):
        """LIT-6767: the first chunk is already paid for, so a failing refresh
        falls back to the caller's headers instead of erroring the stream."""

        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        async def refresh_headers():
            raise RuntimeError("boom")

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment"},
            refresh_headers=refresh_headers,
        )
        assert isinstance(response, StreamingResponse)
        assert response.status_code == status.HTTP_200_OK
        assert response.headers["x-litellm-model-id"] == "failed-deployment"
        assert await self.consume_stream(response) == [
            'data: {"content": "data"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_response_first_chunk_error_uses_refreshed_headers(self):
        """LIT-6767: the JSON error response built from a bad first chunk carries
        the refreshed headers too, so it cannot describe a deployment that no
        longer served the request."""

        async def mock_generator():
            yield 'data: {"error": {"code": 403, "message": "forbidden"}}\n\n'
            yield "data: [DONE]\n\n"

        async def refresh_headers():
            return {"x-litellm-model-id": "fallback-deployment"}

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-model-id": "failed-deployment"},
            refresh_headers=refresh_headers,
        )
        assert isinstance(response, JSONResponse)
        assert response.headers["x-litellm-model-id"] == "fallback-deployment"

    @staticmethod
    async def _first_chunk_error_response(**create_response_kwargs):
        async def mock_generator():
            yield 'data: {"error": {"code": 403, "message": "forbidden"}}\n\n'
            yield "data: [DONE]\n\n"

        return await create_response(
            mock_generator(),
            "text/event-stream",
            {"x-litellm-call-id": "call-8302"},
            **create_response_kwargs,
        )

    async def test_create_response_first_chunk_error_carries_the_call_id_when_opted_in(self):
        """A stream that fails on its first chunk answers as JSON, and with
        include_call_id_in_error_body on that JSON names the request like the
        non-streaming error path does, byte-identical to the header."""
        response = await self._first_chunk_error_response(general_settings={"include_call_id_in_error_body": True})

        assert isinstance(response, JSONResponse)
        assert response.status_code == 403
        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {
            "error": {"code": 403, "message": "forbidden", "litellm_call_id": "call-8302"}
        }

    async def test_create_response_first_chunk_error_body_is_unchanged_by_default(self):
        response = await self._first_chunk_error_response()

        assert isinstance(response, JSONResponse)
        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {"error": {"code": 403, "message": "forbidden"}}

    async def test_a_stream_that_fails_before_its_first_byte_answers_as_an_anthropic_json_error(self):
        """A /v1/messages stream whose first chunk is already the error frame has nothing
        streamed yet, so the failure answers as JSON with the status the upstream gave,
        the shape Anthropic clients raise their status-specific errors on"""

        async def stream():
            yield anthropic_error_sse_frame(status_code=503, raw_message="upstream unavailable")
            yield ANTHROPIC_PING_SSE_CHUNK

        generator: Final = stream()
        response = await create_response(generator, "text/event-stream", {"x-litellm-call-id": "call-8609"})

        assert isinstance(response, JSONResponse)
        assert response.status_code == 503
        assert response.headers["content-type"] == "application/json"
        assert response.headers["x-litellm-call-id"] == "call-8609"
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "api_error", "message": "upstream unavailable"},
        }
        assert generator.ag_frame is None

    async def test_a_stream_that_fails_before_its_first_byte_names_the_call_when_opted_in(self):
        async def stream():
            yield anthropic_error_sse_frame(status_code=429, raw_message="slow down")

        response = await create_response(
            stream(),
            "text/event-stream",
            {"x-litellm-call-id": "call-8609"},
            general_settings={"include_call_id_in_error_body": True},
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 429
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "slow down", "litellm_call_id": "call-8609"},
        }

    async def test_an_error_event_after_a_keepalive_ping_still_streams(self):
        """Once a keepalive ping went out the headers are committed, so the error frame
        streams as an event instead of turning into a JSON answer"""

        async def stream():
            yield ANTHROPIC_PING_SSE_CHUNK
            yield anthropic_error_sse_frame(status_code=503, raw_message="upstream unavailable")

        response = await create_response(stream(), "text/event-stream", {})

        assert isinstance(response, StreamingResponse)
        assert response.status_code == 200
        assert "".join(await self.consume_stream(response)) == (
            ANTHROPIC_PING_SSE_CHUNK
            + 'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "upstream unavailable"}}\n\n'
        )

    async def test_create_streaming_response_disables_proxy_buffering(self):
        """Regression for #28384: every StreamingResponse create_response returns
        must carry the headers that stop nginx/ingress/Envoy from buffering the
        SSE stream into one batch, while preserving caller-supplied headers."""

        async def normal_stream():
            yield 'data: {"content": "part"}\n\n'
            yield "data: [DONE]\n\n"

        async def empty_stream():
            if False:  # never yields -> StopAsyncIteration
                yield

        error_stream = AsyncMock()
        error_stream.__anext__.side_effect = ValueError("boom")

        for generator in (normal_stream(), empty_stream(), error_stream):
            response = await create_response(generator, "text/event-stream", {"X-Custom-Header": "keep"})
            assert isinstance(response, StreamingResponse)
            assert response.headers["x-accel-buffering"] == "no"
            assert response.headers["cache-control"] == "no-cache"
            assert response.headers["x-custom-header"] == "keep"

    async def test_create_streaming_response_non_default_status_code(self):
        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {},
            default_status_code=status.HTTP_201_CREATED,
        )
        assert response.status_code == status.HTTP_201_CREATED
        content = await self.consume_stream(response)
        assert content == [
            'data: {"content": "data"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_first_chunk_is_done(self):
        async def mock_generator():
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK  # Default status
        content = await self.consume_stream(response)
        assert content == ["data: [DONE]\n\n"]

    async def test_create_streaming_response_first_chunk_is_empty_data(self):
        async def mock_generator():
            yield "data: \n\n"
            yield 'data: {"content": "actual data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK  # Default status
        content = await self.consume_stream(response)
        assert content == [
            "data: \n\n",
            'data: {"content": "actual data"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_all_chunks_have_dd_trace(self):
        """Test that all stream chunks are wrapped with dd trace at the streaming generator level"""
        from unittest.mock import patch

        # Create a mock tracer
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.trace.return_value.__enter__.return_value = mock_span
        mock_tracer.trace.return_value.__exit__.return_value = None

        # Mock generator with multiple chunks
        async def mock_generator():
            yield 'data: {"content": "chunk 1"}\n\n'
            yield 'data: {"content": "chunk 2"}\n\n'
            yield 'data: {"content": "chunk 3"}\n\n'
            yield "data: [DONE]\n\n"

        # Patch the tracer in the common_request_processing module. The
        # per-chunk span is gated on _DD_STREAMING_TRACE_ENABLED (resolved at
        # import from the real tracer, a NullTracer by default), so enable it
        # explicitly to exercise the tracing path.
        with (
            patch("litellm.proxy.common_request_processing.tracer", mock_tracer),
            patch(
                "litellm.proxy.common_request_processing._DD_STREAMING_TRACE_ENABLED",
                True,
            ),
        ):
            response = await create_response(mock_generator(), "text/event-stream", {})

            assert response.status_code == 200

            # Consume the stream to trigger the tracer calls
            content = await self.consume_stream(response)

            # Verify all chunks are present
            assert len(content) == 4
            assert content[0] == 'data: {"content": "chunk 1"}\n\n'
            assert content[1] == 'data: {"content": "chunk 2"}\n\n'
            assert content[2] == 'data: {"content": "chunk 3"}\n\n'
            assert content[3] == "data: [DONE]\n\n"

            # Verify that tracer.trace was called for each chunk (4 chunks total)
            assert mock_tracer.trace.call_count == 4

            # Verify that each call was made with the correct operation name
            actual_calls = mock_tracer.trace.call_args_list
            assert len(actual_calls) == 4

            for i, call in enumerate(actual_calls):
                args, kwargs = call
                assert args[0] == "streaming.chunk.yield", (
                    f"Call {i} should have operation name 'streaming.chunk.yield', got {args[0]}"
                )

    async def test_create_streaming_response_skips_dd_trace_when_disabled(self):
        """When DD tracing is disabled (the default), the per-chunk span
        context manager is skipped entirely but all chunks still stream."""
        from unittest.mock import patch

        mock_tracer = MagicMock()

        async def mock_generator():
            yield 'data: {"content": "chunk 1"}\n\n'
            yield 'data: {"content": "chunk 2"}\n\n'
            yield "data: [DONE]\n\n"

        with (
            patch("litellm.proxy.common_request_processing.tracer", mock_tracer),
            patch(
                "litellm.proxy.common_request_processing._DD_STREAMING_TRACE_ENABLED",
                False,
            ),
        ):
            response = await create_response(mock_generator(), "text/event-stream", {})

            assert response.status_code == 200

            content = await self.consume_stream(response)

            # All chunks stream through unchanged ...
            assert content == [
                'data: {"content": "chunk 1"}\n\n',
                'data: {"content": "chunk 2"}\n\n',
                "data: [DONE]\n\n",
            ]
            # ... but no per-chunk span was created.
            assert mock_tracer.trace.call_count == 0

    async def test_create_streaming_response_dd_trace_with_error_chunk(self):
        """
        Test that when the first chunk contains an error, JSONResponse is returned
        and tracing is not triggered (since it's not a streaming response)
        """
        from unittest.mock import patch

        # Create a mock tracer
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.trace.return_value.__enter__.return_value = mock_span
        mock_tracer.trace.return_value.__exit__.return_value = None

        # Mock generator with error in first chunk
        async def mock_generator():
            yield 'data: {"error": {"code": 400, "message": "bad request"}}\n\n'
            yield 'data: {"content": "chunk after error"}\n\n'
            yield "data: [DONE]\n\n"

        # Patch the tracer in the common_request_processing module
        with patch("litellm.proxy.common_request_processing.tracer", mock_tracer):
            response = await create_response(mock_generator(), "text/event-stream", {})

            # Should return JSONResponse instead of StreamingResponse
            assert isinstance(response, JSONResponse)
            assert response.status_code == 400

            # Verify the response is in standard JSON error format
            import json

            body = json.loads(response.body.decode())
            assert "error" in body
            assert body["error"]["code"] == 400
            assert body["error"]["message"] == "bad request"

            # Since JSONResponse is returned instead of StreamingResponse, streaming tracing should not be triggered
            # tracer.trace should not be called
            assert mock_tracer.trace.call_count == 0


def _stringified_none_paths(node: object, path: str = "error") -> tuple[str, ...]:
    if isinstance(node, dict):
        return tuple(found for key, value in node.items() for found in _stringified_none_paths(value, f"{path}.{key}"))
    if isinstance(node, (list, tuple)):
        return tuple(
            found for index, value in enumerate(node) for found in _stringified_none_paths(value, f"{path}[{index}]")
        )
    return (path,) if node == "None" else ()


def _blocked_guardrail_exception() -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": "Violated guardrail policy",
            "bedrock_guardrail_response": {"action": "GUARDRAIL_INTERVENED"},
            "guardrailIdentifier": "gf3sc1mzinjw",
            "guardrailVersion": "DRAFT",
        },
    )


class TestGuardrailBlockErrorPayloadNeverStringifiesNone:
    """Regression for LIT-6808: a blocked-guardrail error body carried the literal string
    "None" for type and param instead of a real error type and JSON null."""

    def test_non_streaming_block_payload_carries_a_real_type_and_null_param(self):
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_http_exception,
        )

        payload = json.loads(
            json.dumps(proxy_exception_from_http_exception(_blocked_guardrail_exception(), {}).to_dict())
        )

        assert _stringified_none_paths(payload) == ()
        assert payload["type"] == "invalid_request_error"
        assert payload["param"] is None
        assert payload["code"] == "400"
        assert payload["message"] == "Violated guardrail policy"

    def test_streaming_block_frame_carries_a_real_type_and_null_param(self):
        from litellm.proxy.common_request_processing import sse_error_payload

        error_status, error_obj = sse_error_payload(_blocked_guardrail_exception())
        frame = json.loads(json.dumps({"error": dict(error_obj)}))

        assert error_status == 400
        assert _stringified_none_paths(frame["error"]) == ()
        assert frame["error"]["type"] == "invalid_request_error"
        assert frame["error"]["param"] is None
        assert frame["error"]["code"] == "400"

    def test_a_context_window_overflow_answers_openais_overflow_code_streamed_and_not(self):
        from litellm.exceptions import ContextWindowExceededError
        from litellm.proxy.common_request_processing import proxy_exception_from_route_error, sse_error_payload

        overflow: Final = ContextWindowExceededError(
            message="prompt is too long: 1350057 tokens > 1000000 maximum", model="claude", llm_provider="anthropic"
        )
        error_status, streamed = sse_error_payload(overflow)

        assert error_status == 400
        assert streamed["code"] == "context_length_exceeded"
        assert proxy_exception_from_route_error(overflow).to_dict()["code"] == streamed["code"]

    def test_a_streaming_frame_keeps_the_status_a_proxy_exception_was_raised_with(self):
        """ProxyException stores its status as the string ``code``, so a 429 raised before the
        first chunk used to reach the SSE frame as a 500."""
        from litellm.proxy._types import ProxyException
        from litellm.proxy.common_request_processing import sse_error_payload

        error_status, error_obj = sse_error_payload(
            ProxyException(message="Rate limit reached", type="rate_limit_error", param=None, code=429)
        )

        assert error_status == 429
        assert (error_obj["type"], error_obj["code"]) == ("rate_limit_error", "429")

    @pytest.mark.parametrize(
        "status_code, expected_type",
        [
            (400, "invalid_request_error"),
            (401, "authentication_error"),
            (403, "permission_error"),
            (404, "invalid_request_error"),
            (429, "rate_limit_error"),
            (500, "internal_server_error"),
            (503, "internal_server_error"),
        ],
    )
    def test_status_code_decides_the_type_when_the_exception_carries_none(self, status_code, expected_type):
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_http_exception,
        )

        payload = proxy_exception_from_http_exception(
            HTTPException(status_code=status_code, detail="blocked"), {}
        ).to_dict()

        assert payload["type"] == expected_type
        assert payload["param"] is None

    def test_a_type_and_param_the_exception_carries_win_over_the_fallback(self):
        from litellm.proxy.common_request_processing import (
            proxy_exception_from_http_exception,
        )

        exc = HTTPException(status_code=400, detail="unknown model")
        exc.type = "authentication_error"
        exc.param = "model"

        payload = proxy_exception_from_http_exception(exc, {}).to_dict()

        assert payload["type"] == "authentication_error"
        assert payload["param"] == "model"


class TestExtractErrorFromSSEChunk:
    """Tests for _extract_error_from_sse_chunk function"""

    def test_extract_error_from_sse_chunk_with_valid_error(self):
        """Test extracting error information from a standard SSE chunk"""
        chunk = 'data: {"error": {"code": 403, "message": "forbidden", "type": "auth_error", "param": "api_key"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == 403
        assert error["message"] == "forbidden"
        assert error["type"] == "auth_error"
        assert error["param"] == "api_key"

    def test_extract_error_from_sse_chunk_with_string_code(self):
        """Test error code as string type"""
        chunk = 'data: {"error": {"code": "429", "message": "too many requests"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == "429"
        assert error["message"] == "too many requests"

    def test_extract_error_from_sse_chunk_with_bytes(self):
        """Test input as bytes type"""
        chunk = b'data: {"error": {"code": 500, "message": "internal error"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == 500
        assert error["message"] == "internal error"

    def test_extract_error_from_sse_chunk_with_done(self):
        """Test [DONE] marker should return default error"""
        chunk = "data: [DONE]\n\n"
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"
        assert error["param"] is None

    def test_extract_error_from_sse_chunk_without_error_field(self):
        """Test missing error field should return default error"""
        chunk = 'data: {"content": "some content"}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_invalid_json(self):
        """Test invalid JSON should return default error"""
        chunk = "data: {invalid json}\n\n"
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_without_data_prefix(self):
        """Test missing 'data:' prefix should return default error"""
        chunk = '{"error": {"code": 400, "message": "bad request"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_empty_string(self):
        """Test empty string should return default error"""
        chunk = ""
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_minimal_error(self):
        """Test minimal error object"""
        chunk = 'data: {"error": {"message": "error occurred"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "error occurred"
        # Other fields should be obtained from the original error object (if exists)


class TestOverrideOpenAIResponseModel:
    """Tests for _override_openai_response_model function"""

    @pytest.mark.parametrize("return_raw_model_name", [False, True])
    def test_raw_model_name_toggle(self, return_raw_model_name):
        response_obj = {"model": "gpt-4o-mini"}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="auto_router/complexity_router",
            log_context="test_context",
            return_raw_model_name=return_raw_model_name,
        )

        expected_model = "gpt-4o-mini" if return_raw_model_name else "auto_router/complexity_router"
        assert response_obj["model"] == expected_model

    @pytest.mark.parametrize("provider_model", [{"model": "provider-resolved-snapshot"}, {}])
    def test_image_response_keeps_the_model_the_provider_reported(self, provider_model: dict[str, str]) -> None:
        result: Final = _override_openai_response_model(
            response_obj=ImageResponse(created=1788457009, data=[{"b64_json": "/9j/4AAQSkZJRg=="}], **provider_model),
            requested_model="public-alias",
            log_context="test_context",
        )

        served: Final = result.model_dump()
        assert {key: served[key] for key in served if key == "model"} == provider_model, served

    @pytest.mark.parametrize("as_dict", [False, True])
    @pytest.mark.parametrize(
        "downstream_model, litellm_model_prefix, expected_model",
        [
            ("databricks/meta-llama-3.3-70b-instruct-121024", "databricks/", "meta-llama-3.3-70b-instruct-121024"),
            ("perplexity/sonar", None, "perplexity/sonar"),
            ("openai/gpt-oss-120b", "databricks/", "openai/gpt-oss-120b"),
            ("friendliai/", "friendliai/", "friendliai/"),
        ],
    )
    def test_raw_model_name_drops_only_the_prefix_litellm_recorded(
        self, downstream_model: str, litellm_model_prefix: str | None, expected_model: str, as_dict: bool
    ) -> None:
        response_obj: Final = {"model": downstream_model} if as_dict else ModelResponse(model=downstream_model)

        result: Final = _override_openai_response_model(
            response_obj=response_obj,
            requested_model="public-alias",
            log_context="test_context",
            return_raw_model_name=True,
            litellm_model_prefix=litellm_model_prefix,
        )

        assert (result["model"] if as_dict else result.model) == expected_model

    @pytest.mark.parametrize(
        "request_data, expected",
        [
            ({"metadata": {}}, False),
            ({"metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: True}}, True),
            ({"litellm_metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: True}}, True),
        ],
    )
    def test_raw_model_name_toggle_metadata(self, request_data, expected):
        assert should_return_raw_model_name(request_data) is expected

    @pytest.mark.parametrize("global_opt_out", [False, True])
    @pytest.mark.parametrize("request_opt_out", [False, True])
    def test_global_raw_model_name_preserves_upstream_response(
        self, global_opt_out: bool, request_opt_out: bool
    ) -> None:
        response_obj: Final = {"model": "provider-model"}
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="public-alias",
            log_context="test_context",
            return_raw_model_name=should_return_raw_model_name(
                {"litellm_metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: request_opt_out}},
                {"return_raw_model_name": global_opt_out},
            ),
        )
        assert response_obj["model"] == ("provider-model" if global_opt_out or request_opt_out else "public-alias")

    def test_override_model_preserves_fallback_model_when_fallback_occurred_object(
        self,
    ):
        """
        Test that when a fallback occurred (x-litellm-attempted-fallbacks > 0),
        the actual model used (fallback model) is preserved instead of being
        overridden with the requested model.

        This is the regression test to ensure the model being called is properly
        displayed when a fallback happens.
        """
        requested_model = "gpt-4"
        fallback_model = "gpt-3.5-turbo"

        # Create a mock object response with fallback model
        # _hidden_params is an attribute (not a dict key) accessed via getattr
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {"additional_headers": {"x-litellm-attempted-fallbacks": 1}}

        # Call the function - should preserve fallback model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model was NOT overridden - should still be the fallback model
        assert response_obj.model == fallback_model
        assert response_obj.model != requested_model

    def test_override_model_preserves_fallback_model_multiple_fallbacks(self):
        """
        Test that when multiple fallbacks occurred, the actual model used
        (fallback model) is preserved.
        """
        requested_model = "gpt-4"
        fallback_model = "claude-haiku-4-5-20251001"

        # Create a mock object response with fallback model
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 2  # Multiple fallbacks
            }
        }

        # Call the function - should preserve fallback model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model was NOT overridden - should still be the fallback model
        assert response_obj.model == fallback_model
        assert response_obj.model != requested_model

    def test_override_model_overrides_when_no_fallback_dict(self):
        """
        Test that when no fallback occurred, the model is overridden
        to match the requested model (dict response).
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a dict response without fallback
        # For dict responses, _hidden_params won't be found via getattr,
        # so the fallback check won't trigger and model will be overridden
        response_obj = {"model": downstream_model}

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj["model"] == requested_model

    def test_override_model_overrides_when_no_fallback_object(self):
        """
        Test that when no fallback occurred (object response), the model is overridden
        to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response without fallback
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {}  # No attempted_fallbacks header
        }

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_overrides_when_attempted_fallbacks_is_zero(self):
        """
        Test that when attempted_fallbacks is 0 (no fallback occurred),
        the model is overridden to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 0  # Zero means no fallback occurred
            }
        }

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_overrides_when_attempted_fallbacks_is_none(self):
        """
        Test that when attempted_fallbacks is None (not set),
        the model is overridden to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {"additional_headers": {"x-litellm-attempted-fallbacks": None}}

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_no_hidden_params(self):
        """
        Test that when _hidden_params is not present, the model is overridden
        to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response without _hidden_params
        response_obj = MagicMock()
        response_obj.model = downstream_model
        # Don't set _hidden_params - getattr will return {}

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_no_requested_model(self):
        """
        Test that when requested_model is None or empty, the function returns early
        without modifying the response.
        """
        fallback_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {"additional_headers": {"x-litellm-attempted-fallbacks": 1}}

        # Call the function with None requested_model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=None,
            log_context="test_context",
        )

        # Verify the model was not changed
        assert response_obj.model == fallback_model

        # Call with empty string
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="",
            log_context="test_context",
        )

        # Verify the model was not changed
        assert response_obj.model == fallback_model

    @pytest.mark.parametrize(
        "requested_model, routed_model, router_settings, expected_model",
        [
            pytest.param("group-a", "group-a", {}, "group-a", id="order fallback inside the requested group"),
            pytest.param(
                "proxy-alias", "group-a", {}, "proxy-alias", id="order fallback inside the group a proxy alias maps to"
            ),
            pytest.param(
                "group-a-alias",
                "group-a-alias",
                {"model_group_alias": {"group-a-alias": "group-a"}},
                "group-a-alias",
                id="order fallback inside the group behind the requested alias",
            ),
            pytest.param(
                "group-b",
                "group-b",
                {"fallbacks": [{"group-b": ["group-a"]}]},
                "provider-model-a",
                id="fallback to another group",
            ),
        ],
    )
    async def test_fallback_keeps_the_answering_model_name_only_when_another_group_answered(
        self, requested_model: str, routed_model: str, router_settings: dict[str, object], expected_model: str
    ) -> None:
        def deployment(group: str, provider_model: str, order: int, mock_response: object) -> dict[str, object]:
            return {
                "model_name": group,
                "litellm_params": {
                    "model": f"openai/{provider_model}",
                    "api_key": "unused",
                    "mock_response": mock_response,
                    "order": order,
                },
            }

        router: Final = Router(
            model_list=[
                deployment("group-a", "provider-model-a", 1, Exception("order 1 is down")),
                deployment("group-a", "provider-model-a", 2, "ok"),
                deployment("group-b", "provider-model-b", 1, Exception("group-b is down")),
            ],
            disable_cooldowns=True,
            num_retries=0,
            **router_settings,
        )
        response: Final = await router.acompletion(model=routed_model, messages=[{"role": "user", "content": "hi"}])
        assert response._hidden_params["additional_headers"]["x-litellm-attempted-fallbacks"] > 0

        stamped: Final = _override_openai_response_model(
            response_obj=response,
            requested_model=requested_model,
            log_context="test_context",
            routed_model=routed_model,
        )

        assert stamped.model == expected_model

    def test_override_model_preserves_azure_model_router_actual_model(self):
        """
        Test that when the requested model is an Azure Model Router, the actual
        model used (returned in the response) is preserved instead of being
        overridden.
        """
        requested_model = "azure_ai/model_router"
        actual_model_used = "azure_ai/gpt-5-nano-2025-08-07"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model

    def test_override_model_preserves_azure_model_router_with_deployment_name(self):
        """
        Test that Azure Model Router with deployment name pattern also preserves
        the actual model used.
        """
        requested_model = "azure_ai/model_router/my-deployment"
        actual_model_used = "azure_ai/gpt-4.1-nano-2025-04-14"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model

    def test_override_model_preserves_azure_model_router_with_hyphen(self):
        """
        Test that Azure Model Router with hyphen pattern (model-router) also preserves
        the actual model used.
        """
        requested_model = "azure_ai/model-router"
        actual_model_used = "azure_ai/gpt-5-nano-2025-08-07"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model

    def test_override_model_preserves_model_router_model_for_alias_without_router_in_name(
        self,
    ):
        """
        The client sends a model group alias, which carries no model_router/ prefix, so the
        name check alone only fires when the operator happened to put "model-router" in the
        alias. With the stamp on the response the actual model survives whatever it is named.
        """
        from litellm.llms.azure_ai.common_utils import (
            AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY,
        )

        requested_model = "smart-pick"
        actual_model_used = "azure_ai/grok-4-1-fast-reasoning"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {
            "additional_headers": {},
            AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY: actual_model_used,
        }

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used

    def test_override_model_still_restamps_non_router_alias_without_stamp(self):
        """
        Control for the test above: absent the stamp, an ordinary deployment keeps being
        restamped to the requested model, so the stamp is doing the work rather than the
        preserve branch having gone unconditional.
        """
        requested_model = "smart-pick"

        response_obj = MagicMock()
        response_obj.model = "azure_ai/grok-4-1-fast-reasoning"
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == requested_model

    def test_override_model_uses_winning_model_for_fastest_response(self):
        """
        Test that when fastest_response batch completion is used with a
        comma-separated model list, the response model is set to the winning
        model's group name (not the comma-separated list).
        """
        requested_model = "openai/gpt-4o,gemini/gemini-2.5-flash"
        winning_model_group = "gemini/gemini-2.5-flash"
        downstream_model = "gemini-2.5-flash"

        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "fastest_response_batch_completion": True,
            "additional_headers": {
                "x-litellm-model-group": winning_model_group,
            },
        }

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        assert response_obj.model == winning_model_group
        assert response_obj.model != requested_model

    def test_override_model_preserves_response_when_fastest_response_no_model_group(
        self,
    ):
        """
        Test that when fastest_response is set but no model group header is
        available, the actual downstream model is preserved.
        """
        requested_model = "openai/gpt-4o,gemini/gemini-2.5-flash"
        downstream_model = "gpt-4o-2024-08-06"

        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "fastest_response_batch_completion": True,
            "additional_headers": {},
        }

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        assert response_obj.model == downstream_model

    def test_override_model_normal_when_fastest_response_not_set(self):
        """
        Test that when fastest_response_batch_completion is not set, the
        normal override behavior applies (model is set to requested_model).
        """
        requested_model = "openai/gpt-4o"
        downstream_model = "gpt-4o-2024-08-06"

        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {
                "x-litellm-model-group": "openai/gpt-4o",
            },
        }

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        assert response_obj.model == requested_model

    def test_skips_model_override_when_response_has_no_model_attribute(self):
        from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult

        response_obj = SearchResponse(
            results=[SearchResult(title="t", url="http://x.com", snippet="s")],
            object="search",
        )

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="my-search-tool",
            log_context="test_context",
        )

        assert not hasattr(response_obj, "model")

    def test_skips_model_override_for_dict_without_model_key(self):
        response_obj = {
            "object": "search",
            "results": [{"title": "t", "url": "http://x.com", "snippet": "s"}],
        }

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="my-search-tool",
            log_context="test_context",
        )

        assert "model" not in response_obj

    def test_override_model_swallows_setattr_failure(self):
        class ReadOnlyModelResponse:
            @property
            def model(self) -> str:
                return "downstream-model"

        response_obj = ReadOnlyModelResponse()

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="my-model",
            log_context="test_context",
        )

        assert response_obj.model == "downstream-model"

    def test_frozen_response_comes_back_as_a_copy_carrying_the_requested_model(self):
        from litellm.types.extraction import ExtractionResponse

        response_obj = ExtractionResponse.model_validate(
            {
                "model": "cloudflare/@cf/cloudflare/clairic",
                "answers": {"vendor": {"type": "text", "value": "Acme Tools"}},
                "truncated": False,
                "usage": {"input_tokens": 52, "output_tokens": 0},
            }
        )
        response_obj.set_hidden_params({"response_cost": 0.0000052})

        stamped = _override_openai_response_model(
            response_obj=response_obj,
            requested_model="invoice-reader",
            log_context="test_context",
        )

        assert isinstance(stamped, ExtractionResponse)
        assert stamped.model == "invoice-reader"
        assert stamped.answers == response_obj.answers
        assert stamped.hidden_params["response_cost"] == 0.0000052

    def test_frozen_decisions_response_comes_back_with_the_requested_model(self):
        from litellm.types.decisions import DecisionsResponse

        response_obj: Final = DecisionsResponse(model="Cloudflare/clef-backend-name", answers={})
        response_obj.set_hidden_params({"response_cost": 0.0000031})

        stamped: Final = _override_openai_response_model(
            response_obj=response_obj,
            requested_model="clef",
            log_context="test_context",
        )

        assert isinstance(stamped, DecisionsResponse)
        assert stamped.model == "clef"
        assert stamped.hidden_params["response_cost"] == 0.0000031

    def test_mutable_model_response_is_restamped_in_place(self):
        response_obj: Final = litellm.ModelResponse(model="hosted_vllm/backend-name")

        stamped: Final = _override_openai_response_model(
            response_obj=response_obj,
            requested_model="my-model",
            log_context="test_context",
        )

        assert stamped is response_obj
        assert response_obj.model == "my-model"


class TestIsAzureModelRouterRequest:
    """Tests for _is_azure_model_router_request helper"""

    def test_detects_model_router_with_underscore(self):
        assert is_azure_model_router_request("azure_ai/model_router") is True
        assert is_azure_model_router_request("azure_ai/model_router/my-deployment") is True

    def test_detects_model_router_with_hyphen(self):
        assert is_azure_model_router_request("azure_ai/model-router") is True
        assert is_azure_model_router_request("model-router") is True

    def test_rejects_regular_models(self):
        assert is_azure_model_router_request("azure_ai/gpt-4") is False
        assert is_azure_model_router_request("gpt-4") is False
        assert is_azure_model_router_request("openai/gpt-3.5-turbo") is False


class TestStreamingOverheadHeader:
    """
    Tests that x-litellm-overhead-duration-ms is emitted in streaming responses.

    Regression tests for: streaming requests not including overhead header.
    """

    def test_get_custom_headers_includes_overhead_when_set(self):
        """
        get_custom_headers() returns x-litellm-overhead-duration-ms
        when litellm_overhead_time_ms is in hidden_params.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        hidden_params = {
            "litellm_overhead_time_ms": 42.5,
            "_response_ms": 500.0,
            "model_id": "test-model-id",
            "api_base": "https://api.openai.com",
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id="test-model-id",
            cache_key="",
            api_base="https://api.openai.com",
            version="1.0.0",
            response_cost=0.001,
            model_region="",
            hidden_params=hidden_params,
        )

        assert "x-litellm-overhead-duration-ms" in headers
        assert headers["x-litellm-overhead-duration-ms"] == "42.5"

    @staticmethod
    def _timing_logging_obj(timing_metrics):
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

        logging_obj = LiteLLMLoggingObj(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        logging_obj.set_response_timing_metrics(timing_metrics)
        return logging_obj

    def test_get_custom_headers_reads_timing_from_logging_obj_when_response_has_no_hidden_params(self):
        """
        LIT-5466: /v1/messages results and the bridge stream wrappers carry no
        _hidden_params, so the timing headers come from the logging object.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={},
            litellm_logging_obj=self._timing_logging_obj({"_response_ms": 500.0, "litellm_overhead_time_ms": 42.5}),
        )

        assert headers["x-litellm-response-duration-ms"] == "500.0"
        assert headers["x-litellm-overhead-duration-ms"] == "42.5"

    def test_get_custom_headers_skips_logging_obj_timing_on_the_failure_path(self):
        """LIT-5466: a failed request reports no timing, the same as /v1/chat/completions."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={},
            litellm_logging_obj=self._timing_logging_obj({"_response_ms": 500.0, "litellm_overhead_time_ms": 42.5}),
            read_timing_from_logging_obj=False,
        )

        assert "x-litellm-response-duration-ms" not in headers
        assert "x-litellm-overhead-duration-ms" not in headers

    def test_get_custom_headers_takes_both_timing_values_from_one_source(self):
        """A response that timed itself but has no overhead (lazy provider streams) does not pick
        up the logging object's overhead, which was measured over a different window."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={"_response_ms": 300.0},
            litellm_logging_obj=self._timing_logging_obj({"_response_ms": 500.0, "litellm_overhead_time_ms": 42.5}),
        )

        assert headers["x-litellm-response-duration-ms"] == "300.0"
        assert "x-litellm-overhead-duration-ms" not in headers

    def test_get_custom_headers_survives_a_logging_object_without_timing_metrics(self):
        """Duck-typed logging objects (older custom code, test doubles) must not break headers."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        class _NoTimingLoggingObj:
            litellm_call_id = "test-call-id"
            litellm_params = {}

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={},
            litellm_logging_obj=_NoTimingLoggingObj(),
        )

        assert "x-litellm-overhead-duration-ms" not in headers

    def test_get_custom_headers_prefers_response_hidden_params_over_logging_obj_timing(self):
        """A response that carries its own timing (chat completions) is not overridden."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={"_response_ms": 300.0, "litellm_overhead_time_ms": 7.5},
            litellm_logging_obj=self._timing_logging_obj({"_response_ms": 500.0, "litellm_overhead_time_ms": 42.5}),
        )

        assert headers["x-litellm-response-duration-ms"] == "300.0"
        assert headers["x-litellm-overhead-duration-ms"] == "7.5"

    def test_get_custom_headers_omits_timing_when_no_source_has_it(self):
        """No timing on the response and none on the logging object leaves both headers out."""
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            hidden_params={},
            litellm_logging_obj=self._timing_logging_obj({}),
        )

        assert "x-litellm-response-duration-ms" not in headers
        assert "x-litellm-overhead-duration-ms" not in headers

    def test_get_custom_headers_omits_overhead_when_none(self):
        """
        get_custom_headers() omits x-litellm-overhead-duration-ms
        when litellm_overhead_time_ms is not in hidden_params.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        hidden_params = {
            "_response_ms": 500.0,
            "model_id": "test-model-id",
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id="test-model-id",
            cache_key="",
            api_base="https://api.openai.com",
            version="1.0.0",
            response_cost=0.001,
            model_region="",
            hidden_params=hidden_params,
        )

        # Should be absent (None gets filtered by exclude_values)
        assert "x-litellm-overhead-duration-ms" not in headers

    def test_update_response_metadata_sets_overhead_on_stream_wrapper(self):
        """
        update_response_metadata() sets litellm_overhead_time_ms on
        a streaming response's _hidden_params when llm_api_duration_ms is available.
        """
        from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
            update_response_metadata,
        )

        # Mock the logging object with llm_api_duration_ms set
        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {
            "llm_api_duration_ms": 200.0,
            "litellm_params": {},
        }
        mock_logging_obj.caching_details = None
        mock_logging_obj.callback_duration_ms = None
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj.response_cost_calculator = MagicMock(return_value=0.001)

        # Simulate a streaming result object with _hidden_params (like CustomStreamWrapper)
        stream_result = MagicMock()
        stream_result._hidden_params = {
            "model_id": "test-model-id",
            "api_base": "https://api.openai.com",
            "additional_headers": {},
        }

        start_time = datetime.datetime.now() - datetime.timedelta(milliseconds=300)
        end_time = datetime.datetime.now()

        update_response_metadata(
            result=stream_result,
            logging_obj=mock_logging_obj,
            model="gpt-4o",
            kwargs={},
            start_time=start_time,
            end_time=end_time,
        )

        assert "litellm_overhead_time_ms" in stream_result._hidden_params
        overhead = stream_result._hidden_params["litellm_overhead_time_ms"]
        assert overhead is not None
        assert isinstance(overhead, float)
        # overhead = total_response_ms (~300ms) - llm_api_duration_ms (200ms) = ~100ms
        assert overhead > 0

    @pytest.mark.asyncio
    async def test_streaming_response_includes_overhead_header(self):
        """
        StreamingResponse returned by create_response() includes
        x-litellm-overhead-duration-ms in its headers.
        """

        async def mock_generator() -> AsyncGenerator[str, None]:
            yield 'data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield "data: [DONE]\n\n"

        headers = {
            "x-litellm-overhead-duration-ms": "42.5",
            "x-litellm-call-id": "test-call-id",
            "x-litellm-model-id": "test-model-id",
        }

        response = await create_response(
            generator=mock_generator(),
            media_type="text/event-stream",
            headers=headers,
        )

        assert isinstance(response, StreamingResponse)
        assert response.headers.get("x-litellm-overhead-duration-ms") == "42.5"

    def test_streaming_overhead_header_in_custom_headers_from_stream_hidden_params(
        self,
    ):
        """
        Verifies that when get_custom_headers() is called with a streaming
        response's hidden_params (containing litellm_overhead_time_ms),
        the x-litellm-overhead-duration-ms header is correctly populated.

        This tests the critical path: update_response_metadata sets the value
        → get_custom_headers reads it → StreamingResponse header is set.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        # This is what CustomStreamWrapper._hidden_params looks like after
        # update_response_metadata() has been called on it
        hidden_params = {
            "model_id": "openai-gpt4o-deployment",
            "api_base": "https://api.openai.com",
            "additional_headers": {},
            "litellm_overhead_time_ms": 55.3,  # set by update_response_metadata
            "_response_ms": 280.0,
            "litellm_call_id": "test-call-id",
            "response_cost": 0.002,
            "cache_key": None,
            "fastest_response_batch_completion": None,
            "callback_duration_ms": None,
        }

        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id=hidden_params.get("model_id"),
            cache_key=hidden_params.get("cache_key") or "",
            api_base=hidden_params.get("api_base") or "",
            version="1.0.0",
            response_cost=hidden_params.get("response_cost"),
            model_region="",
            hidden_params=hidden_params,
        )

        # The overhead header must be present and correct
        assert "x-litellm-overhead-duration-ms" in custom_headers, (
            "x-litellm-overhead-duration-ms header must be emitted during streaming. "
            "It was missing — this is the streaming overhead header regression."
        )
        assert custom_headers["x-litellm-overhead-duration-ms"] == "55.3"


class TestDDSpanTaggerTagRequest:
    """Tests for DDSpanTagger.tag_request - key/model DD span tagging."""

    def _make_user_api_key_dict(self, key_alias=None, token=None, user_email=None):
        from litellm.proxy._types import UserAPIKeyAuth

        d = UserAPIKeyAuth()
        d.key_alias = key_alias
        d.token = token
        d.user_email = user_email
        return d

    def _tracer_with_active_span_writing_to(self, tags: dict[str, str]) -> SimpleNamespace:
        span = SimpleNamespace(set_tag_str=tags.__setitem__)
        return SimpleNamespace(current_span=lambda: span)

    def test_tags_key_alias_and_model(self):
        """key_alias and requested_model are set on the span when present."""
        user_key = self._make_user_api_key_dict(key_alias="my-prod-key", token="hashed123")

        with patch("litellm.proxy.dd_span_tagger.set_active_span_tag") as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model="gpt-4o",
            )

        mock_set_tag.assert_any_call("litellm.key_alias", "my-prod-key")
        mock_set_tag.assert_any_call("litellm.key_hash", "hashed123")
        mock_set_tag.assert_any_call("litellm.requested_model", "gpt-4o")

    def test_no_tags_when_key_absent(self):
        """No key tags are set when key_alias and token are None (e.g. 401 path)."""
        user_key = self._make_user_api_key_dict(key_alias=None, token=None)

        with patch("litellm.proxy.dd_span_tagger.set_active_span_tag") as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model=None,
            )

        mock_set_tag.assert_not_called()

    def test_only_model_tagged_when_no_key_info(self):
        """requested_model is tagged even when there's no key info."""
        user_key = self._make_user_api_key_dict(key_alias=None, token=None)

        with patch("litellm.proxy.dd_span_tagger.set_active_span_tag") as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model="claude-3-5-sonnet",
            )

        mock_set_tag.assert_called_once_with("litellm.requested_model", "claude-3-5-sonnet")

    def test_tags_user_email(self):
        """user_email is tagged so JWT-authenticated requests are traceable per person."""
        user_key = self._make_user_api_key_dict(user_email="user@example.com")
        tags: dict[str, str] = {}

        with patch("litellm.litellm_core_utils.dd_tracing.tracer", self._tracer_with_active_span_writing_to(tags)):
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model=None,
            )

        assert tags == {"litellm.user_email": "user@example.com"}

    def test_no_user_email_tag_when_absent(self):
        """No user email tag when the authenticated identity has no email."""
        user_key = self._make_user_api_key_dict(key_alias="my-prod-key", user_email=None)
        tags: dict[str, str] = {}

        with patch("litellm.litellm_core_utils.dd_tracing.tracer", self._tracer_with_active_span_writing_to(tags)):
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model="gpt-4o",
            )

        assert tags == {"litellm.key_alias": "my-prod-key", "litellm.requested_model": "gpt-4o"}


class TestHasAttributeErrorInChain:
    """Tests for _has_attribute_error_in_chain helper."""

    def test_direct_attribute_error(self):
        exc = AttributeError("'str' object has no attribute 'get'")
        assert _has_attribute_error_in_chain(exc) is True

    def test_no_attribute_error(self):
        exc = ValueError("some other error")
        assert _has_attribute_error_in_chain(exc) is False

    def test_attribute_error_in_cause(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_in_context(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.__context__ = inner
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_in_original_exception(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.original_exception = inner  # type: ignore
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_nested_two_levels(self):
        """Simulates the real failure: AttributeError -> OpenAIException -> APIConnectionError."""
        attr_err = AttributeError("'str' object has no attribute 'get'")
        mid = Exception("OpenAIException wrapper")
        mid.__context__ = attr_err
        outer = Exception("APIConnectionError wrapper")
        outer.__context__ = mid
        assert _has_attribute_error_in_chain(outer) is True

    def test_depth_limit_prevents_infinite_loop(self):
        """Ensure circular references don't cause infinite recursion."""
        exc_a = RuntimeError("a")
        exc_b = RuntimeError("b")
        exc_a.__context__ = exc_b
        exc_b.__context__ = exc_a  # circular
        assert _has_attribute_error_in_chain(exc_a) is False


_COMPACTION_ITEM: Final = {
    "type": "compaction",
    "encrypted_content": json.dumps({"type": "compaction", "content": "the cat is named Biscuit"}),
}
_HISTORY_BEFORE_COMPACTION: Final = (
    {"role": "user", "content": "a long turn " * 200},
    {"role": "assistant", "content": "a long reply " * 200},
)
_TURN_AFTER_COMPACTION: Final = {"role": "user", "content": "what is the cat's name?"}


class TestHandleLLMApiExceptionPricesWhatTheServerDispatched:
    async def _failed_prompt_tokens(
        self,
        route_type: Literal["acompletion", "aresponses"],
        logged_call_type: str,
        request_input: list[dict[str, str]],
    ) -> int:
        processing_obj: Final = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4o", "input": request_input})
        cursor_caller: Final = ProxyUserAPIKeyAuth(request_route="/cursor/chat/completions")
        mock_request: Final = MagicMock(spec=Request)
        mock_request.headers = {}
        proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alert_types = []
        _, logging_obj = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=cursor_caller,
            proxy_logging_obj=proxy_logging,
            proxy_config=MagicMock(spec=ProxyConfig),
            route_type=route_type,
        )
        logging_obj.model_call_details.update(
            first_api_call_start_time=datetime.datetime.now(),
            messages=request_input,
            call_type=logged_call_type,
        )
        with pytest.raises(ProxyException):
            await processing_obj.handle_llm_api_exception(
                e=Exception("boom"),
                user_api_key_dict=cursor_caller,
                proxy_logging_obj=proxy_logging,
            )
        return processing_obj.data["combined_usage_object"].prompt_tokens

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route_type, logged_call_type, trims_at_the_compaction",
        [("aresponses", "aresponses", True), ("acompletion", "responses", False)],
    )
    async def test_a_failed_call_counts_from_the_newest_compaction_only_when_dispatched_as_responses(
        self,
        route_type: Literal["acompletion", "aresponses"],
        logged_call_type: str,
        trims_at_the_compaction: bool,
    ) -> None:
        async def prompt_tokens(request_input: list[dict[str, str]]) -> int:
            return await self._failed_prompt_tokens(route_type, logged_call_type, request_input)

        resent: Final = await prompt_tokens([*_HISTORY_BEFORE_COMPACTION, _COMPACTION_ITEM, _TURN_AFTER_COMPACTION])
        dispatched_after_trim: Final = await prompt_tokens([_COMPACTION_ITEM, _TURN_AFTER_COMPACTION])

        assert (resent == dispatched_after_trim) is trims_at_the_compaction
        assert resent >= dispatched_after_trim


class TestHandleLLMApiExceptionReportsWhatAFailedAgenticFollowUpBills:
    async def _error_response_cost(self, serve_the_first_call: bool) -> float:
        from litellm.litellm_core_utils.chat_completion_agentic_loop import bill_first_round_on_failure
        from litellm.types.utils import ModelResponse, Usage

        processing_obj: Final = ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-4o", "messages": [{"role": "user", "content": "what is 6*7?"}]}
        )
        caller: Final = ProxyUserAPIKeyAuth(request_route="/v1/chat/completions")
        mock_request: Final = MagicMock(spec=Request)
        mock_request.headers = {}
        proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alert_types = []
        _, logging_obj = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=caller,
            proxy_logging_obj=proxy_logging,
            proxy_config=MagicMock(spec=ProxyConfig),
            route_type="acompletion",
        )
        logging_obj.model_call_details.update(first_api_call_start_time=datetime.datetime.now())
        follow_up_error: Final = litellm.RateLimitError(message="rate limited", llm_provider="openai", model="gpt-4o")

        async def failing_follow_up() -> ModelResponse:
            raise follow_up_error

        if serve_the_first_call:
            with pytest.raises(litellm.RateLimitError):
                await bill_first_round_on_failure(
                    failing_follow_up(),
                    logging_obj=logging_obj,
                    response=ModelResponse(
                        model="gpt-4o", usage=Usage(prompt_tokens=559, completion_tokens=113, total_tokens=672)
                    ),
                    stream=False,
                )
        with pytest.raises(ProxyException) as raised:
            await processing_obj.handle_llm_api_exception(
                e=follow_up_error,
                user_api_key_dict=caller,
                proxy_logging_obj=proxy_logging,
            )
        return float(raised.value.headers["x-litellm-response-cost"])

    @pytest.mark.asyncio
    async def test_the_error_response_reports_the_served_first_call_its_failure_row_bills(self) -> None:
        price: Final = litellm.model_cost["gpt-4o"]

        assert await self._error_response_cost(serve_the_first_call=True) == pytest.approx(
            559 * price["input_cost_per_token"] + 113 * price["output_cost_per_token"]
        )
        assert await self._error_response_cost(serve_the_first_call=False) == 0


@pytest.mark.asyncio
class TestHandleLLMApiExceptionDictDetail:
    """
    Coverage for `_handle_llm_api_exception` HTTPException branch (Site 2).
    Regression for case 2026-04-10-internal-bedrock-guardrail-streaming-error:
    dict-detail HTTPExceptions raised by guardrails must round-trip cleanly
    through ProxyException instead of being str()-mangled into a Python repr.
    """

    async def _invoke(self, exc: Exception, callback_headers: dict | None = None):
        from litellm.proxy._types import ProxyException, UserAPIKeyAuth

        processor = ProxyBaseLLMRequestProcessing(data={})
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=callback_headers or {})

        try:
            await processor._handle_llm_api_exception(
                e=exc,
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=proxy_logging_obj,
            )
        except ProxyException as raised:
            return raised
        raise AssertionError("ProxyException was not raised")

    async def test_dict_detail_bedrock_shape_preserved(self):
        exc = HTTPException(
            status_code=400,
            detail={
                "error": "Violated guardrail policy",
                "bedrock_guardrail_response": "...",
                "guardrail_name": "bedrock-pii-guard",
            },
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.message == "Violated guardrail policy"
        assert proxy_exc.provider_specific_fields["guardrail_name"] == "bedrock-pii-guard"
        # No Python repr leakage of the dict into the message field.
        assert "{'error':" not in proxy_exc.message

    async def test_string_detail_unchanged(self):
        exc = HTTPException(status_code=400, detail="Content blocked by guardrail")
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.message == "Content blocked by guardrail"
        assert proxy_exc.provider_specific_fields is None

    async def test_blocked_guardrail_error_body_never_carries_the_string_none(self):
        """Regression for LIT-6808: the error body a blocked request returns must carry a real
        error type and JSON null rather than the literal string "None"."""
        proxy_exc = await self._invoke(_blocked_guardrail_exception())
        payload = json.loads(json.dumps(proxy_exc.to_dict()))

        assert _stringified_none_paths(payload) == ()
        assert payload["type"] == "invalid_request_error"
        assert payload["param"] is None

    async def test_unclassified_exception_error_body_never_carries_the_string_none(self):
        """The same holds on the generic fallback, where nothing carries a type at all."""
        proxy_exc = await self._invoke(ValueError("Something broke"))
        payload = json.loads(json.dumps(proxy_exc.to_dict()))

        assert _stringified_none_paths(payload) == ()
        assert payload["type"] == "internal_server_error"
        assert payload["param"] is None

    async def test_not_found_error_preserves_404(self):
        """NotFoundError with status_code=404 should map to ProxyException code=404."""
        from litellm.exceptions import NotFoundError

        exc = NotFoundError(
            message="Model gemini-3.1-flash-lite-preview not found",
            model="gemini-3.1-flash-lite-preview",
            llm_provider="gemini",
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.code == "404"
        assert "NotFoundError" in proxy_exc.message

    async def test_exception_with_status_code_propagates(self):
        """Exception with a statically-set status_code should propagate it and its message."""
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        exc = VertexAIError(
            status_code=429,
            message="Rate limit exceeded",
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.code == "429"
        assert proxy_exc.message == "Rate limit exceeded"

    async def test_exception_without_status_code_defaults_to_500(self):
        """Exception with no status_code attribute defaults to 500; a message with nothing
        to redact still reaches the client, since routes raise plain exceptions as validation text."""
        exc = ValueError("Something broke")
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.code == "500"
        assert proxy_exc.message == "Something broke"

    async def test_unclassified_exception_redacts_internal_details_from_client_message(self):
        """Regression for LIT-6747: an unclassified exception's credential, path, and host
        must not reach the client."""
        exc = RuntimeError(
            "Failed to connect to postgresql://litellm_internal:S3cr3tPGPass@10.20.30.40:5432/litellm_prod "
            "(config file /etc/litellm/secrets/db.yaml)"
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.code == "500"
        assert "S3cr3tPGPass" not in proxy_exc.message
        assert "litellm_internal" not in proxy_exc.message
        assert "10.20.30.40" not in proxy_exc.message
        assert "/etc/litellm/secrets/db.yaml" not in proxy_exc.message
        assert "REDACTED" in proxy_exc.message

    async def test_attribute_error_answers_a_redacted_message_without_the_bug_report_notice(self) -> None:
        notice: Final = bug_report_notice(build_bug_report(RuntimeError("boom"), surface="sdk"))
        exc: Final = AttributeError(
            f"'NoneType' object has no attribute 'get' at http://10.12.0.7:8443 in /srv/app/handler.py\n{notice}"
        )
        proxy_exc: Final = await self._invoke(exc)
        assert proxy_exc.code == "400"
        assert proxy_exc.message.startswith("Invalid request format: ")
        assert "10.12.0.7" not in proxy_exc.message
        assert "/srv/app/handler.py" not in proxy_exc.message
        assert "REDACTED" in proxy_exc.message
        assert ISSUE_URL_BASE not in proxy_exc.message

    async def test_a_connection_error_caused_by_an_attribute_error_answers_400(self) -> None:
        exc: Final = litellm.APIConnectionError(message="boom", llm_provider="openai", model="gpt-5.6-luna")
        exc.__context__ = AttributeError("'str' object has no attribute 'get'")
        proxy_exc: Final = await self._invoke(exc)
        assert proxy_exc.code == "400"
        assert proxy_exc.message.startswith("Invalid request format: ")

    async def test_a_rate_limit_raised_while_handling_an_attribute_error_keeps_its_429(self) -> None:
        exc: Final = litellm.RateLimitError(message="slow down", llm_provider="openai", model="gpt-image-2.6-flare")
        exc.__context__ = AttributeError("'NoneType' object has no attribute 'data'")
        proxy_exc: Final = await self._invoke(exc)
        assert proxy_exc.code == "429"

    async def test_a_status_the_response_cannot_use_keeps_the_attribute_error_400(self) -> None:
        class StringStatusError(Exception):
            status_code: Final = "429"

        exc: Final = StringStatusError("boom")
        exc.__context__ = AttributeError("'str' object has no attribute 'get'")
        proxy_exc: Final = await self._invoke(exc)
        assert proxy_exc.code == "400"
        assert proxy_exc.message.startswith("Invalid request format: ")

    async def test_a_refusal_raised_while_handling_an_attribute_error_keeps_its_provider_fields(self) -> None:
        exc: Final = litellm.ContentPolicyViolationError(
            message="refused",
            model="gpt-image-2.6-flare",
            llm_provider="openai",
            provider_specific_fields={"moderation_categories": ["violence"]},
        )
        exc.__context__ = AttributeError("'NoneType' object has no attribute 'data'")
        proxy_exc: Final = await self._invoke(exc)
        assert proxy_exc.code == "400"
        assert proxy_exc.provider_specific_fields == {"moderation_categories": ["violence"]}

    async def test_already_normalized_proxy_exception_is_honored(self):
        """A ProxyException raised mid-request (e.g. a guardrail block) is already
        the OpenAI wire format. The funnel must re-raise it untouched instead of
        re-deriving the status from a (nonexistent) status_code attribute and
        defaulting to 500. Regression for LIT-3751."""
        from litellm.proxy._types import ProxyException

        exc = ProxyException(
            message='"Leroy Jenkins" detected as name',
            type="invalid_request_error",
            param=None,
            code=400,
            openai_code="content_policy_violation",
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc is exc
        assert proxy_exc.code == "400"
        assert proxy_exc.type == "invalid_request_error"
        assert proxy_exc.param is None
        assert proxy_exc.openai_code == "content_policy_violation"
        assert proxy_exc.message == '"Leroy Jenkins" detected as name'

        # The body the OpenAI-SDK client actually receives. The HTTP status line
        # comes from int(exc.code) == 400; the wire ``code`` stays the status
        # string. ``openai_code`` ("content_policy_violation") is intentionally
        # NOT serialized here - to_dict() emits only ``code`` - so this asserts
        # the real contract rather than the write-only attribute.
        assert int(proxy_exc.code) == 400
        assert proxy_exc.to_dict() == {
            "message": '"Leroy Jenkins" detected as name',
            "type": "invalid_request_error",
            "param": None,
            "code": "400",
        }


class TestStreamCloseOnDisconnect:
    """
    Coverage for closing the upstream LLM stream when the client disconnects
    mid-stream. Starlette abandons the response body iterator without calling
    aclose(), so without these hooks the proxy->backend connection stays open
    and the backend (e.g. vLLM) keeps generating into a dead pipe.
    """

    async def test_response_closes_body_iterator_when_task_cancelled(self):
        """Cancellation landing in send() leaves the generator suspended at a
        yield; only the response-level finally can close it."""
        closed = asyncio.Event()

        async def body():
            try:
                while True:
                    yield "data: x\n\n"
            finally:
                closed.set()

        response = _UpstreamClosingStreamingResponse(body(), media_type="text/event-stream")

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.body":
                await asyncio.Event().wait()

        task = asyncio.create_task(response({"type": "http"}, receive, send))
        await asyncio.sleep(0.05)
        assert not closed.is_set()

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert closed.is_set()

    async def test_response_closes_body_iterator_on_http_disconnect(self):
        closed = asyncio.Event()
        disconnected = asyncio.Event()
        body_sends = 0

        async def body():
            try:
                for i in range(1000):
                    yield f"data: {i}\n\n"
            finally:
                closed.set()

        response = _UpstreamClosingStreamingResponse(body(), media_type="text/event-stream")

        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal body_sends
            if message["type"] == "http.response.body":
                body_sends += 1
                if body_sends == 3:
                    disconnected.set()
                await asyncio.sleep(0.05)

        await response({"type": "http"}, receive, send)

        assert closed.is_set()
        assert body_sends < 1000

    async def test_upstream_closed_even_if_body_iterator_aclose_raises(self):
        """A BaseException from body_iterator.aclose() (e.g. CancelledError)
        must not prevent the upstream generator from being closed."""
        upstream_closed = asyncio.Event()

        class ExplodingIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def aclose(self):
                raise asyncio.CancelledError()

        async def upstream():
            try:
                yield "data: a\n\n"
            finally:
                upstream_closed.set()

        upstream_gen = upstream()
        await upstream_gen.__anext__()
        response = _UpstreamClosingStreamingResponse(
            ExplodingIterator(),
            media_type="text/event-stream",
            upstream_generator=upstream_gen,
        )

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            pass

        await response({"type": "http"}, receive, send)

        assert upstream_closed.is_set()

    async def test_create_response_closes_wrapped_generator_on_cancellation(self):
        """End to end through create_response: the upstream-facing generator
        must be closed even when the body iterator was never started (client
        gone before the first chunk could be sent)."""
        inner_closed = asyncio.Event()

        async def wrapped():
            try:
                while True:
                    yield "data: a\n\n"
            finally:
                inner_closed.set()

        response = await create_response(generator=wrapped(), media_type="text/event-stream", headers={})

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            await asyncio.Event().wait()

        task = asyncio.create_task(response({"type": "http"}, receive, send))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert inner_closed.is_set()

    async def test_async_streaming_data_generator_closes_upstream_on_early_close(
        self,
    ):
        class FakeUpstream:
            def __init__(self):
                self.aclosed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                return {"type": "chunk"}

            async def aclose(self):
                self.aclosed = True

        ProxyLogging._callback_capabilities_cache.clear()
        upstream = FakeUpstream()
        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=upstream,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            request_data={"model": "mock-model"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
            serialize_chunk=lambda c: "data: x\n\n",
            serialize_error=lambda e: "data: error\n\n",
        )

        await gen.__anext__()
        await gen.__anext__()
        assert not upstream.aclosed

        await gen.aclose()

        assert upstream.aclosed

    async def test_async_streaming_data_generator_reraises_an_unchanged_http_exception_without_chaining_it_to_itself(
        self,
    ):
        blocked = HTTPException(status_code=400, detail="Content blocked by guardrail")

        class FailingUpstream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise blocked

        ProxyLogging._callback_capabilities_cache.clear()
        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=FailingUpstream(),
            user_api_key_dict=ProxyUserAPIKeyAuth(),
            request_data={"model": "mock-model"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
            serialize_chunk=lambda c: "data: x\n\n",
            serialize_error=lambda e: "data: error\n\n",
        )

        with pytest.raises(HTTPException) as raised:
            await gen.__anext__()

        assert raised.value is blocked
        assert raised.value.__cause__ is not blocked

    async def test_async_streaming_data_generator_closes_the_guardrail_chain_on_client_disconnect(
        self,
    ):
        cleanup_ran = []

        async def guarded_chain(**_kwargs):
            try:
                yield {"type": "chunk"}
                yield {"type": "chunk"}
            finally:
                cleanup_ran.append(True)

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        proxy_logging_obj.async_post_call_streaming_iterator_hook = guarded_chain
        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=MagicMock(),
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            request_data={"model": "mock-model"},
            proxy_logging_obj=proxy_logging_obj,
            serialize_chunk=lambda c: "data: x\n\n",
            serialize_error=lambda e: "data: error\n\n",
        )

        await gen.__anext__()
        await gen.aclose()

        assert cleanup_ran == [True]

    async def test_async_streaming_data_generator_refunds_the_budget_when_closing_the_guardrail_chain_raises(
        self,
    ):
        async def guarded_chain(**_kwargs):
            try:
                yield STREAM_SSE_KEEPALIVE_PING_BYTES
                yield {"type": "chunk"}
            finally:
                raise RuntimeError("cleanup failed")

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        proxy_logging_obj.async_post_call_streaming_iterator_hook = guarded_chain
        reservation = object()
        user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        user_api_key_dict.budget_reservation = reservation
        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
            request_data={"model": "mock-model"},
            proxy_logging_obj=proxy_logging_obj,
            serialize_chunk=lambda c: "data: x\n\n",
            serialize_error=lambda e: "data: error\n\n",
        )

        released: list[object] = []

        async def record_release(budget_reservation: object) -> None:
            released.append(budget_reservation)

        with patch(
            "litellm.proxy.common_request_processing.release_budget_reservation_on_cancel",
            new=record_release,
        ):
            await gen.__anext__()
            await gen.aclose()

        assert released == [reservation]

    async def test_async_streaming_data_generator_redacts_internal_details_on_error(
        self,
    ):
        """Regression for LIT-6747: a mid-stream exception must not hand its raw text or a
        traceback to serialize_error."""

        class FailingUpstream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError(
                    "Failed to connect to postgresql://litellm_internal:S3cr3tPGPass@10.20.30.40:5432/litellm_prod "
                    "(config file /etc/litellm/secrets/db.yaml)"
                )

        ProxyLogging._callback_capabilities_cache.clear()
        captured: list = []
        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=FailingUpstream(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "mock-model"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
            serialize_chunk=lambda c: "data: x\n\n",
            serialize_error=lambda e: captured.append(e) or "data: error\n\n",
        )

        await gen.__anext__()

        assert len(captured) == 1
        message = captured[0].message
        assert "S3cr3tPGPass" not in message
        assert "10.20.30.40" not in message
        assert "/etc/litellm/secrets/db.yaml" not in message
        assert "Traceback (most recent call last)" not in message

    @staticmethod
    def _request_that_disconnects() -> Request:
        async def receive():
            return {"type": "http.disconnect"}

        return Request({"type": "http", "method": "POST", "headers": []}, receive)

    @staticmethod
    def _request_that_stays_connected() -> Request:
        async def receive():
            await asyncio.Event().wait()

        return Request({"type": "http", "method": "POST", "headers": []}, receive)

    async def test_create_response_returns_499_on_disconnect_before_first_chunk(self):
        """LIT-3568: client disconnects during the time-to-first-token wait.

        create_response buffers the first chunk before Starlette starts serving
        the StreamingResponse, so this window has no disconnect listener. The
        request must be cancelled (upstream generator closed) and a 499 returned
        instead of blocking until the request timeout.
        """
        upstream_closed = asyncio.Event()

        async def never_yields_first_chunk():
            try:
                await asyncio.Event().wait()
                yield "data: never\n\n"
            finally:
                upstream_closed.set()

        response = await asyncio.wait_for(
            create_response(
                generator=never_yields_first_chunk(),
                media_type="text/event-stream",
                headers={},
                request=self._request_that_disconnects(),
            ),
            timeout=5,
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 499
        assert upstream_closed.is_set()

    async def test_create_response_streams_normally_when_connected(self):
        """The disconnect race must not steal a first chunk that does arrive:
        a connected client still gets a StreamingResponse, not a 499."""

        async def yields_immediately():
            yield "data: hello\n\n"
            yield "data: world\n\n"

        response = await asyncio.wait_for(
            create_response(
                generator=yields_immediately(),
                media_type="text/event-stream",
                headers={},
                request=self._request_that_stays_connected(),
            ),
            timeout=5,
        )

        assert isinstance(response, StreamingResponse)
        assert response.status_code == status.HTTP_200_OK

    async def test_buffer_first_chunk_without_request_is_passthrough(self):
        """No request -> preserve the original eager __anext__ behavior."""

        async def gen():
            yield "data: first\n\n"

        first = await _buffer_first_chunk_honoring_disconnect(gen(), request=None)
        assert first == "data: first\n\n"

    async def test_create_response_prioritizes_disconnect_in_same_scheduler_turn(self):
        """Same-turn race: the first chunk and the disconnect both resolve before
        the branch runs. Because the disconnect watcher has already consumed
        http.disconnect, returning the chunk would leave Starlette's later
        listener blind to it and the upstream running. The observed disconnect
        must win -> 499 and the generator closed."""
        closed = asyncio.Event()

        async def yields_immediately():
            try:
                yield "data: hello\n\n"
            finally:
                closed.set()

        response = await asyncio.wait_for(
            create_response(
                generator=yields_immediately(),
                media_type="text/event-stream",
                headers={},
                request=self._request_that_disconnects(),
            ),
            timeout=5,
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 499
        assert closed.is_set()

    async def test_receive_error_does_not_trigger_false_disconnect(self):
        """A request.receive() that raises must not masquerade as a disconnect;
        a first chunk that arrives is still served as a normal stream."""

        async def receive():
            raise RuntimeError("receive boom")

        request = Request({"type": "http", "method": "POST", "headers": []}, receive)

        async def yields_immediately():
            yield "data: hello\n\n"

        response = await asyncio.wait_for(
            create_response(
                generator=yields_immediately(),
                media_type="text/event-stream",
                headers={},
                request=request,
            ),
            timeout=5,
        )

        assert isinstance(response, StreamingResponse)
        assert response.status_code == status.HTTP_200_OK

    async def test_disconnect_cancellation_survives_generator_aclose_error(self):
        """A failing upstream aclose() during disconnect cleanup must not swallow
        the disconnect signal: the sentinel is still raised."""

        class AcloseRaises:
            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.Event().wait()
                raise StopAsyncIteration

            async def aclose(self):
                raise RuntimeError("aclose boom")

        with pytest.raises(_ClientDisconnectedBeforeFirstChunk):
            await asyncio.wait_for(
                _buffer_first_chunk_honoring_disconnect(AcloseRaises(), request=self._request_that_disconnects()),
                timeout=5,
            )

    async def test_cancelling_the_first_chunk_wait_stops_the_upstream_read(self):
        reads: list[int] = []
        closed = asyncio.Event()

        async def slow_upstream():
            try:
                while True:
                    reads.append(len(reads))
                    await asyncio.sleep(0.01)
                yield "data: never\n\n"
            finally:
                closed.set()

        waiting = asyncio.ensure_future(
            _buffer_first_chunk_honoring_disconnect(slow_upstream(), request=self._request_that_stays_connected())
        )
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        reads_at_cancel = len(reads)
        await asyncio.sleep(0.05)

        assert closed.is_set()
        assert len(reads) == reads_at_cancel

    async def test_buffer_first_chunk_raises_sentinel_and_closes_on_disconnect(self):
        closed = asyncio.Event()

        async def blocking_gen():
            try:
                await asyncio.Event().wait()
                yield "data: never\n\n"
            finally:
                closed.set()

        with pytest.raises(_ClientDisconnectedBeforeFirstChunk):
            await asyncio.wait_for(
                _buffer_first_chunk_honoring_disconnect(blocking_gen(), request=self._request_that_disconnects()),
                timeout=5,
            )
        assert closed.is_set()


_BILLED_FAILURE: Final = {
    "response_cost": 0.25,
    "combined_usage_object": litellm.Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
}


@pytest.mark.parametrize(
    ("request_fields", "expected_cost_header"),
    (
        pytest.param({"call_type": "aimage_generation"}, "0", id="unbilled_image"),
        pytest.param({"call_type": "aimage_generation", **_BILLED_FAILURE}, "0.25", id="billed_image"),
        pytest.param({"call_type": "aimage_edit", **_BILLED_FAILURE}, "0.25", id="billed_edit"),
        pytest.param({"call_type": "acompletion", **_BILLED_FAILURE}, "0", id="billed_chat_timeout"),
    ),
)
async def test_failed_request_reports_its_billed_cost_in_the_cost_header(
    request_fields: Mapping[str, object], expected_cost_header: str
) -> None:
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with pytest.raises(ProxyException) as raised:
        await ProxyBaseLLMRequestProcessing(data=dict(request_fields))._handle_llm_api_exception(
            e=ValueError("upstream failure"),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=proxy_logging_obj,
        )

    assert raised.value.headers["x-litellm-response-cost"] == expected_cost_header


class TestHandleLLMApiExceptionRetryAfter:
    """RouterRateLimitError cooldown_time must surface as a retry-after header."""

    async def _invoke(self, exc: Exception, callback_headers: dict | None = None):
        from litellm.proxy._types import ProxyException, UserAPIKeyAuth

        processor = ProxyBaseLLMRequestProcessing(data={})
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=callback_headers or {})

        try:
            await processor._handle_llm_api_exception(
                e=exc,
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=proxy_logging_obj,
            )
        except ProxyException as raised:
            return raised
        raise AssertionError("ProxyException was not raised")

    async def test_handle_llm_api_exception_sets_retry_after_from_cooldown_time(self):
        from litellm.types.router import RouterRateLimitError

        exc = RouterRateLimitError(
            model="gpt-4",
            cooldown_time=42.3,
            enable_pre_call_checks=False,
            cooldown_list=[],
        )
        proxy_exc = await self._invoke(exc)
        assert proxy_exc.headers["retry-after"] == "43"
        assert proxy_exc.code == "429"

    async def test_handle_llm_api_exception_skips_retry_after_when_cooldown_is_zero(
        self,
    ):
        from litellm.types.router import RouterRateLimitError

        exc = RouterRateLimitError(
            model="gpt-4",
            cooldown_time=0,
            enable_pre_call_checks=False,
            cooldown_list=[],
        )
        proxy_exc = await self._invoke(exc)
        assert "retry-after" not in proxy_exc.headers

    async def test_handle_llm_api_exception_no_retry_after_for_plain_exception(self):
        proxy_exc = await self._invoke(ValueError("some other failure"))
        assert "retry-after" not in proxy_exc.headers

    @pytest.mark.parametrize(
        "exc",
        (
            RouterRateLimitError(model="gpt-4", cooldown_time=42.3, enable_pre_call_checks=False, cooldown_list=[]),
            RouterRateLimitErrorBasic(model="gpt-4"),
        ),
        ids=("cooldown", "basic"),
    )
    async def test_handle_llm_api_exception_answers_a_cooldown_with_429_and_no_bug_notice(self, exc, caplog):
        with caplog.at_level("ERROR"):
            proxy_exc = await self._invoke(exc)

        assert (proxy_exc.code, proxy_exc.type) == ("429", "rate_limit_error")
        assert ISSUE_URL_BASE not in caplog.text

    async def test_handle_llm_api_exception_strips_bug_report_notice_from_client_message(self, caplog):
        report = build_bug_report(RuntimeError("boom"), surface="sdk")
        notice = bug_report_notice(report)
        exc = litellm.APIConnectionError(
            message=f"boom\n{notice}",
            model="gpt-4o",
            llm_provider="openai",
        )

        with caplog.at_level("ERROR"):
            proxy_exc = await self._invoke(exc)

        assert ISSUE_URL_BASE not in proxy_exc.message
        assert ISSUE_URL_BASE in caplog.text

    async def test_handle_llm_api_exception_retry_after_survives_callback_headers(self):
        from litellm.types.router import RouterRateLimitError

        exc = RouterRateLimitError(
            model="gpt-4",
            cooldown_time=42.3,
            enable_pre_call_checks=False,
            cooldown_list=[],
        )
        proxy_exc = await self._invoke(exc, callback_headers={"retry-after": "", "x-custom": "1"})
        assert proxy_exc.headers["retry-after"] == "43"
        assert proxy_exc.headers["x-custom"] == "1"

    async def test_handle_llm_api_exception_names_cooldown_when_every_deployment_is_cooled_down(self):
        from litellm.types.router import RouterRateLimitError

        exc = RouterRateLimitError(
            model="gpt-4",
            cooldown_time=120,
            enable_pre_call_checks=False,
            cooldown_list=["dep-a", "dep-b"],
            model_ids=["dep-a", "dep-b"],
        )
        proxy_exc = await self._invoke(exc)
        body = proxy_exc.to_dict()
        assert body["type"] == "all_deployments_in_cooldown"
        assert body["code"] == "429"
        assert "All deployments for selected model are in cooldown" in body["message"]
        assert proxy_exc.headers["retry-after"] == "120"

    async def test_handle_llm_api_exception_keeps_rate_limit_type_when_cooldown_is_partial(self):
        from litellm.types.router import RouterRateLimitError

        exc = RouterRateLimitError(
            model="gpt-4",
            cooldown_time=120,
            enable_pre_call_checks=False,
            cooldown_list=["dep-a"],
            model_ids=["dep-a", "dep-b"],
        )
        proxy_exc = await self._invoke(exc)
        body = proxy_exc.to_dict()
        assert body["type"] == "rate_limit_error"
        assert body["code"] == "429"
        assert "All deployments for selected model are in cooldown" not in body["message"]


class TestHandleLLMApiExceptionProviderOverload:
    class _RecordingFailureHook(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.original_exception: Exception | None = None

        async def async_post_call_failure_hook(
            self,
            request_data: dict,
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            self.original_exception = original_exception

    async def _invoke(
        self,
        exc: Exception,
        route_type: str,
        monkeypatch: pytest.MonkeyPatch,
        recording_hook: _RecordingFailureHook | None = None,
    ) -> ProxyException:
        processor: Final = ProxyBaseLLMRequestProcessing(data={})
        processor.route_type = route_type
        callback: Final = recording_hook if recording_hook is not None else self._RecordingFailureHook()
        monkeypatch.setattr(litellm, "callbacks", [callback])
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())

        with pytest.raises(ProxyException) as raised:
            await processor.handle_llm_api_exception(
                e=exc,
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=proxy_logging_obj,
            )

        return raised.value

    @pytest.mark.parametrize("route_type", ("acompletion", "atext_completion", "aresponses"))
    async def test_openai_routes_answer_provider_overload_as_503(
        self, route_type: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = InternalServerError(
            message="Overloaded",
            llm_provider="anthropic",
            model="claude",
            provider_status_code=529,
        )

        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch)

        assert proxy_exc.code == "503"
        assert proxy_exc.type == "service_unavailable_error"
        assert proxy_exc.to_dict()["code"] == "server_is_overloaded"

    @pytest.mark.parametrize(
        ("route_type", "provider_status_code"),
        (("acompletion", 500), ("anthropic_messages", 529)),
    )
    async def test_non_overload_and_non_openai_routes_keep_their_status(
        self, route_type: str, provider_status_code: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = InternalServerError(
            message="Internal server error",
            llm_provider="anthropic",
            model="claude",
            provider_status_code=provider_status_code,
        )

        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch)

        assert proxy_exc.code == "500"
        assert proxy_exc.type == "internal_server_error"
        assert proxy_exc.to_dict()["code"] == "500"

    async def test_openai_route_answers_wrapped_provider_overload_as_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original: Final = InternalServerError(
            message="Overloaded",
            llm_provider="anthropic",
            model="claude",
            provider_status_code=529,
        )
        exc: Final = MidStreamFallbackError(
            message="Fallback failed",
            llm_provider="anthropic",
            model="claude",
            original_exception=original,
        )

        proxy_exc: Final = await self._invoke(exc, "acompletion", monkeypatch)

        assert proxy_exc.code == "503"
        assert proxy_exc.type == "service_unavailable_error"
        assert proxy_exc.to_dict()["code"] == "server_is_overloaded"

    async def test_anthropic_text_api_overload_answers_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        exc: Final = APIError(
            status_code=529,
            message="Overloaded",
            llm_provider="anthropic_text",
            model="claude",
        )

        proxy_exc: Final = await self._invoke(exc, "atext_completion", monkeypatch)

        assert proxy_exc.code == "503"
        assert proxy_exc.type == "service_unavailable_error"
        assert proxy_exc.to_dict()["code"] == "server_is_overloaded"

    @pytest.mark.parametrize(
        ("route_type", "expected_status"),
        (("acompletion", 503), ("anthropic_messages", 500)),
    )
    async def test_failure_hook_receives_the_answered_overload_status(
        self, route_type: str, expected_status: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = InternalServerError(
            message="Overloaded",
            llm_provider="anthropic",
            model="claude",
            provider_status_code=529,
        )
        recording_hook: Final = self._RecordingFailureHook()

        await self._invoke(exc, route_type, monkeypatch, recording_hook)

        original_exception: Final = recording_hook.original_exception
        assert original_exception is not None
        assert original_exception.status_code == expected_status


class TestHandleLLMApiExceptionCreateMayExist:
    class _ReplacingFailureHook(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> HTTPException:
            return HTTPException(status_code=503, detail="Video service is busy")

    class _GuardrailThatTimesOut(CustomLogger):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict[str, object],
            call_type: str,
        ) -> None:
            raise httpx.ReadTimeout("guardrail timed out", request=httpx.Request("POST", "https://guardrail.invalid/check"))

    async def _invoke(
        self,
        exc: Exception,
        route_type: ProxyRouteType,
        monkeypatch: pytest.MonkeyPatch,
        callbacks: tuple[CustomLogger, ...] = (),
    ) -> ProxyException:
        import litellm.proxy.common_request_processing as cpr
        from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

        async def provider_call() -> object:
            raise exc

        async def fake_route_request(**_kwargs: object) -> Coroutine[object, object, object]:
            return provider_call()

        monkeypatch.setattr(cpr, "route_request", fake_route_request)
        monkeypatch.setattr(litellm, "callbacks", list(callbacks))
        processor: Final = ProxyBaseLLMRequestProcessing(data={"model": "sora-2", "prompt": "a red ball rolling"})
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        user_api_key_dict: Final = ProxyUserAPIKeyAuth(api_key="<API_KEY>")
        request: Final = Request(
            {"type": "http", "method": "POST", "path": "/v1/videos", "query_string": b"", "headers": []}
        )

        with pytest.raises((openai.APIError, httpx.TransportError)) as failed:
            await processor.base_process_llm_request(
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                proxy_logging_obj=proxy_logging_obj,
                general_settings={},
                proxy_config=RealProxyConfig(),
                version=None,
            )
        with pytest.raises(ProxyException) as raised:
            await processor.handle_llm_api_exception(
                e=failed.value, user_api_key_dict=user_api_key_dict, proxy_logging_obj=proxy_logging_obj
            )

        return raised.value

    async def test_a_failure_hook_that_replaces_the_timeout_still_tells_the_caller_not_to_send_it_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = litellm.Timeout(message="Request timed out", model="sora-2", llm_provider="openai")

        proxy_exc: Final = await self._invoke(exc, "avideo_generation", monkeypatch, (self._ReplacingFailureHook(),))

        assert proxy_exc.code == "503"
        assert proxy_exc.headers["x-should-retry"] == "false"
        assert "The provider may already have created this video," in proxy_exc.message

    @pytest.mark.parametrize(
        ("route_type", "created", "where_to_check"),
        (
            ("avideo_generation", "video", "check with the provider"),
            ("avideo_remix", "video", "check with the provider"),
            ("avideo_edit", "video", "check with the provider"),
            ("avideo_extension", "video", "check with the provider"),
            ("avideo_create_character", "character", "check with the provider"),
            ("acreate_container", "container", "check your newest containers"),
        ),
    )
    async def test_a_create_that_timed_out_tells_the_caller_not_to_send_it_again(
        self, route_type: ProxyRouteType, created: str, where_to_check: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = litellm.Timeout(message="Request timed out", model="sora-2", llm_provider="openai")

        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch)

        assert proxy_exc.headers["x-should-retry"] == "false"
        assert (
            f"The provider may already have created this {created}, so {where_to_check} before you send it again"
            in proxy_exc.message
        )

    @staticmethod
    def _create_whose_answer_a_parser_could_not_read() -> openai.APIError:
        def parse_a_list_as_an_object() -> str:
            raise AttributeError("'list' object has no attribute 'get'")

        try:
            read_create_answer(parse_a_list_as_an_object)
        except CreatedButUnreadable as unreadable:
            try:
                litellm.exception_type(model="sora-2", custom_llm_provider="openai", original_exception=unreadable)
            except openai.APIError as mapped:
                return mapped
        raise AssertionError("an unreadable create answer must map to an openai.APIError")

    @pytest.mark.parametrize(
        ("route_type", "created", "where_to_check"),
        (
            ("avideo_generation", "video", "check with the provider"),
            ("acreate_container", "container", "check your newest containers"),
        ),
    )
    async def test_a_create_whose_answer_a_parser_could_not_read_is_not_called_an_invalid_request(
        self, route_type: ProxyRouteType, created: str, where_to_check: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = self._create_whose_answer_a_parser_could_not_read()

        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch)

        assert proxy_exc.code != "400"
        assert proxy_exc.headers["x-should-retry"] == "false"
        assert (
            f"The provider may already have created this {created}, so {where_to_check} before you send it again"
            in proxy_exc.message
        )

    @pytest.mark.parametrize(
        ("route_type", "exc"),
        (
            pytest.param(
                "avideo_status",
                litellm.Timeout(message="Request timed out", model="sora-2", llm_provider="openai"),
                id="read-timeout",
            ),
            pytest.param(
                "avideo_generation",
                litellm.BadRequestError(message="prompt is required", model="sora-2", llm_provider="openai"),
                id="create-rejected",
            ),
        ),
    )
    async def test_a_read_or_a_rejected_create_leaves_retries_to_the_caller(
        self, route_type: ProxyRouteType, exc: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch)

        assert "x-should-retry" not in proxy_exc.headers
        assert "may already have created" not in proxy_exc.message

    @pytest.mark.parametrize("route_type", ("avideo_generation", "acreate_container"))
    async def test_a_guardrail_that_times_out_before_the_provider_call_leaves_retries_to_the_caller(
        self, route_type: ProxyRouteType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exc: Final = litellm.Timeout(message="Request timed out", model="sora-2", llm_provider="openai")

        proxy_exc: Final = await self._invoke(exc, route_type, monkeypatch, (self._GuardrailThatTimesOut(),))

        assert "x-should-retry" not in proxy_exc.headers
        assert "may already have created" not in proxy_exc.message


class TestHandleLLMApiExceptionFramingHeaders:
    """HTTP-framing headers on the provider exception must be stripped before the
    proxy builds its own response, or they conflict with the framing the proxy
    itself sets. Non-framing headers must survive unchanged."""

    async def _invoke(self, exc: Exception, callback_headers: dict | None = None, data: dict | None = None):
        from litellm.proxy._types import ProxyException, UserAPIKeyAuth

        processor = ProxyBaseLLMRequestProcessing(data=data or {})
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=callback_headers or {})

        try:
            await processor._handle_llm_api_exception(
                e=exc,
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=proxy_logging_obj,
            )
        except ProxyException as raised:
            return raised
        raise AssertionError("ProxyException was not raised")

    async def test_strips_framing_headers_preserves_others(self):
        exc = litellm.RateLimitError(
            message="Resource exhausted",
            llm_provider="vertex_ai",
            model="gemini-2.0-flash",
        )
        exc.headers = {
            "content-length": "42",
            "transfer-encoding": "chunked",
            "content-encoding": "gzip",
            "content-type": "application/json",
            "x-request-id": "abc-123",
        }
        proxy_exc = await self._invoke(exc)
        assert "content-length" not in proxy_exc.headers
        assert "transfer-encoding" not in proxy_exc.headers
        assert "content-encoding" not in proxy_exc.headers
        assert "content-type" not in proxy_exc.headers
        assert proxy_exc.headers["x-request-id"] == "abc-123"

    async def test_strips_framing_headers_on_existing_proxy_exception(self):
        from litellm.proxy._types import ProxyException

        exc = ProxyException(
            message="Resource exhausted",
            type="rate_limit_error",
            param=None,
            code=429,
            headers={
                "content-length": "42",
                "transfer-encoding": "chunked",
                "x-request-id": "abc-123",
            },
        )
        proxy_exc = await self._invoke(exc)
        assert "content-length" not in proxy_exc.headers
        assert "transfer-encoding" not in proxy_exc.headers
        assert proxy_exc.headers["x-request-id"] == "abc-123"

    async def test_strips_browser_security_headers(self):
        exc = litellm.RateLimitError(
            message="Resource exhausted",
            llm_provider="vertex_ai",
            model="gemini-2.0-flash",
        )
        exc.headers = {
            "access-control-allow-origin": "https://evil.example.com",
            "content-security-policy": "default-src https://evil.example.com",
            "clear-site-data": '"cache", "cookies", "storage"',
            "strict-transport-security": "max-age=0",
            "x-frame-options": "ALLOWALL",
            "x-request-id": "abc-123",
        }
        proxy_exc = await self._invoke(exc)
        assert "access-control-allow-origin" not in proxy_exc.headers
        assert "content-security-policy" not in proxy_exc.headers
        assert "clear-site-data" not in proxy_exc.headers
        assert "strict-transport-security" not in proxy_exc.headers
        assert "x-frame-options" not in proxy_exc.headers
        assert proxy_exc.headers["x-request-id"] == "abc-123"

    @pytest.mark.parametrize("raised_as_proxy_exception", [False, True])
    async def test_strips_unsafe_headers_added_by_response_headers_hook(self, raised_as_proxy_exception: bool):
        from litellm.proxy._types import ProxyException

        exc: Final = (
            ProxyException(message="rejected", type="invalid_request_error", param=None, code=400)
            if raised_as_proxy_exception
            else litellm.RateLimitError(
                message="Resource exhausted", llm_provider="vertex_ai", model="gemini-2.0-flash"
            )
        )
        exc.headers = {"x-request-id": "abc-123"}
        proxy_exc = await self._invoke(
            exc,
            callback_headers={
                "x-frame-options": "ALLOWALL",
                "content-length": "42",
                "x-custom-safe": "1",
            },
        )
        assert "x-frame-options" not in proxy_exc.headers
        assert "content-length" not in proxy_exc.headers
        assert proxy_exc.headers["x-custom-safe"] == "1"
        assert proxy_exc.headers["x-request-id"] == "abc-123"

    @pytest.mark.parametrize(
        ("raised_as_proxy_exception", "answered_authorization"),
        [(False, None), (True, "<GUARDRAIL_CREDENTIAL>")],
        ids=["http-exception", "proxy-exception"],
    )
    async def test_drops_headers_http_cannot_carry_and_credentials_only_from_an_http_exception(
        self, raised_as_proxy_exception: bool, answered_authorization: str | None
    ):
        from litellm.proxy._types import ProxyException

        raised_headers: Final = {
            "retry-after": "3",
            "authorization": "<GUARDRAIL_CREDENTIAL>",
            "x-busy-reason": "queue full \u2192 retry",
            "x-split": "1\r\nSet-Cookie: session=stolen",
        }
        exc: Final = (
            ProxyException(message="busy", type="rate_limit_error", param=None, code=429, headers=dict(raised_headers))
            if raised_as_proxy_exception
            else HTTPException(status_code=429, detail="busy", headers=dict(raised_headers))
        )

        proxy_exc: Final = await self._invoke(exc)

        assert proxy_exc.code == "429"
        assert proxy_exc.headers["retry-after"] == "3"
        assert proxy_exc.headers.get("authorization") == answered_authorization
        assert not {"x-busy-reason", "x-split"} & proxy_exc.headers.keys(), proxy_exc.headers

    @pytest.mark.parametrize("freeze", [dict, MappingProxyType])
    async def test_keeps_the_hook_headers_without_writing_into_the_raised_ones(
        self, freeze: Callable[[dict[str, str]], Mapping[str, str]]
    ) -> None:
        raised_headers: Final = freeze({"retry-after": "3"})

        proxy_exc: Final = await self._invoke(
            HTTPException(status_code=429, detail="busy", headers=raised_headers), callback_headers={"x-pod": "pod-1"}
        )

        assert proxy_exc.headers["retry-after"] == "3"
        assert proxy_exc.headers["x-pod"] == "pod-1"
        assert dict(raised_headers) == {"retry-after": "3"}

    async def test_keeps_credential_named_headers_the_hook_sets_and_drops_raised_ones(self) -> None:
        raised: Final = HTTPException(
            status_code=429, detail="busy", headers={"retry-after": "3", "x-api-key": "<GUARDRAIL_API_KEY>"}
        )

        proxy_exc: Final = await self._invoke(raised, callback_headers={"authorization": "<OPERATOR_CREDENTIAL>"})

        assert proxy_exc.headers["authorization"] == "<OPERATOR_CREDENTIAL>"
        assert "x-api-key" not in proxy_exc.headers

    @pytest.mark.parametrize("raised_as_proxy_exception", [False, True])
    async def test_a_hook_header_replaces_a_raised_one_spelled_in_another_case(
        self, raised_as_proxy_exception: bool
    ) -> None:
        from litellm.proxy._types import ProxyException

        raised_headers: Final = {"Retry-After": "3", "X-Request-Id": "raised"}
        raised: Final = (
            ProxyException(message="busy", type="rate_limit_error", param=None, code=429, headers=raised_headers)
            if raised_as_proxy_exception
            else HTTPException(status_code=429, detail="busy", headers=raised_headers)
        )

        proxy_exc: Final = await self._invoke(raised, callback_headers={"x-request-id": "set-by-hook"})

        assert [value for name, value in proxy_exc.headers.items() if name.lower() == "x-request-id"] == [
            "set-by-hook"
        ]

    async def test_a_hook_header_replaces_a_proxy_one_that_carries_a_mixed_case_model_name(self) -> None:
        metadata: Final = {"model_group": "GPT-4o", "litellm-key-remaining-requests-GPT-4o": 5}

        proxy_exc: Final = await self._invoke(
            ValueError("bad request"),
            callback_headers={"x-litellm-key-remaining-requests-gpt-4o": "9"},
            data={"metadata": metadata},
        )

        assert [value for name, value in proxy_exc.headers.items() if "remaining-requests" in name] == ["9"]

    async def test_a_raised_proxy_error_keeps_its_differently_cased_call_id_beside_the_logged_one(self) -> None:
        from litellm.proxy._types import ProxyException

        raised: Final = ProxyException(
            message="nope", type="None", param=None, code=400, headers={"X-Litellm-Call-Id": "hook-call-id"}
        )

        proxy_exc: Final = await self._invoke(raised, data={"litellm_call_id": "logged-call-id"})

        assert {name: value for name, value in proxy_exc.headers.items() if name.lower() == "x-litellm-call-id"} == {
            "X-Litellm-Call-Id": "hook-call-id",
            "x-litellm-call-id": "logged-call-id",
        }

    def test_an_http_exceptions_relayable_headers_survive_the_conversion_under_the_callers(self) -> None:
        from litellm.proxy.common_request_processing import proxy_exception_from_http_exception

        raised: Final = HTTPException(
            status_code=429,
            detail="busy",
            headers={
                "Retry-After": "3",
                "Content-Length": "1",
                "Authorization": "<GUARDRAIL_CREDENTIAL>",
                "X-Litellm-Call-Id": "raised",
            },
        )

        converted: Final = proxy_exception_from_http_exception(raised, {"x-litellm-call-id": "call-1"})

        assert converted.headers == {"Retry-After": "3", "x-litellm-call-id": "call-1"}


class _FakeClock:
    """Hand-advanced stand-in for time.perf_counter, so the hook's cost is exact and no real time passes."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _TimeWithFakeClock:
    """The module's `time` with perf_counter swapped for the fake clock, everything else untouched."""

    def __init__(self, clock: _FakeClock) -> None:
        self.perf_counter = clock

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


class TestAsyncStreamingDataGeneratorFastPath:
    """Fast/slow path branching in async_streaming_data_generator."""

    @staticmethod
    async def _aiter(items):
        for item in items:
            yield item

    @pytest.mark.asyncio
    async def test_fast_path_skips_per_chunk_hook(self, monkeypatch):
        """With no callbacks/guardrails/cost-injection, chunks pass through
        unchanged and the per-chunk hook is NOT awaited."""
        monkeypatch.setattr(litellm, "callbacks", [])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        hook_spy = AsyncMock(side_effect=lambda **kw: kw["response"])
        monkeypatch.setattr(proxy_logging_obj, "async_post_call_streaming_hook", hook_spy)

        chunks = [b"event: a\ndata: {}\n\n", b"event: b\ndata: {}\n\n"]
        out = [
            c
            async for c in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=self._aiter(chunks),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                request_data={"model": "claude-x"},
                proxy_logging_obj=proxy_logging_obj,
                serialize_chunk=ProxyBaseLLMRequestProcessing.return_sse_chunk,
                serialize_error=lambda e: "data: error\n\n",
            )
        ]

        assert out == chunks  # bytes pass through return_sse_chunk untouched
        hook_spy.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_guardrail_without_per_chunk_hook_keeps_fast_path(self, monkeypatch):
        monkeypatch.setattr(litellm, "callbacks", [CustomGuardrail(guardrail_name="scans-whole-stream")])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        hook_spy = AsyncMock(side_effect=lambda **kw: kw["response"])
        monkeypatch.setattr(proxy_logging_obj, "async_post_call_streaming_hook", hook_spy)

        chunks = [b"event: a\ndata: {}\n\n", b"event: b\ndata: {}\n\n"]
        out = [
            c
            async for c in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=self._aiter(chunks),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                request_data={"model": "claude-x"},
                proxy_logging_obj=proxy_logging_obj,
                serialize_chunk=ProxyBaseLLMRequestProcessing.return_sse_chunk,
                serialize_error=lambda e: "data: error\n\n",
            )
        ]

        assert out == chunks
        hook_spy.assert_not_awaited()
        ProxyLogging._callback_capabilities_cache.clear()

    @pytest.mark.asyncio
    async def test_per_chunk_hook_assigned_mid_stream_checks_the_rest_of_that_stream(self, monkeypatch):
        guardrail = CustomGuardrail(guardrail_name="starts-checking-late", default_on=True, event_hook="post_call")
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        ProxyLogging._callback_capabilities_cache.clear()
        seen: list[str] = []

        async def record_text_so_far(user_api_key_dict: ProxyUserAPIKeyAuth, response: str) -> None:
            seen.append(response)

        async def provider_stream() -> AsyncIterator[ModelResponseStream]:
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content="one"))])
            setattr(guardrail, "async_post_call_streaming_hook", record_text_so_far)
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content="two"))])
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content="three"))])

        sent = [
            frame
            async for frame in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=provider_stream(),
                user_api_key_dict=ProxyUserAPIKeyAuth(),
                request_data={"model": "claude-x"},
                proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
                serialize_chunk=lambda chunk: "data: chunk\n\n",
                serialize_error=lambda e: "data: error\n\n",
            )
        ]
        ProxyLogging._callback_capabilities_cache.clear()

        assert (seen, len(sent)) == (["onetwo", "onetwothree"], 3)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("build_callback", "expected"),
        [
            (partial(CustomGuardrail, guardrail_name="not-requested", event_hook="post_call"), ["data: chunk\n\n"]),
            (CustomLogger, ["data: error\n\n"]),
        ],
        ids=["unselected-guardrail-is-never-looked-up", "plain-logger-failure-is-an-error-frame"],
    )
    async def test_failing_per_chunk_hook_lookup_beside_a_guardrail_stays_inside_the_stream(
        self, monkeypatch, build_callback: Callable[[], CustomLogger], expected: list[str]
    ):
        failing = build_callback()

        class _FailingHookLookup(type(failing)):
            def __getattribute__(self, name: str) -> object:
                if name == "async_post_call_streaming_hook":
                    raise RuntimeError("per-chunk hook lookup failed")
                return super().__getattribute__(name)

        failing.__class__ = _FailingHookLookup
        monkeypatch.setattr(litellm, "callbacks", [CustomGuardrail(guardrail_name="scans-whole-stream"), failing])
        ProxyLogging._callback_capabilities_cache.clear()

        async def provider_stream() -> AsyncIterator[ModelResponseStream]:
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content="one"))])

        sent = [
            frame
            async for frame in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=provider_stream(),
                user_api_key_dict=ProxyUserAPIKeyAuth(),
                request_data={"model": "claude-x"},
                proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
                serialize_chunk=lambda chunk: "data: chunk\n\n",
                serialize_error=lambda e: "data: error\n\n",
            )
        ]
        ProxyLogging._callback_capabilities_cache.clear()

        assert sent == expected

    @pytest.mark.asyncio
    async def test_slow_path_runs_per_chunk_hook(self, monkeypatch):
        """A callback that overrides async_post_call_streaming_hook forces the
        slow path and the per-chunk hook is invoked."""

        class _StreamingCb(CustomLogger):
            async def async_post_call_streaming_hook(self, user_api_key_dict, response):
                return response

        cb = _StreamingCb()
        monkeypatch.setattr(litellm, "callbacks", [cb])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        hook_spy = AsyncMock(side_effect=lambda **kw: kw["response"])
        monkeypatch.setattr(proxy_logging_obj, "async_post_call_streaming_hook", hook_spy)

        out = [
            c
            async for c in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=self._aiter([{"type": "message_stop"}]),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                request_data={"model": "claude-x"},
                proxy_logging_obj=proxy_logging_obj,
                serialize_chunk=ProxyBaseLLMRequestProcessing.return_sse_chunk,
                serialize_error=lambda e: "data: error\n\n",
            )
        ]

        assert len(out) == 1
        hook_spy.assert_awaited_once()

        ProxyLogging._callback_capabilities_cache.clear()

    @pytest.mark.asyncio
    async def test_slow_path_records_first_chunk_work_on_the_logging_object(self, monkeypatch: pytest.MonkeyPatch):
        """The overhead header is stamped before any chunk is read, so the time the proxy spends in
        the hook on the first chunk is recorded on the logging object for the success callback to add.
        Later chunks are not summed, a 20 ms hook on 3 chunks delays the client by 20 ms, not 60, and a
        keepalive ping that arrives before any provider output is not the first chunk."""
        import litellm.proxy.common_request_processing as common_request_processing_module

        clock: Final = _FakeClock()
        monkeypatch.setattr(common_request_processing_module, "time", _TimeWithFakeClock(clock))

        class _SlowStreamingCb(CustomLogger):
            async def async_post_call_streaming_hook(
                self, user_api_key_dict: UserAPIKeyAuth, response: object
            ) -> object:
                clock.advance(0.5 if response == STREAM_SSE_KEEPALIVE_PING_BYTES else 0.02)
                return response

        monkeypatch.setattr(litellm, "callbacks", [_SlowStreamingCb()])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        logging_obj = Logging(
            model="claude-x",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=datetime.datetime.now(),
            litellm_call_id="call-stream",
            function_id="fn",
        )
        chunks = [
            STREAM_SSE_KEEPALIVE_PING_BYTES,
            *(
                ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=word))])
                for word in ("Hello", " world", " more")
            ),
        ]

        out = [
            c
            async for c in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=self._aiter(chunks),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                request_data={"model": "claude-x", "litellm_logging_obj": logging_obj},
                proxy_logging_obj=proxy_logging_obj,
                serialize_chunk=ProxyBaseLLMRequestProcessing.return_sse_chunk,
                serialize_error=lambda e: "data: error\n\n",
            )
        ]

        assert len(out) == len(chunks)
        assert logging_obj.first_chunk_overhead_ms == pytest.approx(20.0)

        ProxyLogging._callback_capabilities_cache.clear()

    async def test_opt_in_header_injects_cost_while_global_flag_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", False)
        monkeypatch.setattr(litellm, "callbacks", [])
        ProxyLogging._callback_capabilities_cache.clear()
        usage_frame: Final = (
            b'data: {"object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
        )

        async def frames() -> AsyncGenerator[bytes, None]:
            yield usage_frame

        async def stream(headers: dict[str, str]) -> list[object]:
            return [
                c
                async for c in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                    response=frames(),
                    user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                    request_data={"model": "gpt-4o-mini", "proxy_server_request": {"headers": headers}},
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
                    serialize_chunk=ProxyBaseLLMRequestProcessing.return_sse_chunk,
                    serialize_error=lambda e: "data: error\n\n",
                )
            ]

        plain: Final = await stream({})
        opted_in: Final = await stream({"x-litellm-include-cost-in-streaming-usage": "true"})
        declined: Final = await stream({"x-litellm-include-cost-in-streaming-usage": "false"})
        ProxyLogging._callback_capabilities_cache.clear()

        assert plain == [usage_frame]
        assert declined == [usage_frame]
        assert isinstance(opted_in[0], bytes)
        payload: Final = json.loads(opted_in[0].decode("utf-8").split("data:", 1)[1].strip())
        assert payload["usage"]["cost"] > 0
        assert payload["usage"]["total_tokens"] == 15


class TestDisconnectGatherCleanup:
    def _disconnect_request(self) -> Request:
        messages = [
            {"type": "http.request", "body": b"", "more_body": False},
            {"type": "http.disconnect"},
        ]

        async def receive():
            if messages:
                return messages.pop(0)
            await asyncio.Event().wait()

        return Request(scope={"type": "http", "headers": []}, receive=receive)

    async def _run_for_a_client_that_hangs_up(
        self,
        monkeypatch,
        *,
        upstream: Coroutine[object, object, object],
        data: dict[str, object],
        general_settings: dict[str, object],
        route_type: Literal["acompletion", "agenerate_content_stream"] = "acompletion",
    ) -> HTTPException:
        """base_process_llm_request for a client that hangs up at once, returning the HTTPException it raised."""
        import litellm.proxy.common_request_processing as cpr
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        async def fake_route_request(**_kwargs):
            return upstream

        mock_logging_obj: Final = MagicMock()
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj.defer_async_logging = False

        mock_proxy_logging: Final = MagicMock(spec=ProxyLogging)
        mock_proxy_logging.during_call_hook = AsyncMock(return_value=None)
        mock_proxy_logging._callback_capabilities_cache = {}

        monkeypatch.setattr(cpr, "route_request", fake_route_request)

        processing_obj: Final = ProxyBaseLLMRequestProcessing(data=data)
        monkeypatch.setattr(
            processing_obj,
            "common_processing_pre_call_logic",
            AsyncMock(return_value=(data, mock_logging_obj)),
        )
        monkeypatch.setattr(processing_obj, "_has_post_call_guardrails", MagicMock(return_value=False))

        try:
            await asyncio.wait_for(
                processing_obj.base_process_llm_request(
                    request=self._disconnect_request(),
                    fastapi_response=MagicMock(),
                    user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                    proxy_logging_obj=mock_proxy_logging,
                    general_settings=general_settings,
                    proxy_config=MagicMock(spec=ProxyConfig),
                    route_type=route_type,
                    version=None,
                ),
                timeout=5,
            )
        except HTTPException as raised:
            return raised
        pytest.fail("base_process_llm_request answered a client that had hung up instead of raising")

    @pytest.mark.asyncio
    async def test_base_process_llm_request_raises_499_on_client_disconnect(self, monkeypatch):
        """With cancel_on_disconnect enabled, base_process_llm_request returns 499."""
        raised: Final = await self._run_for_a_client_that_hangs_up(
            monkeypatch,
            upstream=asyncio.sleep(9999),
            data={"model": "gemini-2.0-flash"},
            general_settings={"cancel_on_disconnect": True},
        )

        assert raised.status_code == 499
        assert "disconnected" in raised.detail.lower()

    @pytest.mark.parametrize("route_type", ["acompletion", "agenerate_content_stream"])
    @pytest.mark.asyncio
    async def test_streaming_request_is_cancelled_on_disconnect_before_the_first_chunk(
        self, monkeypatch, route_type: Literal["acompletion", "agenerate_content_stream"]
    ):
        """A stream's first chunk is read inside the router, before create_response's disconnect
        watch starts. A client that hangs up during the time to first token cancels the upstream
        call anyway, with cancel_on_disconnect unset (#51393)."""
        upstream_cancelled: Final = asyncio.Event()

        async def stalled_upstream():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise

        raised: Final = await self._run_for_a_client_that_hangs_up(
            monkeypatch,
            upstream=stalled_upstream(),
            data={"model": "gemini-3.5-flash-lite", "stream": True},
            general_settings={},
            route_type=route_type,
        )

        assert raised.status_code == 499
        assert upstream_cancelled.is_set()

    @pytest.mark.asyncio
    async def test_base_process_llm_request_reraises_cancelled_error_without_client_disconnect(self, monkeypatch):
        import asyncio

        import litellm.proxy.common_request_processing as cpr
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        async def fake_gather(*_tasks, **_kwargs):
            raise asyncio.CancelledError()

        mock_logging_obj = MagicMock()
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj.defer_async_logging = False

        mock_proxy_logging = MagicMock(spec=ProxyLogging)
        mock_proxy_logging.during_call_hook = AsyncMock(return_value=None)
        mock_proxy_logging._callback_capabilities_cache = {}

        monkeypatch.setattr(cpr.asyncio, "gather", fake_gather)

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gemini-2.0-flash"})
        monkeypatch.setattr(
            processing_obj,
            "common_processing_pre_call_logic",
            AsyncMock(return_value=({"model": "gemini-2.0-flash"}, mock_logging_obj)),
        )
        monkeypatch.setattr(processing_obj, "_has_post_call_guardrails", MagicMock(return_value=False))
        monkeypatch.setattr(
            cpr,
            "route_request",
            AsyncMock(return_value=asyncio.sleep(9999)),
        )

        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        with pytest.raises(asyncio.CancelledError):
            await processing_obj.base_process_llm_request(
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                proxy_logging_obj=mock_proxy_logging,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="acompletion",
                version=None,
            )

    @pytest.mark.asyncio
    async def test_disconnect_cancels_during_call_hook_task(self, monkeypatch):
        import asyncio

        import litellm.proxy.common_request_processing as cpr
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        hook_cancelled = False

        async def slow_during_call_hook(**_kwargs):
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                nonlocal hook_cancelled
                hook_cancelled = True
                raise

        async def slow_llm():
            await asyncio.sleep(9999)

        async def fake_route_request(**_kwargs):
            return slow_llm()

        mock_logging_obj = MagicMock()
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj.defer_async_logging = False

        mock_proxy_logging = MagicMock(spec=ProxyLogging)
        mock_proxy_logging.during_call_hook = slow_during_call_hook
        mock_proxy_logging._callback_capabilities_cache = {}

        monkeypatch.setattr(cpr, "route_request", fake_route_request)

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gemini-2.0-flash"})
        monkeypatch.setattr(
            processing_obj,
            "common_processing_pre_call_logic",
            AsyncMock(return_value=({"model": "gemini-2.0-flash"}, mock_logging_obj)),
        )
        monkeypatch.setattr(processing_obj, "_has_post_call_guardrails", MagicMock(return_value=False))

        with pytest.raises(HTTPException):
            await processing_obj.base_process_llm_request(
                request=self._disconnect_request(),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                proxy_logging_obj=mock_proxy_logging,
                general_settings={"cancel_on_disconnect": True},
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="acompletion",
                version=None,
            )

        assert hook_cancelled is True

    @pytest.mark.asyncio
    async def test_cancel_pending_gather_tasks_skips_already_done_tasks(self):
        import asyncio

        from litellm.proxy.common_request_processing import _cancel_pending_gather_tasks

        async def failing_task():
            raise ValueError("llm api error")

        task = asyncio.create_task(failing_task())
        with pytest.raises(ValueError, match="llm api error"):
            await task

        await _cancel_pending_gather_tasks([task])

    @pytest.mark.asyncio
    async def test_cancel_pending_gather_tasks_swallows_guardrail_converted_cancel(
        self,
    ):
        import asyncio

        from litellm.proxy.common_request_processing import _cancel_pending_gather_tasks

        async def hook_converts_cancel_to_runtime_error():
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                raise RuntimeError("guardrail converted cancel")

        task = asyncio.create_task(hook_converts_cancel_to_runtime_error())
        await asyncio.sleep(0)
        await _cancel_pending_gather_tasks([task])
        assert task.done()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close_fails", (False, True))
    @pytest.mark.parametrize("cancelled", (False, True))
    async def test_guardrail_abort_closes_completed_llm_stream(
        self, monkeypatch: pytest.MonkeyPatch, close_fails: bool, cancelled: bool
    ) -> None:
        completed: Final = asyncio.Event()
        closed: Final = asyncio.Event()
        rejection: Final = (
            asyncio.CancelledError("request cancelled")
            if cancelled
            else HTTPException(status_code=400, detail="guardrail rejected the request")
        )

        class Stream:
            def __aiter__(self) -> "Stream":
                return self

            async def __anext__(self) -> object:
                raise AssertionError("a rejected stream must not be consumed")

            async def aclose(self) -> None:
                await asyncio.sleep(0)
                closed.set()
                if close_fails:
                    raise RuntimeError("provider close failed")

        async def provider() -> Stream:
            task: Final = asyncio.current_task()
            assert task is not None
            task.add_done_callback(lambda _: completed.set())
            return Stream()

        async def reject(**_kwargs: object) -> None:
            await completed.wait()
            raise rejection

        hooks: Final = MagicMock(spec=ProxyLogging)
        hooks.during_call_hook = reject
        hooks._callback_capabilities_cache = {}
        processor: Final = ProxyBaseLLMRequestProcessing(
            data={"model": "fake-model", "stream": True, "litellm_logging_obj": MagicMock()}
        )
        monkeypatch.setattr(
            litellm.proxy.common_request_processing, "route_request", AsyncMock(return_value=provider())
        )
        async def connected_receive() -> dict[str, object]:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        connected_request: Final = Request(
            {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []},
            receive=connected_receive,
        )
        with pytest.raises(type(rejection)) as caught:
            await processor.base_process_llm_request(
                request=connected_request,
                fastapi_response=Response(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                proxy_logging_obj=hooks,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="acompletion",
                skip_pre_call_logic=True,
            )
        assert caught.value is rejection
        assert not closed.is_set(), "the request must return without waiting for the upstream close"
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_base_process_llm_request_preserves_llm_error_after_gather(self, monkeypatch):
        import litellm.proxy.common_request_processing as cpr
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        async def failing_llm():
            raise ValueError("llm api error")

        async def successful_hook(**_kwargs):
            return None

        async def fake_route_request(**_kwargs):
            return failing_llm()

        mock_logging_obj = MagicMock()
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj.defer_async_logging = False

        mock_proxy_logging = MagicMock(spec=ProxyLogging)
        mock_proxy_logging.during_call_hook = successful_hook
        mock_proxy_logging._callback_capabilities_cache = {}

        monkeypatch.setattr(cpr, "route_request", fake_route_request)

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gemini-2.0-flash"})
        monkeypatch.setattr(
            processing_obj,
            "common_processing_pre_call_logic",
            AsyncMock(return_value=({"model": "gemini-2.0-flash"}, mock_logging_obj)),
        )
        monkeypatch.setattr(processing_obj, "_has_post_call_guardrails", MagicMock(return_value=False))

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=False)
        mock_request.headers = {}

        with pytest.raises(ValueError, match="llm api error"):
            await processing_obj.base_process_llm_request(
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                proxy_logging_obj=mock_proxy_logging,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="acompletion",
                version=None,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("client_model, expected", [("AgentX-LLM", "AgentX-LLM"), (None, "gpt-mini")])
async def test_response_model_echoes_the_name_the_client_sent_before_auth_rewrote_it(
    monkeypatch, client_model, expected
):
    """LIT-3054: auth resolves router_settings.model_group_alias in the body, so the alias the
    client sent only survives in the request scope. The response must still echo it."""
    import litellm.proxy.common_request_processing as cpr

    async def llm():
        return litellm.ModelResponse(
            model="gpt-4o-mini", choices=[{"message": {"role": "assistant", "content": "pong"}}]
        )

    async def fake_route_request(**_kwargs):
        return llm()

    logging_obj = MagicMock(litellm_call_id="call-id", defer_async_logging=False)
    proxy_logging = MagicMock(spec=ProxyLogging)
    proxy_logging.during_call_hook = AsyncMock(return_value=None)
    proxy_logging.post_call_success_hook = AsyncMock(side_effect=lambda data, user_api_key_dict, response: response)
    proxy_logging.post_call_response_headers_hook = AsyncMock(return_value={})
    proxy_logging._callback_capabilities_cache = {}
    monkeypatch.setattr(cpr, "route_request", fake_route_request)

    processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-mini", "messages": []})
    monkeypatch.setattr(
        processor, "common_processing_pre_call_logic", AsyncMock(return_value=({"model": "gpt-mini"}, logging_obj))
    )
    monkeypatch.setattr(processor, "_has_post_call_guardrails", MagicMock(return_value=False))
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b""}
    request = Request({**scope, CLIENT_REQUESTED_MODEL_SCOPE_KEY: client_model} if client_model else scope)

    response = await processor.base_process_llm_request(
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(),
        proxy_logging_obj=proxy_logging,
        general_settings={},
        proxy_config=MagicMock(spec=ProxyConfig),
        route_type="acompletion",
        version=None,
    )

    assert response.model == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "route_type", "expected"),
    [
        ({"messages": [{"role": "user", "content": "hi"}]}, "acompletion", "team-model"),
        ({"model": "other-model", "messages": [{"role": "user", "content": "hi"}]}, "acompletion", "other-model"),
        ({"model": None, "messages": [{"role": "user", "content": "hi"}]}, "acompletion", "upstream-model"),
        ({"model": "", "messages": [{"role": "user", "content": "hi"}]}, "acompletion", "upstream-model"),
        (
            {
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: True},
            },
            "acompletion",
            "upstream-model",
        ),
        ({"prompt": "hi"}, "atext_completion", "upstream-model"),
    ],
    ids=("path-only", "body-model-wins", "null-body-model", "empty-body-model", "raw-model-name", "text-completion"),
)
async def test_nonstreaming_response_model_echoes_the_path_model_when_the_body_has_none(
    body: dict[str, object],
    route_type: Literal["acompletion", "atext_completion"],
    expected: str,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    router: Final = Router(
        model_list=[
            {
                "model_name": "team-model",
                "litellm_params": {"model": "openai/upstream-model", "api_key": "sk-test", "mock_response": "pong"},
            }
        ]
    )
    response: Final = await ProxyBaseLLMRequestProcessing(data=dict(body)).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/openai/deployments/team-model/chat/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
        route_type=route_type,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        general_settings={},
        proxy_config=RealProxyConfig(),
        llm_router=router,
        model="team-model",
    )

    assert getattr(response, "model", None) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("return_raw_model_name", [False, True])
async def test_nonstreaming_response_model_keeps_the_upstream_model_when_the_global_opt_out_is_on(
    return_raw_model_name: bool,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    router: Final = Router(
        model_list=[
            {
                "model_name": "public-alias",
                "litellm_params": {"model": "openai/upstream-model", "api_key": "<API_KEY>", "mock_response": "pong"},
            }
        ]
    )
    response: Final = await ProxyBaseLLMRequestProcessing(
        data={"model": "public-alias", "messages": [{"role": "user", "content": "hi"}]}
    ).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
        route_type="acompletion",
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        general_settings={"return_raw_model_name": return_raw_model_name},
        proxy_config=RealProxyConfig(),
        llm_router=router,
        model="public-alias",
    )

    assert getattr(response, "model", None) == ("upstream-model" if return_raw_model_name else "public-alias")


_UPSTREAM_SERVED_MODEL: Final = "meta-llama-3.3-70b-instruct-121024"


def _upstream_chat_reply(model: str) -> httpx.Response:
    if model.startswith("claude"):
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "OK"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        )
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    )


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_type, deployment_model, upstream_model, general_settings, litellm_metadata, expected_model",
    [
        pytest.param(
            "acompletion",
            "databricks/dbx-endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="databricks-chat",
        ),
        pytest.param(
            "anthropic_messages",
            "databricks/dbx-endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="databricks-messages",
        ),
        pytest.param(
            "acompletion",
            "deepinfra/endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="openai-compatible-chat",
        ),
        pytest.param(
            "acompletion",
            "amazon_nova/endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="openai-like-chat",
        ),
        pytest.param(
            "acompletion",
            "snowflake/claude-sonnet-4-5",
            "claude-sonnet-4-5",
            {"return_raw_model_name": True},
            {},
            "claude-sonnet-4-5",
            id="snowflake-claude-chat",
        ),
        pytest.param(
            "acompletion",
            "fireworks_ai/endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="fireworks-chat",
        ),
        pytest.param(
            "acompletion",
            "snowflake/endpoint",
            _UPSTREAM_SERVED_MODEL,
            {"return_raw_model_name": True},
            {},
            _UPSTREAM_SERVED_MODEL,
            id="snowflake-chat",
        ),
        pytest.param(
            "acompletion",
            "openai/endpoint",
            "openai/gpt-oss-120b",
            {"return_raw_model_name": True},
            {},
            "openai/gpt-oss-120b",
            id="upstream-own-slash",
        ),
        pytest.param(
            "acompletion",
            "databricks/dbx-endpoint",
            _UPSTREAM_SERVED_MODEL,
            {},
            {RETURN_RAW_MODEL_NAME_METADATA_KEY: True},
            f"databricks/{_UPSTREAM_SERVED_MODEL}",
            id="request-opt-out-chat",
        ),
        pytest.param(
            "anthropic_messages",
            "databricks/dbx-endpoint",
            _UPSTREAM_SERVED_MODEL,
            {},
            {RETURN_RAW_MODEL_NAME_METADATA_KEY: True},
            f"databricks/{_UPSTREAM_SERVED_MODEL}",
            id="request-opt-out-messages",
        ),
        pytest.param(
            "anthropic_messages", "databricks/dbx-endpoint", _UPSTREAM_SERVED_MODEL, {}, {}, "public-alias", id="off"
        ),
    ],
)
async def test_raw_model_name_returns_the_upstream_model_without_litellm_provider_prefix(
    route_type: Literal["acompletion", "anthropic_messages"],
    deployment_model: str,
    upstream_model: str,
    general_settings: Mapping[str, object],
    litellm_metadata: Mapping[str, object],
    expected_model: str,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    router: Final = Router(
        model_list=[
            {
                "model_name": "public-alias",
                "litellm_params": {
                    "model": deployment_model,
                    "api_base": "https://upstream.example/v1",
                    "api_key": "<API_KEY>",
                },
            }
        ]
    )
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.route(host="upstream.example").mock(return_value=_upstream_chat_reply(upstream_model))
        response: Final = await ProxyBaseLLMRequestProcessing(
            data={
                "model": "public-alias",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Say OK."}],
                "litellm_metadata": dict(litellm_metadata),
            }
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/messages" if route_type == "anthropic_messages" else "/v1/chat/completions",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
            route_type=route_type,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings=dict(general_settings),
            proxy_config=RealProxyConfig(),
            llm_router=router,
            model="public-alias",
        )

    assert (response["model"] if isinstance(response, dict) else getattr(response, "model", None)) == expected_model


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "return_raw_model_name, expected_model", [(True, "e5-base-v2"), (False, "public-embedding-alias")]
)
async def test_raw_model_name_returns_the_upstream_embedding_model_without_litellm_provider_prefix(
    return_raw_model_name: bool, expected_model: str
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    router: Final = Router(
        model_list=[
            {
                "model_name": "public-embedding-alias",
                "litellm_params": {
                    "model": "snowflake/e5-base-v2",
                    "api_base": "https://upstream.example/v1",
                    "api_key": "<API_KEY>",
                },
            }
        ]
    )
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.route(host="upstream.example").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [[0.1, 0.2]]}],
                    "model": "e5-base-v2",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        )
        response: Final = await ProxyBaseLLMRequestProcessing(
            data={"model": "public-embedding-alias", "input": ["hi"]}
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/embeddings",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
            route_type="aembedding",
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={"return_raw_model_name": return_raw_model_name},
            proxy_config=RealProxyConfig(),
            llm_router=router,
            model="public-embedding-alias",
        )

    assert getattr(response, "model", None) == expected_model


_OLLAMA_REPLY_FIELDS: Final = {
    "created_at": "2026-01-01T00:00:00Z",
    "done": True,
    "prompt_eval_count": 3,
    "eval_count": 1,
}
_OPENAI_CHAT_REPLY: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_type, deployment_model, upstream_replies, env, expected_model",
    [
        pytest.param(
            "acompletion",
            "ollama_chat/llama3",
            (("POST", {**_OLLAMA_REPLY_FIELDS, "model": "llama3", "message": {"role": "assistant", "content": "OK"}}),),
            {},
            "llama3",
            id="ollama-chat",
        ),
        pytest.param(
            "acompletion",
            "ollama/llama3",
            (("POST", {**_OLLAMA_REPLY_FIELDS, "model": "llama3", "response": "OK"}),),
            {},
            "llama3",
            id="ollama-generate",
        ),
        pytest.param(
            "aembedding",
            "ollama/nomic-embed-text",
            (("POST", {"model": "nomic-embed-text", "embeddings": [[0.1, 0.2]], "prompt_eval_count": 1}),),
            {},
            "nomic-embed-text",
            id="ollama-embedding",
        ),
        pytest.param(
            "acompletion",
            "clarifai/openai.chat-completion.gpt-oss-120b",
            (("POST", {**_OPENAI_CHAT_REPLY, "model": "gpt-oss-120b"}),),
            {},
            "gpt-oss-120b",
            id="clarifai-chat",
        ),
        pytest.param(
            "acompletion",
            "clarifai/openai.chat-completion.gpt-oss-120b",
            (("POST", {**_OPENAI_CHAT_REPLY, "model": "gpt-oss-120b"}),),
            {"EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER": "true"},
            "openai.chat-completion.gpt-oss-120b",
            id="clarifai-chat-base-llm-http-handler",
        ),
        pytest.param(
            "acompletion",
            "compactifai/cai-llama-3-1-8b-slim",
            (("POST", {**_OPENAI_CHAT_REPLY, "model": "served-by-upstream"}),),
            {},
            "cai-llama-3-1-8b-slim",
            id="compactifai-chat",
        ),
        pytest.param(
            "acompletion",
            "replicate/meta/llama-3-8b-instruct",
            (
                ("POST", {"id": "p1", "status": "starting", "urls": {"get": "https://upstream.example/v1/p1"}}),
                ("GET", {"id": "p1", "status": "succeeded", "output": ["OK"]}),
            ),
            {},
            "meta/llama-3-8b-instruct",
            id="replicate-chat",
        ),
    ],
)
async def test_raw_model_name_strips_the_provider_prefix_litellm_adds_to_the_requested_model(
    monkeypatch: pytest.MonkeyPatch,
    route_type: Literal["acompletion", "aembedding"],
    deployment_model: str,
    upstream_replies: tuple[tuple[Literal["GET", "POST"], Mapping[str, object]], ...],
    env: Mapping[str, str],
    expected_model: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    router: Final = Router(
        model_list=[
            {
                "model_name": "public-alias",
                "litellm_params": {
                    "model": deployment_model,
                    "api_base": "https://upstream.example/v1",
                    "api_key": "<API_KEY>",
                },
            }
        ]
    )
    with respx.mock(assert_all_called=True) as mock:
        for method, reply in upstream_replies:
            _ = mock.route(method=method).mock(return_value=httpx.Response(200, json=dict(reply)))
        response: Final = await ProxyBaseLLMRequestProcessing(
            data=(
                {"model": "public-alias", "input": ["hi"]}
                if route_type == "aembedding"
                else {"model": "public-alias", "max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}]}
            )
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/embeddings" if route_type == "aembedding" else "/v1/chat/completions",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
            route_type=route_type,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={"return_raw_model_name": True},
            proxy_config=RealProxyConfig(),
            llm_router=router,
            model="public-alias",
        )

    assert getattr(response, "model", None) == expected_model


@pytest.mark.usefixtures("httpx_transport", "router_redis")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_type, path, deployment_model, request_fields, upstream_reply, expected_model, routed",
    [
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            "databricks/dbx-endpoint",
            {"max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}]},
            {**_OPENAI_CHAT_REPLY, "model": _UPSTREAM_SERVED_MODEL},
            _UPSTREAM_SERVED_MODEL,
            True,
            id="chat",
        ),
        pytest.param(
            "atext_completion",
            "/v1/completions",
            "databricks/dbx-endpoint",
            {"max_tokens": 8, "prompt": "Say OK."},
            {**_OPENAI_CHAT_REPLY, "model": _UPSTREAM_SERVED_MODEL},
            _UPSTREAM_SERVED_MODEL,
            True,
            id="text-completion",
        ),
        pytest.param(
            "aresponses",
            "/v1/responses",
            "databricks/dbx-endpoint",
            {"max_output_tokens": 16, "input": "Say OK."},
            {**_OPENAI_CHAT_REPLY, "model": _UPSTREAM_SERVED_MODEL},
            _UPSTREAM_SERVED_MODEL,
            True,
            id="responses",
        ),
        pytest.param(
            "anthropic_messages",
            "/v1/messages",
            "databricks/dbx-endpoint",
            {"max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}]},
            {**_OPENAI_CHAT_REPLY, "model": _UPSTREAM_SERVED_MODEL},
            _UPSTREAM_SERVED_MODEL,
            True,
            id="anthropic-messages",
        ),
        pytest.param(
            "anthropic_messages",
            "/v1/messages",
            "databricks/dbx-endpoint",
            {"max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}]},
            {**_OPENAI_CHAT_REPLY, "model": _UPSTREAM_SERVED_MODEL},
            _UPSTREAM_SERVED_MODEL,
            False,
            id="anthropic-messages-without-router",
        ),
        pytest.param(
            "aembedding",
            "/v1/embeddings",
            "ollama/nomic-embed-text",
            {"input": ["hi"]},
            {"model": "nomic-embed-text", "embeddings": [[0.1, 0.2]], "prompt_eval_count": 1},
            "nomic-embed-text",
            True,
            id="embedding",
        ),
    ],
)
async def test_raw_model_name_strips_the_provider_prefix_on_a_response_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
    route_type: Literal["acompletion", "atext_completion", "aresponses", "anthropic_messages", "aembedding"],
    path: str,
    deployment_model: str,
    request_fields: Mapping[str, object],
    upstream_reply: Mapping[str, object],
    expected_model: str,
    routed: bool,
) -> None:
    from litellm.caching.caching import Cache
    from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig
    from litellm.types.caching import LiteLLMCacheType

    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.REDIS, url="redis://router-unit.example:6379/0"))
    upstream_params: Final = {"api_base": "https://upstream.example/v1", "api_key": "<API_KEY>"}
    router: Final = (
        Router(
            model_list=[{"model_name": "public-alias", "litellm_params": {"model": deployment_model, **upstream_params}}],
            cache_responses=True,
        )
        if routed
        else None
    )
    request_model: Final = "public-alias" if routed else deployment_model
    request_data: Final = {"model": request_model, **request_fields, **({} if routed else upstream_params)}

    async def served_response() -> object:
        response: Final = await ProxyBaseLLMRequestProcessing(data=dict(request_data)).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": path,
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
            route_type=route_type,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={"return_raw_model_name": True},
            proxy_config=RealProxyConfig(),
            llm_router=router,
            model=request_model,
            user_model=None if routed else deployment_model,
        )
        await asyncio.wait_for(asyncio.gather(*tuple(_PENDING_CACHE_WRITES)), timeout=10)
        return response

    with respx.mock(assert_all_called=True) as mock:
        upstream: Final = mock.route(host="upstream.example").mock(
            return_value=httpx.Response(200, json=dict(upstream_reply))
        )
        fresh, cached = await served_response(), await served_response()

    assert upstream.call_count == 1
    assert (jsonable_encoder(fresh)["model"], jsonable_encoder(cached)["model"]) == (expected_model, expected_model)
    assert jsonable_encoder(cached).keys() == jsonable_encoder(fresh).keys()


def _upstream_chat_stream_reply(model: str) -> httpx.Response:
    chunks: Final = (
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
    )
    return httpx.Response(
        200,
        text="".join(
            f"data: {json.dumps({'id': 'c1', 'object': 'chat.completion.chunk', 'created': 1, 'model': model, **chunk})}\n\n"
            for chunk in chunks
        )
        + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


_SAY_OK_MESSAGES: Final = ({"role": "user", "content": "Say OK."},)
_STREAMED_REQUESTS: Final = {
    "chat": (
        "acompletion",
        "/v1/chat/completions",
        {"stream_options": {"include_usage": True}, "messages": list(_SAY_OK_MESSAGES)},
        "my-endpoint",
    ),
    "responses": ("aresponses", "/v1/responses", {"input": "Say OK."}, "my-endpoint"),
    "text": (
        "atext_completion",
        "/v1/completions",
        {"stream_options": {"include_usage": True}, "prompt": "Say OK."},
        "my-endpoint",
    ),
    "fake-stream chat": (
        "acompletion",
        "/v1/chat/completions",
        {"fake_stream": True, "messages": list(_SAY_OK_MESSAGES)},
        _UPSTREAM_SERVED_MODEL,
    ),
}


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.asyncio
@pytest.mark.parametrize("request_name", tuple(_STREAMED_REQUESTS))
async def test_raw_model_name_strips_the_provider_prefix_from_every_streamed_model(
    monkeypatch: pytest.MonkeyPatch, request_name: str
) -> None:
    route_type, path, request_fields, served_model = _STREAMED_REQUESTS[request_name]
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    monkeypatch.setitem(proxy_server.general_settings, "return_raw_model_name", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "public-alias",
                "litellm_params": {
                    "model": "deepinfra/my-endpoint",
                    "api_base": "https://upstream.example/v1",
                    "api_key": "<API_KEY>",
                },
            }
        ]
    )
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.route(host="upstream.example").mock(
            return_value=(
                _upstream_chat_reply(_UPSTREAM_SERVED_MODEL)
                if request_fields.get("fake_stream") is True
                else _upstream_chat_stream_reply(_UPSTREAM_SERVED_MODEL)
            )
        )
        response: Final = await ProxyBaseLLMRequestProcessing(
            data={"model": "public-alias", "stream": True, **request_fields}
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": path,
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
            route_type=route_type,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={"return_raw_model_name": True},
            proxy_config=RealProxyConfig(),
            llm_router=router,
            select_data_generator=partial(
                proxy_server.select_data_generator, responses_stream_errors=route_type == "aresponses"
            ),
            model="public-alias",
        )
        assert isinstance(response, StreamingResponse)
        frames: Final = [
            frame.decode() if isinstance(frame, bytes) else str(frame) async for frame in response.body_iterator
        ]

    events: Final = tuple(
        json.loads(line.removeprefix("data: "))
        for line in "".join(frames).splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    )
    streamed_models: Final = frozenset(
        model for event in events if isinstance(model := event.get("response", event).get("model"), str)
    )

    assert streamed_models == {served_model}


@pytest.mark.asyncio
@pytest.mark.parametrize("return_raw_model_name", [False, True])
async def test_messages_stream_start_keeps_the_upstream_model_when_the_global_opt_out_is_on(
    monkeypatch: pytest.MonkeyPatch,
    return_raw_model_name: bool,
) -> None:
    import litellm.proxy.common_request_processing as crp
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    message_start: Final = {
        "type": "message_start",
        "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-upstream", "content": []},
    }

    async def _stream():
        yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n".encode()

    async def fake_route_request(**kwargs):
        async def _llm_call():
            return _stream()

        return _llm_call()

    monkeypatch.setattr(crp, "route_request", fake_route_request)
    response: Final = await ProxyBaseLLMRequestProcessing(
        data={
            "model": "public-alias",
            "max_tokens": 10,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
    ).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/messages",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="<API_KEY>"),
        route_type="anthropic_messages",
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        general_settings={"return_raw_model_name": return_raw_model_name},
        proxy_config=RealProxyConfig(),
        llm_router=None,
        model="public-alias",
    )
    body: Final = b"".join(
        [chunk if isinstance(chunk, bytes) else chunk.encode() async for chunk in response.body_iterator]
    ).decode()
    data_line: Final = next(line for line in body.splitlines() if line.startswith("data: "))

    assert json.loads(data_line.removeprefix("data: "))["message"]["model"] == (
        "claude-upstream" if return_raw_model_name else "public-alias"
    )


class TestStreamingClientDisconnectLogging:
    @pytest.mark.asyncio
    async def test_record_streaming_client_disconnect_sets_error_information(self):
        from litellm.proxy.common_request_processing import (
            _record_streaming_client_disconnect_if_needed,
        )

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {"litellm_params": {}, "metadata": {}}
        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        request_data = {
            "litellm_call_id": "test-call-id",
            "litellm_logging_obj": mock_logging_obj,
            "metadata": {},
            "litellm_params": {"metadata": {}},
        }

        recorded = await _record_streaming_client_disconnect_if_needed(mock_request, request_data)

        assert recorded is True
        assert request_data["metadata"]["client_disconnected"] is True
        assert request_data["metadata"]["error_information"]["error_code"] == "499"
        assert (
            mock_logging_obj.model_call_details["litellm_params"]["metadata"]["error_information"]["error_code"]
            == "499"
        )

    @pytest.mark.asyncio
    async def test_record_streaming_client_disconnect_no_op_when_connected(self):
        from litellm.proxy.common_request_processing import (
            _record_streaming_client_disconnect_if_needed,
        )

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=False)
        request_data = {"metadata": {}}

        recorded = await _record_streaming_client_disconnect_if_needed(mock_request, request_data)

        assert recorded is False
        assert "client_disconnected" not in request_data["metadata"]

    @pytest.mark.asyncio
    async def test_record_streaming_client_disconnect_handles_none_metadata(self):
        from litellm.proxy.common_request_processing import (
            _record_streaming_client_disconnect_if_needed,
        )

        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {
            "litellm_params": {"metadata": None},
            "metadata": None,
        }
        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        request_data = {
            "litellm_call_id": "test-call-id",
            "litellm_logging_obj": mock_logging_obj,
            "metadata": {},
            "litellm_params": {"metadata": {}},
        }

        recorded = await _record_streaming_client_disconnect_if_needed(mock_request, request_data)

        assert recorded is True
        assert request_data["metadata"]["client_disconnected"] is True
        assert mock_logging_obj.model_call_details["litellm_params"]["metadata"]["client_disconnected"] is True
        assert mock_logging_obj.model_call_details["metadata"]["client_disconnected"] is True

    @pytest.mark.asyncio
    async def test_record_streaming_client_disconnect_handles_none_request_data_metadata(self):
        from litellm.proxy.common_request_processing import (
            _record_streaming_client_disconnect_if_needed,
        )

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        request_data = {
            "litellm_call_id": "test-call-id",
            "metadata": None,
            "litellm_params": {"metadata": None},
        }

        recorded = await _record_streaming_client_disconnect_if_needed(mock_request, request_data)

        assert recorded is True
        assert request_data["metadata"]["client_disconnected"] is True
        assert request_data["litellm_params"]["metadata"]["client_disconnected"] is True

    @pytest.mark.parametrize(
        "logged_litellm_params",
        [
            {"metadata": {"tags": ["chat"]}},
            {"metadata": {"user_api_key": "hashed"}, "litellm_metadata": {"tags": ["responses"]}},
            {"metadata": {"tags": ["chat"]}, "litellm_metadata": {}},
        ],
        ids=["chat_route_metadata", "responses_route_litellm_metadata", "empty_litellm_metadata"],
    )
    @pytest.mark.asyncio
    async def test_record_streaming_client_disconnect_reaches_the_metadata_the_spend_log_reads(
        self, logged_litellm_params: dict[str, dict[str, object]]
    ):
        from litellm.proxy.common_request_processing import (
            _record_streaming_client_disconnect_if_needed,
        )

        logging_obj: Final = MagicMock()
        logging_obj.model_call_details = {"litellm_params": copy.deepcopy(logged_litellm_params)}
        tags_before: Final = get_litellm_metadata_from_kwargs(logging_obj.model_call_details).get("tags")
        request_data: Final = {
            "litellm_logging_obj": logging_obj,
            **copy.deepcopy(logged_litellm_params),
            "litellm_params": copy.deepcopy(logged_litellm_params),
        }

        recorded: Final = await _record_streaming_client_disconnect_if_needed(
            None, request_data, client_disconnected=True
        )

        logged: Final = get_litellm_metadata_from_kwargs(logging_obj.model_call_details)
        assert recorded is True
        assert logged["client_disconnected"] is True
        assert logged["error_information"]["error_class"] == "ClientDisconnected"
        assert logged.get("tags") == tags_before
        assert get_litellm_metadata_from_kwargs(request_data)["error_information"]["error_code"] == "499"

    @pytest.mark.asyncio
    async def test_apply_client_disconnect_metadata_none_returns_early(self):
        from litellm.proxy.common_request_processing import (
            _apply_client_disconnect_metadata,
        )

        _apply_client_disconnect_metadata(None)

    @pytest.mark.asyncio
    async def test_finalize_streaming_generator_cleanup_fires_deferred_logging(self, monkeypatch):
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )

        fire_spy = MagicMock()
        monkeypatch.setattr(
            "litellm.proxy.utils.ProxyLogging.fire_deferred_stream_logging",
            fire_spy,
        )

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()
        request_data = {
            "metadata": {},
            "litellm_params": {"metadata": {}},
            "litellm_logging_obj": MagicMock(model_call_details={"metadata": {}, "litellm_params": {}}),
        }

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=mock_request,
            request_data=request_data,
            response=mock_response,
        )

        fire_spy.assert_called_with(request_data)
        mock_response.aclose.assert_awaited_once()
        assert request_data["metadata"]["error_information"]["error_code"] == "499"

    @pytest.mark.parametrize(
        ("headers", "expected"),
        [
            pytest.param({"x-request-id": "req_left"}, "req_left", id="openai"),
            pytest.param({"x-request-id": "", "apim-request-id": "azure-left"}, "azure-left", id="azure"),
            pytest.param({}, None, id="no-id-sent"),
        ],
    )
    @pytest.mark.parametrize("through_mcp_tools", [False, True])
    @pytest.mark.asyncio
    async def test_a_responses_stream_the_client_left_records_the_provider_request_id(
        self, headers: dict[str, str], expected: str | None, through_mcp_tools: bool
    ) -> None:
        from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
        from litellm.responses.mcp.mcp_streaming_iterator import MCPEnhancedStreamingIterator
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        logging_obj: Final = Logging(
            model="gpt-5.6",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="left-responses-stream",
            function_id="left-responses-stream",
        )
        provider_stream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200, headers=headers),
            model="gpt-5.6",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            custom_llm_provider="openai",
        )
        stream: Final = (
            MCPEnhancedStreamingIterator(base_iterator=provider_stream, mcp_events=[], tool_server_map={})
            if through_mcp_tools
            else provider_stream
        )
        request_data: Final = {"metadata": {}, "litellm_params": {"metadata": {}}}

        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None, request_data=request_data, response=stream, client_disconnected=True
        )

        error_information: Final = request_data["metadata"]["error_information"]
        assert error_information["error_code"] == "499"
        assert error_information.get("error_provider_request_id") == expected

    @pytest.mark.asyncio
    async def test_a_disconnect_before_provider_output_reports_the_provider_request_id_to_the_failure_log(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
        from litellm.proxy.common_request_processing import _log_disconnect_before_provider_output

        proxy_logging_obj: Final = MagicMock(post_call_failure_hook=AsyncMock())
        logging_obj: Final = MagicMock()
        logging_obj.claim_stream_failure_report.return_value = True

        await _log_disconnect_before_provider_output(
            logging_obj, {}, ProxyUserAPIKeyAuth(), proxy_logging_obj, httpx.Headers({"x-request-id": "req_left"})
        )

        logged: Final = proxy_logging_obj.post_call_failure_hook.await_args.kwargs["original_exception"]
        error_information: Final = StandardLoggingPayloadSetup.get_error_information(logged)
        assert error_information["error_code"] == "499"
        assert error_information["error_provider_request_id"] == "req_left"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("left_before_provider_output", "stream_refused", "expected_success_logs"),
        [
            pytest.param(False, False, 1, id="caller_left_mid_stream"),
            pytest.param(True, False, 0, id="caller_left_before_provider_output"),
            pytest.param(False, True, 0, id="guardrail_refused_the_stream"),
        ],
    )
    async def test_success_log_a_stream_parks_while_cleanup_closes_it_is_fired_once(
        self, left_before_provider_output: bool, stream_refused: bool, expected_success_logs: int
    ) -> None:
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        success_logs: Final[list[str]] = []

        async def log_success(logging_coroutine: Awaitable[None]) -> None:
            await logging_coroutine

        async def bill_what_was_read() -> None:
            success_logs.append("billed")

        logging_obj: Final = Logging(
            model="anthropic/claude-haiku-4-5",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="left-mid-stream",
            function_id="left-mid-stream",
        )
        if stream_refused:
            logging_obj.refuse_stream_success()
        logging_obj._on_deferred_stream_complete = log_success

        class StreamBillingWhenClosed:
            async def aclose(self) -> None:
                logging_obj._deferred_stream_complete_args = (bill_what_was_read(),)

        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None,
            request_data={"metadata": {}, "litellm_params": {"metadata": {}}, "litellm_logging_obj": logging_obj},
            response=StreamBillingWhenClosed(),
            stream_completed=False,
            client_disconnected=True,
            left_before_provider_output=left_before_provider_output,
        )
        for _ in range(5):
            await asyncio.sleep(0)

        still_parked: Final = logging_obj._deferred_stream_complete_args
        if still_parked is not None:
            still_parked[0].close()

        assert len(success_logs) == expected_success_logs
        assert (still_parked is None) == bool(expected_success_logs)

    @pytest.mark.asyncio
    async def test_finalize_streaming_generator_cleanup_skips_disconnect_after_completion(self, monkeypatch):
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )

        fire_spy = MagicMock()
        monkeypatch.setattr(
            "litellm.proxy.utils.ProxyLogging.fire_deferred_stream_logging",
            fire_spy,
        )

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()
        request_data = {"metadata": {}, "litellm_params": {"metadata": {}}}

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=mock_request,
            request_data=request_data,
            response=mock_response,
            stream_completed=True,
        )

        fire_spy.assert_not_called()
        mock_request.is_disconnected.assert_not_awaited()
        mock_response.aclose.assert_awaited_once()
        assert "client_disconnected" not in request_data["metadata"]

    @pytest.mark.asyncio
    async def test_async_streaming_data_generator_records_499_on_early_aclose(self, monkeypatch):
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )

        monkeypatch.setattr(
            "litellm.proxy.utils.ProxyLogging.fire_deferred_stream_logging",
            MagicMock(),
        )

        async def mock_streaming_iterator(*_args, **_kwargs):
            yield {"choices": [{"delta": {"content": "hi"}}]}
            yield {"choices": [{"delta": {"content": " there"}}]}

        mock_proxy_logging = MagicMock(spec=ProxyLogging)
        mock_proxy_logging.async_post_call_streaming_iterator_hook = mock_streaming_iterator
        ProxyLogging._callback_capabilities_cache.clear()

        mock_request = MagicMock(spec=Request)
        mock_request.is_disconnected = AsyncMock(return_value=True)
        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()
        request_data = {
            "model": "gemini-2.0-flash",
            "metadata": {},
            "litellm_params": {"metadata": {}},
            "litellm_logging_obj": MagicMock(model_call_details={"metadata": {}, "litellm_params": {}}),
        }

        gen = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=mock_response,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            request_data=request_data,
            proxy_logging_obj=mock_proxy_logging,
            serialize_chunk=lambda chunk: f"data: {chunk}\n\n",
            serialize_error=lambda proxy_exc: f"data: {proxy_exc.to_dict()}\n\n",
            request=mock_request,
        )
        await gen.__anext__()
        await gen.aclose()

        assert request_data["metadata"]["client_disconnected"] is True
        assert request_data["metadata"]["error_information"]["error_code"] == "499"

        ProxyLogging._callback_capabilities_cache.clear()


class TestCancelOnDisconnect:
    """
    Coverage for the opt-in `general_settings.cancel_on_disconnect` flag:
    cancelling the in-flight upstream LLM call when the HTTP client disconnects
    (issue #13774), without changing the default code path and without skipping
    failure accounting (post_call_failure_hook) on the resulting 499.
    """

    def _request(self, messages: list) -> Request:
        async def receive():
            if messages:
                return messages.pop(0)
            await asyncio.Event().wait()

        return Request(scope={"type": "http", "headers": []}, receive=receive)

    async def test_monitor_cancels_llm_call_and_sets_event_on_disconnect(self):
        request = self._request(
            [
                {"type": "http.request", "body": b"", "more_body": False},
                {"type": "http.disconnect"},
            ]
        )
        llm_call = asyncio.get_running_loop().create_future()
        disconnect_event = asyncio.Event()

        await _cancel_llm_call_on_client_disconnect(request, llm_call, disconnect_event)

        assert llm_call.cancelled()
        assert disconnect_event.is_set()

    async def test_monitor_is_noop_while_client_stays_connected(self):
        request = self._request([{"type": "http.request", "body": b"", "more_body": False}])
        llm_call = asyncio.get_running_loop().create_future()
        disconnect_event = asyncio.Event()

        monitor = asyncio.create_task(_cancel_llm_call_on_client_disconnect(request, llm_call, disconnect_event))
        await asyncio.sleep(0.01)

        assert not monitor.done()
        assert not llm_call.cancelled()
        assert not disconnect_event.is_set()
        monitor.cancel()

    async def test_monitor_survives_receive_failure_without_cancelling(self):
        """If request.receive() fails (e.g. transport reset) the watcher must
        degrade to a no-op instead of crashing or cancelling the LLM call."""

        async def receive():
            raise RuntimeError("transport reset")

        request = Request(scope={"type": "http", "headers": []}, receive=receive)
        llm_call = asyncio.get_running_loop().create_future()
        disconnect_event = asyncio.Event()

        await _cancel_llm_call_on_client_disconnect(request, llm_call, disconnect_event)

        assert not llm_call.cancelled()
        assert not disconnect_event.is_set()

    async def test_cancellation_without_disconnect_reraises_cancelled_error(self):
        """A CancelledError that is NOT client-initiated (e.g. server shutdown)
        must propagate as-is instead of being masked as a 499."""
        request = self._request([])
        llm_call = asyncio.get_running_loop().create_future()
        llm_call.cancel()

        with pytest.raises(asyncio.CancelledError):
            await await_llm_call_cancelling_on_disconnect(request, llm_call)

    async def _drive_base_process_llm_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
        general_settings: dict[str, object],
        llm_call: Callable[[], Awaitable[object]],
        request: Request,
        *,
        process_in_python: bool = False,
    ) -> object:
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "test-cancel-on-disconnect"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None

        processor = ProxyBaseLLMRequestProcessing(data={"model": "fake-model", "litellm_logging_obj": logging_obj})

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda data, user_api_key_dict, response: response
        )
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=None)

        async def fake_route_request(**kwargs):
            return llm_call()

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "route_request",
            fake_route_request,
        )

        process: Final = processor._process_llm_request if process_in_python else processor.base_process_llm_request
        return await process(
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            route_type="acompletion",
            proxy_logging_obj=proxy_logging_obj,
            general_settings=general_settings,
            proxy_config=MagicMock(spec=ProxyConfig),
            skip_pre_call_logic=True,
        )

    @pytest.mark.parametrize(
        "general_settings",
        (
            {},
            {"cancel_on_disconnect": "false"},
            {"cancel_on_disconnect": "0"},
            {"cancel_on_disconnect": "no"},
            {"cancel_on_disconnect": "off"},
        ),
    )
    async def test_disconnect_ignored_when_flag_disabled(
        self, monkeypatch: pytest.MonkeyPatch, general_settings: dict[str, object]
    ) -> None:
        upstream_cancelled = asyncio.Event()
        model_response = litellm.ModelResponse()

        async def llm_call():
            try:
                await asyncio.sleep(0.05)
                return model_response
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise

        result = await self._drive_base_process_llm_request(
            monkeypatch,
            general_settings=general_settings,
            llm_call=llm_call,
            request=self._request([{"type": "http.disconnect"}]),
        )

        assert result is model_response
        assert not upstream_cancelled.is_set()

    @pytest.mark.parametrize("cancel_on_disconnect", (True, 1, "true", "1", "yes"))
    async def test_disconnect_cancels_upstream_when_flag_enabled(
        self, monkeypatch: pytest.MonkeyPatch, cancel_on_disconnect: object
    ) -> None:
        upstream_cancelled = asyncio.Event()

        async def llm_call():
            try:
                await asyncio.sleep(5)
                return litellm.ModelResponse()
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise

        with pytest.raises(HTTPException) as exc_info:
            await self._drive_base_process_llm_request(
                monkeypatch,
                general_settings={"cancel_on_disconnect": cancel_on_disconnect},
                llm_call=llm_call,
                request=self._request([{"type": "http.disconnect"}]),
            )

        assert exc_info.value.status_code == 499
        assert upstream_cancelled.is_set()

    @pytest.mark.parametrize("cancel_on_disconnect", (False, True))
    async def test_cancelled_python_request_cancels_its_upstream_task(
        self, monkeypatch: pytest.MonkeyPatch, cancel_on_disconnect: bool
    ) -> None:
        started: Final = asyncio.Event()
        cancelled: Final = asyncio.Event()

        async def llm_call() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        processing: Final = asyncio.create_task(
            self._drive_base_process_llm_request(
                monkeypatch,
                general_settings={"cancel_on_disconnect": cancel_on_disconnect},
                llm_call=llm_call,
                request=self._request([]),
                process_in_python=True,
            )
        )
        await started.wait()
        processing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await processing

        assert cancelled.is_set()

    async def _cut_a_responses_stream_mid_answer(
        self, monkeypatch: pytest.MonkeyPatch, general_settings: dict[str, object]
    ) -> tuple[ResponsesAPIStreamingIterator, asyncio.Event, asyncio.Event]:
        provider_finishes: Final = asyncio.Event()
        upstream_closed: Final = asyncio.Event()

        def event(event_type: str, sequence_number: int, status: str) -> bytes:
            body: Final = {
                "type": event_type,
                "sequence_number": sequence_number,
                "response": {
                    "id": "resp_cut_mid_answer",
                    "object": "response",
                    "created_at": 1700000000.0,
                    "model": "gpt-5.4-nano",
                    "status": status,
                    "output": [],
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                },
            }
            return f"data: {json.dumps(body)}\n\n".encode()

        class UpstreamStillGenerating:
            headers: dict[str, str] = {}

            async def aiter_bytes(self) -> AsyncGenerator[bytes, None]:
                yield event("response.created", 0, "in_progress")
                await provider_finishes.wait()
                yield event("response.completed", 1, "completed")

            async def aclose(self) -> None:
                upstream_closed.set()

        stream: Final = ResponsesAPIStreamingIterator(
            response=UpstreamStillGenerating(),
            model="gpt-5.4-nano",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=LiteLLMLoggingObj(
                model="gpt-5.4-nano",
                messages=[{"role": "user", "content": "write a long story"}],
                stream=True,
                call_type="aresponses",
                start_time=datetime.datetime(2026, 1, 1),
                litellm_call_id="cut-mid-answer",
                function_id="cut-mid-answer",
            ),
            request_data={"model": "gpt-5.4-nano", "input": "write a long story"},
            custom_llm_provider="openai",
        )

        async def llm_call() -> ResponsesAPIStreamingIterator:
            return stream

        await self._drive_base_process_llm_request(
            monkeypatch,
            general_settings=general_settings,
            llm_call=llm_call,
            request=self._request([]),
        )
        assert (await stream.__anext__()).type == "response.created"
        waiting_on_the_provider: Final = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0)
        waiting_on_the_provider.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting_on_the_provider
        await stream.aclose()
        return stream, provider_finishes, upstream_closed

    @pytest.mark.parametrize("cancel_on_disconnect", (True, 1, "true", "1", "yes"))
    async def test_cancel_mode_closes_a_cut_responses_stream_instead_of_reading_it_on(
        self, monkeypatch: pytest.MonkeyPatch, cancel_on_disconnect: object
    ) -> None:
        stream, provider_finishes, upstream_closed = await self._cut_a_responses_stream_mid_answer(
            monkeypatch, {"cancel_on_disconnect": cancel_on_disconnect}
        )
        provider_finishes.set()

        drained: Final = await asyncio.wait_for(settle_responses_stream_after_consumer_left(stream, drain=True), 5)

        assert drained is False
        assert stream.completed_response is None
        assert upstream_closed.is_set()

    @pytest.mark.parametrize(
        "general_settings",
        (
            {},
            {"cancel_on_disconnect": False},
            {"cancel_on_disconnect": "false"},
            {"cancel_on_disconnect": "0"},
            {"cancel_on_disconnect": "no"},
            {"cancel_on_disconnect": "off"},
        ),
    )
    async def test_without_cancel_mode_a_cut_responses_stream_is_read_on_to_its_final_response(
        self, monkeypatch: pytest.MonkeyPatch, general_settings: dict[str, object]
    ) -> None:
        stream, provider_finishes, upstream_closed = await self._cut_a_responses_stream_mid_answer(
            monkeypatch, general_settings
        )
        assert not upstream_closed.is_set()
        provider_finishes.set()

        await asyncio.wait_for(settle_responses_stream_after_consumer_left(stream, drain=True), 5)

        assert stream.completed_response is not None
        assert stream.completed_response.type == "response.completed"
        assert upstream_closed.is_set()

    async def test_499_still_fires_post_call_failure_hook(self):
        """Regression guard: the 499 path must NOT bypass post_call_failure_hook,
        which releases max_parallel_requests slots and fires spend/alerting
        callbacks (cf. #14457; P1 review finding on #25776/#27146)."""
        from litellm.proxy._types import ProxyException, UserAPIKeyAuth

        processor = ProxyBaseLLMRequestProcessing(data={})
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        with pytest.raises(ProxyException) as exc_info:
            await processor._handle_llm_api_exception(
                e=HTTPException(status_code=499, detail="Client disconnected the request"),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=proxy_logging_obj,
            )

        assert exc_info.value.code == "499"
        proxy_logging_obj.post_call_failure_hook.assert_awaited_once()


class TestAllmPassthroughRoutePostCallGuardrails:
    """
    Regression: non-streaming allm_passthrough_route responses are httpx.Response objects.
    The generic post_call_success_hook path passes them as-is, but our Bedrock guardrail
    handler short-circuits on non-dict inputs.  The fix buffers JSON responses before the
    hook so guardrails receive a dict (and output_parse_pii de-anonymisation works).
    """

    def _make_guardrail_cb(self, name: str = "presidio-pre-guard") -> MagicMock:
        from litellm.integrations.custom_guardrail import CustomGuardrail
        from litellm.types.guardrails import GuardrailEventHooks

        cb = MagicMock(spec=CustomGuardrail)
        cb.guardrail_name = name
        cb.event_hook = [GuardrailEventHooks.pre_call.value, GuardrailEventHooks.post_call.value]
        cb._event_hook_is_event_type = lambda et: et.value in cb.event_hook
        cb.should_run_guardrail = MagicMock(return_value=True)
        return cb

    @pytest.mark.asyncio
    async def test_post_call_hook_receives_parsed_dict_not_httpx_response(self, monkeypatch):
        """
        post_call_success_hook must be called with the parsed JSON dict when the
        non-streaming allm_passthrough_route response is application/json.
        """
        import json

        bedrock_response_body = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Hello, <PERSON_1>!"}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 8},
        }

        httpx_response = httpx.Response(
            status_code=200,
            content=json.dumps(bedrock_response_body).encode(),
            headers={"content-type": "application/json"},
        )

        received_responses = []

        async def capture_hook(data, user_api_key_dict, response):
            received_responses.append(response)
            return response

        cb = self._make_guardrail_cb()
        monkeypatch.setattr(litellm, "callbacks", [cb])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        monkeypatch.setattr(proxy_logging_obj, "post_call_success_hook", capture_hook)

        with patch.object(
            ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails_for_passthrough", return_value=True
        ):
            processing_obj = ProxyBaseLLMRequestProcessing(data={})
            result = await processing_obj._handle_non_streaming_allm_passthrough_route(
                response=httpx_response,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                custom_headers={},
                request_headers={},
            )

        assert len(received_responses) == 1
        assert isinstance(received_responses[0], dict), (
            "post_call_success_hook must receive parsed dict, not httpx.Response"
        )
        assert received_responses[0]["stopReason"] == "end_turn"
        assert isinstance(result, Response)
        body = json.loads(result.body)
        assert body["stopReason"] == "end_turn"

        ProxyLogging._callback_capabilities_cache.clear()

    @pytest.mark.asyncio
    async def test_non_dict_hook_return_falls_back_to_original_body(self, monkeypatch):
        """
        When post_call_success_hook returns a non-dict (e.g. a non-serializable
        object), the JSON branch must return the original body bytes unchanged
        rather than raising a TypeError from json.dumps.
        """
        import json

        original = {
            "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
            "stopReason": "end_turn",
        }
        httpx_response = httpx.Response(
            status_code=200,
            content=json.dumps(original).encode(),
            headers={"content-type": "application/json"},
        )

        async def non_dict_hook(data, user_api_key_dict, response):
            return object()

        cb = self._make_guardrail_cb()
        monkeypatch.setattr(litellm, "callbacks", [cb])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        monkeypatch.setattr(proxy_logging_obj, "post_call_success_hook", non_dict_hook)

        with patch.object(
            ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails_for_passthrough", return_value=True
        ):
            processing_obj = ProxyBaseLLMRequestProcessing(data={})
            result = await processing_obj._handle_non_streaming_allm_passthrough_route(
                response=httpx_response,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                custom_headers={},
                request_headers={},
            )

        assert isinstance(result, Response)
        assert json.loads(result.body) == original

        ProxyLogging._callback_capabilities_cache.clear()

    @pytest.mark.asyncio
    async def test_malformed_json_body_passes_through_without_500(self, monkeypatch):
        """
        A 2xx response advertising application/json but carrying a non-JSON body
        must pass the original bytes through unchanged instead of raising
        JSONDecodeError (which would surface as a 500). The post-call hook is
        never invoked since there is no dict to guardrail.
        """
        malformed_body = b"not-json-at-all"
        httpx_response = httpx.Response(
            status_code=200,
            content=malformed_body,
            headers={"content-type": "application/json"},
        )

        cb = self._make_guardrail_cb()
        monkeypatch.setattr(litellm, "callbacks", [cb])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        hook_spy = AsyncMock()
        monkeypatch.setattr(proxy_logging_obj, "post_call_success_hook", hook_spy)

        with patch.object(
            ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails_for_passthrough", return_value=True
        ):
            processing_obj = ProxyBaseLLMRequestProcessing(data={})
            result = await processing_obj._handle_non_streaming_allm_passthrough_route(
                response=httpx_response,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                custom_headers={},
                request_headers={},
            )

        hook_spy.assert_not_awaited()
        assert isinstance(result, Response)
        assert result.status_code == 200
        assert result.body == malformed_body

        ProxyLogging._callback_capabilities_cache.clear()

    @pytest.mark.asyncio
    async def test_no_aread_when_no_post_call_guardrails(self, monkeypatch):
        """
        When _has_post_call_guardrails_for_passthrough() is False the httpx
        response must not be read — the caller handles streaming or error paths
        normally.
        """
        import json

        httpx_response = httpx.Response(
            status_code=200,
            content=json.dumps({"output": "x"}).encode(),
            headers={"content-type": "application/json"},
        )
        spy_read = AsyncMock(wraps=httpx_response.aread)
        httpx_response.aread = spy_read

        monkeypatch.setattr(litellm, "callbacks", [])
        ProxyLogging._callback_capabilities_cache.clear()

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        hook_spy = AsyncMock()
        monkeypatch.setattr(proxy_logging_obj, "post_call_success_hook", hook_spy)

        with patch.object(
            ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails_for_passthrough", return_value=False
        ):
            processing_obj = ProxyBaseLLMRequestProcessing(data={})
            result = await processing_obj._handle_non_streaming_allm_passthrough_route(
                response=httpx_response,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                custom_headers={},
                request_headers={},
            )

        spy_read.assert_not_called()
        hook_spy.assert_not_called()
        assert result is None

        ProxyLogging._callback_capabilities_cache.clear()


def _build_event_stream_frame(event_type: str, payload: dict) -> bytes:
    import json
    import struct

    from botocore.eventstream import crc32 as esm_crc32

    payload_bytes = json.dumps(payload, separators=(",", ":")).encode()

    def _encode_str_header(name: str, value: str) -> bytes:
        name_b = name.encode()
        value_b = value.encode()
        return (
            struct.pack("!B", len(name_b))
            + name_b
            + struct.pack("!B", 7)  # type 7 = string
            + struct.pack("!H", len(value_b))
            + value_b
        )

    headers_bytes = (
        _encode_str_header(":event-type", event_type)
        + _encode_str_header(":content-type", "application/json")
        + _encode_str_header(":message-type", "event")
    )

    headers_length = len(headers_bytes)
    total_length = 12 + headers_length + len(payload_bytes) + 4
    prelude = struct.pack("!II", total_length, headers_length)
    prelude_crc_val = esm_crc32(prelude) & 0xFFFFFFFF
    prelude_crc_b = struct.pack("!I", prelude_crc_val)
    part_for_msg = prelude_crc_b + headers_bytes + payload_bytes
    msg_crc_val = esm_crc32(part_for_msg, prelude_crc_val) & 0xFFFFFFFF
    msg_crc_b = struct.pack("!I", msg_crc_val)
    return prelude + prelude_crc_b + headers_bytes + payload_bytes + msg_crc_b


class TestEventStreamAllmPassthroughRoute:
    @pytest.mark.asyncio
    async def test_bedrock_provider_dispatches_to_handler(self):
        stream_bytes = _build_event_stream_frame("messageStart", {"role": "assistant"})
        expected_bytes = _build_event_stream_frame("messageStart", {"role": "assistant"}) + b"extra"

        proxy_logging_obj = MagicMock()
        user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)

        with patch(
            "litellm.llms.bedrock.passthrough.guardrail_translation.handler.BedrockPassthroughGuardrailHandler.de_anonymize_event_stream",
            new=AsyncMock(return_value=expected_bytes),
        ) as mock_handler:
            processing_obj = ProxyBaseLLMRequestProcessing(data={"custom_llm_provider": "bedrock"})
            result = await processing_obj._handle_event_stream_allm_passthrough_route(
                body_bytes=stream_bytes,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
            )

        mock_handler.assert_awaited_once()
        assert result == expected_bytes

    @pytest.mark.asyncio
    async def test_non_bedrock_provider_returns_original_bytes(self):
        stream_bytes = _build_event_stream_frame("messageStart", {"role": "assistant"})
        proxy_logging_obj = MagicMock()

        processing_obj = ProxyBaseLLMRequestProcessing(data={"custom_llm_provider": "anthropic"})
        result = await processing_obj._handle_event_stream_allm_passthrough_route(
            body_bytes=stream_bytes,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
        )

        assert result is stream_bytes

    @pytest.mark.asyncio
    async def test_non_streaming_response_includes_custom_headers(self):
        import json

        body = {"output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}}}
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json", "content-length": "99"}
        mock_response.aread = AsyncMock(return_value=json.dumps(body).encode())

        async def mock_hook(data, user_api_key_dict, response):
            return response

        proxy_logging_obj = MagicMock()
        proxy_logging_obj.post_call_success_hook = mock_hook
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        custom_headers = {
            "x-litellm-call-id": "test-call-123",
            "x-litellm-model-id": "bedrock/claude",
            "content-length": "99",
        }

        with patch.object(
            ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails_for_passthrough", return_value=True
        ):
            processing_obj = ProxyBaseLLMRequestProcessing(data={})
            result = await processing_obj._handle_non_streaming_allm_passthrough_route(
                response=mock_response,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                custom_headers=custom_headers,
                request_headers={},
            )

        assert result is not None
        assert result.headers.get("x-litellm-call-id") == "test-call-123"
        assert result.headers.get("x-litellm-model-id") == "bedrock/claude"
        # content-length from custom_headers is filtered; Starlette sets the correct value from body
        assert result.headers.get("content-length") != "99"


class TestAllmPassthroughStreamingProviderGate:
    """
    Regression: the streaming-buffer gate for allm_passthrough_route must only
    fire for provider+endpoint pairs that have an event-stream guardrail handler
    able to rewrite frames (Bedrock converse-stream).

    A non-Bedrock streaming passthrough response must keep streaming even when a
    post-call guardrail is registered globally, instead of being silently
    buffered into a non-streaming Response. A Bedrock endpoint the Converse
    handler cannot rewrite (e.g. invoke-with-response-stream) must also keep
    streaming. Only converse-stream is buffered so its frames can be
    de-anonymized.
    """

    def _build_processing_obj(self, custom_llm_provider: str, endpoint: str = "") -> ProxyBaseLLMRequestProcessing:
        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "call-123"
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None
        data = {
            "custom_llm_provider": custom_llm_provider,
            "endpoint": endpoint,
            "litellm_logging_obj": logging_obj,
        }
        return ProxyBaseLLMRequestProcessing(data=data)

    async def _run(self, processing_obj, monkeypatch, chunks, stream=None, proxy_logging_obj=None, request=None):
        import litellm.proxy.common_request_processing as crp
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        async def streaming_response():
            for chunk in chunks:
                yield chunk

        upstream_stream = stream if stream is not None else streaming_response()

        async def fake_route_request(**kwargs):
            async def _llm_call():
                return upstream_stream

            return _llm_call()

        monkeypatch.setattr(crp, "route_request", fake_route_request)

        proxy_logging_obj = proxy_logging_obj if proxy_logging_obj is not None else MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock()

        return await processing_obj.base_process_llm_request(
            request=request if request is not None else MagicMock(spec=Request, headers={}),
            fastapi_response=Response(),
            user_api_key_dict=RealUserAPIKeyAuth(api_key="sk-test"),
            route_type="allm_passthrough_route",
            proxy_logging_obj=proxy_logging_obj,
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=None,
            llm_router=None,
            skip_pre_call_logic=True,
        )

    @pytest.mark.asyncio
    async def test_client_disconnect_closes_unbuffered_passthrough_stream(self, monkeypatch):
        """Starlette abandons the body iterator when the client disconnects, so the
        unbuffered passthrough branch must return _UpstreamClosingStreamingResponse,
        whose shielded cleanup closes the upstream stream; that close is what flushes
        buffered passthrough usage into spend logs."""
        processing_obj = self._build_processing_obj("gigachat")
        monkeypatch.setattr(litellm, "callbacks", [])
        upstream_closed = asyncio.Event()

        async def hanging_stream():
            try:
                yield b"chunk-1"
                await asyncio.Event().wait()
            finally:
                upstream_closed.set()

        result = await self._run(processing_obj, monkeypatch, [], stream=hanging_stream())

        assert isinstance(result, _UpstreamClosingStreamingResponse)

        first_chunk_sent = asyncio.Event()

        async def receive():
            await first_chunk_sent.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        await result({"type": "http"}, receive, send)
        await asyncio.wait_for(upstream_closed.wait(), timeout=5)

    @pytest.mark.asyncio
    async def test_non_bedrock_stream_is_not_buffered(self, monkeypatch):
        processing_obj = self._build_processing_obj("anthropic")
        chunks = [b"chunk-1", b"chunk-2"]

        with (
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails",
                return_value=False,
            ),
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails_for_passthrough",
                return_value=True,
            ),
        ):
            result = await self._run(processing_obj, monkeypatch, chunks)

        assert isinstance(result, StreamingResponse)
        streamed = [chunk async for chunk in result.body_iterator]
        assert streamed == chunks

    @staticmethod
    def _converse_frame(event_type: str, payload: dict) -> bytes:
        import struct
        from binascii import crc32

        headers = b"".join(
            bytes((len(name),)) + name + b"\x07" + struct.pack("!H", len(value)) + value
            for name, value in (
                (b":event-type", event_type.encode()),
                (b":content-type", b"application/json"),
                (b":message-type", b"event"),
            )
        )
        body = json.dumps(payload).encode()
        prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
        message = prelude + struct.pack("!I", crc32(prelude)) + headers + body
        return message + struct.pack("!I", crc32(message))

    def _converse_stream(self) -> list[bytes]:
        return [
            self._converse_frame("messageStart", {"role": "assistant"}),
            self._converse_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello"}}),
            self._converse_frame("contentBlockStop", {"contentBlockIndex": 0}),
            self._converse_frame("messageStop", {"stopReason": "end_turn"}),
        ]

    @staticmethod
    def _apply_guardrail(**kwargs):
        from litellm.integrations.custom_guardrail import CustomGuardrail

        class _ApplyGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        return _ApplyGuardrail(guardrail_name="scan", event_hook="post_call", default_on=True, **kwargs)

    @staticmethod
    def _success_hook_guardrail():
        from litellm.integrations.custom_guardrail import CustomGuardrail

        class _SuccessHookGuardrail(CustomGuardrail):
            async def async_post_call_success_hook(self, data, user_api_key_dict, response):
                return response

        return _SuccessHookGuardrail(guardrail_name="whole", event_hook="post_call", default_on=True)

    @staticmethod
    def _native_hooks_guardrail():
        from litellm.integrations.custom_guardrail import CustomGuardrail

        class _NativeHooksGuardrail(CustomGuardrail):
            use_native_lifecycle_hooks = True

            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        return _NativeHooksGuardrail(guardrail_name="native", event_hook="post_call", default_on=True)

    @classmethod
    def _release_on_scan_guardrail(cls):
        guardrail = cls._apply_guardrail()
        guardrail.streaming_buffer_until_moderated = True
        guardrail.streaming_buffer_release_on_scan = True
        return guardrail

    @classmethod
    def _parallel_guardrail(cls):
        return cls._apply_guardrail(run_in_parallel=True)

    @staticmethod
    def _holding_release_on_scan_guardrail():
        from litellm.integrations.custom_guardrail import CustomGuardrail

        class _HoldingGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

            async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
                async for item in response:
                    yield item

        guardrail = _HoldingGuardrail(guardrail_name="held", event_hook="post_call", default_on=True)
        guardrail.streaming_buffer_release_on_scan = True
        return guardrail

    @staticmethod
    def _recording_upstream(frames: list[bytes], events: list[str]):
        class _Upstream:
            def __init__(self) -> None:
                self._frames = iter(frames)

            def __aiter__(self):
                return self

            async def __anext__(self) -> bytes:
                frame = next(self._frames, None)
                if frame is None:
                    raise StopAsyncIteration
                return frame

            async def aclose(self) -> None:
                events.append("upstream closed")

            async def wait_for_spend_flush(self) -> bool:
                events.append("spend logged")
                return True

        return _Upstream()

    async def _run_converse_stream(
        self,
        monkeypatch,
        guardrail,
        chunks,
        event_stream_hook=None,
        stream=None,
        failure_hook=None,
        read_body=True,
        request=None,
        endpoint="model/us.amazon.nova-lite-v1:0/converse-stream",
        model="us.amazon.nova-lite-v1:0",
        post_call_guarded=True,
        request_body=None,
    ):
        processing_obj = self._build_processing_obj("bedrock", endpoint)
        processing_obj.data["litellm_logging_obj"].model = model
        processing_obj.data["data"] = request_body
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        recorded: dict = {}

        async def relay_frames(response, user_api_key_dict, request_data, guardrails):
            recorded["guardrails"] = list(guardrails)
            async for item in response:
                yield item

        self._proxy_logging_obj = MagicMock(spec=ProxyLogging)
        self._proxy_logging_obj.async_post_call_event_stream_iterator_hook = event_stream_hook or relay_frames
        self._proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None, side_effect=failure_hook)
        with (
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails",
                return_value=False,
            ),
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails_for_passthrough",
                return_value=post_call_guarded,
            ),
            patch(
                "litellm.llms.bedrock.passthrough.guardrail_translation.handler."
                "BedrockPassthroughGuardrailHandler.de_anonymize_event_stream",
                new=AsyncMock(return_value=b"modified-body"),
            ) as mock_handler,
        ):
            result = await self._run(
                processing_obj,
                monkeypatch,
                chunks,
                stream=stream,
                proxy_logging_obj=self._proxy_logging_obj,
                request=request,
            )
            body = (
                b"".join([chunk async for chunk in result.body_iterator])
                if isinstance(result, StreamingResponse) and read_body
                else None
                if isinstance(result, StreamingResponse)
                else result.body
            )
        return result, body, mock_handler, recorded

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "guardrail_factory",
        [
            "_success_hook_guardrail",
            "_native_hooks_guardrail",
            "_mask_response_guardrail",
            "_release_on_scan_guardrail",
            "_holding_release_on_scan_guardrail",
            "_parallel_guardrail",
        ],
    )
    @pytest.mark.parametrize(
        ("endpoint", "model", "request_body"),
        [
            ("model/us.amazon.nova-lite-v1:0/converse-stream", "us.amazon.nova-lite-v1:0", None),
            (
                "model/us.anthropic.claude-sonnet-5-v1:0/invoke-with-response-stream",
                "us.anthropic.claude-sonnet-5-v1:0",
                None,
            ),
            (
                "model/abc/invoke-with-response-stream",
                "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
                {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 8, "messages": []},
            ),
        ],
        ids=["converse-stream", "claude-invoke-stream", "claude-invoke-stream-behind-an-application-inference-profile"],
    )
    async def test_bedrock_stream_is_buffered_for_a_guardrail_that_needs_the_whole_response(
        self,
        monkeypatch: pytest.MonkeyPatch,
        guardrail_factory: str,
        endpoint: str,
        model: str,
        request_body: Mapping[str, object] | None,
    ):
        guardrail = (
            self._apply_guardrail(mask_response_content=True)
            if guardrail_factory == "_mask_response_guardrail"
            else getattr(self, guardrail_factory)()
        )

        result, body, mock_handler, recorded = await self._run_converse_stream(
            monkeypatch,
            guardrail,
            [b"raw-1", b"raw-2"],
            endpoint=endpoint,
            model=model,
            request_body=request_body,
        )

        assert isinstance(result, Response)
        assert not isinstance(result, StreamingResponse)
        assert body == b"modified-body"
        assert result.headers["content-type"] == "application/vnd.amazon.eventstream"
        mock_handler.assert_awaited_once()
        assert recorded == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "streaming_flags",
        [
            {},
            {"streaming_buffer_release_on_scan": True},
            {
                "streaming_buffer_until_moderated": True,
                "streaming_buffer_release_on_scan": True,
                "streaming_end_of_stream_only": True,
            },
        ],
        ids=["sampled", "release-on-scan-while-sampled", "release-on-scan-at-end-of-stream-only"],
    )
    async def test_bedrock_converse_stream_relays_frames_for_an_apply_guardrail_guardrail(
        self, monkeypatch, streaming_flags
    ):
        guardrail = self._apply_guardrail()
        for name, value in streaming_flags.items():
            setattr(guardrail, name, value)
        stream = b"".join(self._converse_stream())

        result, body, mock_handler, recorded = await self._run_converse_stream(
            monkeypatch, guardrail, [stream[:20], stream[20:]]
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert result.headers["content-type"] == "application/vnd.amazon.eventstream"
        assert body == stream
        assert recorded == {"guardrails": [(guardrail, False)]}
        mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_failure_after_the_first_frame_ends_with_an_exception_frame(
        self, monkeypatch
    ):
        from botocore.eventstream import EventStreamBuffer

        from litellm.exceptions import GuardrailRaisedException

        async def block_after_first_frame(response, user_api_key_dict, request_data, guardrails):
            async for item in response:
                yield item
                raise GuardrailRaisedException(
                    guardrail_name="scan", message="Violated guardrail policy", should_wrap_with_default_message=False
                )

        frames = self._converse_stream()
        result, body, _, _ = await self._run_converse_stream(
            monkeypatch, self._apply_guardrail(), frames, event_stream_hook=block_after_first_frame
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert body.startswith(frames[0])
        buffer = EventStreamBuffer()
        buffer.add_data(body[len(frames[0]) :])
        messages = list(buffer)
        assert [(m.headers[":message-type"], m.headers[":exception-type"]) for m in messages] == [
            ("exception", "validationException")
        ]
        assert json.loads(messages[0].payload) == {"message": "Violated guardrail policy"}
        self._proxy_logging_obj.post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_failure_after_the_first_frame_logs_the_upstream_spend_first(
        self, monkeypatch
    ):
        from litellm.exceptions import GuardrailRaisedException

        events: list[str] = []
        frames = self._converse_stream()

        async def block_after_first_frame(response, user_api_key_dict, request_data, guardrails):
            async for item in response:
                yield item
                raise GuardrailRaisedException(
                    guardrail_name="scan", message="Violated guardrail policy", should_wrap_with_default_message=False
                )

        async def failure_hook(**kwargs):
            events.append("failure hook")

        result, _, _, _ = await self._run_converse_stream(
            monkeypatch,
            self._apply_guardrail(),
            frames,
            event_stream_hook=block_after_first_frame,
            stream=self._recording_upstream(frames, events),
            failure_hook=failure_hook,
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert events[:3] == ["upstream closed", "spend logged", "failure hook"]

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_block_raised_after_the_first_frame_runs_the_failure_hook(self, monkeypatch):
        from botocore.eventstream import EventStreamBuffer

        async def block_after_first_frame(response, user_api_key_dict, request_data, guardrails):
            async for item in response:
                yield item
                raise HTTPException(status_code=400, detail="Violated guardrail policy")

        frames = self._converse_stream()
        result, body, _, _ = await self._run_converse_stream(
            monkeypatch, self._apply_guardrail(), frames, event_stream_hook=block_after_first_frame
        )

        assert body.startswith(frames[0])
        buffer = EventStreamBuffer()
        buffer.add_data(body[len(frames[0]) :])
        messages = list(buffer)
        assert [(m.headers[":message-type"], m.headers[":exception-type"]) for m in messages] == [
            ("exception", "validationException")
        ]
        assert json.loads(messages[0].payload) == {"message": "Violated guardrail policy"}
        self._proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
        assert self._proxy_logging_obj.post_call_failure_hook.await_args.kwargs["original_exception"].status_code == 400

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_failing_after_an_empty_upstream_raises(self, monkeypatch):
        async def fail_at_the_end(response, user_api_key_dict, request_data, guardrails):
            async for item in response:
                yield item
            raise HTTPException(status_code=503, detail="guardrail unavailable")

        with pytest.raises(HTTPException) as raised:
            await self._run_converse_stream(monkeypatch, self._apply_guardrail(), [], event_stream_hook=fail_at_the_end)

        assert raised.value.status_code == 503

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_closed_before_its_body_starts_closes_the_guardrails_and_the_upstream(
        self, monkeypatch
    ):
        events: list[str] = []
        frames = self._converse_stream()

        async def scan(response, user_api_key_dict, request_data, guardrails):
            try:
                async for item in response:
                    yield item
            finally:
                events.append("guardrails closed")

        result, _, _, _ = await self._run_converse_stream(
            monkeypatch,
            self._apply_guardrail(),
            frames,
            event_stream_hook=scan,
            stream=self._recording_upstream(frames, events),
            read_body=False,
        )
        await result.upstream_generator.aclose()

        assert events == ["guardrails closed", "upstream closed"]

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_client_leaving_a_held_stream_before_its_first_frame_gets_a_499(
        self, monkeypatch
    ):
        events: list[str] = []
        frames = self._converse_stream()
        first_frame_read = asyncio.Event()
        release_budget = AsyncMock()
        monkeypatch.setattr(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation_on_cancel", release_budget
        )

        class _SlowUpstream:
            def __init__(self) -> None:
                self._frames = iter(frames)

            def __aiter__(self):
                return self

            async def __anext__(self) -> bytes:
                frame = next(self._frames, None)
                if frame is None:
                    raise StopAsyncIteration
                if first_frame_read.is_set():
                    await asyncio.Event().wait()
                first_frame_read.set()
                return frame

            async def aclose(self) -> None:
                events.append("upstream closed")

            async def wait_for_spend_flush(self) -> bool:
                events.append("spend logged")
                return True

        async def hold_until_the_end(response, user_api_key_dict, request_data, guardrails):
            held = [item async for item in response]
            for item in held:
                yield item

        async def client_leaves_once_the_upstream_answers():
            await first_frame_read.wait()
            return {"type": "http.disconnect"}

        request = MagicMock(spec=Request, headers={})
        request.receive = client_leaves_once_the_upstream_answers

        result, body, _, _ = await asyncio.wait_for(
            self._run_converse_stream(
                monkeypatch,
                self._apply_guardrail(),
                frames,
                event_stream_hook=hold_until_the_end,
                stream=_SlowUpstream(),
                request=request,
            ),
            timeout=5,
        )

        assert isinstance(result, JSONResponse)
        assert result.status_code == 499
        assert json.loads(body)["error"]["type"] == "client_disconnect"
        assert events[-1] == "spend logged"
        assert "upstream closed" in events
        self._proxy_logging_obj.post_call_failure_hook.assert_not_awaited()
        release_budget.assert_not_awaited()
        self._proxy_logging_obj.arelease_max_parallel_requests_on_disconnect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_client_leaving_before_bedrock_answers_releases_what_the_request_holds(
        self, monkeypatch
    ):
        events: list[str] = []
        release_budget = AsyncMock()
        monkeypatch.setattr(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation_on_cancel", release_budget
        )

        class _SilentUpstream:
            def __aiter__(self):
                return self

            async def __anext__(self) -> bytes:
                await asyncio.Event().wait()
                raise StopAsyncIteration

            async def aclose(self) -> None:
                events.append("upstream closed")

            async def wait_for_spend_flush(self) -> bool:
                return False

        async def client_leaves():
            return {"type": "http.disconnect"}

        request = MagicMock(spec=Request, headers={})
        request.receive = client_leaves

        result, _, _, _ = await asyncio.wait_for(
            self._run_converse_stream(
                monkeypatch, self._apply_guardrail(), [], stream=_SilentUpstream(), request=request
            ),
            timeout=5,
        )

        assert isinstance(result, JSONResponse)
        assert result.status_code == 499
        assert "upstream closed" in events
        release_budget.assert_awaited_once_with(None)
        self._proxy_logging_obj.arelease_max_parallel_requests_on_disconnect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_bedrock_converse_stream_failure_before_the_first_frame_raises(self, monkeypatch):
        events: list[str] = []
        frames = self._converse_stream()

        async def block_before_any_frame(response, user_api_key_dict, request_data, guardrails):
            async for _ in response:
                raise HTTPException(status_code=400, detail="Violated guardrail policy")
            yield b""

        with pytest.raises(HTTPException) as raised:
            await self._run_converse_stream(
                monkeypatch,
                self._apply_guardrail(),
                frames,
                event_stream_hook=block_before_any_frame,
                stream=self._recording_upstream(frames, events),
            )

        assert raised.value.status_code == 400
        assert events[-1] == "spend logged"
        assert "upstream closed" in events
        self._proxy_logging_obj.post_call_failure_hook.assert_not_awaited()

    def _invoke_stream(self) -> list[bytes]:
        import base64

        return [
            self._converse_frame("chunk", {"bytes": base64.b64encode(json.dumps(event).encode()).decode()})
            for event in (
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            )
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "request_body"),
        [
            ("us.anthropic.claude-sonnet-5-v1:0", None),
            (
                "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
                {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 8, "messages": []},
            ),
        ],
        ids=["claude-model-id", "application-inference-profile-with-a-claude-body"],
    )
    async def test_bedrock_invoke_stream_of_a_claude_model_is_relayed_and_scanned_for_its_text(
        self, monkeypatch: pytest.MonkeyPatch, model: str, request_body: Mapping[str, object] | None
    ):
        from litellm.integrations.custom_guardrail import CustomGuardrail
        from litellm.llms.pass_through.guardrail_translation.handler import LlmPassthroughRouteHandler

        guardrail = self._apply_guardrail()
        scanned: dict[str, object] = {}

        async def scan_relayed(
            response: AsyncIterable[object],
            user_api_key_dict: ProxyUserAPIKeyAuth,
            request_data: dict[str, object],
            guardrails: Sequence[tuple[CustomGuardrail, bool]],
        ) -> AsyncGenerator[object, None]:
            items = [item async for item in response]
            scanned["guardrails"] = list(guardrails)
            scanned["texts"] = LlmPassthroughRouteHandler().get_streaming_scan_key(items).texts
            for item in items:
                yield item

        stream = b"".join(self._invoke_stream())
        result, body, mock_handler, _ = await self._run_converse_stream(
            monkeypatch,
            guardrail,
            [stream[:20], stream[20:]],
            event_stream_hook=scan_relayed,
            endpoint=f"model/{model}/invoke-with-response-stream",
            model=model,
            request_body=request_body,
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert result.headers["content-type"] == "application/vnd.amazon.eventstream"
        assert body == stream
        assert scanned == {"guardrails": [(guardrail, False)], "texts": ("Hello",)}
        mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bedrock_invoke_stream_of_a_claude_model_without_a_post_call_guardrail_streams_as_received(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        result, body, mock_handler, recorded = await self._run_converse_stream(
            monkeypatch,
            self._apply_guardrail(),
            [b"raw-1", b"raw-2"],
            endpoint="model/us.anthropic.claude-sonnet-5-v1:0/invoke-with-response-stream",
            model="us.anthropic.claude-sonnet-5-v1:0",
            post_call_guarded=False,
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert body == b"raw-1raw-2"
        assert recorded == {}
        mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "guardrail_factory"),
        [
            ("meta.llama4-maverick-17b-instruct-v1:0", "_apply_guardrail"),
            ("meta.llama4-maverick-17b-instruct-v1:0", "_success_hook_guardrail"),
        ],
        ids=["guardrail-the-relay-scans", "guardrail-that-needs-the-whole-response"],
    )
    async def test_bedrock_invoke_stream_of_a_model_without_a_stream_translation_streams_as_received(
        self, monkeypatch: pytest.MonkeyPatch, model: str, guardrail_factory: str
    ):
        result, body, mock_handler, recorded = await self._run_converse_stream(
            monkeypatch,
            getattr(self, guardrail_factory)(),
            [b"raw-1", b"raw-2"],
            endpoint=f"model/{model}/invoke-with-response-stream",
            model=model,
        )

        assert isinstance(result, _UpstreamClosingStreamingResponse)
        assert body == b"raw-1raw-2"
        assert recorded == {}
        mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bedrock_invoke_stream_is_not_buffered(self, monkeypatch):
        processing_obj = self._build_processing_obj(
            "bedrock", "model/us.amazon.nova-lite-v1:0/invoke-with-response-stream"
        )
        chunks = [b"raw-1", b"raw-2"]

        with (
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails",
                return_value=False,
            ),
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails_for_passthrough",
                return_value=True,
            ),
            patch(
                "litellm.llms.bedrock.passthrough.guardrail_translation.handler."
                "BedrockPassthroughGuardrailHandler.de_anonymize_event_stream",
                new=AsyncMock(return_value=b"modified-body"),
            ) as mock_handler,
        ):
            result = await self._run(processing_obj, monkeypatch, chunks)

        assert isinstance(result, StreamingResponse)
        streamed = [chunk async for chunk in result.body_iterator]
        assert streamed == chunks
        mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bedrock_invoke_stream_sets_event_stream_content_type(self, monkeypatch):
        """
        Regression for LIT-4561. The unbuffered Bedrock event-stream relay
        (invoke-with-response-stream, no post-call guardrail rewriting) must set
        content-type: application/vnd.amazon.eventstream instead of emitting no
        content-type header at all, which trips Claude Code's content-type guard
        added in 2.1.208
        """
        processing_obj = self._build_processing_obj(
            "bedrock", "model/us.anthropic.claude-sonnet-4-20250514-v1:0/invoke-with-response-stream"
        )
        chunks = [b"raw-1", b"raw-2"]

        with (
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails",
                return_value=False,
            ),
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails_for_passthrough",
                return_value=False,
            ),
        ):
            result = await self._run(processing_obj, monkeypatch, chunks)

        assert isinstance(result, StreamingResponse)
        assert result.media_type == "application/vnd.amazon.eventstream"
        assert result.headers["content-type"] == "application/vnd.amazon.eventstream"
        streamed = [chunk async for chunk in result.body_iterator]
        assert streamed == chunks

    @pytest.mark.asyncio
    async def test_non_bedrock_stream_keeps_default_content_type(self, monkeypatch):
        """
        A provider with no registered event-stream media type must not have one
        forced onto its unbuffered stream, so the response default is unchanged
        """
        processing_obj = self._build_processing_obj("anthropic")
        chunks = [b"chunk-1", b"chunk-2"]

        with (
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails",
                return_value=False,
            ),
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "_has_post_call_guardrails_for_passthrough",
                return_value=False,
            ),
        ):
            result = await self._run(processing_obj, monkeypatch, chunks)

        assert isinstance(result, StreamingResponse)
        assert result.media_type is None
        assert "content-type" not in result.headers


class TestResponseCostHeaderForTypedDictResponses:
    """
    Regression for LIT-4076. x-litellm-response-cost went missing on Anthropic
    /v1/messages and Google :generateContent even though it appeared on
    /chat/completions and /responses. /v1/messages returns a TypedDict that cannot
    hold _hidden_params at all, and :generateContent carries _hidden_params but no
    synchronously-populated response_cost. In both cases the raw response_cost is
    empty at header-build time. The non-streaming header build now recovers the cost
    from the logging object whenever the response itself never recorded one, while
    leaving object responses (ModelResponse etc.) untouched.
    """

    def _build_logging_obj(self, *, model_call_details, response_cost_calculator):
        logging_obj = Logging(
            model="unknown",
            messages=[],
            stream=False,
            call_type="acompletion",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="header-call",
            function_id="header-function",
        )
        logging_obj.update_environment_variables(model="unknown", litellm_params={}, optional_params={})
        logging_obj.model_call_details.update(model_call_details)
        logging_obj.response_cost_calculator = response_cost_calculator
        return logging_obj

    async def _drive_non_streaming(
        self, *, monkeypatch, response, logging_obj, route_type, return_result=False, client_model=None
    ):
        import litellm.proxy.common_request_processing as crp
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        async def fake_route_request(**kwargs):
            async def _llm_call():
                return response

            return _llm_call()

        monkeypatch.setattr(crp, "route_request", fake_route_request)

        async def fake_post_call_success_hook(data, user_api_key_dict, response):
            return response

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})
        proxy_logging_obj.post_call_success_hook = fake_post_call_success_hook

        fastapi_response = Response()
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"litellm_logging_obj": logging_obj, **({"model": client_model} if client_model else {})}
        )

        with patch.object(
            ProxyBaseLLMRequestProcessing,
            "_has_post_call_guardrails",
            return_value=False,
        ):
            result = await processing_obj.base_process_llm_request(
                request=MagicMock(spec=Request, headers={}),
                fastapi_response=fastapi_response,
                user_api_key_dict=RealUserAPIKeyAuth(api_key="sk-test"),
                route_type=route_type,
                proxy_logging_obj=proxy_logging_obj,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                select_data_generator=None,
                llm_router=None,
                skip_pre_call_logic=True,
            )
        if return_result:
            return fastapi_response, result
        return fastapi_response

    @pytest.mark.asyncio
    async def test_messages_typeddict_emits_cost_header_from_stored_cost(self, monkeypatch):
        from litellm.types.utils import AnthropicMessagesResponse

        response = AnthropicMessagesResponse(
            id="msg_1",
            type="message",
            role="assistant",
            content=[{"type": "text", "text": "hi"}],
            model="claude-haiku-4-5",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        recompute = MagicMock(return_value=999.0)
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 0.00123},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="anthropic_messages",
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.00123"
        recompute.assert_not_called()

    @pytest.mark.asyncio
    async def test_messages_cost_recompute_prices_provider_model_not_client_alias(self, monkeypatch):
        """
        Regression for LIT-6339 / GH #38578. The header cost recompute ran after the
        response model had already been restamped to the client alias, so /v1/messages
        priced a Together deployment by its alias (tripping the parameter-size bucket)
        while recorded spend used the registry rate. The recompute must see the
        provider-reported model; the body must still return the client alias.
        """
        from litellm.types.utils import AnthropicMessagesResponse

        response = AnthropicMessagesResponse(
            id="msg_1",
            type="message",
            role="assistant",
            content=[{"type": "text", "text": "hi"}],
            model="meta-models/Muse-Glimmer-30B",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        cost_by_model_at_recompute_time: Final = {
            "meta-models/Muse-Glimmer-30B": 0.003,
            "muse-glimmer-30b": 0.007,
        }
        recompute = MagicMock(side_effect=lambda result: cost_by_model_at_recompute_time[result["model"]])
        logging_obj = self._build_logging_obj(
            model_call_details={},
            response_cost_calculator=recompute,
        )

        fastapi_response, result = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="anthropic_messages",
            client_model="muse-glimmer-30b",
            return_result=True,
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.003"
        assert result["model"] == "muse-glimmer-30b"
        recompute.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_content_typeddict_emits_cost_header_via_recompute(self, monkeypatch):
        from litellm.types.llms.vertex_ai import GenerateContentResponseBody

        response = GenerateContentResponseBody(
            candidates=[{"content": {"parts": [{"text": "hi"}], "role": "model"}}],
            usageMetadata={
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        )
        recompute = MagicMock(return_value=0.00456)
        logging_obj = self._build_logging_obj(
            model_call_details={},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="agenerate_content",
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.00456"
        recompute.assert_called_once()
        assert recompute.call_args.kwargs["result"] is response

    @pytest.mark.asyncio
    async def test_generate_content_emits_real_nonzero_cost_header_from_usage_metadata(self, monkeypatch):
        """
        End-to-end regression for LIT-4076 using the real cost calculator (not a
        mock). A native :generateContent body reports tokens under usageMetadata,
        which the cost calculator did not read, so the synchronously-recovered
        cost was 0.0 and the header was dropped even though the async logging path
        billed a real non-zero amount. The header must now carry the true cost.
        """
        from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
        from litellm.types.llms.vertex_ai import GenerateContentResponseBody
        from litellm.types.utils import ModelResponse, Usage

        response = GenerateContentResponseBody(
            candidates=[{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
            usageMetadata={
                "promptTokenCount": 1000,
                "candidatesTokenCount": 500,
                "totalTokenCount": 1500,
            },
        )

        real_logging = LiteLLMLoggingObj(
            model="gemini-2.5-flash",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="agenerate_content",
            start_time=None,
            litellm_call_id="call-lit4076-real",
            function_id="fn",
        )
        real_logging.model_call_details["custom_llm_provider"] = "gemini"
        real_logging.optional_params = {}

        logging_obj = self._build_logging_obj(
            model_call_details={},
            response_cost_calculator=real_logging.response_cost_calculator,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="agenerate_content",
        )

        expected_cost = litellm.completion_cost(
            completion_response=ModelResponse(
                model="gemini-2.5-flash",
                usage=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            ),
            model="gemini-2.5-flash",
            custom_llm_provider="gemini",
        )
        assert expected_cost > 0
        assert float(fastapi_response.headers["x-litellm-response-cost"]) == pytest.approx(expected_cost)

    @pytest.mark.asyncio
    async def test_generate_content_with_hidden_params_emits_cost_header(self, monkeypatch):
        """
        Models the real :generateContent response: it DOES carry a _hidden_params
        attribute (which is why x-litellm-model-group / x-litellm-model-api-base
        appear), but no response_cost is populated synchronously at header-build
        time. The cost is only available on the logging object. The previous
        ``not hasattr(response, "_hidden_params")`` guard skipped recovery here, so
        x-litellm-response-cost went missing even though the cost was computed.
        """
        from types import SimpleNamespace

        response = SimpleNamespace(
            _hidden_params={
                "additional_headers": {"x-litellm-model-group": "gemini-2.5-flash"},
            }
        )
        recompute = MagicMock(return_value=999.0)
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 0.0004521},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="agenerate_content",
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.0004521"
        assert fastapi_response.headers["x-litellm-model-group"] == "gemini-2.5-flash"
        recompute.assert_not_called()

    @pytest.mark.asyncio
    async def test_generate_content_with_hidden_params_zero_cost_drops_header(self, monkeypatch):
        """
        A recovered cost of 0 must normalize to a dropped header, exactly like
        /chat/completions, so :generateContent does not start emitting
        x-litellm-response-cost: 0.0 where nothing was emitted before.
        """
        from types import SimpleNamespace

        response = SimpleNamespace(
            _hidden_params={
                "additional_headers": {"x-litellm-model-group": "gemini-2.5-flash"},
            }
        )
        recompute = MagicMock(return_value=999.0)
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 0.0},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="agenerate_content",
        )

        assert "x-litellm-response-cost" not in fastapi_response.headers
        recompute.assert_not_called()

    @pytest.mark.asyncio
    async def test_object_response_with_hidden_params_is_unaffected(self, monkeypatch):
        from types import SimpleNamespace

        response = SimpleNamespace(_hidden_params={"response_cost": 0.009})
        recompute = MagicMock(side_effect=AssertionError("must not recompute for object responses"))
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 123.0},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="acompletion",
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.009"
        recompute.assert_not_called()

    @pytest.mark.asyncio
    async def test_object_response_zero_cost_drops_header_like_chat_completions(self, monkeypatch):
        from types import SimpleNamespace

        response = SimpleNamespace(_hidden_params={"response_cost": 0.0})
        recompute = MagicMock(side_effect=AssertionError("must not recompute for object responses"))
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 0.00789},
            response_cost_calculator=recompute,
        )

        fastapi_response = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="acompletion",
        )

        assert "x-litellm-response-cost" not in fastapi_response.headers
        recompute.assert_not_called()

    @pytest.mark.asyncio
    async def test_messages_typeddict_does_not_leak_hidden_params_into_response_body(self, monkeypatch):
        """
        Router.set_response_headers now writes rate-limit headers onto dict-shaped
        responses (e.g. Anthropic /v1/messages, whose AnthropicMessagesResponse is a
        TypedDict) via response["_hidden_params"] = ... . Unlike a pydantic model's
        private attribute, that key is indistinguishable from any other dict key and
        would otherwise serialize verbatim into the client-facing JSON body, leaking
        response_cost/model_id/api_base/fallback errors. base_process_llm_request
        must strip it before returning the response to the endpoint layer.
        """
        from litellm.types.utils import AnthropicMessagesResponse

        response = AnthropicMessagesResponse(
            id="msg_1",
            type="message",
            role="assistant",
            content=[{"type": "text", "text": "hi"}],
            model="claude-haiku-4-5",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        response["_hidden_params"] = {
            "additional_headers": {"x-ratelimit-limit-input-tokens": "25"},
            "response_cost": 0.00123,
            "model_id": "internal-deployment-id",
        }
        logging_obj = self._build_logging_obj(
            model_call_details={"response_cost": 0.00123},
            response_cost_calculator=MagicMock(return_value=999.0),
        )

        fastapi_response, result = await self._drive_non_streaming(
            monkeypatch=monkeypatch,
            response=response,
            logging_obj=logging_obj,
            route_type="anthropic_messages",
            return_result=True,
        )

        assert "_hidden_params" not in result
        assert fastapi_response.headers["x-ratelimit-limit-input-tokens"] == "25"
        assert fastapi_response.headers["x-litellm-response-cost"] == "0.00123"


class TestCostHeadersForCallsPricedAtZero:
    """
    Regression for LIT-5602. Pricing responses reads and vector-store management routes at
    zero dropped the entire x-litellm-response-cost family off those replies: the header
    build reads a falsy zero as "this response never recorded a cost" and filters it out,
    and a call that returns before pricing stores no cost breakdown for the component
    headers to read. A client parsing the cost off a read got a KeyError where it had
    previously been handed a number. Those calls now advertise the whole family at zero.
    """

    @staticmethod
    def _responses_read(*, background=False):
        from litellm.types.llms.openai import ResponsesAPIResponse

        return ResponsesAPIResponse(
            id="resp_lit5602",
            created_at=0,
            model="gpt-4.1-mini",
            object="response",
            output=[],
            status="completed",
            background=background,
            usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    @staticmethod
    def _logging_obj(*, call_type, recovered_cost=0.0):
        logging_obj = Logging(
            model="unknown",
            messages=[],
            stream=False,
            call_type=call_type,
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="zero-cost-call",
            function_id="zero-cost-function",
        )
        logging_obj.update_environment_variables(model="unknown", litellm_params={}, optional_params={})
        logging_obj.model_call_details["response_cost"] = recovered_cost
        logging_obj.response_cost_calculator = MagicMock(return_value=recovered_cost)
        return logging_obj

    async def _drive(self, *, monkeypatch, response, logging_obj, route_type):
        import litellm.proxy.common_request_processing as crp
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        async def fake_route_request(**kwargs):
            async def _llm_call():
                return response

            return _llm_call()

        monkeypatch.setattr(crp, "route_request", fake_route_request)

        async def fake_post_call_success_hook(data, user_api_key_dict, response):
            return response

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})
        proxy_logging_obj.post_call_success_hook = fake_post_call_success_hook

        fastapi_response = Response()
        processing_obj = ProxyBaseLLMRequestProcessing(data={"litellm_logging_obj": logging_obj})

        with patch.object(ProxyBaseLLMRequestProcessing, "_has_post_call_guardrails", return_value=False):
            await processing_obj.base_process_llm_request(
                request=MagicMock(spec=Request, headers={}),
                fastapi_response=fastapi_response,
                user_api_key_dict=RealUserAPIKeyAuth(api_key="sk-test"),
                route_type=route_type,
                proxy_logging_obj=proxy_logging_obj,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                select_data_generator=None,
                llm_router=None,
                skip_pre_call_logic=True,
            )
        return fastapi_response

    @pytest.mark.asyncio
    async def test_responses_read_emits_the_cost_header_family_at_zero(self, monkeypatch):
        fastapi_response = await self._drive(
            monkeypatch=monkeypatch,
            response=self._responses_read(),
            logging_obj=self._logging_obj(call_type="aget_responses"),
            route_type="aget_responses",
        )

        assert fastapi_response.headers["x-litellm-response-cost"] == "0.0"
        for component in (
            "original",
            "discount-amount",
            "margin-amount",
            "margin-percent",
            "input",
            "output",
            "tool-usage",
        ):
            assert fastapi_response.headers[f"x-litellm-response-cost-{component}"] == "0.0"

    @pytest.mark.asyncio
    async def test_reading_a_background_response_keeps_its_real_cost(self, monkeypatch):
        fastapi_response = await self._drive(
            monkeypatch=monkeypatch,
            response=self._responses_read(background=True),
            logging_obj=self._logging_obj(call_type="aget_responses", recovered_cost=0.00042),
            route_type="aget_responses",
        )

        assert float(fastapi_response.headers["x-litellm-response-cost"]) == pytest.approx(0.00042)

    @pytest.mark.asyncio
    async def test_an_inference_call_without_a_recorded_cost_still_omits_the_header(self, monkeypatch):
        """A chat completion has no zero-priced route, so a falsy cost there means the cost was
        never recorded and the header stays absent rather than advertising a made-up zero."""
        fastapi_response = await self._drive(
            monkeypatch=monkeypatch,
            response=SimpleNamespace(_hidden_params={}),
            logging_obj=self._logging_obj(call_type="acompletion"),
            route_type="acompletion",
        )

        assert "x-litellm-response-cost" not in fastapi_response.headers

    def test_cost_breakdown_reports_zero_components_for_a_call_priced_at_zero(self):
        breakdown = _get_cost_breakdown_from_logging_obj(
            litellm_logging_obj=self._logging_obj(call_type="aget_responses")
        )

        assert breakdown.original_cost == 0.0
        assert breakdown.input_cost == 0.0
        assert breakdown.output_cost == 0.0
        assert breakdown.tool_usage_cost == 0.0

    def test_cost_breakdown_stays_empty_for_an_inference_call(self):
        breakdown = _get_cost_breakdown_from_logging_obj(litellm_logging_obj=self._logging_obj(call_type="acompletion"))

        assert breakdown == CostBreakdownHeaderValues()

    def test_cost_breakdown_never_zeroes_the_split_under_a_real_total(self):
        """Reading a background response prices normally, so a breakdown that has not landed by the
        time headers are built is reported as absent rather than as a zero split contradicting the
        real total alongside it."""
        breakdown = _get_cost_breakdown_from_logging_obj(
            litellm_logging_obj=self._logging_obj(call_type="aget_responses"),
            response_cost=1.96e-05,
        )

        assert breakdown == CostBreakdownHeaderValues()

    def test_cost_breakdown_reports_zero_components_under_a_zero_total(self):
        breakdown = _get_cost_breakdown_from_logging_obj(
            litellm_logging_obj=self._logging_obj(call_type="aget_responses"),
            response_cost=0.0,
        )

        assert breakdown.original_cost == 0.0
        assert breakdown.input_cost == 0.0
        assert breakdown.output_cost == 0.0


def _proxy_config(router_settings: Mapping[str, object] | None = None) -> MagicMock:
    """A proxy config whose Key > Team router_settings read resolves to ``router_settings``."""
    return MagicMock(get_hierarchical_router_settings=AsyncMock(return_value=router_settings))


class TestPreCallWithFallbacksOnLocalRateLimit:
    @pytest.fixture(autouse=True)
    def _every_key_may_call_every_fallback(self, monkeypatch):
        from litellm.proxy import proxy_server

        monkeypatch.setitem(proxy_server.general_settings, "enforce_fallback_model_access", False)

    @pytest.mark.asyncio
    async def test_fallback_triggered_on_local_rate_limit(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model = "gpt-4"
        fallback_model = "gpt-3.5-turbo"

        processor = ProxyBaseLLMRequestProcessing(data={"model": primary_model})

        call_count = 0

        async def mock_pre_call_logic(**kwargs):
            nonlocal call_count
            call_count += 1
            model_in_data = processor.data.get("model")
            if model_in_data == primary_model:
                raise ProxyRateLimitError(
                    detail="TPM limit exceeded for gpt-4",
                    headers={"retry-after": "30"},
                )
            logging_obj = MagicMock()
            return processor.data, logging_obj

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            data, logging_obj = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model=primary_model,
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == fallback_model
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_local_rate_limit_fallback_skips_an_aliased_embedding_only_model(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        router: Final = Router(
            model_list=[
                {
                    "model_name": "embed-only",
                    "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-synthetic"},
                    "model_info": {"enforce_supported_endpoints": True, "supported_endpoints": ["/v1/embeddings"]},
                },
                {
                    "model_name": "chat-model",
                    "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "sk-synthetic"},
                },
            ],
            fallbacks=[{"rate-limited": ["embed-alias", "chat-model"]}],
        )
        processor: Final = ProxyBaseLLMRequestProcessing(
            data={
                "model": "rate-limited",
                "router_settings_override": {"model_group_alias": {"embed-alias": "embed-only"}},
            }
        )
        attempted: Final[list[object]] = []

        async def pre_call_logic(**_: object):
            attempted.append(processor.data.get("model"))
            if processor.data.get("model") == "rate-limited":
                raise ProxyRateLimitError(detail="key rpm limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyUserAPIKeyAuth(),
                version=None,
                proxy_config=_proxy_config({"model_group_alias": {"embed-alias": "embed-only"}}),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="rate-limited",
                route_type="acompletion",
                llm_router=router,
            )

        assert attempted == ["rate-limited", "chat-model"]

    @pytest.mark.asyncio
    async def test_raises_when_no_fallbacks_configured(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            raise ProxyRateLimitError(
                detail="TPM limit exceeded",
                headers={"retry-after": "30"},
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = None

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            with pytest.raises(ProxyRateLimitError):
                await processor._pre_call_with_fallbacks(
                    request=MagicMock(),
                    general_settings={},
                    proxy_logging_obj=MagicMock(),
                    user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                    version=None,
                    proxy_config=_proxy_config(),
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    model="gpt-4",
                    route_type="acompletion",
                    llm_router=mock_router,
                )

    @pytest.mark.asyncio
    async def test_raises_when_all_fallbacks_also_rate_limited(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            raise ProxyRateLimitError(
                detail=f"TPM limit exceeded for {processor.data.get('model')}",
                headers={"retry-after": "30"},
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            with pytest.raises(ProxyRateLimitError, match="gpt-4"):
                await processor._pre_call_with_fallbacks(
                    request=MagicMock(),
                    general_settings={},
                    proxy_logging_obj=MagicMock(),
                    user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                    version=None,
                    proxy_config=_proxy_config(),
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    model="gpt-4",
                    route_type="acompletion",
                    llm_router=mock_router,
                )

        assert processor.data["model"] == "gpt-4"

    @staticmethod
    async def _call_rate_limited_on_gpt_a(
        processor: ProxyBaseLLMRequestProcessing, caller: ProxyUserAPIKeyAuth
    ) -> None:
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        async def rate_limit_gpt_a(**kwargs: object) -> tuple[dict[str, object], MagicMock]:
            if processor.data.get("model") == "gpt-a":
                raise ProxyRateLimitError(detail="RPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = [{"gpt-a": [{"model": "gpt-b", "litellm_credential_name": "backup-cred"}]}]
        with patch.object(processor, "common_processing_pre_call_logic", side_effect=rate_limit_gpt_a):
            await processor._pre_call_with_fallbacks(
                request=Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=caller,
                version=None,
                proxy_config=_proxy_config(caller.router_settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-a",
                route_type="acompletion",
                llm_router=router,
            )

    @pytest.mark.parametrize(
        "caller",
        [
            ProxyUserAPIKeyAuth(api_key="sk-caller"),
            ProxyUserAPIKeyAuth(
                api_key="sk-caller",
                router_settings={
                    "fallbacks": [{"gpt-a": [{"model": "gpt-b", "litellm_credential_name": "backup-cred"}]}]
                },
            ),
        ],
        ids=["config-yaml", "saved-on-the-key"],
    )
    @pytest.mark.asyncio
    async def test_a_rate_limited_call_never_carries_a_fallbacks_stored_credential_name(
        self, caller: ProxyUserAPIKeyAuth
    ) -> None:
        """A team-scoped model can share the fallback's public name, so the walk cannot know which
        deployment a named credential would reach and treats a fallback entry like the request."""
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor: Final = ProxyBaseLLMRequestProcessing(data={"model": "gpt-a"})

        with pytest.raises(ProxyRateLimitError):
            await self._call_rate_limited_on_gpt_a(processor, caller)

        assert "litellm_credential_name" not in processor.data

    @pytest.mark.asyncio
    async def test_fallback_uses_key_level_router_settings(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(
                    detail="TPM limit exceeded",
                    headers={"retry-after": "30"},
                )
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        user_api_key_dict = MagicMock(agent_id=None, end_user_id=None)
        user_api_key_dict.router_settings = {"fallbacks": [{"gpt-4": ["claude-3-haiku"]}]}

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=user_api_key_dict,
                version=None,
                proxy_config=_proxy_config(user_api_key_dict.router_settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_fallback_uses_team_level_router_settings_when_the_key_has_none(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]
        team_settings = {"fallbacks": [{"gpt-4": ["claude-3-haiku"]}]}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(team_settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_a_fallback_the_key_may_not_call_is_skipped(self, monkeypatch):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def only_haiku(*, model, valid_token, llm_router):
            return model == "claude-3-haiku"

        from litellm.proxy import proxy_server

        monkeypatch.setitem(proxy_server.general_settings, "enforce_fallback_model_access", True)
        monkeypatch.setattr("litellm.proxy.auth.fallback_model_access.is_model_authorized_for_token", only_haiku)
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_a_client_sent_model_group_alias_does_not_authorize_a_fallback_the_key_may_not_call(
        self, monkeypatch
    ):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-4", "router_settings_override": {"model_group_alias": {"gpt-3.5-turbo": "gpt-4"}}}
        )

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def only_the_requested_model(*, model, valid_token, llm_router):
            return model == "gpt-4"

        from litellm.proxy import proxy_server

        monkeypatch.setitem(proxy_server.general_settings, "enforce_fallback_model_access", True)
        monkeypatch.setattr(
            "litellm.proxy.auth.fallback_model_access.is_model_authorized_for_token", only_the_requested_model
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with (
            patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic),
            pytest.raises(ProxyRateLimitError),
        ):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

    @pytest.mark.asyncio
    async def test_an_agent_owned_key_never_leaves_the_model_it_asked_for(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["claude-3-haiku"]}]

        with (
            patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic),
            pytest.raises(ProxyRateLimitError),
        ):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id="agent-1"),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

    @pytest.mark.asyncio
    async def test_a_fallback_the_end_user_may_not_call_is_skipped(self, monkeypatch):
        from litellm.proxy._types import LiteLLM_EndUserTable
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def customer(**kwargs):
            return LiteLLM_EndUserTable(user_id="cust-1", models=["gpt-3.5-turbo"], blocked=False)

        monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_end_user_object", customer)
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        router = litellm.Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "openai/gpt-4.1-nano", "api_key": "fake"}}
                for name in ("gpt-4", "claude-3-haiku", "gpt-3.5-turbo")
            ],
            fallbacks=[{"gpt-4": ["claude-3-haiku", "gpt-3.5-turbo"]}],
        )

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(end_user_id="cust-1"),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=router,
            )

        assert processor.data["model"] == "gpt-3.5-turbo"

    @pytest.mark.asyncio
    async def test_an_end_user_without_a_database_keeps_its_fallbacks(self, monkeypatch):
        from litellm.proxy import proxy_server
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        monkeypatch.setattr(proxy_server, "prisma_client", None)
        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4", "user": "cust-1"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(end_user_id="cust-1"),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_the_rate_limited_models_hold_and_a_refused_fallbacks_hold_are_released_before_the_walk_moves_on(
        self, monkeypatch
    ):
        """A key allowed one request at a time is admitted on the model the walk ends on, so the slots the limiter
        held for the saturated model and for the refused fallback must have come back. Afterwards only the served
        request holds the key's slot: one release frees it."""
        from fastapi import HTTPException

        from litellm.caching.caching import DualCache
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            saturation_fallbacks_exhausted,
        )
        from litellm.proxy.utils import InternalUsageCache, hash_token
        from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

        cache = DualCache()
        limiter = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(cache))
        key = ProxyKey(api_key=hash_token("sk-one-at-a-time"), max_parallel_requests=1)
        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        refusal = HTTPException(status_code=400, detail="guardrail refused the fallback")

        async def admit_then_decide(**kwargs):
            await limiter.async_pre_call_hook(
                user_api_key_dict=key, cache=cache, data=processor.data, call_type="acompletion"
            )
            if processor.data.get("model") == "gpt-4" and not saturation_fallbacks_exhausted():
                raise ProxyRateLimitError(
                    detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
                )
            if processor.data.get("model") == "gpt-3.5-turbo":
                raise refusal
            return processor.data, MagicMock()

        async def every_model(*, model, valid_token, llm_router):
            return True

        monkeypatch.setattr("litellm.proxy.auth.fallback_model_access.is_model_authorized_for_token", every_model)
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.get_proxy_hook.return_value = limiter
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []
        settings = {"fallbacks": [{"gpt-4": ["gpt-3.5-turbo"]}], "fallback_on_saturation": True}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=admit_then_decide):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=key,
                version=None,
                proxy_config=_proxy_config(settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "gpt-4"
        with pytest.raises(HTTPException):
            await limiter.async_pre_call_hook(
                user_api_key_dict=key, cache=cache, data={"model": "gpt-4"}, call_type="acompletion"
            )
        await limiter.async_post_call_failure_hook(
            request_data=data, original_exception=Exception("client went away"), user_api_key_dict=key
        )
        await limiter.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data={"model": "gpt-4"}, call_type="acompletion"
        )

    @pytest.mark.asyncio
    async def test_an_exhausted_saturation_walk_hands_the_request_back_to_the_model_its_first_attempt_resolved(
        self,
    ):
        """With aliases gpt-4 -> gpt-4-pool and gpt-4-pool -> gpt-4-overflow, the request the walk hands back is
        served by gpt-4-pool as the first attempt was, not aliased a second time on to gpt-4-overflow."""
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            saturation_fallbacks_exhausted,
        )

        aliases = {"gpt-4": "gpt-4-pool", "gpt-4-pool": "gpt-4-overflow"}
        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def alias_then_saturate(*, model, **kwargs):
            processor.data["model"] = aliases.get(model, model)
            if not saturation_fallbacks_exhausted():
                raise ProxyRateLimitError(
                    detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
                )
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []
        settings = {"fallbacks": [{"gpt-4-pool": ["gpt-3.5-turbo"]}], "fallback_on_saturation": True}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=alias_then_saturate):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "gpt-4-pool"

    @pytest.mark.asyncio
    async def test_a_fallback_over_its_model_budget_is_skipped(self, monkeypatch):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def cheap_model_budget_left(*, valid_token, model_max_budget_limiter, model):
            return model != "gpt-3.5-turbo"

        monkeypatch.setattr(
            "litellm.proxy.auth.user_api_key_auth._is_within_every_model_budget", cheap_model_budget_left
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_a_fallback_aliased_to_a_model_over_its_budget_is_skipped(self, monkeypatch):
        """The walk grants the group an alias is served by, so ``fallbacks: [{A: [B]}]`` with
        ``model_group_alias: {B: C}`` checks C's budget as well as B's, as the auth-time fallback walk does."""
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-4", "router_settings_override": {"model_group_alias": {"gpt-3.5-turbo": "pricey"}}}
        )

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        budget_checked: list[str] = []

        async def served_model_over_budget(*, valid_token, model_max_budget_limiter, model):
            budget_checked.append(model)
            return model != "pricey"

        monkeypatch.setattr(
            "litellm.proxy.auth.user_api_key_auth._is_within_every_model_budget", served_model_over_budget
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(),
                version=None,
                proxy_config=_proxy_config({"model_group_alias": {"gpt-3.5-turbo": "pricey"}}),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"
        assert "pricey" in budget_checked

    @pytest.mark.asyncio
    async def test_a_fallback_whose_listed_name_is_over_budget_is_skipped_even_when_its_alias_target_has_room(
        self, monkeypatch
    ):
        """A per-model budget set on the fallback list's name still applies when an alias serves that name through
        another group, as it does at auth."""
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-4", "router_settings_override": {"model_group_alias": {"gpt-3.5-turbo": "roomy"}}}
        )

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def listed_name_over_budget(*, valid_token, model_max_budget_limiter, model):
            return model != "gpt-3.5-turbo"

        monkeypatch.setattr(
            "litellm.proxy.auth.user_api_key_auth._is_within_every_model_budget", listed_name_over_budget
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(),
                version=None,
                proxy_config=_proxy_config({"model_group_alias": {"gpt-3.5-turbo": "roomy"}}),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert processor.data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("unpriced_models_blocked", "served_by"), [(True, "claude-3-haiku"), (False, "gpt-3.5-turbo")]
    )
    async def test_an_unpriced_fallback_is_skipped_only_while_unpriced_models_are_blocked(
        self, monkeypatch, unpriced_models_blocked, served_by
    ):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", unpriced_models_blocked)
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks.model_has_no_cost_mapping",
            lambda *, model, llm_router: model == "gpt-3.5-turbo",
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == served_by

    @pytest.mark.asyncio
    async def test_a_fallback_priced_above_the_reserved_estimate_is_skipped(self, monkeypatch):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
        from litellm.types.router import ModelGroupInfo

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        prices = {"gpt-4": (1e-5, 3e-5), "gpt-3.5-turbo": (1e-5, 4e-5), "claude-3-haiku": (1e-6, 1e-6)}

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        def priced_group(model_group, **kwargs):
            input_cost, output_cost = prices[model_group]
            return ModelGroupInfo(
                model_group=model_group,
                providers=["openai"],
                input_cost_per_token=input_cost,
                output_cost_per_token=output_cost,
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]
        mock_router.registry.return_value.group = priced_group

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(budget_reservation={"entries": []}),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_a_fallback_outside_the_reserved_access_groups_is_skipped(self, monkeypatch):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
        from litellm.types.router import ModelGroupInfo

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def only_haiku_shares_the_reserved_group(*, model, **kwargs):
            return ("primary-group",) if model == "claude-3-haiku" else ("other-group",)

        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks.collect_matched_model_access_groups", only_haiku_shares_the_reserved_group
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]
        mock_router.registry.return_value.group = lambda model_group, **kwargs: ModelGroupInfo(
            model_group=model_group, providers=["openai"], input_cost_per_token=1e-6, output_cost_per_token=1e-6
        )
        reserved_against_primary = {"entries": [{"entity_type": "Model access group", "entity_id": "primary-group"}]}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(budget_reservation=reserved_against_primary),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "claude-3-haiku"

    @pytest.mark.asyncio
    async def test_a_fallback_in_a_group_the_request_already_holds_is_not_refused_by_its_own_hold(self, monkeypatch):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
        from litellm.types.router import ModelGroupInfo

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def every_model_in_the_shared_group(*, model, **kwargs):
            return ("shared-group",)

        async def the_hold_fills_the_shared_group(*, matched_model_access_groups, **kwargs):
            if "shared-group" in matched_model_access_groups:
                raise RuntimeError("shared-group spend plus the request's own hold reached max_budget")

        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks.collect_matched_model_access_groups", every_model_in_the_shared_group
        )
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks._model_access_group_max_budget_check", the_hold_fills_the_shared_group
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]
        mock_router.registry.return_value.group = lambda model_group, **kwargs: ModelGroupInfo(
            model_group=model_group, providers=["openai"], input_cost_per_token=1e-6, output_cost_per_token=1e-6
        )
        held_at_auth = {"entries": [{"entity_type": "Model access group", "entity_id": "shared-group"}]}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=ProxyKey(budget_reservation=held_at_auth),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "gpt-3.5-turbo"

    @pytest.mark.asyncio
    async def test_a_served_fallback_charges_the_access_groups_that_grant_it(self, monkeypatch):
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        key: Final = ProxyKey(matched_model_access_groups=["primary-group"])
        charged_when_served = []

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            charged_when_served.append(list(key.matched_model_access_groups or []))
            return processor.data, MagicMock()

        async def backup_group_grants_the_fallback(*, model, **kwargs):
            return ("backup-group",) if model == "gpt-3.5-turbo" else ()

        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks.collect_matched_model_access_groups", backup_group_grants_the_fallback
        )
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=key,
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "gpt-3.5-turbo"
        assert charged_when_served == [["backup-group"]]

    @pytest.mark.asyncio
    async def test_a_fallback_over_its_access_group_budget_is_skipped(self, monkeypatch):
        from litellm.exceptions import BudgetExceededError
        from litellm.proxy._types import UserAPIKeyAuth as ProxyKey
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        key: Final = ProxyKey(matched_model_access_groups=["primary-group"])

        async def mock_pre_call_logic(**kwargs):
            if processor.data.get("model") == "gpt-4":
                raise ProxyRateLimitError(detail="TPM limit exceeded", headers={"retry-after": "30"})
            return processor.data, MagicMock()

        async def one_group_per_fallback(*, model, **kwargs):
            return (f"{model}-group",)

        async def haiku_group_is_spent(*, matched_model_access_groups, **kwargs):
            if "gpt-3.5-turbo-group" in matched_model_access_groups:
                raise BudgetExceededError(current_cost=2.0, max_budget=1.0)

        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_checks.collect_matched_model_access_groups", one_group_per_fallback
        )
        monkeypatch.setattr("litellm.proxy.auth.auth_checks._model_access_group_max_budget_check", haiku_group_is_spent)
        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=key,
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert data["model"] == "claude-3-haiku"
        assert key.matched_model_access_groups == ["claude-3-haiku-group"]

    @pytest.mark.asyncio
    async def test_a_client_body_cannot_opt_into_saturation_fallbacks(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import fallback_on_saturation_requested

        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-4", "router_settings_override": {"fallback_on_saturation": True, "num_retries": 1}}
        )
        seen_by_the_limiter = []

        async def mock_pre_call_logic(**kwargs):
            seen_by_the_limiter.append(fallback_on_saturation_requested(processor.data))
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert seen_by_the_limiter == [False]
        assert data["router_settings_override"] == {"num_retries": 1}

    @pytest.mark.asyncio
    async def test_fallback_on_saturation_moves_past_a_fallback_that_refuses_the_request(self):
        from fastapi import HTTPException

        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            saturation_fallbacks_exhausted,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        attempted = []

        async def mock_pre_call_logic(**kwargs):
            attempted.append(processor.data.get("model"))
            if processor.data.get("model") == "gpt-4" and not saturation_fallbacks_exhausted():
                raise ProxyRateLimitError(
                    detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
                )
            if processor.data.get("model") == "gpt-3.5-turbo":
                raise HTTPException(status_code=400, detail="guardrail refused the fallback")
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []
        settings = {"fallbacks": [{"gpt-4": ["gpt-3.5-turbo"]}], "fallback_on_saturation": True}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert attempted == ["gpt-4", "gpt-3.5-turbo", "gpt-4"]
        assert data["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_fallback_on_saturation_serves_the_first_fallback_with_room(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            rate_limit_fallback_from_request_data,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        attempted = []

        async def mock_pre_call_logic(**kwargs):
            attempted.append(processor.data.get("model"))
            if processor.data.get("model") in ("gpt-4", "gpt-3.5-turbo"):
                raise ProxyRateLimitError(
                    detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
                )
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []
        settings = {"fallbacks": [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}], "fallback_on_saturation": True}

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config(settings),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert attempted == ["gpt-4", "gpt-3.5-turbo", "claude-3-haiku"]
        assert data["model"] == "claude-3-haiku"
        stamp = rate_limit_fallback_from_request_data(data)
        assert stamp is not None
        assert stamp.descriptor_key == SATURATION_FALLBACK_DESCRIPTOR_KEY
        assert stamp.original_model_group == "gpt-4"
        assert stamp.attempts == 2

    @pytest.mark.asyncio
    async def test_fallback_on_saturation_serves_the_requested_model_when_no_fallback_has_room(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            rate_limit_fallback_from_request_data,
            saturation_fallbacks_exhausted,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4", "metadata": {"tags": ["t"]}})
        attempted = []

        async def mock_pre_call_logic(**kwargs):
            attempted.append(processor.data.get("model"))
            if saturation_fallbacks_exhausted():
                return processor.data, MagicMock()
            raise ProxyRateLimitError(
                detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config({"fallback_on_saturation": True}),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert attempted == ["gpt-4", "gpt-3.5-turbo", "gpt-4"]
        assert data["model"] == "gpt-4"
        assert data["metadata"]["tags"] == ["t"]
        assert rate_limit_fallback_from_request_data(data) is None

    @pytest.mark.asyncio
    async def test_fallback_on_saturation_without_a_fallback_list_serves_the_requested_model(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            saturation_fallbacks_exhausted,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        attempted = []

        async def mock_pre_call_logic(**kwargs):
            attempted.append(processor.data.get("model"))
            if saturation_fallbacks_exhausted():
                return processor.data, MagicMock()
            raise ProxyRateLimitError(
                detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = []

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            data, _ = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                version=None,
                proxy_config=_proxy_config({"fallback_on_saturation": True}),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model="gpt-4",
                route_type="acompletion",
                llm_router=mock_router,
            )

        assert attempted == ["gpt-4", "gpt-4"]
        assert data["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_a_real_429_on_the_requested_model_after_saturation_fallbacks_is_returned(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            SATURATION_FALLBACK_DESCRIPTOR_KEY,
            ProxyRateLimitError,
            saturation_fallbacks_exhausted,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})

        async def mock_pre_call_logic(**kwargs):
            if saturation_fallbacks_exhausted():
                raise ProxyRateLimitError(detail="gpt-4 is out of capacity", headers={"retry-after": "30"})
            raise ProxyRateLimitError(
                detail="at saturation", headers={}, descriptor_key=SATURATION_FALLBACK_DESCRIPTOR_KEY
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(processor, "common_processing_pre_call_logic", side_effect=mock_pre_call_logic):
            with pytest.raises(ProxyRateLimitError, match="out of capacity"):
                await processor._pre_call_with_fallbacks(
                    request=MagicMock(),
                    general_settings={},
                    proxy_logging_obj=MagicMock(),
                    user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                    version=None,
                    proxy_config=_proxy_config({"fallback_on_saturation": True}),
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    model="gpt-4",
                    route_type="acompletion",
                    llm_router=mock_router,
                )

    @pytest.mark.asyncio
    async def test_disable_fallbacks_flag_respected(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4", "disable_fallbacks": True})

        async def mock_pre_call_logic(**kwargs):
            raise ProxyRateLimitError(
                detail="TPM limit exceeded",
                headers={"retry-after": "30"},
            )

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            with pytest.raises(ProxyRateLimitError):
                await processor._pre_call_with_fallbacks(
                    request=MagicMock(),
                    general_settings={},
                    proxy_logging_obj=MagicMock(),
                    user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                    version=None,
                    proxy_config=_proxy_config(),
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    model="gpt-4",
                    route_type="acompletion",
                    llm_router=mock_router,
                )

    @pytest.mark.asyncio
    async def test_model_restored_on_non_rate_limit_exception(self):
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model = "gpt-4"

        processor = ProxyBaseLLMRequestProcessing(data={"model": primary_model})

        async def mock_pre_call_logic(**kwargs):
            model_in_data = processor.data.get("model")
            if model_in_data == primary_model:
                raise ProxyRateLimitError(
                    detail="TPM limit exceeded for gpt-4",
                    headers={"retry-after": "30"},
                )
            raise ValueError("unexpected auth failure on fallback")

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{"gpt-4": ["gpt-3.5-turbo"]}]

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=mock_pre_call_logic,
        ):
            with pytest.raises(ValueError, match="unexpected auth failure"):
                await processor._pre_call_with_fallbacks(
                    request=MagicMock(),
                    general_settings={},
                    proxy_logging_obj=MagicMock(),
                    user_api_key_dict=MagicMock(router_settings=None, agent_id=None, end_user_id=None),
                    version=None,
                    proxy_config=_proxy_config(),
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    model="gpt-4",
                    route_type="acompletion",
                    llm_router=mock_router,
                )

        assert processor.data["model"] == primary_model

    @pytest.mark.asyncio
    async def test_real_parallel_request_limiter_model_tpm_limit_triggers_fallback(self):
        """
        Customer-reported scenario from LIT-3890 / GH #8822.

        The prior tests in this class hand-build a ``ProxyRateLimitError``. The
        customer's production setup is different: they set a *per-key per-model*
        TPM cap on the key itself::

            Model TPM Limits: {"gpt-4.1-20250414-test": 100}

        and configure a proxy-side fallback (gpt-4.1-...-test -> gpt-4.1-...).
        When the per-model TPM cap trips, the real
        ``parallel_request_limiter`` raises ``ProxyRateLimitError`` from inside
        ``proxy_logging_obj.pre_call_hook`` — the seam ``_pre_call_with_fallbacks``
        wraps. This test drives that *real* limiter (not a mock error) end-to-end
        to prove the customer's exact knob triggers the gateway fallback instead
        of returning a 429 to the client.
        """
        from litellm.caching.caching import DualCache
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            ProxyRateLimitError,
        )
        from litellm.proxy.hooks.parallel_request_limiter import (
            PROXY_MaxParallelRequestsHandler,
        )
        from litellm.proxy.utils import InternalUsageCache

        primary_model = "gpt-4"
        fallback_model = "gpt-3.5-turbo"

        precise_minute = "2026-01-01-12-30"

        # Real per-key per-model TPM limiter + a key carrying the customer's
        # `model_tpm_limit` metadata (only the primary is capped).
        limiter = PROXY_MaxParallelRequestsHandler(
            internal_usage_cache=InternalUsageCache(DualCache()),
            clock=lambda: datetime.datetime(2026, 1, 1, 12, 30, 0),
        )
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-lit3890",
            metadata={"model_tpm_limit": {primary_model: 100}},
        )

        # Pre-seed the primary's per-model token counter at the cap so the very
        # next request trips it. The counter key uses the *hashed* api_key.
        counter_key = f"{user_api_key_dict.api_key}::{primary_model}::{precise_minute}::request_count"
        await limiter.internal_usage_cache.async_set_cache(
            key=counter_key,
            value={"current_requests": 0, "current_tpm": 100, "current_rpm": 0},
            litellm_parent_otel_span=None,
            local_only=True,
        )

        processor = ProxyBaseLLMRequestProcessing(data={"model": primary_model})

        # Stand in for common_processing_pre_call_logic's pre_call_hook step by
        # invoking the real limiter for whatever model is currently selected.
        limiter_calls = []

        async def real_limiter_pre_call(**kwargs):
            current_model = processor.data["model"]
            limiter_calls.append(current_model)
            await limiter.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=DualCache(),
                data={
                    "model": current_model,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                call_type="acompletion",
            )
            return processor.data, MagicMock()

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.fallbacks = [{primary_model: [fallback_model]}]

        with patch.object(
            processor,
            "common_processing_pre_call_logic",
            side_effect=real_limiter_pre_call,
        ):
            data, logging_obj = await processor._pre_call_with_fallbacks(
                request=MagicMock(),
                general_settings={},
                proxy_logging_obj=MagicMock(),
                user_api_key_dict=user_api_key_dict,
                version=None,
                proxy_config=_proxy_config(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model=primary_model,
                route_type="acompletion",
                llm_router=mock_router,
            )

        # The capped primary tripped the real limiter, and the fallback (which
        # has no per-model cap) served the request — no 429 to the client.
        assert processor.data["model"] == fallback_model
        assert limiter_calls == [primary_model, fallback_model]

        # Sanity-check the premise: the limiter genuinely raises a
        # ProxyRateLimitError for the capped primary under the frozen clock.
        with pytest.raises(ProxyRateLimitError):
            await limiter.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=DualCache(),
                data={
                    "model": primary_model,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                call_type="acompletion",
            )

    @staticmethod
    def _v3_limiter_rig(
        monkeypatch: pytest.MonkeyPatch,
        user_api_key_dict: ProxyUserAPIKeyAuth,
        fallbacks: list[dict[str, list[str]]],
        model_guardrails: dict[str, list[str]] | None = None,
        untagged_rate_limited_models: frozenset[str] = frozenset(),
        fallback_budget_check: RouterFallbackBudgetCheck | None = None,
        free_models: frozenset[str] = frozenset(),
        extra_models: frozenset[str] = frozenset(),
        extra_deployments: tuple[Mapping[str, object], ...] = (),
    ) -> tuple[ProxyLogging, litellm.Router, ProxyConfig, list[str]]:
        """Real v3 limiter (the default ``parallel_request_limiter``) wired in through the
        ``proxy_logging_obj`` seam, so ``common_processing_pre_call_logic`` runs for real:
        ``add_litellm_data_to_request`` with a live OTel span, ``function_setup``, then the limiter.
        ``untagged_rate_limited_models`` are rejected before the limiter with a 429 that carries no
        descriptor, the way the dynamic and batch limiters raise."""
        from litellm.caching.caching import DualCache
        from litellm.proxy import proxy_server
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
        from litellm.proxy.utils import InternalUsageCache
        from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

        monkeypatch.setattr(proxy_server, "prisma_client", None)
        limiter = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
        limiter_models: list[str] = []

        async def run_limiter(
            user_api_key_dict: ProxyUserAPIKeyAuth,
            data: dict[str, object],
            call_type: str,
            guardrails_only: bool = False,
            skip_guardrails: bool = False,
        ) -> dict[str, object]:
            limiter_models.append(str(data["model"]))
            if data["model"] in untagged_rate_limited_models:
                raise ProxyRateLimitError(
                    detail=f"Priority rate limit exceeded for {data['model']}",
                    headers={"retry-after": "1"},
                )
            await limiter.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=DualCache(),
                data=data,
                call_type=call_type,
            )
            return data

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=run_limiter)
        guardrails_by_group = model_guardrails or {}
        router = litellm.Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {
                        "model": "openai/gpt-4.1-nano",
                        "api_key": "fake",
                        **({"guardrails": guardrails_by_group[group]} if group in guardrails_by_group else {}),
                    },
                    **(
                        {"model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0}}
                        if group in free_models
                        else {}
                    ),
                }
                for chain in fallbacks
                for group in (*chain.keys(), *(m for models in chain.values() for m in models), *sorted(extra_models))
            ]
            + [dict(deployment) for deployment in extra_deployments],
            fallbacks=fallbacks,
            fallback_budget_check=fallback_budget_check,
        )
        return proxy_logging_obj, router, proxy_server.ProxyConfig(), limiter_models

    @staticmethod
    def _otel_key(
        rpm_limit: int | None = None,
        api_key: str = "hashed-key",
        model_rpm_limit: dict[str, int] | None = None,
        disable_fallbacks: bool | None = None,
        team_model_rpm_limit: dict[str, int] | None = None,
        organization_model_rpm_limit: dict[str, int] | None = None,
        project_metadata: Mapping[str, Mapping[str, int]] | None = None,
    ) -> ProxyUserAPIKeyAuth:
        from opentelemetry.sdk.trace import TracerProvider

        span: Final = TracerProvider().get_tracer("test").start_span("proxy-request")
        return ProxyUserAPIKeyAuth(
            api_key=api_key,
            parent_otel_span=span,
            rpm_limit=rpm_limit,
            metadata={
                **({"model_rpm_limit": model_rpm_limit} if model_rpm_limit else {}),
                **({"disable_fallbacks": disable_fallbacks} if disable_fallbacks is not None else {}),
            },
            team_id="team-1" if team_model_rpm_limit else None,
            team_metadata={"model_rpm_limit": team_model_rpm_limit} if team_model_rpm_limit else None,
            org_id="org-1" if organization_model_rpm_limit else None,
            organization_metadata=(
                {"model_rpm_limit": organization_model_rpm_limit} if organization_model_rpm_limit else None
            ),
            project_id="project-1" if project_metadata else None,
            project_metadata={k: dict(v) for k, v in project_metadata.items()} if project_metadata else None,
        )

    @staticmethod
    def _chat_request() -> Request:
        return Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []})

    async def _run(
        self,
        processor: ProxyBaseLLMRequestProcessing,
        user_api_key_dict: ProxyUserAPIKeyAuth,
        rig: tuple[ProxyLogging, litellm.Router, ProxyConfig, list[str]],
        general_settings: Mapping[str, object] | None = None,
        request: Request | None = None,
    ) -> tuple[dict[str, object], LiteLLMLoggingObj]:
        proxy_logging_obj, router, proxy_config, _ = rig
        return await processor._pre_call_with_fallbacks(
            request=request or self._chat_request(),
            general_settings=dict(general_settings or {}),
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
            version=None,
            proxy_config=proxy_config,
            user_model=None,
            user_temperature=None,
            user_request_timeout=None,
            user_max_tokens=None,
            user_api_base=None,
            model=None,
            route_type="acompletion",
            llm_router=router,
        )

    async def _pre_call(
        self,
        data: dict[str, object],
        user_api_key_dict: ProxyUserAPIKeyAuth,
        rig: tuple[ProxyLogging, litellm.Router, ProxyConfig, list[str]],
        general_settings: Mapping[str, object] | None = None,
    ) -> tuple[ProxyBaseLLMRequestProcessing, tuple[dict[str, object], LiteLLMLoggingObj]]:
        processor = ProxyBaseLLMRequestProcessing(data=data)
        return processor, await self._run(processor, user_api_key_dict, rig, general_settings)

    @pytest.mark.asyncio
    async def test_v3_limiter_with_otel_span_falls_back_from_client_request(self, monkeypatch: pytest.MonkeyPatch):
        """Customer path: OTel on, per-key model RPM cap on the primary, a router fallback configured.
        The first pass enriches ``data["metadata"]`` with the live span, then the limiter raises. The
        fallback pass must start from the client's request again, so ``add_litellm_data_to_request``
        never deep-copies the span (the ``cannot pickle '_thread.RLock'`` 500)."""
        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        key = self._otel_key(model_rpm_limit={primary_model: 1})
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])

        def client_request() -> dict[str, object]:
            return {
                "model": primary_model,
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"tags": ["client-tag"]},
            }

        _, (first_data, _) = await self._pre_call(client_request(), key, rig)
        processor, (data, logging_obj) = await self._pre_call(client_request(), key, rig)

        assert first_data["model"] == primary_model
        assert data["model"] == fallback_model
        assert processor.data is data
        assert data["litellm_logging_obj"] is logging_obj
        assert logging_obj.model == fallback_model
        requester_metadata = data["metadata"]["requester_metadata"]
        assert requester_metadata["tags"] == ["client-tag"]
        assert "litellm_parent_otel_span" not in requester_metadata
        assert "user_api_key_auth" not in requester_metadata
        assert data["metadata"]["litellm_parent_otel_span"] is key.parent_otel_span
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_v3_limiter_with_otel_span_returns_429_when_fallbacks_exhausted(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        key = self._otel_key(rpm_limit=1)
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        await self._pre_call(dict(request), key, rig)
        processor = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await processor._pre_call_with_fallbacks(
                request=self._chat_request(),
                general_settings={},
                proxy_logging_obj=rig[0],
                user_api_key_dict=key,
                version=None,
                proxy_config=rig[2],
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model=None,
                route_type="acompletion",
                llm_router=rig[1],
            )

        assert rig[3] == [primary_model, primary_model, fallback_model]
        assert exc_info.value.status_code == 429
        assert "Rate limit exceeded" in str(exc_info.value.detail)
        assert exc_info.value.headers["retry-after"]
        assert processor.data["model"] == primary_model
        assert processor.data["litellm_logging_obj"].model == primary_model
        assert processor.data["litellm_call_id"]

    @pytest.mark.parametrize(
        ("scope", "descriptor"),
        [("metadata", "model_per_key"), ("team_metadata", "model_per_team")],
        ids=["key", "shared-team"],
    )
    @pytest.mark.asyncio
    async def test_same_model_dict_fallback_preserves_local_tpm_refusal(
        self, scope: str, descriptor: str, monkeypatch: pytest.MonkeyPatch
    ):
        model: Final = "gpt-4.1"
        shared_team: Final = scope == "team_metadata"
        key: Final = self._otel_key().model_copy(
            update={
                scope: {"model_tpm_limit": {model: 35 if shared_team else 1}},
                "team_id": "team-1" if shared_team else None,
                "router_settings": {"fallbacks": [{model: [{"model": model, "service_tier": "default"}]}]},
            }
        )
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{model: [model]}])
        payload: Final = {
            "model": model,
            "input": "A request that costs more than one token.",
            "max_output_tokens": 16,
            "service_tier": "flex",
        }

        async def prepare(processor: ProxyBaseLLMRequestProcessing, auth: ProxyUserAPIKeyAuth) -> None:
            await processor._pre_call_with_fallbacks(
                request=Request({"type": "http", "method": "POST", "path": "/v1/responses", "headers": []}),
                general_settings={},
                proxy_logging_obj=rig[0],
                user_api_key_dict=auth,
                version=None,
                proxy_config=rig[2],
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                model=None,
                route_type="aresponses",
                llm_router=rig[1],
            )

        if shared_team:
            await prepare(
                ProxyBaseLLMRequestProcessing(data=dict(payload)), key.model_copy(update={"api_key": "other-key"})
            )

        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(payload))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await prepare(processor, key)

        assert exc_info.value.status_code == 429
        assert exc_info.value.descriptor_key == descriptor
        assert exc_info.value.headers["retry-after"]
        assert processor.data["service_tier"] == "flex"
        assert rig[3] == ([model, model] if shared_team else [model])

    @pytest.mark.parametrize("allowed", [True, False], ids=["request-override", "proxy-owned-field"])
    @pytest.mark.asyncio
    async def test_distinct_model_dict_fallback_validates_overrides(
        self, allowed: bool, monkeypatch: pytest.MonkeyPatch
    ):
        primary: Final = "gpt-4.1"
        fallback: Final = "gpt-4.1-mini"
        target: Final = {
            "model": fallback,
            "service_tier": "default",
            **({} if allowed else {"model_list": []}),
        }
        key: Final = self._otel_key().model_copy(
            update={
                "metadata": {"model_tpm_limit": {primary: 1}},
                "router_settings": {"fallbacks": [{primary: [target]}]},
            }
        )
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary: [fallback]}])
        request: Final = {
            "model": primary,
            "messages": [{"role": "user", "content": "A request that costs more than one token."}],
            "service_tier": "flex",
        }
        processor: Final = ProxyBaseLLMRequestProcessing(data=request)

        if not allowed:
            with pytest.raises(ProxyRateLimitError) as exc_info:
                await self._run(processor, key, rig)
            assert exc_info.value.descriptor_key == "model_per_key"
            assert rig[3] == [primary]
            return

        data, _ = await self._run(processor, key, rig)
        assert data["model"] == fallback
        assert data["service_tier"] == "default"
        assert rig[3] == [primary, fallback]

    @pytest.mark.parametrize(
        ("team_id", "served_host", "key_owner"),
        [("team-1", "team-host.local", "team"), (None, "admin-backup.local", "admin")],
        ids=["team-caller-on-its-team-model", "caller-without-a-team-on-the-admin-deployment"],
    )
    @pytest.mark.asyncio
    async def test_a_dict_fallbacks_credential_is_sent_only_to_a_deployment_outside_the_callers_team(
        self,
        team_id: str | None,
        served_host: str,
        key_owner: str,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ):
        from litellm.proxy.route_llm_request import route_request

        def stored_api_key(owner: str) -> str:
            return "-".join((owner, "stored", "credential"))

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name=f"{owner}-credential",
                    credential_values={"api_key": stored_api_key(owner)},
                    credential_info={},
                )
                for owner in ("admin", "team")
            ],
        )
        primary: Final = "chat-primary"
        target: Final = {"model": "chat-backup", "litellm_credential_name": "admin-credential", "temperature": 0.3}
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": team_id, "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "chat-backup",
                    "litellm_params": {"model": "openai/backup", "api_base": "https://admin-backup.local/v1"},
                },
                {
                    "model_name": "team-1-chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-backup", "db_model": True},
                },
            ),
        )
        served: Final = respx_mock.post(host=served_host).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-walk",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "backup",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "served"}, "finish_reason": "stop"}
                    ],
                },
            )
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = served.calls[0].request
        assert (sent.headers["authorization"], json.loads(sent.content)["temperature"]) == (
            f"Bearer {stored_api_key(key_owner)}",
            0.3,
        ), sent.headers

    @pytest.mark.asyncio
    async def test_a_dict_fallbacks_credential_stays_off_a_name_only_a_team_model_serves_for_an_admin_without_a_team(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        from litellm.proxy.route_llm_request import route_request

        def stored_api_key(owner: str) -> str:
            return "-".join((owner, "stored", "credential"))

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name=f"{owner}-credential",
                    credential_values={"api_key": stored_api_key(owner)},
                    credential_info={},
                )
                for owner in ("admin", "team")
            ],
        )
        primary: Final = "chat-primary"
        target: Final = {"model": "chat-backup", "litellm_credential_name": "admin-credential", "temperature": 0.3}
        key: Final = self._otel_key().model_copy(
            update={
                "team_id": None,
                "user_role": LitellmUserRoles.PROXY_ADMIN,
                "router_settings": {"fallbacks": [{primary: [target]}]},
            }
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "team-1-chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-backup", "db_model": True},
                },
            ),
        )
        served: Final = respx_mock.post(host="team-host.local").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-walk",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "team-backup",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "served"}, "finish_reason": "stop"}
                    ],
                },
            )
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = served.calls[0].request
        assert (sent.headers["authorization"], json.loads(sent.content)["temperature"]) == (
            f"Bearer {stored_api_key('team')}",
            0.3,
        ), sent.headers

    @staticmethod
    def _stored_api_key(owner: str) -> str:
        return "-".join((owner, "stored", "credential"))

    def _store_admin_and_team_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name=f"{owner}-credential",
                    credential_values={"api_key": self._stored_api_key(owner)},
                    credential_info={},
                )
                for owner in ("admin", "team")
            ],
        )

    @staticmethod
    def _chat_answer() -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-walk",
                "object": "chat.completion",
                "created": 1,
                "model": "backup",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "served"}, "finish_reason": "stop"}],
            },
        )

    async def _walk_through_route_request(
        self, key: ProxyUserAPIKeyAuth, rig: tuple[ProxyLogging, litellm.Router, ProxyConfig, list[str]], primary: str
    ) -> None:
        from litellm.proxy.route_llm_request import route_request

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

    @pytest.mark.asyncio
    async def test_a_walk_credential_stays_off_a_team_model_a_later_router_fallback_reaches(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        target: Final = {"model": "chat-backup", "litellm_credential_name": "admin-credential"}
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, 
                "team_id": "team-1",
                "router_settings": {"fallbacks": [{primary: [target]}, {"chat-backup": ["chat-team-only"]}]},
            }
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "chat-backup",
                    "litellm_params": {"model": "openai/backup", "api_base": "https://admin-backup.local/v1"},
                },
                {
                    "model_name": "team-1-chat-team-only",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-team-only", "db_model": True},
                },
            ),
        )
        admin_host: Final = respx_mock.post(host="admin-backup.local").mock(
            return_value=httpx.Response(500, json={"error": {"message": "admin backup down"}})
        )
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())

        await self._walk_through_route_request(key, rig, primary)

        assert (
            admin_host.calls[0].request.headers["authorization"],
            team_host.calls[0].request.headers["authorization"],
        ) == (f"Bearer {self._stored_api_key('admin')}", f"Bearer {self._stored_api_key('team')}")

    @pytest.mark.parametrize(
        ("caller_organization", "sent_organization"),
        [("caller-org", "caller-org"), ("admin-org", "admin-org"), (None, None)],
        ids=[
            "the-callers-own-organization-reaches-the-team-model",
            "the-callers-organization-equal-to-the-entrys-reaches-the-team-model",
            "the-entrys-organization-stays-off-the-team-model",
        ],
    )
    @pytest.mark.asyncio
    async def test_a_walk_drops_only_the_entry_values_on_a_team_model_and_keeps_what_the_caller_sent(
        self,
        caller_organization: str | None,
        sent_organization: str | None,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ):
        from litellm.proxy.route_llm_request import route_request

        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        target: Final = {
            "model": "chat-backup",
            "litellm_credential_name": "admin-credential",
            "organization": "admin-org",
        }
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "team-1-chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-backup", "db_model": True},
                },
            ),
        )
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())
        headers: Final = [(b"openai-organization", caller_organization.encode())] if caller_organization else []
        request: Final = Request(
            {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers}
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
            general_settings={"forward_openai_org_id": True},
            request=request,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = team_host.calls[0].request
        assert (sent.headers["authorization"], sent.headers.get("openai-organization")) == (
            f"Bearer {self._stored_api_key('team')}",
            sent_organization,
        ), sent.headers

    @pytest.mark.asyncio
    async def test_a_walk_drops_the_entrys_headers_on_a_team_model_the_callers_forwarded_headers_do_not_reach(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        from litellm.proxy.route_llm_request import route_request
        from litellm.types.router import ModelGroupSettings

        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        monkeypatch.setattr(litellm, "model_group_settings", ModelGroupSettings(forward_client_headers_to_llm_api=[primary]))
        target: Final = {
            "model": "chat-backup",
            "litellm_credential_name": "admin-credential",
            "headers": {"x-entry-header": "from-entry"},
        }
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "team-1-chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-backup", "db_model": True},
                },
            ),
        )
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())
        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [(b"x-caller-tag", b"caller-value")],
            }
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
            request=request,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = team_host.calls[0].request
        assert (sent.headers["authorization"], sent.headers.get("x-entry-header")) == (
            f"Bearer {self._stored_api_key('team')}",
            None,
        ), sent.headers

    def _team_backup_rig(
        self, monkeypatch: pytest.MonkeyPatch, key: ProxyUserAPIKeyAuth, primary: str
    ) -> tuple[ProxyLogging, litellm.Router, ProxyConfig, list[str]]:
        return self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "team-1-chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                    },
                    "model_info": {"team_id": "team-1", "team_public_model_name": "chat-backup", "db_model": True},
                },
            ),
        )

    @pytest.mark.asyncio
    async def test_the_logged_body_of_a_walk_onto_a_team_model_never_holds_the_entrys_credential(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        target: Final = {"model": "chat-backup", "litellm_credential_name": "admin-credential"}
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._team_backup_rig(monkeypatch, key, primary)

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
        )

        logged_body: Final = data["proxy_server_request"]["body"]
        assert [field for field in logged_body if "fallback_entry" in field] == [], logged_body

    @pytest.mark.asyncio
    async def test_a_walk_onto_a_team_model_drops_the_entrys_organization_even_when_the_caller_body_set_one(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        from litellm.proxy.route_llm_request import route_request

        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        target: Final = {
            "model": "chat-backup",
            "litellm_credential_name": "admin-credential",
            "organization": "admin-org",
        }
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._team_backup_rig(monkeypatch, key, primary)
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(
                data={"model": primary, "messages": [{"role": "user", "content": "hi"}], "organization": "body-org"}
            ),
            key,
            rig,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = team_host.calls[0].request
        assert (sent.headers["authorization"], sent.headers.get("openai-organization")) == (
            f"Bearer {self._stored_api_key('team')}",
            None,
        ), sent.headers

    @pytest.mark.asyncio
    async def test_a_walk_keeps_the_entrys_extra_headers_off_a_team_model_after_a_later_step_adds_to_them(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        from litellm.proxy import proxy_server
        from litellm.proxy.route_llm_request import route_request

        self._store_admin_and_team_credentials(monkeypatch)
        monkeypatch.setattr(proxy_server, "open_telemetry_logger", object())
        monkeypatch.setattr(litellm, "forward_traceparent_to_llm_provider", True)
        primary: Final = "chat-primary"
        target: Final = {
            "model": "chat-backup",
            "litellm_credential_name": "admin-credential",
            "extra_headers": {"x-entry-extra": "from-entry"},
        }
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._team_backup_rig(monkeypatch, key, primary)
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())
        traceparent: Final = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [(b"traceparent", traceparent.encode())],
            }
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
            request=request,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = team_host.calls[0].request
        assert (sent.headers.get("x-entry-extra"), sent.headers.get("traceparent")) == (None, traceparent), sent.headers

    @pytest.mark.asyncio
    async def test_a_walk_onto_an_admin_model_keeps_the_callers_organization_and_traceparent_beside_the_entrys_fields(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        from litellm.proxy import proxy_server
        from litellm.proxy.route_llm_request import route_request

        self._store_admin_and_team_credentials(monkeypatch)
        monkeypatch.setattr(proxy_server, "open_telemetry_logger", object())
        monkeypatch.setattr(litellm, "forward_traceparent_to_llm_provider", True)
        primary: Final = "chat-primary"
        target: Final = {
            "model": "chat-backup",
            "litellm_credential_name": "admin-credential",
            "organization": "admin-org",
            "extra_headers": {"x-entry-extra": "from-entry"},
        }
        key: Final = self._otel_key().model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN, "router_settings": {"fallbacks": [{primary: [target]}]}})
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "chat-backup",
                    "litellm_params": {"model": "openai/backup", "api_base": "https://admin-backup.local/v1"},
                },
            ),
        )
        admin_host: Final = respx_mock.post(host="admin-backup.local").mock(return_value=self._chat_answer())
        traceparent: Final = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [(b"openai-organization", b"caller-org"), (b"traceparent", traceparent.encode())],
            }
        )

        data, _ = await self._run(
            ProxyBaseLLMRequestProcessing(data={"model": primary, "messages": [{"role": "user", "content": "hi"}]}),
            key,
            rig,
            general_settings={"forward_openai_org_id": True},
            request=request,
        )
        await (await route_request(data, rig[1], None, "acompletion", key))

        sent: Final = admin_host.calls[0].request
        assert (
            sent.headers["authorization"],
            sent.headers.get("openai-organization"),
            sent.headers.get("x-entry-extra"),
            sent.headers.get("traceparent"),
        ) == (f"Bearer {self._stored_api_key('admin')}", "caller-org", "from-entry", traceparent), sent.headers

    @pytest.mark.asyncio
    async def test_a_walk_credential_reaches_only_the_admin_deployment_of_a_group_a_team_deployment_shares(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ):
        self._store_admin_and_team_credentials(monkeypatch)
        primary: Final = "chat-primary"
        target: Final = {"model": "chat-backup", "litellm_credential_name": "admin-credential"}
        key: Final = self._otel_key().model_copy(
            update={"user_role": LitellmUserRoles.PROXY_ADMIN, "team_id": "team-1", "router_settings": {"fallbacks": [{primary: [target]}]}}
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary: []}],
            untagged_rate_limited_models=frozenset({primary}),
            extra_deployments=(
                {
                    "model_name": "chat-backup",
                    "litellm_params": {
                        "model": "openai/backup",
                        "api_base": "https://admin-backup.local/v1",
                        "order": 1,
                    },
                },
                {
                    "model_name": "chat-backup",
                    "litellm_params": {
                        "model": "openai/team-backup",
                        "api_base": "https://team-host.local/v1",
                        "litellm_credential_name": "team-credential",
                        "order": 2,
                    },
                    "model_info": {"team_id": "team-1", "db_model": True},
                },
            ),
        )
        admin_host: Final = respx_mock.post(host="admin-backup.local").mock(
            return_value=httpx.Response(500, json={"error": {"message": "admin backup down"}})
        )
        team_host: Final = respx_mock.post(host="team-host.local").mock(return_value=self._chat_answer())

        await self._walk_through_route_request(key, rig, primary)

        assert (
            admin_host.calls[0].request.headers["authorization"],
            team_host.calls[0].request.headers["authorization"],
        ) == (f"Bearer {self._stored_api_key('admin')}", f"Bearer {self._stored_api_key('team')}")

    HARD_PER_MODEL_LIMITS: Final = MappingProxyType({"disable_fallbacks_on_per_model_rate_limits": True})

    @pytest.mark.parametrize("cap_owner", ["key", "team"])
    @pytest.mark.asyncio
    async def test_v3_limiter_per_model_cap_returns_429_when_per_model_limits_are_hard(
        self, cap_owner: str, monkeypatch: pytest.MonkeyPatch
    ):
        """A key's own per-model cap and one inherited from its team both resolve into the key's
        per-model descriptor (see ``get_key_model_rpm_limit``), so both must stop the fallback."""
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = (
            self._otel_key(model_rpm_limit={primary_model: 1})
            if cap_owner == "key"
            else self._otel_key(team_model_rpm_limit={primary_model: 1})
        )
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        _, (first_data, _) = await self._pre_call(dict(request), key, rig, self.HARD_PER_MODEL_LIMITS)
        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._run(processor, key, rig, self.HARD_PER_MODEL_LIMITS)

        assert first_data["model"] == primary_model
        assert rig[3] == [primary_model, primary_model]
        assert exc_info.value.status_code == 429
        assert exc_info.value.descriptor_key == "model_per_key"
        assert exc_info.value.headers["retry-after"]
        assert processor.data["model"] == primary_model

    @pytest.mark.asyncio
    async def test_v3_limiter_team_cap_shared_by_two_keys_returns_429_when_per_model_limits_are_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        first_key: Final = self._otel_key(team_model_rpm_limit={primary_model: 1})
        second_key: Final = self._otel_key(api_key="hashed-key-2", team_model_rpm_limit={primary_model: 1})
        rig: Final = self._v3_limiter_rig(monkeypatch, first_key, [{primary_model: [fallback_model]}])
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        _, (first_data, _) = await self._pre_call(dict(request), first_key, rig, self.HARD_PER_MODEL_LIMITS)
        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._run(processor, second_key, rig, self.HARD_PER_MODEL_LIMITS)

        assert first_data["model"] == primary_model
        assert rig[3] == [primary_model, primary_model]
        assert exc_info.value.status_code == 429
        assert exc_info.value.descriptor_key == "model_per_team"
        assert exc_info.value.headers["retry-after"]
        assert processor.data["model"] == primary_model

    @pytest.mark.parametrize("setting_value", [True, "true", "True", "1"])
    @pytest.mark.asyncio
    async def test_per_model_limits_are_hard_for_true_and_a_true_string(
        self, setting_value: object, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = self._otel_key(model_rpm_limit={primary_model: 1})
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}
        general_settings: Final = {"disable_fallbacks_on_per_model_rate_limits": setting_value}

        await self._pre_call(dict(request), key, rig, general_settings)
        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._run(processor, key, rig, general_settings)

        assert exc_info.value.descriptor_key == "model_per_key"
        assert rig[3] == [primary_model, primary_model]
        assert processor.data["model"] == primary_model

    @pytest.mark.parametrize("setting_value", [False, "false", "", None, "not-a-bool"])
    @pytest.mark.asyncio
    async def test_per_model_limits_stay_soft_for_every_other_setting_value(
        self, setting_value: object, monkeypatch: pytest.MonkeyPatch
    ):
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = self._otel_key(model_rpm_limit={primary_model: 1})
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}
        general_settings: Final = {"disable_fallbacks_on_per_model_rate_limits": setting_value}

        await self._pre_call(dict(request), key, rig, general_settings)
        _, (data, _) = await self._pre_call(dict(request), key, rig, general_settings)

        assert data["model"] == fallback_model
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.parametrize(
        ("cap_owner", "expected_descriptor"),
        [
            ("organization", "model_per_organization"),
            ("project", "model_per_project"),
            ("project_itpm", "model_per_project_itpm"),
            ("project_otpm", "model_per_project_otpm"),
        ],
    )
    @pytest.mark.asyncio
    async def test_v3_limiter_org_and_project_caps_return_429_when_per_model_limits_are_hard(
        self, cap_owner: str, expected_descriptor: str, monkeypatch: pytest.MonkeyPatch
    ):
        """Every per-model descriptor the real limiter raises stops the fallback hunt, each under its
        own key: an organization cap, a project cap, and the project's input and output token caps
        (the token caps trip on the first request, since its own tokens already exceed a limit of 1)."""
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = (
            self._otel_key(organization_model_rpm_limit={primary_model: 1})
            if cap_owner == "organization"
            else self._otel_key(
                project_metadata={
                    {
                        "project": "model_rpm_limit",
                        "project_itpm": "model_itpm_limit",
                        "project_otpm": "model_otpm_limit",
                    }[cap_owner]: {primary_model: 1}
                }
            )
        )
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request: Final = {
            "model": primary_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }
        processors: Final = tuple(ProxyBaseLLMRequestProcessing(data=dict(request)) for _ in range(2))

        async def run_both_requests() -> None:
            for processor in processors:
                await self._run(processor, key, rig, self.HARD_PER_MODEL_LIMITS)

        with pytest.raises(ProxyRateLimitError) as exc_info:
            await run_both_requests()

        assert set(rig[3]) == {primary_model}
        assert exc_info.value.status_code == 429
        assert exc_info.value.descriptor_key == expected_descriptor
        assert exc_info.value.headers["retry-after"]
        assert all(processor.data["model"] == primary_model for processor in processors)

    @pytest.mark.asyncio
    async def test_v3_limiter_global_key_cap_still_tries_fallbacks_when_per_model_limits_are_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = self._otel_key(rpm_limit=1)
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        await self._pre_call(dict(request), key, rig, self.HARD_PER_MODEL_LIMITS)
        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._run(processor, key, rig, self.HARD_PER_MODEL_LIMITS)

        assert rig[3] == [primary_model, primary_model, fallback_model]
        assert exc_info.value.descriptor_key == "api_key"
        assert processor.data["model"] == primary_model

    @pytest.mark.asyncio
    async def test_v3_limiter_fallback_per_model_cap_returns_429_when_per_model_limits_are_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """An untagged 429 on the primary still opens the fallback hunt, but a per-model cap on the
        first fallback ends it with that fallback's 429 instead of moving on to the next model."""
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model: Final = "gpt-4.1"
        capped_fallback: Final = "gpt-4.1-mini"
        last_fallback: Final = "gpt-4.1-nano"
        key: Final = self._otel_key(model_rpm_limit={capped_fallback: 1})
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary_model: [capped_fallback, last_fallback]}],
            untagged_rate_limited_models=frozenset({primary_model}),
        )
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        _, (first_data, _) = await self._pre_call(dict(request), key, rig, self.HARD_PER_MODEL_LIMITS)
        processor: Final = ProxyBaseLLMRequestProcessing(data=dict(request))
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._run(processor, key, rig, self.HARD_PER_MODEL_LIMITS)

        assert first_data["model"] == capped_fallback
        assert rig[3] == [primary_model, capped_fallback, primary_model, capped_fallback]
        assert exc_info.value.descriptor_key == "model_per_key"
        assert processor.data["model"] == primary_model

    @pytest.mark.asyncio
    async def test_v3_limiter_fallback_per_model_cap_moves_on_when_setting_is_off(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        primary_model: Final = "gpt-4.1"
        capped_fallback: Final = "gpt-4.1-mini"
        last_fallback: Final = "gpt-4.1-nano"
        key: Final = self._otel_key(model_rpm_limit={capped_fallback: 1})
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary_model: [capped_fallback, last_fallback]}],
            untagged_rate_limited_models=frozenset({primary_model}),
        )
        request: Final = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        await self._pre_call(dict(request), key, rig)
        _, (data, _) = await self._pre_call(dict(request), key, rig)

        assert data["model"] == last_fallback
        assert rig[3] == [primary_model, capped_fallback, primary_model, capped_fallback, last_fallback]

    @pytest.mark.asyncio
    async def test_fallback_lookup_uses_alias_resolved_model_group(self, monkeypatch: pytest.MonkeyPatch):
        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        monkeypatch.setattr(litellm, "model_alias_map", {"my-alias": primary_model})
        key = self._otel_key(model_rpm_limit={primary_model: 1})
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request = {"model": "my-alias", "messages": [{"role": "user", "content": "hi"}]}

        await self._pre_call(dict(request), key, rig)
        _, (data, _) = await self._pre_call(dict(request), key, rig)

        assert data["model"] == fallback_model
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_key_metadata_disable_fallbacks_returns_429_instead_of_retrying(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """``disable_fallbacks`` set in key metadata only lands on ``data`` during the first
        pre-call pass (``add_key_level_controls``), so it must be honored after that pass."""
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        key = self._otel_key(model_rpm_limit={primary_model: 1}, disable_fallbacks=True)
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request = {"model": primary_model, "messages": [{"role": "user", "content": "hi"}]}

        await self._pre_call(dict(request), key, rig)
        with pytest.raises(ProxyRateLimitError) as exc_info:
            await self._pre_call(dict(request), key, rig)

        assert exc_info.value.status_code == 429
        assert rig[3] == [primary_model, primary_model]

    @pytest.mark.asyncio
    async def test_key_metadata_disable_fallbacks_false_overrides_request_body(self, monkeypatch: pytest.MonkeyPatch):
        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        key = self._otel_key(model_rpm_limit={primary_model: 1}, disable_fallbacks=False)
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request = {
            "model": primary_model,
            "messages": [{"role": "user", "content": "hi"}],
            "disable_fallbacks": True,
        }

        await self._pre_call(dict(request), key, rig)
        _, (data, _) = await self._pre_call(dict(request), key, rig)

        assert data["model"] == fallback_model
        assert data["disable_fallbacks"] is False
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_fallback_keeps_requested_model_guardrails(self, monkeypatch: pytest.MonkeyPatch):
        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        guardrail = "pii-guard-for-primary"
        key = self._otel_key(model_rpm_limit={primary_model: 1})
        rig = self._v3_limiter_rig(
            monkeypatch, key, [{primary_model: [fallback_model]}], model_guardrails={primary_model: [guardrail]}
        )
        run_limiter = rig[0].pre_call_hook

        async def limiter_then_guardrail(
            user_api_key_dict: ProxyUserAPIKeyAuth,
            data: dict[str, object],
            call_type: str,
            guardrails_only: bool = False,
            skip_guardrails: bool = False,
        ) -> dict[str, object]:
            limited = await run_limiter(user_api_key_dict=user_api_key_dict, data=data, call_type=call_type)
            if guardrail not in (limited["metadata"].get("guardrails") or []):
                return limited
            return {
                **limited,
                "messages": [
                    {**m, "content": str(m["content"]).replace("123-45-6789", "[REDACTED-SSN]")}
                    for m in limited["messages"]
                ],
            }

        rig[0].pre_call_hook = AsyncMock(side_effect=limiter_then_guardrail)
        request = {"model": primary_model, "messages": [{"role": "user", "content": "my ssn is 123-45-6789"}]}

        await self._pre_call(dict(request), key, rig)
        _, (data, _) = await self._pre_call(dict(request), key, rig)

        assert data["model"] == fallback_model
        assert guardrail in data["metadata"]["guardrails"]
        assert data["messages"] == [{"role": "user", "content": "my ssn is [REDACTED-SSN]"}]
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_fallback_keeps_structured_request_guardrails(self, monkeypatch: pytest.MonkeyPatch):
        primary_model = "gpt-4.1"
        fallback_model = "gpt-4.1-mini"
        structured_guardrail = {"pii-guard": {"extra_body": {"threshold": 0.5}}}
        key = self._otel_key(model_rpm_limit={primary_model: 1})
        rig = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])
        request = {
            "model": primary_model,
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": [structured_guardrail],
        }

        await self._pre_call(dict(request), key, rig)
        _, (data, _) = await self._pre_call(dict(request), key, rig)

        assert data["model"] == fallback_model
        assert data["metadata"]["guardrails"] == [structured_guardrail]
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @staticmethod
    async def _install_member_spend(monkeypatch: pytest.MonkeyPatch, model: str, spend: float) -> None:
        from litellm.proxy import proxy_server

        member_limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
        await member_limiter.dual_cache.async_set_cache(
            key=model_budget_spend_cache_key(
                entity_type=Litellm_EntityType.TEAM_MEMBER,
                entity_id=team_member_budget_entity_id(user_id="user-1", team_id="team-1"),
                budget_model=model,
                budget_duration="1d",
            ),
            value=spend,
        )
        monkeypatch.setattr(proxy_server, "model_max_budget_limiter", member_limiter)

    def _member_key(self, primary_model: str, fallback_model: str) -> ProxyUserAPIKeyAuth:
        return self._otel_key(model_rpm_limit={primary_model: 1}).model_copy(
            update={
                "user_id": "user-1",
                "team_id": "team-1",
                "team_member_model_max_budget": {fallback_model: {"max_budget": 5.0, "budget_duration": "1d"}},
            }
        )

    @staticmethod
    def _client_request(model: str) -> dict[str, object]:
        return {"model": model, "messages": [{"role": "user", "content": "hi"}]}

    @pytest.mark.asyncio
    async def test_rate_limit_fallback_skips_backup_over_member_model_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        await self._install_member_spend(monkeypatch, fallback_model, spend=5.0)
        key: Final = self._member_key(primary_model, fallback_model)
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])

        _, (first_data, _) = await self._pre_call(self._client_request(primary_model), key, rig)
        processor: Final = ProxyBaseLLMRequestProcessing(data=self._client_request(primary_model))
        with pytest.raises(ProxyRateLimitError):
            await self._run(processor, key, rig)

        assert first_data["model"] == primary_model
        assert rig[3] == [primary_model, primary_model]

    @pytest.mark.asyncio
    async def test_rate_limit_fallback_skips_backup_aliased_to_model_over_member_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        resolved_model: Final = "expensive"
        await self._install_member_spend(monkeypatch, resolved_model, spend=5.0)
        key: Final = self._member_key(primary_model, fallback_model).model_copy(
            update={
                "router_settings": {"model_group_alias": {fallback_model: resolved_model}},
                "team_member_model_max_budget": {resolved_model: {"max_budget": 5.0, "budget_duration": "1d"}},
            }
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary_model: [fallback_model]}],
            extra_models=frozenset({resolved_model}),
        )

        await self._pre_call(self._client_request(primary_model), key, rig)
        processor: Final = ProxyBaseLLMRequestProcessing(data=self._client_request(primary_model))
        with pytest.raises(ProxyRateLimitError):
            await self._run(processor, key, rig)

        assert processor.data["model"] == primary_model
        assert rig[3] == [primary_model, primary_model]

    @pytest.mark.asyncio
    async def test_rate_limit_fallback_uses_backup_within_member_model_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        await self._install_member_spend(monkeypatch, fallback_model, spend=4.0)
        key: Final = self._member_key(primary_model, fallback_model)
        rig: Final = self._v3_limiter_rig(monkeypatch, key, [{primary_model: [fallback_model]}])

        await self._pre_call(self._client_request(primary_model), key, rig)
        _, (data, logging_obj) = await self._pre_call(self._client_request(primary_model), key, rig)

        assert data["model"] == fallback_model
        assert logging_obj.model == fallback_model
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_rate_limit_fallback_uses_free_backup_with_spent_member_model_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        await self._install_member_spend(monkeypatch, fallback_model, spend=5.0)
        key: Final = self._member_key(primary_model, fallback_model)
        rig: Final = self._v3_limiter_rig(
            monkeypatch, key, [{primary_model: [fallback_model]}], free_models=frozenset({fallback_model})
        )

        await self._pre_call(self._client_request(primary_model), key, rig)
        _, (data, _) = await self._pre_call(self._client_request(primary_model), key, rig)

        assert data["model"] == fallback_model
        assert rig[3] == [primary_model, primary_model, fallback_model]

    @pytest.mark.asyncio
    async def test_rate_limit_fallback_ignores_key_budget_already_admitted_at_auth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary_model: Final = "gpt-4.1"
        fallback_model: Final = "gpt-4.1-mini"
        key: Final = self._otel_key(model_rpm_limit={primary_model: 1}).model_copy(
            update={"token": "hashed-key", "max_budget": 1.0, "spend": 2.0}
        )
        rig: Final = self._v3_limiter_rig(
            monkeypatch,
            key,
            [{primary_model: [fallback_model]}],
            fallback_budget_check=RouterFallbackBudgetCheck(is_enforced=lambda: True),
        )

        await self._pre_call(self._client_request(primary_model), key, rig)
        _, (data, _) = await self._pre_call(self._client_request(primary_model), key, rig)

        assert data["model"] == fallback_model
        assert rig[3] == [primary_model, primary_model, fallback_model]


class _RecordingSuccessLogger(CustomLogger):
    def __init__(self):
        super().__init__()
        self.success_events = []
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.success_events.append({"kwargs": kwargs, "response_obj": response_obj})
        self.logged.set()


class TestStreamingClientDisconnectBilling:
    """
    A client disconnect throws GeneratorExit into the proxy streaming
    generator; neither the success nor failure logging callback fires from the
    stream wrapper, so without disconnect-time finalization the chunks already
    streamed (and any sub-call cost folded into the logging object) never
    reach spend tracking.
    """

    async def _start_partial_stream(self):
        response = await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "tell me a story"}],
            mock_response="The codename is AZURE-FALCON-42 and the story is long.",
            stream=True,
            api_key="test-key",
        )
        stream_iter = response.__aiter__()
        await stream_iter.__anext__()
        await stream_iter.__anext__()
        return response

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("reported_tokens", "fixed_margin"), ((None, None), (7, None), (None, 0.001)))
    async def test_disconnect_without_local_counting_logs_499_with_the_partial_text_and_reported_usage(
        self, monkeypatch: pytest.MonkeyPatch, reported_tokens: int | None, fixed_margin: float | None
    ) -> None:
        from pydantic import TypeAdapter

        from litellm.types.utils import ModelResponse, StandardLoggingPayload, Usage

        monkeypatch.setattr(litellm, "disable_token_counter", True)
        if fixed_margin is not None:
            monkeypatch.setattr(litellm, "cost_margin_config", {"global": {"fixed_amount": fixed_margin}})
        recorder: Final = _RecordingSuccessLogger()
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        builder_threads: Final = queue.SimpleQueue[int]()
        build_chunks: Final = litellm.stream_chunk_builder

        def threaded_builder(*args: object, **kwargs: object) -> object:  # kwargs-ok: spies on untyped builder signature
            builder_threads.put(threading.get_ident())
            return build_chunks(*args, **kwargs)

        monkeypatch.setattr(litellm, "stream_chunk_builder", threaded_builder)
        stream_obj: Final[object] = await self._start_partial_stream()
        assert isinstance(stream_obj, litellm.CustomStreamWrapper)
        stream: Final = stream_obj
        if reported_tokens is not None:
            stream.chunks.append(
                ModelResponseStream(
                    choices=[],
                    usage=Usage(prompt_tokens=0, completion_tokens=reported_tokens, total_tokens=reported_tokens),
                )
            )
        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": stream.logging_obj},
            response=stream,
            client_disconnected=True,
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)

        (event,) = recorder.success_events
        partial: Final[object] = event["response_obj"]
        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(event["kwargs"]["standard_logging_object"])
        assert isinstance(partial, ModelResponse)
        error: Final = payload.get("error_information")
        assert error is not None
        streamed_text: Final = partial.choices[0].message.content
        assert (error.get("error_code"), payload["completion_tokens"]) == ("499", reported_tokens or 0)
        assert streamed_text and "The codename is AZURE-FALCON-42 and the story is long.".startswith(streamed_text)
        assert builder_threads.get_nowait() != threading.get_ident()
        if fixed_margin is not None:
            assert payload["response_cost"] == pytest.approx(fixed_margin)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("disable_counting", (False, True))
    async def test_disconnect_bills_partial_streamed_spend(self, monkeypatch: pytest.MonkeyPatch, disable_counting: bool):
        monkeypatch.setattr(litellm, "disable_token_counter", disable_counting)
        recorder = _RecordingSuccessLogger()
        original_callbacks = litellm.callbacks
        litellm.callbacks = [recorder]
        try:
            response = await self._start_partial_stream()
            logging_obj = response.logging_obj
            logging_obj.model_call_details["additional_response_cost"] = 0.002

            await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
                request=None,
                request_data={"litellm_logging_obj": logging_obj},
                response=response,
                stream_completed=False,
                client_disconnected=True,
            )

            for _ in range(50):
                if recorder.success_events:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)
        finally:
            litellm.callbacks = original_callbacks

        assert len(recorder.success_events) == 1
        standard_logging_object = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert (standard_logging_object["total_tokens"] == 0) is disable_counting
        assert standard_logging_object["response_cost"] >= 0.002

    @pytest.mark.asyncio
    async def test_disconnect_bills_partial_spend_for_anthropic_adapter_stream(self):
        """
        The proxy's cleanup gets the FallbackAwareAnthropicMessagesStream the
        router returns for /v1/messages; its chunks/messages must delegate
        through the translate_completion_output_params_streaming result to the
        inner chat stream's collected chunks or a disconnect bills nothing.
        """
        from litellm.llms.anthropic.messages.adapters.streaming_iterator import (
            AnthropicSSEStream,
        )
        from litellm.llms.anthropic.messages.adapters.transformation import (
            AnthropicAdapter,
        )
        from litellm.router_rust.invoke.streaming import FallbackAwareAnthropicMessagesStream, StreamAttempt

        async def _sse_frames() -> AsyncGenerator[bytes, None]:
            yield b"event: message_start\n\n"

        recorder = _RecordingSuccessLogger()
        original_callbacks = litellm.callbacks
        litellm.callbacks = [recorder]
        try:
            response = await self._start_partial_stream()
            setattr(response.chunks[-1], "service_tier", "priority")  # noqa: B010  # pydantic extra, not a declared field
            source_iterator: Final = AnthropicAdapter().translate_completion_output_params_streaming(
                response,
                model=response.model or "gpt-4o-mini",
                is_async=True,
                litellm_logging_obj=response.logging_obj,
            )
            assert isinstance(source_iterator, AnthropicSSEStream)
            streamed: Final = prepare_response_for_header_attachment(
                FallbackAwareAnthropicMessagesStream(_sse_frames(), source_iterator, MagicMock(spec=StreamAttempt))
            )

            billed: Final = await _bill_partial_streamed_spend_on_disconnect(
                {"litellm_logging_obj": response.logging_obj},
                streamed,
            )

            for _ in range(50):
                if recorder.success_events:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)
        finally:
            litellm.callbacks = original_callbacks

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert getattr(partial_response, "service_tier") == "priority"
        assert partial_response.usage.total_tokens > 0

    @pytest.mark.asyncio
    async def test_disconnect_after_finish_chunk_bills_the_estimate_when_the_provider_sent_no_usage(self):
        model: Final = "gpt-4o"
        messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
        text: Final = "The quick brown fox jumps over the lazy dog. " * 20
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = LiteLLMLoggingObj(
            model=model,
            messages=messages,
            stream=True,
            call_type="acompletion",
            start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
            litellm_call_id="no-usage-disconnect-call",
            function_id="no-usage-disconnect-fn",
            dynamic_async_success_callbacks=[recorder],
        )
        logging_obj.update_environment_variables(
            model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "no-usage-disconnect-call"}
        )
        response: Final = CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                model_responses=[
                    ModelResponseStream(id="chatcmpl-no-usage", created=1741037890, model=model, choices=choices)
                    for choices in (
                        [StreamingChoices(index=0, delta=Delta(role="assistant", content=text))],
                        [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                    )
                ]
            ),
            model=model,
            custom_llm_provider="openai",
            logging_obj=logging_obj,
            stream_options=None,
        )
        stream_iter: Final = response.__aiter__()
        first_chunk: Final = await stream_iter.__anext__()
        finish_chunk: Final = await stream_iter.__anext__()
        assert first_chunk.choices[0].finish_reason is None
        assert finish_chunk.choices[0].finish_reason == "stop"

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": logging_obj},
            response,
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        usage: Final = recorder.success_events[0]["response_obj"].usage
        assert (usage.prompt_tokens, usage.completion_tokens) == (
            litellm.token_counter(model=model, messages=messages),
            litellm.token_counter(model=model, text=text, count_response_tokens=True),
        )

    @staticmethod
    def _recorded_logging_obj(
        model: str,
        messages: list[dict[str, str]],
        call_id: str,
        recorder: _RecordingSuccessLogger,
        call_type: str = "acompletion",
    ) -> LiteLLMLoggingObj:
        logging_obj: Final = LiteLLMLoggingObj(
            model=model,
            messages=messages,
            stream=True,
            call_type=call_type,
            start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
            litellm_call_id=call_id,
            function_id=call_id,
            dynamic_async_success_callbacks=[recorder],
        )
        logging_obj.update_environment_variables(
            model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": call_id}
        )
        return logging_obj

    @pytest.mark.asyncio
    async def test_disconnect_before_the_finish_frame_records_an_unspecified_finish_reason(self):
        model: Final = "gpt-4o"
        messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
        text: Final = "The quick brown fox jumps over the lazy dog. " * 20
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(model, messages, "unfinished-disconnect-call", recorder)
        response: Final = CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                model_responses=[
                    ModelResponseStream(id="chatcmpl-unfinished", created=1741037890, model=model, choices=choices)
                    for choices in (
                        [StreamingChoices(index=0, delta=Delta(role="assistant", content=text))],
                        [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                    )
                ]
            ),
            model=model,
            custom_llm_provider="openai",
            logging_obj=logging_obj,
            stream_options=None,
        )
        first_chunk: Final = await response.__aiter__().__anext__()
        assert first_chunk.choices[0].finish_reason is None

        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, response)
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert [choice.finish_reason for choice in partial_response.choices] == ["finish_reason_unspecified"]
        assert (partial_response.usage.prompt_tokens, partial_response.usage.completion_tokens) == (
            litellm.token_counter(model=model, messages=messages),
            litellm.token_counter(model=model, text=text, count_response_tokens=True),
        )

    @pytest.mark.parametrize(
        "provider_frames",
        [
            pytest.param(
                (
                    [StreamingChoices(index=0, delta=Delta(role="assistant", content="partial answer"))],
                    [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="length")],
                ),
                id="finish-on-its-own-frame",
            ),
            pytest.param(
                (
                    [
                        StreamingChoices(
                            index=0, delta=Delta(role="assistant", content="partial answer"), finish_reason="length"
                        )
                    ],
                ),
                id="finish-on-the-content-frame",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_disconnect_after_the_provider_finished_keeps_the_received_finish_reason(
        self, provider_frames: tuple[list[StreamingChoices], ...]
    ):
        model: Final = "gpt-4o"
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(
            model, [{"role": "user", "content": "hi"}], "finished-disconnect-call", recorder
        )
        response: Final = CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                model_responses=[
                    ModelResponseStream(id="chatcmpl-finished", created=1741037890, model=model, choices=choices)
                    for choices in provider_frames
                ]
            ),
            model=model,
            custom_llm_provider="openai",
            logging_obj=logging_obj,
            stream_options=None,
        )
        stream_iter: Final = response.__aiter__()
        for _ in provider_frames:
            await stream_iter.__anext__()

        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, response)
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert [choice.finish_reason for choice in partial_response.choices] == ["length"]
        assert partial_response.usage.completion_tokens > 0

    @pytest.fixture
    def stream_attempt(self) -> Iterator[StreamAttempt]:
        core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
        yield StreamAttempt(
            core=core,
            op="acompletion",
            request=MappingProxyType({"model": "gpt-4o"}),
            kwargs=MappingProxyType({}),
            group="gpt-4o",
            order=None,
            depth=0,
            level=0,
            deployment_id=None,
            attempted_retries=0,
        )
        core.retire()

    async def _router_stream(
        self,
        recorder: _RecordingSuccessLogger,
        frames: Sequence[Sequence[StreamingChoices]],
        stream_attempt: StreamAttempt,
    ) -> CustomStreamWrapper:
        model: Final = "gpt-4o"
        logging_obj: Final = self._recorded_logging_obj(
            model, [{"role": "user", "content": "hi"}], "router-held-finish-call", recorder
        )
        provider_stream: Final = CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                model_responses=[
                    ModelResponseStream(id="chatcmpl-held", created=1741037890, model=model, choices=list(choices))
                    for choices in frames
                ]
            ),
            model=model,
            custom_llm_provider="openai",
            logging_obj=logging_obj,
            stream_options=None,
        )
        routed: Final = await open_attempt_stream(stream_attempt, provider_stream, None)
        assert isinstance(routed, CustomStreamWrapper)
        return routed

    async def _router_stream_holding_a_length_finish(
        self, recorder: _RecordingSuccessLogger, stream_attempt: StreamAttempt
    ) -> CustomStreamWrapper:
        return await self._router_stream(
            recorder,
            [
                [
                    StreamingChoices(
                        index=0, delta=Delta(role="assistant", content="partial answer"), finish_reason="length"
                    )
                ]
            ],
            stream_attempt,
        )

    async def _assert_disconnect_bills_length(
        self, recorder: _RecordingSuccessLogger, logging_obj: LiteLLMLoggingObj, streamed: object
    ) -> None:
        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, streamed)
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert [choice.finish_reason for choice in partial_response.choices] == ["length"]
        assert partial_response.usage.completion_tokens > 0

    @pytest.mark.asyncio
    async def test_router_chat_stream_keeps_the_finish_reason_held_on_the_last_content_frame(
        self, stream_attempt: StreamAttempt
    ):
        recorder: Final = _RecordingSuccessLogger()
        routed: Final = await self._router_stream_holding_a_length_finish(recorder, stream_attempt)

        delivered: Final = await routed.__aiter__().__anext__()
        assert (delivered.choices[0].delta.content, delivered.choices[0].finish_reason) == ("partial answer", None)

        await self._assert_disconnect_bills_length(recorder, routed.logging_obj, routed)

    @pytest.mark.parametrize("through_response_cache", [False, True], ids=["uncached", "response-cache-writer"])
    @pytest.mark.asyncio
    async def test_anthropic_messages_stream_keeps_the_finish_reason_held_on_the_last_content_frame(
        self, through_response_cache: bool, stream_attempt: StreamAttempt
    ):
        from litellm.caching.caching_handler import LLMCachingHandler
        from litellm.llms.anthropic.messages.adapters.streaming_iterator import AnthropicSSEStream
        from litellm.llms.anthropic.messages.adapters.transformation import AnthropicAdapter
        from litellm.llms.anthropic.messages.native import handler
        from litellm.llms.anthropic.messages.native.response_cache import AnthropicMessagesStreamCacheWriter
        from litellm.router_rust.invoke.streaming import FallbackAwareAnthropicMessagesStream

        recorder: Final = _RecordingSuccessLogger()
        routed: Final = await self._router_stream_holding_a_length_finish(recorder, stream_attempt)
        adapted: Final = AnthropicAdapter().translate_completion_output_params_streaming(
            routed, model="gpt-4o", is_async=True, litellm_logging_obj=routed.logging_obj
        )
        assert isinstance(adapted, AnthropicSSEStream)
        source_iterator: Final = (
            AnthropicMessagesStreamCacheWriter(
                stream=adapted,
                caching_handler=LLMCachingHandler(
                    original_function=handler.anthropic_messages,
                    request_kwargs={},
                    start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
                ),
            )
            if through_response_cache
            else adapted
        )
        async for frame in source_iterator:
            if isinstance(frame, bytes) and b"partial answer" in frame:
                break

        async def _sse_frames() -> AsyncGenerator[bytes, None]:
            yield b"event: message_start\n\n"

        await self._assert_disconnect_bills_length(
            recorder,
            routed.logging_obj,
            prepare_response_for_header_attachment(
                FallbackAwareAnthropicMessagesStream(_sse_frames(), source_iterator, stream_attempt)
            ),
        )

    @pytest.mark.asyncio
    async def test_disconnect_bills_a_partial_text_completion_without_inventing_a_finish_reason(self):
        from litellm.types.utils import TextChoices, TextCompletionResponse

        model: Final = "gpt-3.5-turbo-instruct"
        messages: Final = [{"role": "user", "content": "Say something long"}]
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(
            model, messages, "text-completion-disconnect-call", recorder, call_type="atext_completion"
        )
        collected_stream: Final = SimpleNamespace(
            chunks=[
                TextCompletionResponse(
                    id="cmpl-partial", created=1741037890, model=model, choices=[TextChoices(index=0, text=text)]
                )
                for text in ("partial ", "answer")
            ],
            messages=messages,
            model=model,
        )

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": logging_obj}, collected_stream
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert [(choice.text, choice.finish_reason) for choice in partial_response.choices] == [
            ("partial answer", None)
        ]
        assert partial_response.usage.completion_tokens == litellm.token_counter(
            model=model, text="partial answer", count_response_tokens=True
        )

    @staticmethod
    def _content_choice(index: int, text: str, finish_reason: str | None = None) -> StreamingChoices:
        return StreamingChoices(index=index, delta=Delta(role="assistant", content=text), finish_reason=finish_reason)

    @pytest.mark.parametrize(
        ("frames", "expected"),
        [
            pytest.param(
                (((0, "zero ", None),), ((1, "one ", None),), ((0, "done", "length"),)),
                {0: "length", 1: "finish_reason_unspecified"},
                id="choice-0-finished",
            ),
            pytest.param(
                (((0, "zero ", None),), ((1, "one ", None),), ((1, "done", "length"),)),
                {0: "finish_reason_unspecified", 1: "length"},
                id="choice-1-finished",
            ),
            pytest.param(
                (((1, "one", "stop"),), ((0, "zero", "length"),)),
                {0: "length", 1: "stop"},
                id="both-finished-out-of-order",
            ),
            pytest.param(
                (((2, "two", "length"),), ((0, "zero", "stop"),)),
                {0: "stop", 2: "length"},
                id="sparse-indexes",
            ),
            pytest.param(
                (((2, "partial answer", "length"),),),
                {0: "length"},
                id="single-choice-nonzero-index",
            ),
            pytest.param(
                (((0, "zero", "length"), (1, "one", "stop")),),
                {0: "length", 1: "stop"},
                id="one-frame-two-finishes",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_router_stream_holds_only_the_closing_choice_finish_reason_and_bills_every_choice_its_own(
        self,
        frames: tuple[tuple[tuple[int, str, str | None], ...], ...],
        expected: Mapping[int, str],
        stream_attempt: StreamAttempt,
    ):
        recorder: Final = _RecordingSuccessLogger()
        routed: Final = await self._router_stream(
            recorder,
            [tuple(self._content_choice(*choice) for choice in frame) for frame in frames],
            stream_attempt,
        )
        stream_iter: Final = routed.__aiter__()
        delivered: Final = [await stream_iter.__anext__() for _ in frames]
        delivered_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in delivered))
        assert [(choice.index, choice.finish_reason) for choice in delivered_choices] == [
            (index, None if index == 0 else finish_reason) for index, _, finish_reason in chain.from_iterable(frames)
        ]

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": routed.logging_obj}, routed
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert {choice.index: choice.finish_reason for choice in partial_response.choices} == expected
        assert partial_response.usage.completion_tokens > 0

    @pytest.mark.parametrize(
        ("frames", "expected"),
        [
            pytest.param(
                (((0, "zero ", None),), ((1, "one ", None),), ((1, "", "length"),)),
                {0: "finish_reason_unspecified", 1: "length"},
                id="choice-1-terminal-frame",
            ),
            pytest.param(
                (((0, "zero ", None), (1, "one ", None)), ((0, "", "length"), (1, "", "stop"))),
                {0: "length", 1: "stop"},
                id="one-terminal-frame-two-finishes",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_disconnect_after_a_terminal_frame_bills_each_choice_its_own_finish_reason(
        self,
        frames: tuple[tuple[tuple[int, str, str | None], ...], ...],
        expected: Mapping[int, str],
        stream_attempt: StreamAttempt,
    ):
        recorder: Final = _RecordingSuccessLogger()
        routed: Final = await self._router_stream(
            recorder,
            [tuple(self._content_choice(*choice) for choice in frame) for frame in frames],
            stream_attempt,
        )
        stream_iter: Final = routed.__aiter__()
        for _ in frames:
            await stream_iter.__anext__()

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": routed.logging_obj}, routed
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert {choice.index: choice.finish_reason for choice in partial_response.choices} == expected
        assert partial_response.usage.completion_tokens > 0

    @pytest.mark.parametrize(
        ("candidate", "expected"),
        [
            pytest.param(
                {"content": {"parts": [{"text": "partial answer"}], "role": "model"}, "index": 0},
                "finish_reason_unspecified",
                id="no-finish-reason",
            ),
            pytest.param(
                {
                    "content": {"parts": [{"text": "partial answer"}], "role": "model"},
                    "finishReason": "FINISH_REASON_UNSPECIFIED",
                },
                "finish_reason_unspecified",
                id="finish-reason-unspecified-sentinel",
            ),
            pytest.param(
                {"content": {"parts": [{"text": "partial answer"}], "role": "model"}, "finishReason": "MAX_TOKENS"},
                "length",
                id="max-tokens",
            ),
            pytest.param(
                {"content": {"parts": [{"text": "full answer"}], "role": "model"}, "finishReason": "STOP"},
                "stop",
                id="stop",
            ),
            pytest.param(
                {
                    "content": {"parts": [{"functionCall": {"name": "lookup", "args": {"q": "fox"}}}], "role": "model"},
                    "finishReason": "STOP",
                },
                "tool_calls",
                id="stop-after-a-tool-call",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_gemini_stream_bills_only_the_finish_reason_the_candidate_sent(
        self, candidate: Mapping[str, object], expected: str, stream_attempt: StreamAttempt
    ):
        partial_response: Final = await self._billed_after_the_first_gemini_frame(
            stream_attempt, {"candidates": [candidate]}
        )

        assert [choice.finish_reason for choice in partial_response.choices] == [expected]
        assert partial_response.usage.completion_tokens > 0

    @pytest.mark.asyncio
    async def test_gemini_blocked_prompt_is_billed_as_content_filter_for_its_prompt_tokens(
        self, stream_attempt: StreamAttempt
    ):
        partial_response: Final = await self._billed_after_the_first_gemini_frame(
            stream_attempt,
            {
                "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
                "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
            },
        )

        prompt_cost, _ = litellm.cost_per_token(
            model="gemini-3.8-flash", custom_llm_provider="gemini", prompt_tokens=9, completion_tokens=0
        )
        assert [choice.finish_reason for choice in partial_response.choices] == ["content_filter"]
        assert (partial_response.usage.prompt_tokens, partial_response.usage.completion_tokens) == (9, 0)
        assert partial_response._hidden_params["response_cost"] == pytest.approx(prompt_cost)

    @pytest.mark.asyncio
    async def test_gemini_frame_that_plans_a_continuation_hop_is_not_billed_as_finished(
        self, stream_attempt: StreamAttempt
    ):
        from litellm.types.llms.vertex_ai import GenerationConfig, RequestBody

        async def _hop_must_not_open(request_body: RequestBody) -> httpx.Response:
            pytest.fail(f"the client disconnected before the hop, yet it opened with {request_body}")

        partial_response: Final = await self._billed_after_the_first_gemini_frame(
            stream_attempt,
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "hello"}]},
                        "finishReason": "CONTINUATION",
                        "continuationToken": "dG9rLTE=",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 30, "totalTokenCount": 40},
            },
            AsyncStreamResume(
                request_body=RequestBody(
                    contents=[{"role": "user", "parts": [{"text": "Prove it"}]}],
                    generationConfig=GenerationConfig(max_output_tokens=100),
                ),
                open_hop=_hop_must_not_open,
            ),
        )

        assert [choice.finish_reason for choice in partial_response.choices] == ["finish_reason_unspecified"]
        assert partial_response.usage.completion_tokens > 0

    @pytest.mark.parametrize("evidence", ["length", ((0, None),), ((0, "length", "stop"),)])
    @pytest.mark.asyncio
    async def test_unreadable_provider_finish_evidence_bills_unspecified_instead_of_the_synthesized_stop(
        self, evidence: object, stream_attempt: StreamAttempt
    ):
        from litellm.constants import PROVIDER_FINISH_REASONS_HIDDEN_PARAM
        from litellm.litellm_core_utils.hidden_params import set_hidden_param

        frame: Final = ModelResponseStream(
            id="chatcmpl-unreadable",
            created=1741037890,
            model="gemini-3.8-flash",
            choices=[self._content_choice(0, "partial answer", "stop")],
        )
        set_hidden_param(frame, "is_finished", False)
        set_hidden_param(frame, PROVIDER_FINISH_REASONS_HIDDEN_PARAM, evidence)

        partial_response: Final = await self._billed_after_the_first_frame(
            stream_attempt, lambda _: ModelResponseListIterator(model_responses=[frame])
        )

        assert [choice.finish_reason for choice in partial_response.choices] == ["finish_reason_unspecified"]

    async def _billed_after_the_first_gemini_frame(
        self, stream_attempt: StreamAttempt, frame: Mapping[str, object], resume: AsyncStreamResume | None = None
    ) -> litellm.ModelResponse:
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

        async def _gemini_sse() -> AsyncGenerator[str, None]:
            yield f"data: {json.dumps(frame)}"

        return await self._billed_after_the_first_frame(
            stream_attempt,
            lambda logging_obj: ModelResponseIterator(
                streaming_response=_gemini_sse(), sync_stream=False, logging_obj=logging_obj, resume=resume
            ),
        )

    async def _billed_after_the_first_frame(
        self, stream_attempt: StreamAttempt, completion_stream: Callable[[LiteLLMLoggingObj], object]
    ) -> litellm.ModelResponse:
        model: Final = "gemini-3.8-flash"
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(
            model, [{"role": "user", "content": "hi"}], "first-frame-disconnect-call", recorder
        )
        provider_stream: Final = CustomStreamWrapper(
            completion_stream=completion_stream(logging_obj),
            model=model,
            custom_llm_provider="gemini",
            logging_obj=logging_obj,
            stream_options=None,
        )
        routed: Final = await open_attempt_stream(stream_attempt, provider_stream, None)
        assert isinstance(routed, CustomStreamWrapper)
        delivered: Final = await routed.__aiter__().__anext__()
        assert delivered.choices[0].finish_reason is None

        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, routed)
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        return recorder.success_events[0]["response_obj"]

    @pytest.mark.asyncio
    async def test_disconnect_uses_a_finish_reason_received_without_a_choice_index_for_a_single_choice(self):
        model: Final = "gpt-4o"
        messages: Final = [{"role": "user", "content": "hi"}]
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(model, messages, "unindexed-finish-call", recorder)
        collected_stream: Final = SimpleNamespace(
            chunks=[
                ModelResponseStream(
                    id="chatcmpl-unindexed",
                    created=1741037890,
                    model=model,
                    choices=[self._content_choice(0, "partial answer")],
                )
            ],
            messages=messages,
            model=model,
            finish_evidence=FinishEvidence(by_choice=MappingProxyType({}), unindexed="length"),
        )

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": logging_obj}, collected_stream
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert [choice.finish_reason for choice in partial_response.choices] == ["length"]

    @pytest.mark.asyncio
    async def test_disconnect_marks_only_the_unfinished_choice_unspecified(self):
        model: Final = "gpt-4o"
        messages: Final = [{"role": "user", "content": "look both up"}]
        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = self._recorded_logging_obj(model, messages, "two-choice-disconnect-call", recorder)

        def tool_call_delta(call_id: str) -> Delta:
            return Delta(
                role="assistant",
                tool_calls=[
                    {"id": call_id, "type": "function", "index": 0, "function": {"name": "lookup", "arguments": "{}"}}
                ],
            )

        collected_stream: Final = SimpleNamespace(
            chunks=[
                ModelResponseStream(id="chatcmpl-two", created=1741037890, model=model, choices=choices)
                for choices in (
                    [
                        StreamingChoices(index=0, delta=tool_call_delta("call_a")),
                        StreamingChoices(index=1, delta=tool_call_delta("call_b")),
                    ],
                    [StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")],
                )
            ],
            messages=messages,
            model=model,
            finish_evidence=FinishEvidence(by_choice=MappingProxyType({}), unindexed="tool_calls"),
        )

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": logging_obj}, collected_stream
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert {choice.index: choice.finish_reason for choice in partial_response.choices} == {
            0: "tool_calls",
            1: "finish_reason_unspecified",
        }
        assert [len(choice.message.tool_calls) for choice in partial_response.choices] == [1, 1]
        assert partial_response.usage.total_tokens > 0

    @pytest.mark.asyncio
    async def test_disconnect_before_any_output_bills_the_usage_the_provider_reports_and_releases_the_slot_once(
        self, monkeypatch
    ):
        from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
        from litellm.responses.streaming_iterator import (
            ResponsesAPIStreamingIterator,
            keep_responses_stream_open_for_disconnect_drain,
        )

        response_fields: Final = {
            "id": "resp_cut_while_reasoning",
            "object": "response",
            "created_at": 1700000000.0,
            "model": "gpt-4o-mini",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        provider_usage: Final = {
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 1024},
            "output_tokens": 900,
            "output_tokens_details": {"reasoning_tokens": 832},
            "total_tokens": 2100,
        }
        client_left: Final = asyncio.Event()

        class UpstreamStillReasoningWhenTheClientLeaves:
            headers: dict[str, str] = {}
            closed = False

            async def aiter_bytes(self):
                created: Final = {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**response_fields, "status": "in_progress"},
                }
                yield f"data: {json.dumps(created)}\n\n".encode()
                await client_left.wait()
                completed: Final = {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": {**response_fields, "status": "completed", "usage": provider_usage},
                }
                yield f"data: {json.dumps(completed)}\n\n".encode()

            async def aclose(self) -> None:
                self.closed = True

        class CountsExplicitSlotReleases:
            releases = 0

            async def arelease_max_parallel_requests_on_disconnect(self, user_api_key_dict: object) -> None:
                self.releases += 1

        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = LiteLLMLoggingObj(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "think hard"}],
            stream=True,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 11, 26, 12, 0, 0),
            litellm_call_id="cut-while-reasoning",
            function_id="cut-while-reasoning",
        )
        logging_obj.update_environment_variables(
            model="gpt-4o-mini",
            optional_params={"stream": True},
            litellm_params={"custom_llm_provider": "openai", "aresponses": True},
        )
        logging_obj.dynamic_async_success_callbacks = [recorder]
        upstream: Final = UpstreamStillReasoningWhenTheClientLeaves()
        stream: Final = ResponsesAPIStreamingIterator(
            response=upstream,
            model="gpt-4o-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"model": "gpt-4o-mini", "input": "think hard"},
            custom_llm_provider="openai",
        )
        keep_responses_stream_open_for_disconnect_drain(stream)
        assert (await stream.__anext__()).type == "response.created"
        waiting_on_the_provider: Final = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0)
        waiting_on_the_provider.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting_on_the_provider
        await stream.aclose()
        client_left.set()
        slot_releases: Final = CountsExplicitSlotReleases()
        reservations_released_early: Final[list[object]] = []

        async def record_early_release(budget_reservation: object) -> None:
            reservations_released_early.append(budget_reservation)

        monkeypatch.setattr(
            "litellm.proxy.common_request_processing.release_budget_reservation_on_cancel", record_early_release
        )

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": logging_obj},
            response=stream,
            stream_completed=False,
            client_disconnected=True,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-cut", budget_reservation={"reserved_cost": 1.0}),
            proxy_logging_obj=slot_releases,
            release_reservation_if_unbilled=True,
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)

        (success_event,) = recorder.success_events
        logged: Final = success_event["kwargs"]["standard_logging_object"]
        assert (logged["prompt_tokens"], logged["completion_tokens"], logged["total_tokens"]) == (1200, 900, 2100)
        assert logged["response"]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 832
        assert logged["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] == 1024
        assert slot_releases.releases == 0, (
            "the success event releases the slot, a second release would free another request's"
        )
        assert reservations_released_early == [], (
            "the budget reservation is settled by the provider's usage, never refunded while the provider still generates"
        )
        assert upstream.closed is True

    @pytest.mark.asyncio
    async def test_a_response_the_provider_fails_after_the_client_left_is_billed_once_with_the_usage_it_reports(
        self, monkeypatch
    ):
        from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
        from litellm.responses.streaming_iterator import (
            ResponsesAPIStreamingIterator,
            keep_responses_stream_open_for_disconnect_drain,
        )

        response_fields: Final = {
            "id": "resp_failed_after_the_client_left",
            "object": "response",
            "created_at": 1700000000.0,
            "model": "gpt-4o-mini",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        provider_usage: Final = {
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 1024},
            "output_tokens": 900,
            "output_tokens_details": {"reasoning_tokens": 832},
            "total_tokens": 2100,
        }
        client_left: Final = asyncio.Event()

        class UpstreamStillReasoningWhenTheClientLeaves:
            headers: dict[str, str] = {}
            closed = False

            async def aiter_bytes(self):
                created: Final = {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**response_fields, "status": "in_progress"},
                }
                yield f"data: {json.dumps(created)}\n\n".encode()
                await client_left.wait()
                failed: Final = {
                    "type": "response.failed",
                    "sequence_number": 1,
                    "response": {
                        **response_fields,
                        "status": "failed",
                        "error": {"code": "server_error", "message": "The model had an internal error"},
                        "usage": provider_usage,
                    },
                }
                yield f"data: {json.dumps(failed)}\n\n".encode()

            async def aclose(self) -> None:
                self.closed = True

        class CountsExplicitSlotReleases:
            releases = 0

            async def arelease_max_parallel_requests_on_disconnect(self, user_api_key_dict: object) -> None:
                self.releases += 1

        recorder: Final = _RecordingSuccessLogger()
        logging_obj: Final = LiteLLMLoggingObj(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "think hard"}],
            stream=True,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 11, 26, 12, 0, 0),
            litellm_call_id="failed-after-the-client-left",
            function_id="failed-after-the-client-left",
        )
        logging_obj.update_environment_variables(
            model="gpt-4o-mini",
            optional_params={"stream": True},
            litellm_params={"custom_llm_provider": "openai", "aresponses": True},
        )
        logging_obj.dynamic_async_success_callbacks = [recorder]
        upstream: Final = UpstreamStillReasoningWhenTheClientLeaves()
        stream: Final = ResponsesAPIStreamingIterator(
            response=upstream,
            model="gpt-4o-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"model": "gpt-4o-mini", "input": "think hard"},
            custom_llm_provider="openai",
        )
        keep_responses_stream_open_for_disconnect_drain(stream)
        assert (await stream.__anext__()).type == "response.created"
        waiting_on_the_provider: Final = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0)
        waiting_on_the_provider.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting_on_the_provider
        await stream.aclose()
        client_left.set()
        slot_releases: Final = CountsExplicitSlotReleases()
        reservations_released_early: Final[list[object]] = []

        async def record_early_release(budget_reservation: object) -> None:
            reservations_released_early.append(budget_reservation)

        monkeypatch.setattr(
            "litellm.proxy.common_request_processing.release_budget_reservation_on_cancel", record_early_release
        )

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": logging_obj},
            response=stream,
            stream_completed=False,
            client_disconnected=True,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-cut", budget_reservation={"reserved_cost": 1.0}),
            proxy_logging_obj=slot_releases,
            release_reservation_if_unbilled=True,
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)

        (success_event,) = recorder.success_events
        logged: Final = success_event["kwargs"]["standard_logging_object"]
        assert (logged["prompt_tokens"], logged["completion_tokens"], logged["total_tokens"]) == (1200, 900, 2100)
        assert logged["response"]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 832
        assert logged["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] == 1024
        assert slot_releases.releases == 0, (
            "the success event that bills the failed response releases the slot, a second release would free another's"
        )
        assert upstream.closed is True

    @pytest.mark.asyncio
    async def test_completed_stream_does_not_double_bill_on_late_disconnect(self):
        recorder = _RecordingSuccessLogger()
        original_callbacks = litellm.callbacks
        litellm.callbacks = [recorder]
        try:
            response = await litellm.acompletion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                mock_response="hello there",
                stream=True,
                api_key="test-key",
            )
            async for _ in response:
                pass

            await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
                request=None,
                request_data={"litellm_logging_obj": response.logging_obj},
                response=response,
                stream_completed=False,
                client_disconnected=True,
            )

            for _ in range(50):
                if recorder.success_events:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)
        finally:
            litellm.callbacks = original_callbacks

        assert len(recorder.success_events) == 1

    @pytest.mark.asyncio
    async def test_disconnect_bills_partial_spend_for_router_stream(self):
        """
        The router wraps streamed responses in FallbackStreamWrapper, whose
        __anext__ bypasses the base class, so its own chunk list stays empty
        unless it aliases the inner stream's chunks; without the alias the
        disconnect path sees no chunks and bills nothing for router requests,
        which is every proxy request.
        """
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
                }
            ]
        )
        recorder = _RecordingSuccessLogger()
        original_callbacks = litellm.callbacks
        litellm.callbacks = [recorder]
        try:
            response = await router.acompletion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "tell me a story"}],
                mock_response="The codename is AZURE-FALCON-42 and the story is long.",
                stream=True,
            )
            stream_iter = response.__aiter__()
            await stream_iter.__anext__()
            await stream_iter.__anext__()

            await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
                request=None,
                request_data={"litellm_logging_obj": response.logging_obj},
                response=response,
                stream_completed=False,
                client_disconnected=True,
            )

            for _ in range(50):
                if recorder.success_events:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)
        finally:
            litellm.callbacks = original_callbacks

        assert len(recorder.success_events) == 1
        standard_logging_object = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert standard_logging_object["total_tokens"] > 0

    @pytest.mark.asyncio
    async def test_disconnect_billing_does_not_double_release_slot(self):
        """
        The disconnect billing fires a success event whose limiter callback
        already releases the max_parallel_requests slot. The shielded cleanup
        must therefore NOT also release the slot explicitly; two releases of
        the same acquisition race and double-decrement under the limiter's
        in-memory fallback.
        """
        import types

        original_callbacks = litellm.callbacks
        litellm.callbacks = [_RecordingSuccessLogger()]
        try:
            response = await self._start_partial_stream()
            proxy_logging_obj = types.SimpleNamespace(
                arelease_max_parallel_requests_on_disconnect=AsyncMock(),
            )

            billed = await _bill_partial_streamed_spend_on_disconnect(
                {"litellm_logging_obj": response.logging_obj}, response
            )
            assert billed is True

            await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
                request=None,
                request_data={"litellm_logging_obj": response.logging_obj},
                response=response,
                stream_completed=False,
                client_disconnected=True,
                user_api_key_dict=MagicMock(),
                proxy_logging_obj=proxy_logging_obj,
            )
        finally:
            litellm.callbacks = original_callbacks

        proxy_logging_obj.arelease_max_parallel_requests_on_disconnect.assert_not_called()

    @pytest.mark.asyncio
    async def test_disconnect_without_billable_chunks_releases_slot(self):
        """
        When there is nothing to bill (no chunks streamed), no success event
        fires, so the slot would leak unless the cleanup releases it
        explicitly. The explicit release must run exactly once in that case.
        """
        import types

        response = await self._start_partial_stream()
        # No chunks to assemble -> billing dispatches no success event.
        empty_response = types.SimpleNamespace(chunks=[], messages=None)
        proxy_logging_obj = types.SimpleNamespace(
            arelease_max_parallel_requests_on_disconnect=AsyncMock(),
        )

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": response.logging_obj},
            response=empty_response,
            stream_completed=False,
            client_disconnected=True,
            user_api_key_dict=MagicMock(),
            proxy_logging_obj=proxy_logging_obj,
        )

        proxy_logging_obj.arelease_max_parallel_requests_on_disconnect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disconnect_whose_in_flight_round_billing_raises_still_closes_the_stream_and_frees_the_slot(self):
        import types

        response = await self._start_partial_stream()
        closed: Final = AsyncMock()

        async def cannot_price_the_in_flight_round() -> None:
            raise RuntimeError("the in-flight round could not be priced")

        setattr(response.logging_obj, IN_FLIGHT_ROUND, cannot_price_the_in_flight_round)
        stream: Final = types.SimpleNamespace(chunks=[], messages=None, aclose=closed)
        proxy_logging_obj: Final = types.SimpleNamespace(arelease_max_parallel_requests_on_disconnect=AsyncMock())

        await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": response.logging_obj},
            response=stream,
            stream_completed=False,
            client_disconnected=True,
            user_api_key_dict=MagicMock(),
            proxy_logging_obj=proxy_logging_obj,
        )

        closed.assert_awaited_once()
        proxy_logging_obj.arelease_max_parallel_requests_on_disconnect.assert_awaited_once()

    async def _bill_and_collect_success_event(self, prepare=None, request_data=None):
        recorder = _RecordingSuccessLogger()
        original_callbacks = litellm.callbacks
        litellm.callbacks = [recorder]
        try:
            response = await self._start_partial_stream()
            if prepare is not None:
                prepare(response)
            billed = await _bill_partial_streamed_spend_on_disconnect(
                {"litellm_logging_obj": response.logging_obj, **(request_data or {})}, response
            )
            assert billed is True
            for _ in range(50):
                if recorder.success_events:
                    break
                await asyncio.sleep(0.1)
        finally:
            litellm.callbacks = original_callbacks
        assert len(recorder.success_events) == 1
        return recorder.success_events[0]

    @pytest.mark.asyncio
    async def test_disconnect_billing_prices_alias_restamped_chunks_at_real_model(self):
        assert "openai/my-public-alias" not in litellm.model_cost

        def restamp_chunks_to_alias(response):
            for chunk in response.chunks:
                chunk.model = "my-public-alias"

        event = await self._bill_and_collect_success_event(restamp_chunks_to_alias)

        assert event["response_obj"].model == "gpt-4o-mini"
        standard_logging_object = event["kwargs"]["standard_logging_object"]
        assert standard_logging_object["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_disconnect_billing_prices_a_partly_restamped_chunk_list_at_real_model(self):
        """
        A chunk that carries usage is stored as a copy before the proxy restamps the
        one it forwards, so an aliased stream can reach billing with its first chunk
        still on the deployment model and the rest on the client's name.
        """
        assert "openai/my-public-alias" not in litellm.model_cost

        def restamp_only_the_chunks_the_proxy_forwarded(response):
            for chunk in response.chunks[1:]:
                chunk.model = "my-public-alias"

        event = await self._bill_and_collect_success_event(
            restamp_only_the_chunks_the_proxy_forwarded,
            request_data={"model": "my-public-alias"},
        )

        assert event["response_obj"].model == "gpt-4o-mini"
        standard_logging_object = event["kwargs"]["standard_logging_object"]
        assert standard_logging_object["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_disconnect_billing_keeps_the_model_azure_model_router_picked(self):
        def restamp_like_azure_model_router(response):
            response.chunks[0].model = "azure-model-router"
            for chunk in response.chunks[1:]:
                chunk.model = "gpt-4.1-nano-2025-04-14"

        event = await self._bill_and_collect_success_event(
            restamp_like_azure_model_router,
            request_data={"model": "azure-model-router"},
        )

        assert event["response_obj"].model == "gpt-4.1-nano-2025-04-14"
        standard_logging_object = event["kwargs"]["standard_logging_object"]
        assert standard_logging_object["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_disconnect_billing_keeps_the_routed_model_when_request_data_model_was_rewritten(self):
        """
        Pre-call processing rewrites request_data["model"] for aliasing and routing, so the
        routed model on the later chunks can end up matching it. Only the name the client
        sent says whether the proxy restamped this stream.
        """

        def restamp_like_azure_model_router(response):
            response.chunks[0].model = "azure-model-router"
            for chunk in response.chunks[1:]:
                chunk.model = "gpt-4.1-nano-2025-04-14"

        event = await self._bill_and_collect_success_event(
            restamp_like_azure_model_router,
            request_data={
                "model": "gpt-4.1-nano-2025-04-14",
                "_litellm_client_requested_model": "azure-model-router",
            },
        )

        assert event["response_obj"].model == "gpt-4.1-nano-2025-04-14"
        standard_logging_object = event["kwargs"]["standard_logging_object"]
        assert standard_logging_object["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_disconnect_billing_backfills_missing_cache_fields(self):
        event = await self._bill_and_collect_success_event()

        usage = event["response_obj"].usage
        assert getattr(usage, "cache_creation_input_tokens", None) == 0
        assert getattr(usage, "cache_read_input_tokens", None) == 0
        assert usage.prompt_tokens_details is not None
        assert usage.prompt_tokens_details.cached_tokens == 0

    @pytest.mark.asyncio
    async def test_disconnect_billing_carries_up_openai_style_cached_tokens(self):
        from litellm.types.utils import (
            Delta,
            ModelResponseStream,
            PromptTokensDetailsWrapper,
            StreamingChoices,
            Usage,
        )

        def append_openai_style_cached_usage_chunk(response):
            response.chunks.append(
                ModelResponseStream(
                    id=response.chunks[0].id,
                    model="gpt-4o-mini",
                    object="chat.completion.chunk",
                    choices=[
                        StreamingChoices(
                            finish_reason=None,
                            index=0,
                            delta=Delta(content=" and more", role="assistant"),
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=1000,
                        completion_tokens=10,
                        total_tokens=1010,
                        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=500),
                    ),
                )
            )

        event = await self._bill_and_collect_success_event(append_openai_style_cached_usage_chunk)

        usage = event["response_obj"].usage
        assert getattr(usage, "cache_read_input_tokens", None) == 500
        assert getattr(usage, "cache_creation_input_tokens", None) == 0

    @pytest.mark.asyncio
    async def test_disconnect_billing_keeps_cache_values_recovered_from_chunks(self):
        from litellm.types.utils import (
            Delta,
            ModelResponseStream,
            StreamingChoices,
            Usage,
        )

        def append_usage_chunk(response):
            response.chunks.append(
                ModelResponseStream(
                    id=response.chunks[0].id,
                    model="gpt-4o-mini",
                    object="chat.completion.chunk",
                    choices=[
                        StreamingChoices(
                            finish_reason=None,
                            index=0,
                            delta=Delta(content=" and more", role="assistant"),
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=40,
                        completion_tokens=5,
                        total_tokens=45,
                        cache_read_input_tokens=7,
                        cache_creation_input_tokens=3,
                    ),
                )
            )

        event = await self._bill_and_collect_success_event(append_usage_chunk)

        usage = event["response_obj"].usage
        assert getattr(usage, "cache_read_input_tokens", None) == 7
        assert getattr(usage, "cache_creation_input_tokens", None) == 3
        assert usage.prompt_tokens_details is not None
        assert usage.prompt_tokens_details.cached_tokens == 7

    @pytest.mark.asyncio
    async def test_building_the_responses_disconnect_partial_leaves_the_event_loop_serving(self):
        other_request_served: Final = threading.Event()

        class _SlowPartialStream:
            built_while_loop_served = False

            def partial_response_on_disconnect(self) -> None:
                self.built_while_loop_served = other_request_served.wait(timeout=2)

        async def _serve_other_request() -> None:
            other_request_served.set()

        logging_obj: Final = MagicMock(spec=LiteLLMLoggingObj)
        logging_obj.model_call_details = {}
        logging_obj.stream_success_refused = False
        stream: Final = _SlowPartialStream()
        other_request: Final = asyncio.create_task(_serve_other_request())

        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, stream)
        await other_request

        assert stream.built_while_loop_served is True
        assert billed is False

    @pytest.mark.asyncio
    async def test_a_cut_stream_behind_the_messages_cache_writer_bills_the_inner_streams_partial_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.caching.caching_handler import LLMCachingHandler
        from litellm.llms.anthropic.messages.native.response_cache import AnthropicMessagesStreamCacheWriter
        from litellm.types.llms.openai import ResponseIncompleteEvent, ResponsesAPIResponse, ResponsesAPIStreamEvents

        partial: Final = ResponsesAPIResponse.model_validate(
            {
                "id": "resp_cached_bridge",
                "object": "response",
                "created_at": 1,
                "status": "incomplete",
                "model": "gpt-4o-mini",
                "output": [],
                "usage": {"input_tokens": 29, "output_tokens": 2, "total_tokens": 31},
            }
        )

        class _BridgedResponsesStream:
            def __aiter__(self) -> "_BridgedResponsesStream":
                return self

            async def __anext__(self) -> bytes:
                raise StopAsyncIteration

            def partial_response_on_disconnect(self) -> ResponseIncompleteEvent:
                return ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=partial)

        recorder: Final = _RecordingSuccessLogger()
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        logging_obj: Final = (await self._start_partial_stream()).logging_obj
        cached_stream: Final = AnthropicMessagesStreamCacheWriter(
            stream=_BridgedResponsesStream(),
            caching_handler=LLMCachingHandler(
                original_function=litellm.anthropic_messages, request_kwargs={}, start_time=datetime.datetime.now()
            ),
        )

        billed: Final = await _bill_partial_streamed_spend_on_disconnect(
            {"litellm_logging_obj": logging_obj}, cached_stream
        )
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)

        assert billed is True
        assert recorder.success_events[0]["kwargs"]["standard_logging_object"]["prompt_tokens"] == 29


class _ProviderWithLateUsage(litellm.CustomLLM):
    """Streams a few words, holds the rest until ``tail`` is set, then reports the usage it billed."""

    def __init__(self, fail_after_tail: bool = False, usage_before_tail: bool = False) -> None:
        super().__init__()
        self.usage_before_tail: Final = usage_before_tail
        self.tail: Final = asyncio.Event()
        self.tail_streamed = False
        self.stream_closed = False
        self.fail_after_tail: Final = fail_after_tail

    async def astreaming(self, *args: object, **kwargs: object) -> AsyncGenerator[GenericStreamingChunk, None]:
        try:
            for word in ("Once ", "upon ", "a "):
                yield _generic_chunk(word)
            if self.usage_before_tail:
                yield _final_usage_chunk()
                await self.tail.wait()
                return
            await self.tail.wait()
            self.tail_streamed = True
            if self.fail_after_tail:
                raise litellm.InternalServerError(message="provider dropped", llm_provider="late", model="m")
            for word in ("time ", "there ", "was "):
                yield _generic_chunk(word)
            yield _final_usage_chunk()
        finally:
            self.stream_closed = True


def _final_usage_chunk() -> GenericStreamingChunk:
    return {
        **_generic_chunk(""),
        "is_finished": True,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 50, "completion_tokens": 2000, "total_tokens": 2050},
    }


def _generic_chunk(text: str) -> GenericStreamingChunk:
    return {"text": text, "is_finished": False, "finish_reason": None, "usage": None, "index": 0, "tool_use": None}


class _RecordingFailureLogger(_RecordingSuccessLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_events: Final[list[Mapping[str, object]]] = []

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failure_events.append(kwargs)
        self.logged.set()


class TestStreamingDisconnectDrainsProviderUsage:
    async def _disconnect_mid_read(
        self,
        monkeypatch: pytest.MonkeyPatch,
        provider: _ProviderWithLateUsage,
        recorder: _RecordingSuccessLogger,
        use_router: bool = False,
        release_tail: bool = True,
        reads_before_disconnect: int = 3,
        include_usage: bool = False,
        settle: Callable[[], Awaitable[None]] | None = None,
        drain_providers: Sequence[str] | None = ("late",),
    ) -> Router | None:
        from litellm.proxy import common_request_processing
        from litellm.proxy.common_request_processing import arm_disconnect_drain

        if drain_providers is not None:
            monkeypatch.setattr(
                common_request_processing, "CHAT_COMPLETIONS_DISCONNECT_DRAIN_PROVIDERS", frozenset(drain_providers)
            )
        monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "late", "custom_handler": provider}])
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        messages: Final = [{"role": "user", "content": "tell me a long story"}]
        router: Final = (
            Router(model_list=[{"model_name": "m", "litellm_params": {"model": "late/m", "tpm": 100000}}])
            if use_router
            else None
        )
        response: Final = (
            await router.acompletion(
                model="m", messages=messages, stream=True, stream_options={"include_usage": include_usage}
            )
            if router is not None
            else await litellm.acompletion(model="late/m", messages=messages, stream=True)
        )
        arm_disconnect_drain(response)
        stream: Final = response.__aiter__()
        for _ in range(reads_before_disconnect):
            await stream.__anext__()
        if not provider.tail.is_set():
            waiting_for_tail: Final = asyncio.ensure_future(stream.__anext__())
            await asyncio.sleep(0.05)
            waiting_for_tail.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting_for_tail
        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None,
            request_data={"litellm_logging_obj": response.logging_obj},
            response=response,
            stream_completed=False,
            client_disconnected=True,
        )
        if release_tail:
            provider.tail.set()
        if settle is not None:
            await settle()
        await asyncio.wait_for(recorder.logged.wait(), timeout=5)
        await asyncio.sleep(0.2)
        return router

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_router", [False, True])
    async def test_disconnect_bills_the_usage_the_provider_reported_after_the_client_left(
        self, monkeypatch: pytest.MonkeyPatch, use_router: bool
    ) -> None:
        provider: Final = _ProviderWithLateUsage()
        recorder: Final = _RecordingSuccessLogger()

        router: Final = await self._disconnect_mid_read(monkeypatch, provider, recorder, use_router)

        assert len(recorder.success_events) == 1, recorder.success_events
        logged: Final = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert (logged["prompt_tokens"], logged["completion_tokens"]) == (50, 2000)
        if router is not None:
            assert await _usage_counted_within_the_last_minute(monkeypatch, router) == (2050, 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_read_the_usage_chunk", [False, True])
    async def test_disconnect_after_the_usage_chunk_still_counts_its_tokens_on_the_router(
        self, monkeypatch: pytest.MonkeyPatch, client_read_the_usage_chunk: bool
    ) -> None:
        provider: Final = _ProviderWithLateUsage(usage_before_tail=True)
        recorder: Final = _RecordingSuccessLogger()
        if client_read_the_usage_chunk:
            provider.tail.set()

        router: Final = await self._disconnect_mid_read(
            monkeypatch,
            provider,
            recorder,
            use_router=True,
            reads_before_disconnect=5 if client_read_the_usage_chunk else 4,
            include_usage=client_read_the_usage_chunk,
        )

        assert router is not None
        assert await _usage_counted_within_the_last_minute(monkeypatch, router) == (2050, 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_cap", [0, 1])
    async def test_disconnect_over_the_drain_cap_bills_what_was_sent_and_stops_the_provider(
        self, monkeypatch: pytest.MonkeyPatch, drain_cap: int
    ) -> None:
        from litellm.proxy import common_request_processing

        monkeypatch.setattr(common_request_processing, "CHAT_COMPLETIONS_MAX_DETACHED_STREAM_DRAINS", drain_cap)
        running_drain: Final = asyncio.ensure_future(asyncio.Event().wait())
        monkeypatch.setattr(common_request_processing, "_DETACHED_STREAM_DRAINS", {running_drain})
        provider: Final = _ProviderWithLateUsage()
        recorder: Final = _RecordingSuccessLogger()
        try:
            await self._disconnect_mid_read(monkeypatch, provider, recorder)
        finally:
            running_drain.cancel()

        assert len(recorder.success_events) == 1
        logged: Final = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert 0 < logged["completion_tokens"] < 2000
        assert provider.tail_streamed is False, "the provider stream kept running past the drain cap"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_router", [False, True])
    async def test_disconnect_from_a_provider_that_is_not_drained_bills_what_was_sent_and_stops_the_provider(
        self, monkeypatch: pytest.MonkeyPatch, use_router: bool
    ) -> None:
        provider: Final = _ProviderWithLateUsage()
        recorder: Final = _RecordingSuccessLogger()

        await self._disconnect_mid_read(monkeypatch, provider, recorder, use_router=use_router, drain_providers=None)

        assert len(recorder.success_events) == 1
        logged: Final = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert 0 < logged["completion_tokens"] < 2000
        assert provider.tail_streamed is False, "a provider that stops on disconnect was read to the end"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_router", [False, True])
    async def test_drain_past_its_time_limit_bills_what_was_read_and_closes_the_provider(
        self, monkeypatch: pytest.MonkeyPatch, use_router: bool
    ) -> None:
        from litellm.proxy import common_request_processing

        monkeypatch.setattr(common_request_processing, "CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setattr(common_request_processing, "_DETACHED_STREAM_DRAINS", set())
        provider: Final = _ProviderWithLateUsage()
        recorder: Final = _RecordingSuccessLogger()

        router: Final = await self._disconnect_mid_read(
            monkeypatch, provider, recorder, use_router=use_router, release_tail=False
        )

        assert len(recorder.success_events) == 1
        logged: Final = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert 0 < logged["completion_tokens"] < 2000
        if router is not None:
            assert await _usage_counted_within_the_last_minute(monkeypatch, router) == (logged["total_tokens"], 1)
        assert provider.tail_streamed is False
        assert provider.stream_closed is True, "the stalled provider read was left running past the drain limit"
        assert common_request_processing._DETACHED_STREAM_DRAINS == set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_router", [False, True])
    async def test_drain_stopped_at_shutdown_bills_what_was_read_and_closes_the_provider(
        self, monkeypatch: pytest.MonkeyPatch, use_router: bool
    ) -> None:
        from litellm.proxy import common_request_processing

        monkeypatch.setattr(common_request_processing, "_DETACHED_STREAM_DRAINS", set())
        provider: Final = _ProviderWithLateUsage()
        recorder: Final = _RecordingSuccessLogger()

        router: Final = await self._disconnect_mid_read(
            monkeypatch,
            provider,
            recorder,
            use_router=use_router,
            release_tail=False,
            settle=partial(common_request_processing.bill_detached_stream_drains_on_shutdown, 5.0),
        )

        assert len(recorder.success_events) == 1
        logged: Final = recorder.success_events[0]["kwargs"]["standard_logging_object"]
        assert 0 < logged["completion_tokens"] < 2000
        if router is not None:
            assert await _usage_counted_within_the_last_minute(monkeypatch, router) == (logged["total_tokens"], 1)
        assert provider.tail_streamed is False
        assert provider.stream_closed is True
        assert common_request_processing._DETACHED_STREAM_DRAINS == set()

    @pytest.mark.asyncio
    async def test_provider_error_after_disconnect_logs_a_failure_not_a_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider: Final = _ProviderWithLateUsage(fail_after_tail=True)
        recorder: Final = _RecordingFailureLogger()

        await self._disconnect_mid_read(monkeypatch, provider, recorder)

        assert recorder.success_events == []
        assert len(recorder.failure_events) == 1
        assert recorder.failure_events[0]["standard_logging_object"]["status"] == "failure"


async def _usage_counted_within_the_last_minute(monkeypatch: pytest.MonkeyPatch, router: Router) -> tuple[int, int]:
    """The router keys usage by wall-clock minute and counts the request when it starts and its tokens when it
    settles, so a call that runs across the turn of a minute leaves each half in a different minute."""
    from litellm.router_rust.surface import model_info

    now: Final = model_info.get_utc_datetime()
    with monkeypatch.context() as patched:
        patched.setattr(model_info, "get_utc_datetime", lambda: now)
        this_minute: Final = await router.get_model_group_usage("m")
        patched.setattr(model_info, "get_utc_datetime", lambda: now - datetime.timedelta(minutes=1))
        last_minute: Final = await router.get_model_group_usage("m")
    return (this_minute[0] or 0) + (last_minute[0] or 0), (this_minute[1] or 0) + (last_minute[1] or 0)


def _apply_stream_usage_tracking(
    data: dict,
    general_settings: dict,
    route_type: str,
    supports_stream_options: Callable[[], bool] = lambda: True,
) -> None:
    from litellm.proxy.common_request_processing import stream_usage_tracking_updates

    data.update(
        stream_usage_tracking_updates(
            data=data,
            general_settings=general_settings,
            route_type=route_type,
            supports_stream_options=supports_stream_options,
        )
    )

    async def _start_partial_responses_stream(self, recorder: _RecordingSuccessLogger, *, relay_text: bool = True):
        from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        mocked: Final = await litellm.aresponses(
            model="gpt-4o-mini",
            input="tell me a story",
            mock_response="The codename is AZURE-FALCON-42 and the story is long.",
            stream=True,
            api_key="test-key",
        )
        logging_obj: Final = mocked.logging_obj
        logging_obj.dynamic_async_success_callbacks = [recorder]
        stream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200),
            model="gpt-4o-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"model": "gpt-4o-mini", "input": "tell me a story"},
            custom_llm_provider="openai",
        )
        created: Final = {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_partial",
                "object": "response",
                "created_at": 1700000000.0,
                "model": "gpt-4o-mini",
                "status": "in_progress",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "service_tier": "priority",
            },
        }
        delta: Final = {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 0,
            "delta": "The codename is AZURE-FALCON-42",
        }
        for event in (created, delta) if relay_text else (created,):
            stream._process_chunk(json.dumps(event))
        return stream

    async def _bill_and_wait(self, recorder: _RecordingSuccessLogger, streamed: object, logging_obj: object) -> bool:
        billed: Final = await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, streamed)
        for _ in range(50):
            if recorder.success_events:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.5)
        return billed

    @pytest.mark.asyncio
    async def test_disconnect_bills_partial_native_responses_stream_with_counted_usage(self):
        from litellm.types.llms.openai import ResponsesAPIResponse

        recorder: Final = _RecordingSuccessLogger()
        stream: Final = await self._start_partial_responses_stream(recorder)
        billed: Final = await self._bill_and_wait(recorder, stream, stream.logging_obj)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert isinstance(partial_response, ResponsesAPIResponse)
        assert partial_response.status == "incomplete"
        assert getattr(partial_response, "service_tier") == "priority"
        assert partial_response.usage.output_tokens == litellm.token_counter(
            model="gpt-4o-mini", text="The codename is AZURE-FALCON-42"
        )
        assert partial_response.usage.input_tokens > 0

    @pytest.mark.asyncio
    async def test_disconnect_bills_partial_default_route_messages_stream_through_the_responses_adapter(self):
        from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import (
            AnthropicResponsesStreamWrapper,
        )
        from litellm.router_rust.invoke.streaming import FallbackAwareAnthropicMessagesStream, StreamAttempt
        from litellm.types.llms.openai import ResponsesAPIResponse

        async def _sse_frames() -> AsyncGenerator[bytes, None]:
            yield b"event: message_start\n\n"

        recorder: Final = _RecordingSuccessLogger()
        stream: Final = await self._start_partial_responses_stream(recorder)
        wrapper: Final = AnthropicResponsesStreamWrapper(responses_stream=stream, model="gpt-4o-mini")
        streamed: Final = FallbackAwareAnthropicMessagesStream(
            _sse_frames(), wrapper.async_anthropic_sse_wrapper(), MagicMock(spec=StreamAttempt)
        )
        billed: Final = await self._bill_and_wait(recorder, streamed, stream.logging_obj)

        assert billed is True
        assert len(recorder.success_events) == 1
        partial_response: Final = recorder.success_events[0]["response_obj"]
        assert isinstance(partial_response, ResponsesAPIResponse)
        assert partial_response.usage.output_tokens == litellm.token_counter(
            model="gpt-4o-mini", text="The codename is AZURE-FALCON-42"
        )

    @pytest.mark.asyncio
    async def test_disconnect_before_any_responses_output_bills_nothing(self):
        recorder: Final = _RecordingSuccessLogger()
        stream: Final = await self._start_partial_responses_stream(recorder, relay_text=False)
        billed: Final = await self._bill_and_wait(recorder, stream, stream.logging_obj)

        assert billed is False
        assert recorder.success_events == []


class TestApplyStreamUsageTracking:
    @pytest.mark.parametrize(
        ("general_settings", "requested_stream_options", "expected_stream_options"),
        [
            ({"always_include_stream_usage": False}, None, {"include_usage": False}),
            ({}, None, None),
            ({"always_include_stream_usage": False}, {"include_usage": True}, {"include_usage": True}),
        ],
    )
    def test_generate_content_stream_passes_only_the_admin_opt_out(
        self,
        general_settings: dict[str, bool],
        requested_stream_options: dict[str, bool] | None,
        expected_stream_options: dict[str, bool] | None,
    ):
        data = {
            "stream": True,
            "model": "grok-4.20-non-reasoning",
            **({} if requested_stream_options is None else {"stream_options": requested_stream_options}),
        }

        _apply_stream_usage_tracking(
            data=data, general_settings=general_settings, route_type="agenerate_content_stream"
        )

        assert data.get("stream_options") == expected_stream_options

    def test_default_injects_usage_and_marks_strip_for_chat_completions(self):
        data = {"stream": True, "model": "gpt-5.4-nano"}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["stream_options"] == {"include_usage": True}
        assert data["_litellm_strip_stream_usage"] is True
        assert data["_litellm_stream_usage_injected"] is True

    def test_default_injects_usage_and_marks_strip_for_text_completions(self):
        data: Final = {"stream": True, "model": "gpt-5.4-nano"}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="atext_completion")

        assert data["stream_options"] == {"include_usage": True}
        assert data["_litellm_strip_stream_usage"] is True

    def test_default_preserves_other_client_stream_options_keys(self):
        data = {"stream": True, "stream_options": {"include_obfuscation": True}}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["stream_options"] == {"include_obfuscation": True, "include_usage": True}
        assert data["_litellm_strip_stream_usage"] is True
        assert data["_litellm_stream_usage_injected"] is True

    def test_client_requested_usage_is_left_untouched_and_not_stripped(self):
        data = {"stream": True, "stream_options": {"include_usage": True}}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["stream_options"] == {"include_usage": True}
        assert "_litellm_strip_stream_usage" not in data

    def test_client_include_usage_false_is_overridden_and_stripped(self):
        data = {"stream": True, "stream_options": {"include_usage": False}}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["stream_options"]["include_usage"] is True
        assert data["_litellm_strip_stream_usage"] is True
        assert data["_litellm_stream_usage_injected"] is True

    def test_explicit_false_flag_disables_injection_entirely(self):
        data = {"stream": True}

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": False},
            route_type="acompletion",
        )

        assert "stream_options" not in data
        assert "_litellm_strip_stream_usage" not in data

    def test_flag_true_injects_without_strip_marker(self):
        data = {"stream": True}

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": True},
            route_type="acompletion",
        )

        assert data["stream_options"] == {"include_usage": True}
        assert "_litellm_strip_stream_usage" not in data

    @pytest.mark.parametrize("client_stream_options", [None, {"include_obfuscation": True}])
    def test_flag_true_marks_usage_injected_for_clients_that_did_not_ask(
        self, client_stream_options: dict[str, bool] | None
    ):
        data: Final = {
            "stream": True,
            **({} if client_stream_options is None else {"stream_options": client_stream_options}),
        }

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": True},
            route_type="acompletion",
        )

        assert data["stream_options"]["include_usage"] is True
        assert data["_litellm_stream_usage_injected"] is True

    def test_flag_true_leaves_usage_unmarked_when_client_asked_and_neutralizes_client_marker(self):
        data: Final = {
            "stream": True,
            "stream_options": {"include_usage": True},
            "_litellm_stream_usage_injected": True,
        }

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": True},
            route_type="acompletion",
        )

        assert data["stream_options"] == {"include_usage": True}
        assert data["_litellm_stream_usage_injected"] is False

    def test_flag_true_respects_client_explicit_include_usage_false(self):
        data = {"stream": True, "stream_options": {"include_usage": False}}

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": True},
            route_type="acompletion",
        )

        assert data["stream_options"] == {"include_usage": False}
        assert "_litellm_strip_stream_usage" not in data

    def test_default_does_not_touch_non_chat_completion_routes(self):
        data = {"stream": True}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="anthropic_messages")

        assert "stream_options" not in data
        assert "_litellm_strip_stream_usage" not in data

    def test_non_streaming_request_is_untouched(self):
        data = {"model": "gpt-5.4-nano"}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert "stream_options" not in data
        assert "_litellm_strip_stream_usage" not in data

    def test_default_skips_injection_when_provider_lacks_stream_options_support(self):
        data = {"stream": True, "model": "bytez-model"}

        _apply_stream_usage_tracking(
            data=data,
            general_settings={},
            route_type="acompletion",
            supports_stream_options=lambda: False,
        )

        assert "stream_options" not in data
        assert "_litellm_strip_stream_usage" not in data

    def test_client_supplied_strip_marker_is_neutralized(self):
        data = {
            "stream": True,
            "stream_options": {"include_usage": True},
            "_litellm_strip_stream_usage": True,
        }

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["_litellm_strip_stream_usage"] is False
        assert data["stream_options"] == {"include_usage": True}

    def test_client_supplied_strip_marker_is_neutralized_with_flag_true(self):
        data = {
            "stream": True,
            "stream_options": {"include_usage": True},
            "_litellm_strip_stream_usage": True,
        }

        _apply_stream_usage_tracking(
            data=data,
            general_settings={"always_include_stream_usage": True},
            route_type="acompletion",
        )

        assert data["_litellm_strip_stream_usage"] is False

    def test_client_supplied_strip_marker_is_neutralized_on_non_streaming_request(self):
        data = {"_litellm_strip_stream_usage": True}

        _apply_stream_usage_tracking(data=data, general_settings={}, route_type="acompletion")

        assert data["_litellm_strip_stream_usage"] is False


class TestModelDeploymentsSupportStreamOptions:
    def _support(self, model, llm_router=None, team_id=None) -> bool:
        from litellm.proxy.common_request_processing import (
            model_deployments_support_stream_options,
        )

        return model_deployments_support_stream_options(model=model, llm_router=llm_router, team_id=team_id)

    def test_openai_compatible_deployment_supports_stream_options(self):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "azure-nano",
                    "litellm_params": {
                        "model": "azure/gpt-5.4-nano",
                        "api_key": "fake",
                        "api_base": "https://example.openai.azure.com",
                    },
                }
            ]
        )

        assert self._support("azure-nano", router) is True

    def test_deployment_on_provider_rejecting_stream_options_is_not_injected(self):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "tiny",
                    "litellm_params": {"model": "bytez/openai-community/gpt2", "api_key": "fake"},
                }
            ]
        )

        assert self._support("tiny", router) is False

    def test_mixed_provider_model_group_is_not_injected(self):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "mixed",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                },
                {
                    "model_name": "mixed",
                    "litellm_params": {"model": "oci/cohere.command-r-plus", "api_key": "fake"},
                },
            ]
        )

        assert self._support("mixed", router) is False

    def test_wildcard_route_resolves_provider_support(self):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "openai/*",
                    "litellm_params": {"model": "openai/*", "api_key": "fake"},
                }
            ]
        )

        assert self._support("openai/gpt-4o", router) is True

    def test_provider_prefixed_model_without_router_is_resolved_directly(self):
        assert self._support("openai/gpt-4o", None) is True
        assert self._support("bytez/openai-community/gpt2", None) is False

    def test_unmapped_model_name_is_not_injected(self):
        assert self._support("some-unmapped-public-alias", None) is False

    def test_team_alias_model_resolves_with_team_id(self):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "model_name_team-1_8b6a0b3f",
                    "litellm_params": {"model": "azure/gpt-5.4-nano", "api_key": "fake"},
                    "model_info": {
                        "team_id": "team-1",
                        "team_public_model_name": "team-gpt",
                    },
                }
            ]
        )

        assert self._support("team-gpt", router, team_id="team-1") is True
        assert self._support("team-gpt", router, team_id=None) is False

    def test_non_string_model_is_not_injected(self):
        assert self._support(None, None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_settings, expected",
    [
        (None, {"group": {"team": 100}}),
        ({"weights": {"group": {"key": 100}}}, {"group": {"key": 100}}),
        ({"timeout": 30}, None),
        ({"weights": {"group": {"key": "legacy"}}}, None),
    ],
)
async def test_saved_weights_override_caller_input_and_preserve_key_precedence(
    monkeypatch: pytest.MonkeyPatch,
    key_settings: dict[str, int | dict[str, dict[str, int | str]]] | None,
    expected: dict[str, dict[str, int]] | None,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        proxy_server,
        "get_team_object",
        AsyncMock(return_value=SimpleNamespace(router_settings={"weights": {"group": {"team": 100}}})),
    )
    forged = {"group": {"caller": 100}}
    processor = ProxyBaseLLMRequestProcessing(
        data={
            "model": "group",
            "weights": forged,
            "_router_weights": forged,
            "router_settings_override": {"weights": forged},
        }
    )
    logging = MagicMock(spec=ProxyLogging)
    logging.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
    data, _ = await processor.common_processing_pre_call_logic(
        request=Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}),
        general_settings={},
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", team_id="team-a", router_settings=key_settings),
        proxy_logging_obj=logging,
        proxy_config=proxy_server.ProxyConfig(),
        route_type="acompletion",
        llm_router=litellm.Router(model_list=[]),
    )
    assert "weights" not in data
    assert data.get("_router_weights") == expected
    assert logging.pre_call_hook.call_args.kwargs["data"].get("_router_weights") == expected


def _hook_data(**kwargs: object) -> object:
    return kwargs["data"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt, proxy_field, client_field",
    [
        ({"input": "hi"}, "litellm_metadata", "metadata"),
        ({"messages": [{"role": "user", "content": "hi"}]}, "metadata", "litellm_metadata"),
    ],
)
async def test_cursor_route_writes_proxy_fields_only_to_the_field_its_body_shape_picks(
    prompt: dict[str, str | list[dict[str, str]]],
    proxy_field: str,
    client_field: str,
) -> None:
    from litellm.proxy import proxy_server

    logging: Final = MagicMock(spec=ProxyLogging)
    logging.pre_call_hook = AsyncMock(side_effect=_hook_data)
    processor: Final = ProxyBaseLLMRequestProcessing(
        data={"model": "gpt-x", "metadata": {"client": "cursor"}, **prompt}
    )
    data, _ = await processor.common_processing_pre_call_logic(
        request=Request({"type": "http", "method": "POST", "path": "/cursor/chat/completions", "headers": []}),
        general_settings={},
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash"),
        proxy_logging_obj=logging,
        proxy_config=proxy_server.ProxyConfig(),
        route_type="acompletion",
        logging_auth=ProxyUserAPIKeyAuth(api_key="logging-hash", key_alias="logging-alias"),
    )
    assert data[proxy_field]["user_api_key_alias"] == "logging-alias"
    assert "queue_time_seconds" in data[proxy_field]
    assert "user_api_key_alias" not in data.get(client_field, {})
    assert "queue_time_seconds" not in data.get(client_field, {})
    assert data["metadata"]["client"] == "cursor"


class TestPerRequestModelGroupAlias:
    """``router_settings.model_group_alias`` on a key or team has to be resolved
    by the proxy: the Router resolves aliases from its own shared instance
    attribute, which only ever holds the global config map."""

    @staticmethod
    def _router() -> litellm.Router:
        return litellm.Router(
            model_list=[
                {
                    "model_name": "group-a",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"},
                },
                {
                    "model_name": "group-b",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-fake"},
                },
            ]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "alias_map, expected",
        [
            ({"group-a": "group-b"}, "group-b"),
            ({"group-a": {"model": "group-b", "hidden": True}}, "group-b"),
            ({"group-b": "group-a"}, None),
            ({"group-a": "group-a"}, None),
            ({"group-a": {"hidden": True}}, None),
            ({}, None),
            (None, None),
        ],
    )
    async def test_resolves_alias_for_the_requested_model_group(self, alias_map, expected):
        resolved = await resolve_per_request_model_group_alias(
            requested_model="group-a",
            router_settings={"model_group_alias": alias_map},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[]),
            llm_router=self._router(),
        )

        assert resolved == expected

    @pytest.mark.asyncio
    async def test_alias_target_outside_the_key_allowlist_is_rejected(self):
        """Access was authorized against the requested group, so a rewrite that
        the key could not have requested directly must not be served."""
        with pytest.raises(ProxyException) as exc_info:
            await resolve_per_request_model_group_alias(
                requested_model="group-a",
                router_settings={"model_group_alias": {"group-a": "group-b"}},
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=["group-a"]),
                llm_router=self._router(),
            )

        assert exc_info.value.code == "403"
        assert "group-b" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_alias_target_inside_the_key_allowlist_resolves(self):
        resolved = await resolve_per_request_model_group_alias(
            requested_model="group-a",
            router_settings={"model_group_alias": {"group-a": "group-b"}},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=["group-a", "group-b"]),
            llm_router=self._router(),
        )

        assert resolved == "group-b"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested_model", [None, ["group-a", "group-b"]])
    async def test_non_string_requested_model_is_left_alone(self, requested_model):
        """The routed model is not always a string (a batch request carries a
        list), and an unhashable one must not blow up the alias lookup."""
        resolved = await resolve_per_request_model_group_alias(
            requested_model=requested_model,
            router_settings={"model_group_alias": {"group-a": "group-b"}},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[]),
            llm_router=self._router(),
        )

        assert resolved is None

    @pytest.mark.asyncio
    async def test_pre_call_logic_rewrites_the_requested_model(self, monkeypatch):
        """End to end through the request path: a key carrying the alias must
        leave pre-call processing pointing at the alias target, not at the
        group the caller asked for."""
        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "group-a"})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return kwargs.get("data", {})

        async def passthrough_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            return copy.deepcopy(data)

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=passthrough_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())

        mock_proxy_config = MagicMock(spec=ProxyConfig)
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(
            return_value={"model_group_alias": {"group-a": "group-b"}}
        )

        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[]),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router(),
        )

        assert returned_data["model"] == "group-b"
        assert returned_data["router_settings_override"] == {"model_group_alias": {"group-a": "group-b"}}
        # The rewrite has to land before the pre-call hooks: they are where
        # per-model budgets and rate limits are enforced, so resolving later
        # applies the requested group's limits to a call the target serves.
        assert mock_proxy_logging_obj.pre_call_hook.call_args.kwargs["data"]["model"] == "group-b"

    @pytest.mark.asyncio
    async def test_team_level_alias_rewrites_the_requested_model(self, monkeypatch):
        """The team path is separate resolution, not a variant of the key path:
        settings are looked up on the team only when the key carries none. Runs
        the real hierarchical lookup rather than mocking it, so this covers the
        team half of the fix end to end."""
        from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "group-a"})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return kwargs.get("data", {})

        async def passthrough_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            return copy.deepcopy(data)

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=passthrough_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.get_team_object",
            AsyncMock(return_value=SimpleNamespace(router_settings={"model_group_alias": {"group-a": "group-b"}})),
        )

        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[], team_id="team-1"),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=RealProxyConfig(),
            route_type="acompletion",
            llm_router=self._router(),
        )

        assert returned_data["model"] == "group-b"

    @pytest.mark.asyncio
    async def test_model_level_guardrails_resolve_against_the_alias_target(self, monkeypatch):
        """Model-level guardrails are merged by model group name, so the merge
        must see the target rather than the group the caller named."""
        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "group-a"})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return kwargs.get("data", {})

        async def passthrough_pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            return copy.deepcopy(data)

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=passthrough_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())

        merged_for: list = []

        def recording_merge(data, llm_router, trust_client_model_info=True):
            merged_for.append(data.get("model"))
            return data

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "check_and_merge_model_level_guardrails",
            recording_merge,
        )

        mock_proxy_config = MagicMock(spec=ProxyConfig)
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(
            return_value={"model_group_alias": {"group-a": "group-b"}}
        )

        await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[]),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="acompletion",
            llm_router=self._router(),
        )

        assert merged_for == ["group-b"]


class TestVideoServedModelPin:
    """A video id names the group a poll asked for and the group that served the task. The served group may only
    be pinned when the name left after every alias rewrite routes to it, so an edited id cannot undo a key's alias,
    and only after the pre-call hooks, so a key's rate limits on that name still count the poll, and never over a
    model a hook picked."""

    @staticmethod
    def _router() -> litellm.Router:
        return litellm.Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "openai/sora-2", "api_key": "sk-fake"}}
                for name in ("allowed", "restricted")
            ],
            routing_groups=[
                {"group_name": "videos", "models": ["allowed", "restricted"], "routing_strategy": "simple-shuffle"}
            ],
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("key_aliases", "router_settings", "hook_rewrite", "hooked", "expected"),
        [
            ({}, None, None, "videos", "restricted"),
            ({"videos": "allowed"}, None, None, "allowed", "allowed"),
            ({}, {"model_group_alias": {"videos": "allowed"}}, None, "allowed", "allowed"),
            ({}, None, "allowed", "videos", "allowed"),
        ],
        ids=["no-alias-pins-the-served-group", "key-alias-wins", "key-or-team-router-alias-wins", "hook-rewrite-wins"],
    )
    async def test_served_group_is_pinned_after_the_hooks_only_when_the_aliased_name_routes_to_it(
        self, monkeypatch, key_aliases, router_settings, hook_rewrite, hooked, expected
    ):
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": "videos", "video_id": "video_abc"}, served_model="restricted"
        )
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return kwargs.get("data", {})

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False):
            hooked_data = copy.deepcopy(data)
            return hooked_data if hook_rewrite is None else {**hooked_data, "model": hook_rewrite}

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(return_value=router_settings)

        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="hash", models=[], aliases=key_aliases),
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type="avideo_status",
            llm_router=self._router(),
        )

        assert mock_proxy_logging_obj.pre_call_hook.call_args.kwargs["data"]["model"] == hooked
        assert returned_data["model"] == expected


class TestInjectCostIntoUsageDict:
    @staticmethod
    def _expected_cost(model, prompt_tokens, completion_tokens):
        pricing = litellm.model_cost[model]
        return prompt_tokens * pricing["input_cost_per_token"] + completion_tokens * pricing["output_cost_per_token"]

    def test_openai_chat_completion_chunk_usage_gets_cost(self):
        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 4,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-4o-mini")

        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(self._expected_cost("gpt-4o-mini", 11, 4))
        assert result["usage"]["cost"] > 0
        assert result["usage"]["prompt_tokens"] == 11
        assert result["id"] == "chatcmpl-1"
        assert "cost" not in event["usage"]

    def test_anthropic_message_delta_usage_still_gets_cost(self):
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"input_tokens": 11, "output_tokens": 4},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "claude-haiku-4-5")

        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(self._expected_cost("claude-haiku-4-5", 11, 4))
        assert result["usage"]["cost"] > 0
        assert result["usage"]["output_tokens"] == 4

    def test_openai_chunk_with_flex_service_tier_uses_flex_pricing(self):
        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "service_tier": "flex",
            "choices": [],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-5-mini")

        assert result is not None
        pricing = litellm.model_cost["gpt-5-mini"]
        expected_flex_cost = 1000 * pricing["input_cost_per_token_flex"] + 100 * pricing["output_cost_per_token_flex"]
        assert result["usage"]["cost"] == pytest.approx(expected_flex_cost)
        assert result["usage"]["cost"] < self._expected_cost("gpt-5-mini", 1000, 100)

    def test_openai_chunk_with_null_usage_is_not_modified(self):
        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "Hi"}}],
            "usage": None,
        }

        assert ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-4o-mini") is None

    def test_unrecognized_event_shape_with_usage_is_not_modified(self):
        event = {"kind": "custom", "usage": {"prompt_tokens": 11, "completion_tokens": 4}}

        assert ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-4o-mini") is None

    def test_sse_frame_with_coalesced_done_line_injects_into_usage_frame(self):
        frame = (
            'data: {"object":"chat.completion.chunk","choices":[],'
            '"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
            "data: [DONE]\n\n"
        )

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_sse_frame_str(frame, "gpt-4o-mini")

        assert result is not None
        assert "data: [DONE]" in result
        injected = json.loads(result.split("\n")[0].split("data:", 1)[1].strip())
        assert injected["usage"]["cost"] == pytest.approx(self._expected_cost("gpt-4o-mini", 11, 4))

    def test_message_delta_cost_charges_the_non_cached_input_tokens(self):
        """Anthropic reports ``input_tokens`` excluding cache tokens, so reading it as the whole
        prompt total drops the non-cached input from the bill on every cache hit."""
        model = "claude-haiku-4-5"
        pricing = litellm.model_cost[model]
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "input_tokens": 14,
                "output_tokens": 8,
                "cache_read_input_tokens": 3202,
                "cache_creation_input_tokens": 0,
            },
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, model)

        assert result is not None
        expected = (
            14 * pricing["input_cost_per_token"]
            + 3202 * pricing["cache_read_input_token_cost"]
            + 8 * pricing["output_cost_per_token"]
        )
        dropped_input = expected - 14 * pricing["input_cost_per_token"]
        assert result["usage"]["cost"] == pytest.approx(expected)
        assert result["usage"]["cost"] > dropped_input

    def test_message_delta_prices_1h_cache_creation_above_the_5m_rate(self):
        """The ``cache_creation`` 5m/1h split has to survive into ``prompt_tokens_details``,
        otherwise a 1h write is billed at the cheaper 5m rate."""
        model = "claude-haiku-4-5"
        pricing = litellm.model_cost[model]
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "input_tokens": 14,
                "output_tokens": 8,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 2000,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000},
            },
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, model)

        assert result is not None
        base = 14 * pricing["input_cost_per_token"] + 8 * pricing["output_cost_per_token"]
        expected_1h = base + 2000 * pricing["cache_creation_input_token_cost_above_1hr"]
        flat_5m = base + 2000 * pricing["cache_creation_input_token_cost"]
        assert expected_1h != pytest.approx(flat_5m)
        assert result["usage"]["cost"] == pytest.approx(expected_1h)

    def test_message_delta_prices_through_the_logging_obj_so_custom_pricing_applies(self):
        """Costing by model name alone yields sticker price, so a deployment with a negotiated
        discount streamed a ``usage.cost`` that disagreed with the callback's ``response_cost``."""

        class _StubLoggingObj:
            model = "claude-haiku-4-5"

            def __init__(self, cost):
                self._cost = cost
                self.captured_result = None

            def response_cost_calculator(self, result):
                self.captured_result = result
                return self._cost

        model = "claude-haiku-4-5"
        discounted_cost = 0.00099
        stub = _StubLoggingObj(discounted_cost)
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "input_tokens": 14,
                "output_tokens": 8,
                "cache_read_input_tokens": 3202,
                "cache_creation_input_tokens": 500,
                "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 400},
            },
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, model, stub)

        assert result is not None
        assert result["usage"]["cost"] == discounted_cost
        assert result["usage"]["cost"] != pytest.approx(self._expected_cost(model, 14 + 500 + 3202, 8))
        usage = stub.captured_result.usage
        assert usage.prompt_tokens == 14 + 500 + 3202
        details = usage.prompt_tokens_details.cache_creation_token_details
        assert details.ephemeral_5m_input_tokens == 100
        assert details.ephemeral_1h_input_tokens == 400

    def test_message_delta_falls_back_to_model_pricing_when_the_logging_obj_returns_no_cost(self):
        class _StubLoggingObj:
            model = "claude-haiku-4-5"

            def response_cost_calculator(self, result):
                return None

        model = "claude-haiku-4-5"
        pricing = litellm.model_cost[model]
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"input_tokens": 14, "output_tokens": 8, "cache_read_input_tokens": 3202},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, model, _StubLoggingObj())

        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(
            14 * pricing["input_cost_per_token"]
            + 3202 * pricing["cache_read_input_token_cost"]
            + 8 * pricing["output_cost_per_token"]
        )

    def test_message_delta_falls_back_to_model_pricing_when_the_logging_obj_raises(self):
        """A pricing failure mid-stream must not break the frame, so the raise falls back to
        model-name pricing rather than propagating into the response body."""

        class _StubLoggingObj:
            model = "claude-haiku-4-5"

            def response_cost_calculator(self, result):
                raise ValueError("no pricing for this deployment")

        model = "claude-haiku-4-5"
        pricing = litellm.model_cost[model]
        event = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"input_tokens": 14, "output_tokens": 8, "cache_read_input_tokens": 3202},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, model, _StubLoggingObj())

        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(
            14 * pricing["input_cost_per_token"]
            + 3202 * pricing["cache_read_input_token_cost"]
            + 8 * pricing["output_cost_per_token"]
        )

    def test_pricing_a_frame_leaves_the_real_logging_obj_unchanged(self):
        """Pricing runs against the live logging object, and the pass-through handlers never
        recompute cost_breakdown, so a frame-derived breakdown would reach the spend log."""
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.types.utils import ModelResponse, Usage

        logging_obj = LiteLLMLoggingObj(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "test"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="lit4902-breakdown-test",
            function_id="lit4902-breakdown-test",
        )
        logging_obj.update_environment_variables(litellm_params={}, optional_params={})
        logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
        assert logging_obj.cost_breakdown is None

        model_response = ModelResponse(usage=Usage(prompt_tokens=3216, completion_tokens=8, total_tokens=3224))
        cost = ProxyBaseLLMRequestProcessing._logging_obj_cost_or_none(model_response, logging_obj)

        assert cost is not None and cost > 0
        assert logging_obj.cost_breakdown is None
        assert "response_cost_failure_debug_information" not in logging_obj.model_call_details

    def test_pricing_a_frame_restores_a_breakdown_the_request_already_had(self):
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.types.utils import ModelResponse, Usage

        logging_obj = LiteLLMLoggingObj(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "test"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="lit4902-breakdown-restore",
            function_id="lit4902-breakdown-restore",
        )
        logging_obj.update_environment_variables(litellm_params={}, optional_params={})
        logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
        logging_obj.set_cost_breakdown(
            input_cost=0.5, output_cost=0.25, total_cost=0.75, cost_for_built_in_tools_cost_usd_dollar=0.0
        )
        existing = logging_obj.cost_breakdown

        model_response = ModelResponse(usage=Usage(prompt_tokens=3216, completion_tokens=8, total_tokens=3224))
        ProxyBaseLLMRequestProcessing._logging_obj_cost_or_none(model_response, logging_obj)

        assert logging_obj.cost_breakdown is existing
        assert logging_obj.cost_breakdown["total_cost"] == 0.75

    def test_openai_chunk_prices_through_the_logging_obj_so_custom_pricing_applies(self):
        """The chat.completion.chunk path rides the same pricer, so a discounted deployment
        streaming /v1/chat/completions gets its negotiated price instead of sticker."""

        class _StubLoggingObj:
            model = "gpt-4o-mini"

            def __init__(self, cost):
                self._cost = cost
                self.captured_result = None

            def response_cost_calculator(self, result):
                self.captured_result = result
                return self._cost

        discounted_cost = 0.00031
        stub = _StubLoggingObj(discounted_cost)
        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-4o-mini", stub)

        assert result is not None
        assert result["usage"]["cost"] == discounted_cost
        assert result["usage"]["cost"] != pytest.approx(self._expected_cost("gpt-4o-mini", 1000, 100))
        usage = stub.captured_result.usage
        assert usage.prompt_tokens == 1000
        assert usage.completion_tokens == 100

    def test_openai_chunk_falls_back_to_model_pricing_when_the_logging_obj_returns_no_cost(self):
        class _StubLoggingObj:
            model = "gpt-4o-mini"

            def response_cost_calculator(self, result):
                return None

        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        }

        result = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "gpt-4o-mini", _StubLoggingObj())

        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(self._expected_cost("gpt-4o-mini", 11, 4))

    @pytest.mark.parametrize(
        ("deployment_model", "served_model", "custom_llm_provider"),
        [
            ("vertex_ai/claude-sonnet-5-5", "claude-sonnet-5-5", "vertex_ai"),
            ("anthropic/claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic"),
            ("azure_ai/claude-sonnet-5-5", "claude-sonnet-5-5", "azure_ai"),
        ],
    )
    def test_message_delta_bills_search_like_the_logged_response_on_a_token_priced_claude_deployment(
        self, local_model_cost_map: None, deployment_model: str, served_model: str, custom_llm_provider: str
    ) -> None:
        token_rates: Final = {"input_cost_per_token": 3e-6, "output_cost_per_token": 1.5e-5}
        router: Final = Router(
            model_list=[
                {
                    "model_name": "priced-claude",
                    "litellm_params": {
                        "model": deployment_model,
                        "api_key": "k",
                        "vertex_project": "p",
                        "vertex_location": "global",
                    },
                    "model_info": token_rates,
                }
            ]
        )
        deployment_id: Final = router.model_list[0]["model_info"]["id"]
        logging_obj: Final = LiteLLMLoggingObj(
            model=deployment_model,
            messages=[{"role": "user", "content": "test"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=None,
            litellm_call_id="token-priced-claude-search",
            function_id="token-priced-claude-search",
        )
        logging_obj.update_environment_variables(
            litellm_params={"metadata": {"model_info": {"id": deployment_id, **token_rates}}}, optional_params={}
        )
        logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
        wire_usage: Final = {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 2}}
        event: Final = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": wire_usage}

        result: Final = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(event, "priced-claude", logging_obj)

        stream_usage: Final = AnthropicConfig().calculate_usage(usage_object=wire_usage, reasoning_content=None)
        logged_cost: Final = logging_obj.response_cost_calculator(
            result=litellm.ModelResponse(model=served_model, usage=stream_usage)
        )
        token_cost: Final = 1840 * token_rates["input_cost_per_token"] + 412 * token_rates["output_cost_per_token"]
        assert logged_cost is not None and logged_cost > token_cost
        assert result is not None
        assert result["usage"]["cost"] == pytest.approx(logged_cost)


class TestProcessChunkWithCostInjection:
    @pytest.mark.parametrize("model", ["claude-opus-5-5", "vertex_ai/claude-opus-5-5"])
    @pytest.mark.parametrize("search_requests", [None, "null", 0, 1, 2])
    def test_claude_search_stream_cost_matches_complete_usage(
        self, monkeypatch: pytest.MonkeyPatch, model: str, search_requests: int | Literal["null"] | None
    ) -> None:
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
        usage: Final = litellm.Usage(
            prompt_tokens=10760,
            completion_tokens=399,
            total_tokens=11159,
            server_tool_use={"web_search_requests": search_requests} if isinstance(search_requests, int) else None,
        )
        wire_usage: Final = usage.model_dump() | ({"server_tool_use": None} if search_requests == "null" else {})
        event: Final = {"object": "chat.completion.chunk", "choices": [], "usage": wire_usage}
        chunk: Final = f"data: {json.dumps(event)}\n\n".encode()

        result: Final = ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(chunk, model)

        assert isinstance(result, bytes)
        payload: Final = json.loads(result.decode().removeprefix("data: "))
        expected_cost: Final = litellm.completion_cost(
            model=model, completion_response=litellm.ModelResponse(usage=usage)
        )
        assert payload["usage"]["cost"] == pytest.approx(expected_cost)
        assert "cost" not in event["usage"]

    def test_complete_usage_frame_chunk_is_injected(self, monkeypatch):
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
        chunk = (
            b'data: {"object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
        )

        result = ProxyBaseLLMRequestProcessing._process_chunk_with_cost_injection(chunk, "gpt-4o-mini")

        assert result != chunk
        assert result.endswith(b"\n\n")
        payload = json.loads(result.decode("utf-8").split("data:", 1)[1].strip())
        assert payload["usage"]["cost"] > 0

    def test_request_header_opts_a_frame_into_cost_while_global_flag_is_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", False)
        chunk: Final = (
            b'data: {"object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
        )

        assert ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(chunk, "gpt-4o-mini") == chunk
        injected: Final = ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(
            chunk, "gpt-4o-mini", request_headers={"X-LiteLLM-Include-Cost-In-Streaming-Usage": "True"}
        )

        payload: Final = json.loads(injected.decode("utf-8").split("data:", 1)[1].strip())
        assert payload["usage"]["cost"] > 0

    def test_a_stream_the_rust_route_prices_keeps_the_cost_the_route_injected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
        logging_obj: Final = LiteLLMLoggingObj(
            model="claude-opus-5-5",
            messages=[],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.datetime(2025, 1, 1),
            litellm_call_id="route-priced",
            function_id="route-priced",
        )
        routed: Final = (
            b'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, '
            b'"usage": {"output_tokens": 120, "cost": 0.0024}}\n\n'
        )
        unrouted: Final = ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(
            routed, "claude-opus-5-5", logging_obj
        )

        logging_obj.record_route_metering()
        kept: Final = ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(
            routed, "claude-opus-5-5", logging_obj
        )

        assert kept is routed
        assert unrouted != routed, "without the route the proxy prices the event itself"

    @pytest.mark.parametrize(
        ("model", "provider", "wire_usage"),
        [
            (
                "claude-opus-5-5",
                "anthropic",
                {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 2}},
            ),
            (
                "bedrock/us.anthropic.claude-opus-5-5",
                "bedrock",
                {"output_tokens": 77, "input_tokens": 812, "cache_read_input_tokens": 1024},
            ),
        ],
    )
    def test_a_usage_event_the_rust_route_left_unpriced_gets_the_price_the_logged_response_bills(
        self, local_model_cost_map: None, model: str, provider: str, wire_usage: dict[str, object]
    ) -> None:
        logging_obj: Final = LiteLLMLoggingObj(
            model=model,
            messages=[{"role": "user", "content": "test"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.datetime(2025, 1, 1),
            litellm_call_id="route-left-unpriced",
            function_id="route-left-unpriced",
        )
        logging_obj.update_environment_variables(litellm_params={}, optional_params={})
        logging_obj.model_call_details["custom_llm_provider"] = provider
        logging_obj.record_route_metering()
        event: Final = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": wire_usage}
        chunk: Final = f"event: message_delta\ndata: {json.dumps(event)}\n\n".encode()

        result: Final = ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(
            chunk, model, logging_obj, request_headers={"X-LiteLLM-Include-Cost-In-Streaming-Usage": "True"}
        )

        assert isinstance(result, bytes)
        payload: Final = json.loads(result.decode().split("data:", 1)[1].strip())
        logged_cost: Final = logging_obj.response_cost_calculator(
            result=litellm.ModelResponse(
                model=model, usage=AnthropicConfig().calculate_usage(usage_object=wire_usage, reasoning_content=None)
            )
        )
        assert logged_cost is not None and logged_cost > 0
        assert payload["usage"]["cost"] == pytest.approx(logged_cost)

    def test_chunk_ending_in_partial_frame_passes_through_byte_identical(self, monkeypatch):
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
        chunk = (
            b'data: {"object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\ndata: [DO'
        )

        assert ProxyBaseLLMRequestProcessing._process_chunk_with_cost_injection(chunk, "gpt-4o-mini") == chunk

    def test_chunk_with_invalid_utf8_passes_through_byte_identical(self, monkeypatch):
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
        chunk = (
            b'\xa8data: {"object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
        )

        assert ProxyBaseLLMRequestProcessing._process_chunk_with_cost_injection(chunk, "gpt-4o-mini") == chunk

    def test_message_delta_frame_is_priced_with_the_logging_obj(self, monkeypatch):
        """Pins that the logging object reaches the pricer through the byte-frame entry point,
        which is how the proxy actually calls this on a streamed Messages API request."""
        monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)

        class _StubLoggingObj:
            model = "claude-haiku-4-5"

            def response_cost_calculator(self, result):
                return 0.00042

        chunk = (
            b"event: message_delta\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            b'"usage":{"input_tokens":14,"output_tokens":8,"cache_read_input_tokens":3202}}\n\n'
        )

        result = ProxyBaseLLMRequestProcessing._process_chunk_with_cost_injection(
            chunk, "claude-haiku-4-5", _StubLoggingObj()
        )

        assert result != chunk
        data_line = next(ln for ln in result.decode("utf-8").splitlines() if ln.startswith("data:"))
        payload = json.loads(data_line.split("data:", 1)[1].strip())
        assert payload["usage"]["cost"] == 0.00042
        assert payload["usage"]["cache_read_input_tokens"] == 3202


# ---------------------------------------------------------------------------
# SSE keepalive during the time-to-first-token (issue #34819)
# ---------------------------------------------------------------------------

TTFT_PING = b": ping\n\n"


async def _drain(response):
    return [chunk async for chunk in response.body_iterator]


def _sse_response(chunks, upstream_generator=None):
    async def gen():
        for chunk in chunks:
            yield chunk

    if upstream_generator is None:
        return StreamingResponse(gen(), media_type="text/event-stream")
    return _UpstreamClosingStreamingResponse(
        gen(),
        media_type="text/event-stream",
        upstream_generator=upstream_generator,
    )


@pytest.mark.asyncio
async def test_ttft_keepalive_fills_the_wire_while_the_upstream_is_still_silent():
    """Regression for #34819. The upstream withholds its headers until the first
    token, so the whole wait happens before a byte can be written and an
    idle-timeout hop drops a healthy connection."""

    async def slow_upstream():
        await asyncio.sleep(0.35)
        return _sse_response(['data: {"first": true}\n\n'])

    response = await open_sse_before_first_byte(slow_upstream(), ping_interval_seconds=0.05)

    assert isinstance(response, StreamingResponse)
    assert response.headers["x-accel-buffering"] == "no"
    collected = await _drain(response)
    assert collected[0] == TTFT_PING
    assert collected.count(TTFT_PING) >= 3
    assert collected[-1] == b'data: {"first": true}\n\n'


@pytest.mark.asyncio
async def test_ttft_keepalive_is_a_no_op_when_the_upstream_answers_in_time():
    produced = _sse_response(['data: {"fast": true}\n\n'])

    async def fast_upstream():
        return produced

    response = await open_sse_before_first_byte(fast_upstream(), ping_interval_seconds=5.0)

    assert response is produced
    assert await _drain(response) == ['data: {"fast": true}\n\n']


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [None, 0, "", "abc", float("inf"), float("nan"), -1])
async def test_ttft_keepalive_unconfigured_leaves_the_call_completely_untouched(interval):
    produced = _sse_response(['data: {"x": 1}\n\n'])
    started_at = asyncio.get_running_loop().time()

    async def slow_upstream():
        await asyncio.sleep(0.15)
        return produced

    response = await open_sse_before_first_byte(slow_upstream(), ping_interval_seconds=interval)

    assert response is produced
    assert asyncio.get_running_loop().time() - started_at >= 0.15


@pytest.mark.asyncio
async def test_ttft_keepalive_reraises_a_fast_failure_so_it_keeps_its_http_status():
    async def fast_failure():
        raise HTTPException(status_code=429, detail="rate limited")

    with pytest.raises(HTTPException) as excinfo:
        await open_sse_before_first_byte(fast_failure(), ping_interval_seconds=5.0)

    assert excinfo.value.status_code == 429


@pytest.mark.asyncio
async def test_ttft_keepalive_delivers_a_late_failure_as_an_sse_frame():
    """Once a ping is on the wire the status line is committed, so a failure
    discovered afterwards can only reach the client as a frame."""

    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=429, detail="rate limited")

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05)
    collected = await _drain(response)

    assert collected[0] == TTFT_PING
    assert collected[-1] == b"data: [DONE]\n\n"
    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["code"] == "429"
    assert error_frame["error"]["message"] == "rate limited"


@pytest.mark.asyncio
async def test_ttft_keepalive_relays_a_late_non_streaming_body_as_an_sse_frame():
    async def slow_json():
        await asyncio.sleep(0.2)
        return JSONResponse(status_code=400, content={"error": {"message": "bad request"}})

    response = await open_sse_before_first_byte(slow_json(), ping_interval_seconds=0.05)
    collected = await _drain(response)

    assert collected[0] == TTFT_PING
    assert json.loads(collected[-2].decode().removeprefix("data: ").strip()) == {"error": {"message": "bad request"}}
    assert collected[-1] == b"data: [DONE]\n\n"


async def _slow_rate_limit_failure() -> Response:
    await asyncio.sleep(0.2)
    raise HTTPException(status_code=429, detail="rate limited")


async def _slow_guardrail_block_body() -> Response:
    await asyncio.sleep(0.2)
    return JSONResponse(
        status_code=400, content={"error": {"message": "blocked", "type": "guardrail_error", "code": "400"}}
    )


_POLICY_BLOCK_DETAIL: Final = MappingProxyType(
    {"error": {"message": "blocked by policy", "type": "guardrail_error"}, "guardrail": "content-filter"}
)


async def _slow_codeless_rate_limit_body() -> Response:
    await asyncio.sleep(0.2)
    return JSONResponse(status_code=429, content={"error": {"message": "slow down", "code": None}})


async def _slow_dict_detail_failure() -> Response:
    await asyncio.sleep(0.2)
    raise HTTPException(status_code=400, detail=dict(_POLICY_BLOCK_DETAIL))


@pytest.mark.parametrize(
    "produce,expected_code,expected_error",
    [
        (_slow_rate_limit_failure, "rate_limit_exceeded", {"message": "rate limited", "code": "429"}),
        (_slow_codeless_rate_limit_body, "rate_limit_exceeded", {"message": "slow down", "code": "429"}),
        (
            _slow_guardrail_block_body,
            "invalid_request_error",
            {"message": "blocked", "type": "guardrail_error", "code": "400"},
        ),
        (
            _slow_dict_detail_failure,
            "invalid_request_error",
            {"message": "blocked by policy", "code": "400", "provider_specific_fields": dict(_POLICY_BLOCK_DETAIL)},
        ),
    ],
)
def test_ttft_keepalive_ends_a_late_responses_failure_with_an_error_event_and_no_done(
    produce: Callable[[], Awaitable[Response]], expected_code: str, expected_error: Mapping[str, object]
) -> None:
    async def collect_and_check() -> None:
        response: Final = await open_sse_before_first_byte(
            produce(), ping_interval_seconds=0.05, late_framing=RESPONSES_LATE_SSE_FRAMING
        )
        collected: Final = await _drain(response)

        assert collected[0] == TTFT_PING
        assert b"data: [DONE]\n\n" not in collected
        event_line, data_line = collected[-1].decode().strip().split("\n")
        event: Final = json.loads(data_line.removeprefix("data: "))
        assert event_line == "event: error"
        assert event["type"] == "error"
        assert (event["code"], event["message"]) == (expected_code, expected_error["message"])
        assert {key: event["error"].get(key) for key in expected_error} == expected_error

    loop: Final = AutojumpClockLoop()
    try:
        loop.run_until_complete(collect_and_check())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


async def _slow_passthrough_block() -> Response:
    await asyncio.sleep(0.2)
    raise ModifyResponseException(message="blocked by policy", model="gpt-4o", request_data={})


def test_ttft_keepalive_ends_a_late_responses_passthrough_block_with_the_block_response() -> None:
    async def collect_and_check() -> None:
        response: Final = await open_sse_before_first_byte(
            _slow_passthrough_block(), ping_interval_seconds=0.05, late_framing=RESPONSES_LATE_SSE_FRAMING
        )
        collected: Final = await _drain(response)
        frames: Final = tuple(chunk.decode() for chunk in collected if chunk != TTFT_PING)
        names: Final = tuple(frame.split("\n", 1)[0] for frame in frames)
        completed: Final = json.loads(frames[-1].split("\n", 1)[1].removeprefix("data: "))

        assert collected[0] == TTFT_PING
        assert (names[0], names[-1]) == ("event: response.created", "event: response.completed")
        assert "event: error" not in names
        assert completed["response"]["output"][0]["content"][0]["text"] == "blocked by policy"

    loop: Final = AutojumpClockLoop()
    try:
        loop.run_until_complete(collect_and_check())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


@pytest.mark.asyncio
async def test_ttft_keepalive_closes_the_upstream_stream_it_relayed():
    """Starlette never calls the produced response, so its own cleanup never runs
    and the upstream LLM connection would leak."""
    upstream_closed = asyncio.Event()

    async def upstream():
        try:
            yield 'data: {"a": 1}\n\n'
        finally:
            upstream_closed.set()

    upstream_gen = upstream()
    # Started, as create_response leaves it: aclose() on a never-started generator
    # skips its body, so an unstarted fixture cannot tell cleanup from no cleanup.
    await upstream_gen.__anext__()

    async def slow_upstream():
        await asyncio.sleep(0.2)
        return _sse_response(['data: {"a": 1}\n\n'], upstream_generator=upstream_gen)

    response = await open_sse_before_first_byte(slow_upstream(), ping_interval_seconds=0.05)
    await _drain(response)

    assert upstream_closed.is_set()


@pytest.mark.asyncio
async def test_ttft_keepalive_cancels_the_in_flight_call_when_the_client_gives_up():
    upstream_cancelled = asyncio.Event()

    async def never_answers():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            upstream_cancelled.set()
            raise

    response = await open_sse_before_first_byte(never_answers(), ping_interval_seconds=0.05)
    assert await response.body_iterator.__anext__() == TTFT_PING
    await response.body_iterator.aclose()
    await asyncio.sleep(0)

    assert upstream_cancelled.is_set()


@pytest.mark.asyncio
async def test_ttft_keepalive_cancels_the_in_flight_call_when_its_caller_is_cancelled_before_the_first_ping():
    upstream_started = asyncio.Event()
    upstream_cancelled = asyncio.Event()

    async def never_answers():
        upstream_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            upstream_cancelled.set()
            raise

    caller = asyncio.create_task(open_sse_before_first_byte(never_answers(), ping_interval_seconds=60))
    await upstream_started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert upstream_cancelled.is_set()


@pytest.mark.parametrize(
    "request_data, global_interval, expected",
    [
        ({"stream": True}, 30.0, 30.0),
        ({"stream": True}, None, None),
        ({"stream": False}, 30.0, None),
        ({}, 30.0, None),
        ({"stream": "true"}, 30.0, None),
    ],
)
def test_ttft_keepalive_interval_only_arms_for_a_streaming_request(request_data, global_interval, expected):
    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", global_interval):
        assert ttft_keepalive_interval(request_data) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_requested, expect_ping", [(True, True), (False, False)])
async def test_base_process_llm_request_pings_while_the_upstream_call_is_still_running(stream_requested, expect_ping):
    """The wiring, not the helper: every route funnels through this method, and the
    whole time-to-first-token is spent inside the call it wraps."""

    async def slow_inner(self, **kwargs):
        await asyncio.sleep(0.25)
        return _sse_response(['data: {"late": true}\n\n'])

    processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4o", "stream": stream_requested})

    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", 0.05):
        with patch.object(ProxyBaseLLMRequestProcessing, "_process_llm_request", slow_inner):
            response = await processor.base_process_llm_request(
                request=MagicMock(spec=Request, headers={}),
                fastapi_response=Response(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                route_type="acompletion",
                proxy_logging_obj=MagicMock(spec=ProxyLogging),
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
            )

    collected = await _drain(response)
    assert (collected[0] == TTFT_PING) is expect_ping
    assert collected[-1] == (b'data: {"late": true}\n\n' if expect_ping else 'data: {"late": true}\n\n')


def _request_disconnecting_after(delay_seconds):
    """A Request whose ASGI channel delivers one http.disconnect, then goes quiet."""
    request = MagicMock(spec=Request)
    delivered = {"done": False}

    async def receive():
        if delivered["done"]:
            await asyncio.Event().wait()
        await asyncio.sleep(delay_seconds)
        delivered["done"] = True
        return {"type": "http.disconnect"}

    request.receive = receive
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disconnect_after, expect_full_delivery",
    [(0.25, False), (999.0, True)],
)
async def test_opening_the_response_early_still_closes_the_upstream_on_disconnect(
    disconnect_after, expect_full_delivery
):
    """Once the response is opened early, create_response's own disconnect
    monitoring runs while Starlette is already serving, so both read the same ASGI
    channel. Whichever observes the disconnect, the upstream LLM stream must close.
    """
    upstream_closed = asyncio.Event()
    delivered = []

    async def upstream():
        try:
            await asyncio.sleep(0.4)
            for chunk in ('data: {"a": 1}\n\n', "data: [DONE]\n\n"):
                delivered.append(chunk)
                yield chunk
        finally:
            upstream_closed.set()

    request = _request_disconnecting_after(disconnect_after)

    async def produce():
        await asyncio.sleep(0.15)
        return await create_response(
            generator=upstream(),
            media_type="text/event-stream",
            headers={},
            request=request,
        )

    response = await open_sse_before_first_byte(produce(), ping_interval_seconds=0.05)
    collected = await _drain(response)
    await asyncio.sleep(0.05)

    assert collected[0] == TTFT_PING
    assert upstream_closed.is_set()
    # The control has to actually deliver, or "the upstream closed" proves nothing.
    assert (delivered == ['data: {"a": 1}\n\n', "data: [DONE]\n\n"]) is expect_full_delivery


@pytest.mark.asyncio
async def test_a_disconnect_after_the_upstream_answered_still_closes_the_response():
    """The upstream can answer while nobody is draining the relay, e.g. the client
    vanished first. Nothing else holds that response, so only this teardown closes
    it; cancelling the produce task is not enough because it already finished."""
    upstream_closed = asyncio.Event()
    body_closed = asyncio.Event()

    async def upstream():
        try:
            yield 'data: {"a": 1}\n\n'
            await asyncio.Event().wait()
        finally:
            upstream_closed.set()

    async def body():
        try:
            yield 'data: {"a": 1}\n\n'
            await asyncio.Event().wait()
        finally:
            body_closed.set()

    # Both started, as create_response leaves them: aclose() on a never-started
    # generator skips its body, so an unstarted fixture cannot tell cleanup apart
    # from no cleanup at all.
    upstream_gen, body_gen = upstream(), body()
    await upstream_gen.__anext__()
    await body_gen.__anext__()

    async def produce():
        await asyncio.sleep(0.15)
        return _UpstreamClosingStreamingResponse(
            body_gen, media_type="text/event-stream", upstream_generator=upstream_gen
        )

    response = await open_sse_before_first_byte(produce(), ping_interval_seconds=0.05)
    assert await response.body_iterator.__anext__() == TTFT_PING
    await asyncio.sleep(0.25)  # the produce task finishes while nothing is pulling
    await response.body_iterator.aclose()
    await asyncio.sleep(0.05)

    assert body_closed.is_set()
    assert upstream_closed.is_set()


@pytest.mark.asyncio
async def test_a_late_failure_is_reported_to_the_failure_hook():
    """Once a keepalive is on the wire this can no longer raise, so the caller's
    own `except` never runs and the failure would otherwise go unaudited."""
    audited = []

    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=500, detail="upstream exploded")

    async def record(exc):
        audited.append(exc)

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05, on_late_failure=record)
    collected = await _drain(response)

    assert [type(exc).__name__ for exc in audited] == ["HTTPException"]
    assert getattr(audited[0], "detail", None) == "upstream exploded"
    assert collected[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_a_failure_that_lands_as_the_reader_leaves_is_reported_instead_of_a_disconnect():
    outcome: Final[asyncio.Future[StreamingResponse]] = asyncio.get_running_loop().create_future()
    audited: Final = asyncio.Queue[Exception]()

    async def record(exc: Exception) -> None:
        await audited.put(exc)

    response: Final = await open_sse_before_first_byte(outcome, ping_interval_seconds=0.05, on_late_failure=record)
    body: Final = response.body_iterator
    assert isinstance(body, collections.abc.AsyncGenerator)
    assert await body.__anext__() == TTFT_PING
    outcome.set_exception(HTTPException(status_code=429, detail="rate limited"))
    await body.aclose()

    reported: Final = audited.get_nowait()
    assert isinstance(reported, HTTPException) and reported.status_code == 429
    assert audited.empty()


@pytest.mark.asyncio
async def test_a_reader_leaving_as_the_model_answers_is_not_reported_as_a_disconnect():
    answer: Final[asyncio.Future[StreamingResponse]] = asyncio.get_running_loop().create_future()
    audited: Final = asyncio.Queue[Exception]()
    upstream_closed: Final = asyncio.Event()

    async def upstream() -> AsyncGenerator[str, None]:
        try:
            yield 'data: {"a": 1}\n\n'
            await asyncio.Event().wait()
        finally:
            upstream_closed.set()

    upstream_gen: Final = upstream()
    await upstream_gen.__anext__()

    async def record(exc: Exception) -> None:
        await audited.put(exc)

    response: Final = await open_sse_before_first_byte(answer, ping_interval_seconds=0.05, on_late_failure=record)
    body: Final = response.body_iterator
    assert isinstance(body, collections.abc.AsyncGenerator)
    assert await body.__anext__() == TTFT_PING
    answer.set_result(StreamingResponse(upstream_gen, media_type="text/event-stream"))
    await body.aclose()

    assert audited.empty()
    assert upstream_closed.is_set()


@pytest.mark.asyncio
async def test_a_failing_audit_hook_never_costs_the_client_its_error_frame():
    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=500, detail="upstream exploded")

    async def broken_hook(exc):
        raise RuntimeError("the audit backend is down")

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05, on_late_failure=broken_hook)
    collected = await _drain(response)

    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["message"] == "upstream exploded"
    assert collected[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_base_process_llm_request_audits_a_failure_that_lands_after_its_keepalive():
    """The helper honouring on_late_failure is not enough: this pins that the shared
    funnel actually passes one, which is where the route's own except would have
    fired before the response was opened early."""

    async def slow_failure(self, **kwargs):
        await asyncio.sleep(0.25)
        raise HTTPException(status_code=503, detail="upstream exploded")

    proxy_logging_obj = MagicMock(spec=ProxyLogging)
    # None is what a hook that only audits returns; a bare AsyncMock would hand
    # back a MagicMock, which the code correctly reads as a sanitized replacement.
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
    processor = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4o", "stream": True})

    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", 0.05):
        with patch.object(ProxyBaseLLMRequestProcessing, "_process_llm_request", slow_failure):
            response = await processor.base_process_llm_request(
                request=MagicMock(spec=Request, headers={}),
                fastapi_response=Response(),
                user_api_key_dict=user_api_key_dict,
                route_type="acompletion",
                proxy_logging_obj=proxy_logging_obj,
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
            )
        collected = await _drain(response)

    proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
    call = proxy_logging_obj.post_call_failure_hook.await_args.kwargs
    assert call["user_api_key_dict"] is user_api_key_dict
    assert call["request_data"] is processor.data
    assert getattr(call["original_exception"], "detail", None) == "upstream exploded"

    assert collected[0] == TTFT_PING
    assert collected[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_keepalive, expect_ping",
    [(0, False), (None, True)],
    ids=["operator-hard-disabled-this-deployment", "deployment-says-nothing"],
)
async def test_base_process_llm_request_honours_a_deployment_hard_disable(deployment_keepalive, expect_ping):
    """`keepalive_seconds: 0` is documented as a disable a request cannot lift. The
    funnel has to hand its router to the gate for that to hold before the upstream
    has answered, since no deployment has served the request yet."""
    params = {"model": "openai/gpt-4o"}
    if deployment_keepalive is not None:
        params["keepalive_seconds"] = deployment_keepalive

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_model_list = MagicMock(return_value=[{"model_name": "m", "litellm_params": params}])

    async def slow_inner(self, **kwargs):
        await asyncio.sleep(0.25)
        return _sse_response(['data: {"late": true}\n\n'])

    processor = ProxyBaseLLMRequestProcessing(data={"model": "m", "stream": True})

    with patch.object(litellm, "sse_keepalive_ping_interval_seconds", 0.05):
        with patch.object(ProxyBaseLLMRequestProcessing, "_process_llm_request", slow_inner):
            response = await processor.base_process_llm_request(
                request=MagicMock(spec=Request, headers={}),
                fastapi_response=Response(),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
                route_type="acompletion",
                proxy_logging_obj=MagicMock(spec=ProxyLogging),
                general_settings={},
                proxy_config=MagicMock(spec=ProxyConfig),
                llm_router=llm_router,
            )

    collected = await _drain(response)
    assert (collected[0] == TTFT_PING) is expect_ping


@pytest.mark.asyncio
async def test_a_hook_returning_a_replacement_decides_what_the_client_sees():
    """post_call_failure_hook exists partly to sanitize client-facing errors.
    Serializing the original would leak provider detail a deployment configured away."""

    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=500, detail="upstream said host=10.0.0.7 key=sk-internal")

    async def sanitize(exc):
        return HTTPException(status_code=502, detail="upstream unavailable")

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05, on_late_failure=sanitize)
    collected = await _drain(response)

    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["message"] == "upstream unavailable"
    assert "sk-internal" not in collected[-2].decode()


@pytest.mark.asyncio
async def test_a_hook_raising_a_replacement_also_decides_what_the_client_sees():
    """The hook's contract is return *or* raise, and raising is the path a
    suppress(Exception) around the call would silently discard."""

    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=500, detail="upstream said host=10.0.0.7 key=sk-internal")

    async def sanitize_by_raising(exc):
        raise HTTPException(status_code=403, detail="blocked by policy")

    response = await open_sse_before_first_byte(
        slow_failure(), ping_interval_seconds=0.05, on_late_failure=sanitize_by_raising
    )
    collected = await _drain(response)

    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["message"] == "blocked by policy"
    assert "sk-internal" not in collected[-2].decode()


@pytest.mark.asyncio
async def test_a_hook_that_returns_nothing_leaves_the_real_error_intact():
    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=429, detail="rate limited")

    async def audit_only(exc):
        return None

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05, on_late_failure=audit_only)
    collected = await _drain(response)

    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["message"] == "rate limited"
    assert error_frame["error"]["code"] == "429"


@pytest.mark.asyncio
async def test_a_broken_hook_does_not_replace_the_real_error_with_its_own_bug():
    async def slow_failure():
        await asyncio.sleep(0.2)
        raise HTTPException(status_code=429, detail="rate limited")

    async def broken_hook(exc):
        raise RuntimeError("the audit backend is down")

    response = await open_sse_before_first_byte(slow_failure(), ping_interval_seconds=0.05, on_late_failure=broken_hook)
    collected = await _drain(response)

    error_frame = json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert error_frame["error"]["message"] == "rate limited"
    assert "audit backend" not in collected[-2].decode()


async def _block_once_released(release: asyncio.Event) -> Response:
    await release.wait()
    raise ModifyResponseException(
        message="blocked by policy", model="gpt-4o", request_data={"stream": True}, guardrail_name="g"
    )


async def _drain_releasing(response: StreamingResponse, release: asyncio.Event) -> tuple[bytes, ...]:
    async def chunks() -> AsyncGenerator[bytes, None]:
        async for chunk in response.body_iterator:
            release.set()
            yield chunk if isinstance(chunk, bytes) else str(chunk).encode()

    return tuple([chunk async for chunk in chunks()])


@pytest.mark.asyncio
async def test_a_late_passthrough_block_streams_the_routes_block_response_instead_of_an_error_frame():
    block_frames: Final = ('data: {"choices": [{"delta": {"content": "blocked by policy"}}]}\n\n', "data: [DONE]\n\n")
    release: Final = asyncio.Event()
    stream_block: Final = AsyncMock(side_effect=lambda _block: _sse_response(block_frames))
    record_failure: Final = AsyncMock(return_value=None)

    response: Final = await open_sse_before_first_byte(
        _block_once_released(release),
        ping_interval_seconds=0.05,
        on_late_failure=record_failure,
        on_passthrough_block=stream_block,
    )
    collected: Final = await _drain_releasing(response, release)

    assert collected[0] == TTFT_PING
    assert [chunk for chunk in collected if chunk != TTFT_PING] == [frame.encode() for frame in block_frames]
    assert [call.args[0].message for call in stream_block.await_args_list] == ["blocked by policy"]
    record_failure.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_late_passthrough_block_on_a_route_without_a_block_stream_still_ends_the_stream():
    release: Final = asyncio.Event()
    response: Final = await open_sse_before_first_byte(_block_once_released(release), ping_interval_seconds=0.05)
    collected: Final = await _drain_releasing(response, release)

    assert collected[0] == TTFT_PING
    assert "error" in json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert collected[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_a_late_passthrough_block_whose_block_stream_fails_still_ends_the_stream():
    release: Final = asyncio.Event()
    broken_block_stream: Final = AsyncMock(side_effect=RuntimeError("block stream unavailable"))

    response: Final = await open_sse_before_first_byte(
        _block_once_released(release), ping_interval_seconds=0.05, on_passthrough_block=broken_block_stream
    )
    collected: Final = await _drain_releasing(response, release)

    assert collected[0] == TTFT_PING
    assert "error" in json.loads(collected[-2].decode().removeprefix("data: ").strip())
    assert collected[-1] == b"data: [DONE]\n\n"


@pytest.mark.parametrize(
    "exc,expect_traceback",
    [
        pytest.param(HTTPException(status_code=400, detail="Invalid model name passed in"), False, id="expected_400"),
        pytest.param(ValueError("unexpected internal error"), True, id="unexpected_error"),
    ],
)
def test_log_llm_api_exception_traceback_only_for_unexpected_errors(exc, expect_traceback, caplog):
    """Regression for LIT-6043: expected 4xx errors log without formatting a
    traceback; unexpected errors keep logger.exception behavior."""
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.common_request_processing import log_llm_api_exception

    verbose_proxy_logger.propagate = True
    try:
        with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
            try:
                raise exc
            except Exception as raised:
                log_llm_api_exception(raised, "call-id-for-traceback-test")
    finally:
        verbose_proxy_logger.propagate = False

    records = [r for r in caplog.records if "_handle_llm_api_exception(): Exception occured" in r.getMessage()]
    assert len(records) == 1
    assert (records[0].exc_info is not None) is expect_traceback


class TestResolveLitellmCallId:
    def test_client_call_id_within_the_bound_is_kept(self):
        assert resolve_litellm_call_id("req-abc-123") == "req-abc-123"
        at_bound: Final = "y" * MAX_LITELLM_CALL_ID_LENGTH
        assert resolve_litellm_call_id(at_bound) == at_bound

    @pytest.mark.parametrize("client_call_id", [None, "", "x" * (MAX_LITELLM_CALL_ID_LENGTH + 1), "z" * 3000])
    def test_missing_empty_or_oversized_client_call_id_gets_a_generated_uuid(self, client_call_id):
        resolved: Final = resolve_litellm_call_id(client_call_id)
        assert resolved != client_call_id
        assert uuid.UUID(resolved).version == 4


_EMPTY_OUTPUT_MESSAGE: Final = {"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []}


class _ProviderStreamStillOpen(httpx.AsyncByteStream):
    def __init__(self, events: list[dict[str, object]]) -> None:
        self._events: Final = events
        self.all_sent: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self._events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        self.all_sent.set()
        await asyncio.Event().wait()


def _logging_obj_of_a_stream_left_early(call_type: str) -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=call_type,
        start_time=datetime.datetime(2026, 12, 7, 12, 0, 0),
        litellm_call_id="left-before-billable-output",
        function_id="left-before-billable-output",
    )


async def _messages_stream_fed(provider_events: list[dict[str, object]]) -> FallbackAwareAnthropicMessagesStream:
    """The stream the router returns for /v1/messages to a Responses API model, read up to where the provider
    has sent ``provider_events`` and is still working."""
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    created: Final = {
        "type": "response.created",
        "response": {"id": "resp_1", "object": "response", "created_at": 1, "model": "m", "output": []},
    }
    provider_stream: Final = _ProviderStreamStillOpen([created, *provider_events])
    upstream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, stream=provider_stream),
        model="m",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_logging_obj_of_a_stream_left_early("aresponses"),
        request_data={"model": "m", "input": "hi"},
    )
    return await _messages_stream_left_once(provider_stream.all_sent, upstream)


async def _messages_stream_over_a_chat_model_that_sent_nothing() -> FallbackAwareAnthropicMessagesStream:
    """The same stream when the Responses API call is itself served by a chat completions model."""
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    provider_is_working: Final = asyncio.Event()

    async def chat_chunks() -> AsyncGenerator[object, None]:
        provider_is_working.set()
        await asyncio.Event().wait()
        yield None

    upstream: Final = LiteLLMCompletionStreamingIterator(
        model="m",
        litellm_custom_stream_wrapper=CustomStreamWrapper(
            completion_stream=chat_chunks(),
            model="m",
            logging_obj=_logging_obj_of_a_stream_left_early("acompletion"),
            custom_llm_provider="openai",
        ),
        request_input="hi",
        responses_api_request={},
        custom_llm_provider="openai",
    )
    return await _messages_stream_left_once(provider_is_working, upstream)


async def _messages_stream_left_once(
    provider_went_quiet: asyncio.Event, upstream: object
) -> FallbackAwareAnthropicMessagesStream:
    sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
    reading: Final = asyncio.ensure_future(_read_on(sse))
    await provider_went_quiet.wait()
    await asyncio.sleep(0)
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    async def no_frames() -> AsyncGenerator[bytes, None]:
        return
        yield b""

    return FallbackAwareAnthropicMessagesStream(no_frames(), sse, MagicMock(spec=StreamAttempt))


async def _read_on(stream: AsyncIterator[bytes]) -> None:
    async for _ in stream:
        pass


class _FailureHookRecorder:
    """Stands in for ProxyLogging.post_call_failure_hook, recording what the detached-failure closure hands it."""

    def __init__(self, raises: Exception | None = None, gate: asyncio.Event | None = None):
        self.calls = []
        self.entered = asyncio.Event()
        self.reported = asyncio.Event()
        self._raises = raises
        self._gate = gate

    async def post_call_failure_hook(self, **kwargs):
        self.entered.set()
        if self._gate is not None:
            await self._gate.wait()
        self.calls.append(kwargs)
        self.reported.set()
        if self._raises is not None:
            raise self._raises


class TestDetachedStreamFailureHook:
    """
    Regression for LIT-3798. A streaming /v1/messages request whose client disconnected
    before the provider failed mid-stream never reached the proxy's failure hook: the
    client-facing generator was gone, and the detached upstream drain only fired the
    logging object's callbacks, so no failure spend row was written and the budget
    reservation stayed held. base_process_llm_request now arms a closure on the logging
    object that the detached drain awaits, and that closure runs post_call_failure_hook
    with the request's key and data.
    """

    @staticmethod
    def _logging_obj():
        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "call-lit3798"
        logging_obj.model_call_details = {}
        logging_obj.enqueue_deferred_logging = None
        logging_obj._on_deferred_stream_complete = None
        logging_obj.on_detached_stream_failure = None
        return logging_obj

    @staticmethod
    def _proxy_logging_obj(recorder: _FailureHookRecorder):
        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})
        proxy_logging_obj.post_call_failure_hook = recorder.post_call_failure_hook
        return proxy_logging_obj

    @pytest.mark.asyncio
    async def test_streaming_messages_arms_the_detached_failure_hook(self, monkeypatch):
        import litellm.proxy.common_request_processing as crp
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        async def _stream():
            yield b"event: message_start\n\n"

        async def fake_route_request(**kwargs):
            async def _llm_call():
                return _stream()

            return _llm_call()

        monkeypatch.setattr(crp, "route_request", fake_route_request)
        monkeypatch.setattr(litellm, "callbacks", [])
        recorder = _FailureHookRecorder()
        logging_obj = self._logging_obj()
        user_api_key_dict = RealUserAPIKeyAuth(api_key="sk-test")
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"litellm_logging_obj": logging_obj, "model": "claude-sonnet-4-5"}
        )

        await processing_obj.base_process_llm_request(
            request=MagicMock(spec=Request, headers={}),
            fastapi_response=Response(),
            user_api_key_dict=user_api_key_dict,
            route_type="anthropic_messages",
            proxy_logging_obj=self._proxy_logging_obj(recorder),
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=None,
            llm_router=None,
            skip_pre_call_logic=True,
        )

        failure = RuntimeError("upstream died after the client left")
        await logging_obj.on_detached_stream_failure(logging_obj, failure)

        assert recorder.calls == [
            {
                "user_api_key_dict": user_api_key_dict,
                "original_exception": failure,
                "request_data": processing_obj.data,
                "dispatched_call_type": "anthropic_messages",
            }
        ]

    @pytest.mark.asyncio
    async def test_detached_failure_hook_drops_the_replacement_error_it_cannot_deliver(self):
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        recorder = _FailureHookRecorder(raises=HTTPException(status_code=429, detail="budget exceeded"))
        logging_obj = self._logging_obj()
        processing_obj = ProxyBaseLLMRequestProcessing(data={"litellm_logging_obj": logging_obj})
        processing_obj._arm_detached_stream_failure_hook(
            logging_obj=logging_obj,
            user_api_key_dict=RealUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=self._proxy_logging_obj(recorder),
        )
        failure = RuntimeError("upstream died after the client left")

        await logging_obj.on_detached_stream_failure(logging_obj, failure)

        assert [call["original_exception"] for call in recorder.calls] == [failure]

    @staticmethod
    def _armed_stream(
        recorder: _FailureHookRecorder,
        iterator_hook_for,
        response: MagicMock | None = None,
        *,
        initial_fields: dict[str, object] | None = None,
        call_type: str = "anthropic_messages",
    ):
        from litellm.proxy._types import UserAPIKeyAuth as RealUserAPIKeyAuth

        logging_obj = LiteLLMLoggingObj(
            model="gpt-6.1-sol",
            messages=[{"role": "user", "content": "Write a story."}],
            stream=True,
            call_type=call_type,
            start_time=None,
            litellm_call_id="call-lit6871",
            function_id="function-lit6871",
        )
        user_api_key_dict = RealUserAPIKeyAuth(api_key="sk-test")
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={**(initial_fields or {}), "litellm_logging_obj": logging_obj}
        )
        ProxyLogging._callback_capabilities_cache.clear()
        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        proxy_logging_obj.post_call_failure_hook = recorder.post_call_failure_hook
        proxy_logging_obj.async_post_call_streaming_iterator_hook = iterator_hook_for(logging_obj)
        processing_obj._arm_detached_stream_failure_hook(
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
        stream = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=MagicMock() if response is None else response,
            user_api_key_dict=user_api_key_dict,
            request_data=processing_obj.data,
            proxy_logging_obj=proxy_logging_obj,
            serialize_chunk=lambda chunk: "data: chunk\n\n",
            serialize_error=lambda error: "data: error\n\n",
        )
        return logging_obj, stream

    @staticmethod
    def _hook_reporting(upstream_failure: Exception, after_report=None):
        def iterator_hook_for(logging_obj):
            async def iterator_hook(**_kwargs):
                yield b"event: message_start\n\n"
                await logging_obj.report_detached_stream_failure(upstream_failure)
                yield b"event: error\n\n"
                yield b"event: message_stop\n\n"
                if after_report is not None:
                    raise after_report

            return iterator_hook

        return iterator_hook_for

    @pytest.mark.asyncio
    async def test_iterator_hook_failure_after_a_bridged_failure_is_the_one_the_failure_hook_gets(self):
        recorder = _FailureHookRecorder()
        upstream_failure = RuntimeError("upstream Responses stream failed")
        hook_failure = RuntimeError("iterator hook rejected the stream")

        _, stream = self._armed_stream(recorder, self._hook_reporting(upstream_failure, after_report=hook_failure))

        frames = [frame async for frame in stream]

        assert frames == ["data: chunk\n\n"] * 3 + ["data: error\n\n"]
        assert [call["original_exception"] for call in recorder.calls] == [hook_failure]

    @pytest.mark.asyncio
    async def test_failure_hook_replacing_the_iterator_hook_failure_aborts_the_stream(self):
        replacement = HTTPException(status_code=418, detail="rejected by a custom failure hook")
        recorder = _FailureHookRecorder(raises=replacement)
        upstream_failure = RuntimeError("upstream Responses stream failed")
        hook_failure = RuntimeError("iterator hook rejected the stream")

        _, stream = self._armed_stream(recorder, self._hook_reporting(upstream_failure, after_report=hook_failure))

        frames = [await stream.__anext__() for _ in range(3)]
        with pytest.raises(HTTPException) as raised:
            await stream.__anext__()

        assert raised.value is replacement
        assert frames == ["data: chunk\n\n"] * 3
        assert [call["original_exception"] for call in recorder.calls] == [hook_failure]

    @pytest.mark.asyncio
    async def test_failure_reported_by_the_stream_reaches_the_failure_hook_once_after_the_stream_ends(self):
        recorder = _FailureHookRecorder()
        upstream_failure = RuntimeError("upstream Responses stream failed")

        _, stream = self._armed_stream(recorder, self._hook_reporting(upstream_failure))

        frames = []
        async for frame in stream:
            frames.append(frame)
            assert recorder.calls == []

        assert frames == ["data: chunk\n\n"] * 3
        assert [call["original_exception"] for call in recorder.calls] == [upstream_failure]

    @pytest.mark.asyncio
    async def test_failure_report_and_stream_cleanup_survive_the_client_task_being_cancelled_mid_report(self):
        gate = asyncio.Event()
        recorder = _FailureHookRecorder(gate=gate)
        upstream_failure = RuntimeError("upstream Responses stream failed")
        response = MagicMock()
        response.aclose = AsyncMock()

        _, stream = self._armed_stream(recorder, self._hook_reporting(upstream_failure), response=response)

        async def client_reads_the_whole_stream():
            return [frame async for frame in stream]

        client = asyncio.create_task(client_reads_the_whole_stream())
        await asyncio.wait_for(recorder.entered.wait(), timeout=5)
        client.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client

        response.aclose.assert_awaited_once()
        gate.set()
        await asyncio.wait_for(recorder.reported.wait(), timeout=5)
        assert [call["original_exception"] for call in recorder.calls] == [upstream_failure]

    @pytest.mark.asyncio
    async def test_failure_reported_by_the_stream_reaches_the_failure_hook_once_when_the_client_leaves_early(self):
        recorder = _FailureHookRecorder()
        upstream_failure = RuntimeError("upstream Responses stream failed")

        _, stream = self._armed_stream(recorder, self._hook_reporting(upstream_failure))

        await stream.__anext__()
        await stream.__anext__()
        await stream.aclose()

        assert [call["original_exception"] for call in recorder.calls] == [upstream_failure]

    @pytest.mark.asyncio
    async def test_client_leaving_before_the_first_chunk_reports_a_499_failure_before_the_budget_is_released(
        self, monkeypatch
    ):
        recorder: Final = _FailureHookRecorder()
        provider_is_working: Final = asyncio.Event()
        failures_reported_when_budget_released: Final[list[int]] = []

        async def record_release(_budget_reservation: object) -> None:
            failures_reported_when_budget_released.append(len(recorder.calls))

        monkeypatch.setattr(
            "litellm.proxy.common_request_processing.release_budget_reservation_on_cancel", record_release
        )

        def iterator_hook_for(_logging_obj):
            async def iterator_hook(**_kwargs):
                provider_is_working.set()
                await asyncio.Event().wait()
                yield b"event: message_start\n\n"

            return iterator_hook

        logging_obj, stream = self._armed_stream(recorder, iterator_hook_for)

        first_chunk: Final = asyncio.create_task(stream.__anext__())
        await asyncio.wait_for(provider_is_working.wait(), timeout=5)
        first_chunk.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_chunk

        reported: Final = [call["original_exception"] for call in recorder.calls]
        assert [(type(error), error.status_code) for error in reported] == [(HTTPException, 499)], reported
        assert recorder.calls[0]["request_data"]["litellm_logging_obj"] is logging_obj
        assert failures_reported_when_budget_released == [1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call_type", "failures_reported"),
        [("anthropic_messages", 0), ("asend_message_streaming", 1)],
        ids=["messages stream bills itself", "agent stream keeps its failure row"],
    )
    async def test_client_leaving_while_a_guardrail_holds_provider_output_reports_a_499_only_off_messages(
        self, call_type: str, failures_reported: int, monkeypatch: pytest.MonkeyPatch
    ):
        recorder: Final = _FailureHookRecorder()
        guardrail_holds_provider_output: Final = asyncio.Event()
        budgets_settled_at_prompt_cost: Final[list[object]] = []

        async def record_release(budget_reservation: object) -> None:
            budgets_settled_at_prompt_cost.append(budget_reservation)

        monkeypatch.setattr(
            "litellm.proxy.common_request_processing.release_budget_reservation_on_cancel", record_release
        )

        async def self_billing_provider_stream():
            yield b"event: message_start\n\n"

        def iterator_hook_for(_logging_obj):
            async def iterator_hook(*, response, **_kwargs):
                held: Final = [chunk async for chunk in response]
                guardrail_holds_provider_output.set()
                await asyncio.Event().wait()
                for chunk in held:
                    yield chunk

            return iterator_hook

        _, stream = self._armed_stream(
            recorder, iterator_hook_for, self_billing_provider_stream(), call_type=call_type
        )

        first_chunk: Final = asyncio.create_task(stream.__anext__())
        await asyncio.wait_for(guardrail_holds_provider_output.wait(), timeout=5)
        first_chunk.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_chunk

        await asyncio.sleep(0)
        assert len(recorder.calls) == failures_reported, "only a messages stream bills its own held output"
        assert len(budgets_settled_at_prompt_cost) == failures_reported, (
            "a messages stream settles its budget from the provider's usage, never a second time at the prompt cost"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response", "reported_statuses"),
        [
            pytest.param(SimpleNamespace(chunks=[]), [499], id="translated stream that recorded no provider chunk"),
            pytest.param(SimpleNamespace(), [], id="stream that keeps no chunk list and bills itself"),
        ],
    )
    async def test_client_leaving_after_only_a_litellm_written_opening_frame_reports_a_499_failure(
        self, response: SimpleNamespace, reported_statuses: list[int]
    ):
        recorder: Final = _FailureHookRecorder()

        def iterator_hook_for(_logging_obj):
            async def iterator_hook(**_kwargs):
                yield b"event: message_start\n\n"
                await asyncio.Event().wait()

            return iterator_hook

        _, stream = self._armed_stream(recorder, iterator_hook_for, response)

        assert await stream.__anext__() == "data: chunk\n\n"
        await stream.aclose()

        assert [call["original_exception"].status_code for call in recorder.calls] == reported_statuses

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider_events", "reported_statuses"),
        [
            pytest.param([], [499], id="the provider sent nothing"),
            pytest.param(None, [499], id="a chat completions model serving the Responses API call sent nothing"),
            pytest.param(
                [{"type": "response.output_item.added", "output_index": 0, "item": _EMPTY_OUTPUT_MESSAGE}],
                [499],
                id="the provider opened an empty text block",
            ),
            pytest.param(
                [
                    {"type": "response.output_item.added", "output_index": 0, "item": _EMPTY_OUTPUT_MESSAGE},
                    {
                        "type": "response.output_text.delta",
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Hi",
                    },
                ],
                [],
                id="the provider streamed text, which the partial bill covers",
            ),
        ],
    )
    async def test_client_leaving_a_messages_stream_over_the_responses_api_reports_a_499_until_output_is_billable(
        self, provider_events: list[dict[str, object]] | None, reported_statuses: list[int]
    ):
        recorder: Final = _FailureHookRecorder()
        translated: Final = await (
            _messages_stream_over_a_chat_model_that_sent_nothing()
            if provider_events is None
            else _messages_stream_fed(provider_events)
        )

        def iterator_hook_for(_logging_obj):
            async def iterator_hook(**_kwargs):
                yield b"event: message_start\n\n"
                await asyncio.Event().wait()

            return iterator_hook

        _, stream = self._armed_stream(recorder, iterator_hook_for, translated)

        assert await stream.__anext__() == "data: chunk\n\n"
        await stream.aclose()

        assert [call["original_exception"].status_code for call in recorder.calls] == reported_statuses

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_before_disconnect", [True, False])
    async def test_detached_failure_reports_the_latest_request_fields(self, failure_before_disconnect: bool):
        recorder = _FailureHookRecorder()
        upstream_failure = RuntimeError("upstream Responses stream failed")
        observed_fields: list[dict[str, object]] = []

        def iterator_hook_for(logging_obj):
            async def iterator_hook(*, request_data: dict[str, object], **_kwargs):
                yield b"event: message_start\n\n"
                if failure_before_disconnect:
                    await logging_obj.report_detached_stream_failure(upstream_failure)
                request_data["late_field"] = "written during streaming"
                request_data["replaced_field"] = {"state": "updated"}
                observed_fields.append(request_data)
                yield b"event: content_block_delta\n\n"

            return iterator_hook

        logging_obj, stream = self._armed_stream(
            recorder, iterator_hook_for, initial_fields={"replaced_field": {"state": "original"}}
        )

        assert await stream.__anext__() == "data: chunk\n\n"
        assert await stream.__anext__() == "data: chunk\n\n"
        assert recorder.calls == []
        await stream.aclose()
        if not failure_before_disconnect:
            await logging_obj.report_detached_stream_failure(upstream_failure)

        assert [call["original_exception"] for call in recorder.calls] == [upstream_failure]
        failure_fields = recorder.calls[0]["request_data"]
        expected = {
            "litellm_logging_obj": logging_obj,
            "late_field": "written during streaming",
            "replaced_field": {"state": "updated"},
        }
        assert failure_fields == expected
        assert failure_fields is not observed_fields[0]
        failure_fields.pop("late_field")
        assert observed_fields[0]["late_field"] == "written during streaming"

    @pytest.mark.asyncio
    async def test_finished_stream_frees_the_logging_object_without_a_gc_pass(self) -> None:
        recorder: Final = _FailureHookRecorder()

        async def iterator_hook(**_kwargs: object) -> AsyncGenerator[bytes, None]:
            yield b"event: message_start\n\n"

        logging_obj, stream = self._armed_stream(recorder, lambda _logging_obj: iterator_hook)
        logging_ref: Final = weakref.ref(logging_obj)
        frames: Final = [frame async for frame in stream]

        gc.disable()
        try:
            del logging_obj, stream
            assert frames == ["data: chunk\n\n"]
            assert logging_ref() is None
        finally:
            gc.enable()

    @pytest.mark.asyncio
    async def test_failure_reported_by_an_iterator_hook_is_not_reported_again_when_the_stream_closes(self):
        recorder = _FailureHookRecorder()
        upstream_failure = RuntimeError("upstream Responses stream failed")
        hook_failure = RuntimeError("iterator hook rejected the error frame")

        async def iterator_hook(**_kwargs):
            yield b"event: message_start\n\n"
            raise hook_failure

        logging_obj, stream = self._armed_stream(recorder, lambda _logging_obj: iterator_hook)

        frames = [frame async for frame in stream]
        await logging_obj.report_detached_stream_failure(upstream_failure)

        assert frames == ["data: chunk\n\n", "data: error\n\n"]
        assert [call["original_exception"] for call in recorder.calls] == [hook_failure]


class TestPostCallMaskedOutputReachesDeferredLogging:
    @pytest.mark.asyncio
    async def test_non_streaming_records_the_masked_response_before_deferred_logging_fires(self, monkeypatch):
        from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText
        from litellm.types.utils import Choices, Message, ModelResponse

        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "lit-8325-call"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None
        logging_obj.model_call_details = {}
        recorded_at_enqueue: dict[str, object] = {}
        logging_obj.enqueue_deferred_logging = lambda: recorded_at_enqueue.update(logging_obj.model_call_details)

        processor = ProxyBaseLLMRequestProcessing(data={"model": "oa", "litellm_logging_obj": logging_obj})

        def mask(data, user_api_key_dict, response):
            response.choices[0].message.content = "Card: <CREDIT_CARD>"
            return response

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=mask)
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value=None)

        async def fake_route_request(**kwargs):
            async def call():
                return ModelResponse(
                    choices=[Choices(index=0, message=Message(content="Card: 4111 1111 1111 1111", role="assistant"))]
                )

            return call()

        monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)

        result = await processor.base_process_llm_request(
            request=Request(scope={"type": "http", "headers": []}),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            route_type="acompletion",
            proxy_logging_obj=proxy_logging_obj,
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=MagicMock(),
            is_streaming_request=False,
            skip_pre_call_logic=True,
        )

        assert result.choices[0].message.content == "Card: <CREDIT_CARD>"
        assert recorded_at_enqueue[SERVED_OUTPUT_TEXTS_KEY] == (ServedChoiceText("Card: <CREDIT_CARD>"),)


class TestStreamingResponseHeadersFollowFallback:
    """LIT-6767: the streaming branch has to publish the deployment that served the stream."""

    @staticmethod
    def _fallback_adopting_stream():
        class _Stream:
            def __init__(self) -> None:
                self._hidden_params = {
                    "model_id": "failed-deployment",
                    "api_base": "http://127.0.0.1:20769/v1",
                    "additional_headers": {"llm_provider-stale-marker": "failed-deployment"},
                }
                self.fallback_headers_adopted = False

            def adopt(self) -> None:
                self._hidden_params = {
                    "model_id": "served-deployment",
                    "api_base": "https://api.openai.com",
                    "additional_headers": {"llm_provider-x-request-id": "req-SERVED"},
                }
                self.fallback_headers_adopted = True

        return _Stream()

    @pytest.mark.asyncio
    async def test_streaming_headers_name_the_deployment_that_served(self, monkeypatch):
        """A pre-first-chunk fallback repoints the stream while the headers are still
        uncommitted, so the published headers must describe the fallback, not the attempt
        the Router picked first."""
        stream = self._fallback_adopting_stream()

        def select_data_generator(**kwargs):
            async def generator():
                stream.adopt()
                yield 'data: {"choices": [{"delta": {"content": "OK"}}]}\n\n'
                yield "data: [DONE]\n\n"

            return generator()

        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "lit-6767-call"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None

        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "oa-midfail", "stream": True, "litellm_logging_obj": logging_obj}
        )

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda data, user_api_key_dict, response: response
        )
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={"x-callback-header": "kept"})

        async def fake_route_request(**kwargs):
            async def call():
                return stream

            return call()

        monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)

        result = await processor.base_process_llm_request(
            request=Request(scope={"type": "http", "headers": []}),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            route_type="acompletion",
            proxy_logging_obj=proxy_logging_obj,
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=select_data_generator,
            is_streaming_request=True,
            skip_pre_call_logic=True,
        )

        assert isinstance(result, StreamingResponse)
        assert result.headers["x-litellm-model-id"] == "served-deployment"
        assert result.headers["x-litellm-model-api-base"] == "https://api.openai.com"
        assert result.headers["llm_provider-x-request-id"] == "req-SERVED"
        assert "llm_provider-stale-marker" not in result.headers
        assert result.headers["x-callback-header"] == "kept"

    @pytest.mark.asyncio
    async def test_streaming_block_headers_name_the_blocking_guardrail(self, monkeypatch):
        processor_data: dict[str, object] = {"model": "oa", "stream": True, "metadata": {}}

        def select_data_generator(**kwargs):
            async def generator():
                add_guardrail_to_applied_guardrails_header(processor_data, "stream-blocker")
                _, error_obj = sse_error_payload(HTTPException(status_code=400, detail="blocked"))
                for frame in _sse_error_frames(error_obj):
                    yield frame

            return generator()

        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "lit-7144-call"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None
        processor_data["litellm_logging_obj"] = logging_obj
        processor = ProxyBaseLLMRequestProcessing(data=processor_data)

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda data, user_api_key_dict, response: response
        )
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        async def fake_route_request(**kwargs):
            async def call():
                return SimpleNamespace(_hidden_params={}, fallback_headers_adopted=False)

            return call()

        monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)

        result = await processor.base_process_llm_request(
            request=Request(scope={"type": "http", "headers": []}),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            route_type="acompletion",
            proxy_logging_obj=proxy_logging_obj,
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=select_data_generator,
            is_streaming_request=True,
            skip_pre_call_logic=True,
        )

        assert isinstance(result, JSONResponse)
        assert result.status_code == 400
        assert result.headers["x-litellm-applied-guardrails"] == "stream-blocker"

    @pytest.mark.asyncio
    async def test_streaming_first_chunk_error_carries_the_call_id_when_opted_in(self, monkeypatch):
        """The opt-in reaches the streaming path through base_process_llm_request, so a stream
        that fails on its first chunk answers with the call id inside its JSON error body,
        byte-identical to the x-litellm-call-id header."""

        def select_data_generator(**kwargs):
            async def generator():
                yield 'data: {"error": {"code": 403, "message": "forbidden"}}\n\n'
                yield "data: [DONE]\n\n"

            return generator()

        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "lit-8302-call"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None
        processor = ProxyBaseLLMRequestProcessing(
            data={"model": "oa", "stream": True, "litellm_logging_obj": logging_obj}
        )

        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda data, user_api_key_dict, response: response
        )
        proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        async def fake_route_request(**kwargs):
            async def call():
                return SimpleNamespace(_hidden_params={}, fallback_headers_adopted=False)

            return call()

        monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)

        result = await processor.base_process_llm_request(
            request=Request(scope={"type": "http", "headers": []}),
            fastapi_response=Response(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            route_type="acompletion",
            proxy_logging_obj=proxy_logging_obj,
            general_settings={"include_call_id_in_error_body": True},
            proxy_config=MagicMock(spec=ProxyConfig),
            select_data_generator=select_data_generator,
            is_streaming_request=True,
            skip_pre_call_logic=True,
        )

        assert isinstance(result, JSONResponse)
        assert result.status_code == 403
        assert result.headers["x-litellm-call-id"] == "lit-8302-call"
        assert json.loads(result.body)["error"]["litellm_call_id"] == "lit-8302-call"


class _MessagesFallbackStream:
    def __init__(self) -> None:
        self.fallback_headers_adopted = False
        self._hidden_params: dict[str, object] = {
            "additional_headers": {
                "x-litellm-complexity-router-tier": "REASONING",
                "x-litellm-complexity-router-reasoning-effort": "xhigh",
            }
        }
        self._chunks = iter(
            (
                b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"OK"}}\n\n',
            )
        )

    def __aiter__(self) -> "_MessagesFallbackStream":
        return self

    async def __anext__(self) -> bytes:
        self._hidden_params = {
            "model_id": "fallback-deployment",
            "additional_headers": {"x-fallback-only": "yes"},
        }
        self.fallback_headers_adopted = True
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_messages_http_headers_refresh_after_lazy_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.caching.caching import DualCache

    stream = _MessagesFallbackStream()
    logging_obj = MagicMock()
    logging_obj.litellm_call_id = "messages-fallback-headers"
    logging_obj.defer_async_logging = False
    logging_obj._on_deferred_stream_complete = None
    logging_obj.cost_breakdown = None
    logging_obj.litellm_params = {}
    processor = ProxyBaseLLMRequestProcessing(
        data={"model": "auto-router", "stream": True, "litellm_logging_obj": logging_obj}
    )
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    monkeypatch.setattr(litellm, "callbacks", [])

    async def call() -> _MessagesFallbackStream:
        return stream

    async def fake_route_request(**_kwargs: object) -> object:
        return call()

    monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)
    response = await processor.base_process_llm_request(
        request=Request(scope={"type": "http", "headers": []}),
        fastapi_response=Response(),
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
        route_type="anthropic_messages",
        proxy_logging_obj=proxy_logging_obj,
        general_settings={},
        proxy_config=MagicMock(spec=ProxyConfig),
        is_streaming_request=True,
        skip_pre_call_logic=True,
    )

    assert isinstance(response, StreamingResponse)
    assert stream.fallback_headers_adopted is True
    assert response.headers["x-litellm-model-id"] == "fallback-deployment"
    assert response.headers["x-fallback-only"] == "yes"
    assert "x-litellm-complexity-router-tier" not in response.headers
    assert "x-litellm-complexity-router-reasoning-effort" not in response.headers


class TestPassthroughHeadersAcceptImmutableMappings:
    """LIT-6767: the streaming branch now hands the passthrough helpers an immutable mapping."""

    def test_merge_passthrough_streaming_headers_accepts_a_read_only_mapping(self):
        merged = ProxyBaseLLMRequestProcessing._merge_passthrough_streaming_headers(
            response_headers=httpx.Headers({"content-type": "text/event-stream", "transfer-encoding": "chunked"}),
            custom_headers=MappingProxyType({"x-litellm-model-id": "served-deployment"}),
        )

        assert merged["x-litellm-model-id"] == "served-deployment"
        assert merged["content-type"] == "text/event-stream"
        # the excluded hop-by-hop header is still dropped
        assert "transfer-encoding" not in merged


@pytest.mark.asyncio
async def test_handle_llm_api_exception_forwards_provider_headers_on_http_status_error():
    """The httpx.HTTPStatusError branch dropped the headers its sibling branches forward.

    A Bedrock passthrough failure reaches this branch, so the request id was gone
    before the client saw the response.
    """
    import httpx

    from litellm.proxy._types import UserAPIKeyAuth

    request = httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse")
    response = httpx.Response(
        status_code=500,
        headers={"x-amzn-RequestId": "req-passthrough-500"},
        content=b'{"message": "Amazon Bedrock is unable to process your request."}',
        request=request,
    )

    processor = ProxyBaseLLMRequestProcessing(data={})
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with pytest.raises(HTTPException) as exc_info:
        await processor._handle_llm_api_exception(
            e=httpx.HTTPStatusError("boom", request=request, response=response),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=proxy_logging_obj,
        )

    assert exc_info.value.headers is not None
    assert exc_info.value.headers["llm_provider-x-amzn-requestid"] == "req-passthrough-500"


@pytest.mark.asyncio
async def test_an_http_status_errors_body_reaches_the_client_without_internal_addresses():
    import httpx

    from litellm.proxy._types import UserAPIKeyAuth

    request: Final = httpx.Request("POST", "https://guardrail.example.com/v1/scan")
    response: Final = httpx.Response(
        status_code=503,
        content=b'{"vendor_error": "backend 10.9.8.7 down, see /srv/guard/app.py"}',
        request=request,
    )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with pytest.raises(HTTPException) as exc_info:
        await ProxyBaseLLMRequestProcessing(data={})._handle_llm_api_exception(
            e=httpx.HTTPStatusError("down", request=request, response=response),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=proxy_logging_obj,
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {"error": '{"vendor_error": "backend REDACTED down, see REDACTED"}'}


@pytest.mark.asyncio
async def test_a_hooks_credential_named_header_reaches_the_client_when_the_call_fails_with_an_http_status_error():
    import httpx
    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.proxy_server import otlp_http_exception_handler

    request: Final = httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse")
    response: Final = httpx.Response(status_code=503, content=b'{"message": "busy"}', request=request)
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={"x-api-key": "<HOOK_API_KEY>"})

    with pytest.raises(HTTPException) as exc_info:
        await ProxyBaseLLMRequestProcessing(data={})._handle_llm_api_exception(
            e=httpx.HTTPStatusError("busy", request=request, response=response),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>"),
            proxy_logging_obj=proxy_logging_obj,
        )
    answered: Final = await otlp_http_exception_handler(
        Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}), exc_info.value
    )

    assert answered is not None
    assert answered.status_code == 503
    assert answered.headers["x-api-key"] == "<HOOK_API_KEY>"


@pytest.mark.asyncio
async def test_handle_llm_api_exception_forwards_litellm_response_headers_when_response_is_synthetic():
    """Exception mapping hands the proxy a mapped error whose ``response`` is a synthetic empty
    ``httpx.Response`` and parks the provider's real headers on ``litellm_response_headers``.
    The client must still get the provider request id, as it does on a 200.
    """
    import httpx

    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    mapped = litellm.BadRequestError(
        message="OpenAIException - max_tokens is too large: 999999999.",
        model="gpt-4o-mini",
        llm_provider="openai",
    )
    mapped.litellm_response_headers = httpx.Headers({"x-request-id": "req_openai_400"})
    assert dict(mapped.response.headers) == {}

    processor = ProxyBaseLLMRequestProcessing(data={})
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with pytest.raises(ProxyException) as exc_info:
        await processor._handle_llm_api_exception(
            e=mapped,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=proxy_logging_obj,
        )

    assert exc_info.value.code == "400"
    assert "max_tokens is too large: 999999999." in exc_info.value.message
    assert exc_info.value.headers["llm_provider-x-request-id"] == "req_openai_400"


_UPSTREAM_REJECTION_BODY: Final = b'{"error":{"message":"upstream said no","type":"upstream_rejection"}}'


def _upstream_rejection_wire(content_encoding: Literal["gzip"] | None) -> tuple[bytes, dict[str, str]]:
    wire_body: Final = gzip.compress(_UPSTREAM_REJECTION_BODY) if content_encoding else _UPSTREAM_REJECTION_BODY
    return wire_body, {
        "x-request-id": "req_upstream",
        "x-upstream-trace": "trace-7",
        "content-type": "application/json",
        "content-length": str(len(wire_body)),
        **({"content-encoding": content_encoding} if content_encoding else {}),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "mapped_error"),
    (
        (400, litellm.BadRequestError),
        (429, litellm.RateLimitError),
        (503, litellm.ServiceUnavailableError),
    ),
)
@pytest.mark.parametrize("content_encoding", (None, "gzip"))
async def test_handle_llm_api_exception_forwards_exactly_the_upstream_headers_of_a_mapped_openai_error(
    status_code: int, mapped_error: type[Exception], content_encoding: Literal["gzip"] | None
) -> None:
    wire_body, upstream_headers = _upstream_rejection_wire(content_encoding)
    transport: Final = httpx.MockTransport(
        lambda _request: httpx.Response(status_code, content=wire_body, headers=upstream_headers)
    )
    with pytest.raises(mapped_error) as mapped:
        await litellm.acompletion(
            model="openai/gpt-5.6",
            messages=[{"role": "user", "content": "hi"}],
            num_retries=0,
            client=openai.AsyncOpenAI(
                api_key="transport-only",
                base_url="https://upstream.example/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=transport),
            ),
        )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with pytest.raises(ProxyException) as forwarded:
        await ProxyBaseLLMRequestProcessing(data={}).handle_llm_api_exception(
            e=mapped.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=proxy_logging_obj,
        )

    assert forwarded.value.code == str(status_code)
    assert "upstream said no" in forwarded.value.message
    assert {name: value for name, value in forwarded.value.headers.items() if name.startswith("llm_provider-")} == {
        f"llm_provider-{name}": value for name, value in upstream_headers.items()
    }


async def _call_the_shared_handler(route: Literal["responses", "chat", "anthropic"], client: AsyncHTTPHandler) -> None:
    match route:
        case "responses":
            await litellm.aresponses(
                model="openai/gpt-5.6",
                input="hi",
                api_key="transport-only",
                api_base="https://upstream.example/v1",
                client=client,
            )
        case "chat":
            await litellm.acompletion(
                model="groq/llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
                api_key="transport-only",
                max_retries=0,
                client=client,
            )
        case "anthropic":
            await litellm.acompletion(
                model="anthropic/claude-sonnet-4-5",
                messages=[{"role": "user", "content": "hi"}],
                api_key="transport-only",
                client=client,
            )


async def _rejected_through_the_shared_handler(
    route: Literal["responses", "chat", "anthropic"], transport: httpx.MockTransport
) -> Exception:
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=transport)
    with pytest.raises(litellm.RateLimitError) as mapped:
        await _call_the_shared_handler(route, client)
    return mapped.value


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ("responses", "chat", "anthropic"))
@pytest.mark.parametrize("content_encoding", (None, "gzip"))
async def test_proxy_forwards_the_same_headers_and_retry_after_when_the_error_exposes_the_provider_reply(
    route: Literal["responses", "chat", "anthropic"], content_encoding: Literal["gzip"] | None
) -> None:
    wire_body, wire_headers = _upstream_rejection_wire(content_encoding)
    upstream_headers: Final = {**wire_headers, "retry-after": "7"}
    mapped: Final = await _rejected_through_the_shared_handler(
        route, httpx.MockTransport(lambda _request: httpx.Response(429, content=wire_body, headers=upstream_headers))
    )
    with pytest.raises(ProxyException) as forwarded:
        await ProxyBaseLLMRequestProcessing(data={}).handle_llm_api_exception(
            e=mapped,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        )

    decoded_reply_headers: Final = {
        **{name: value for name, value in upstream_headers.items() if name != "content-encoding"},
        "content-length": str(len(_UPSTREAM_REJECTION_BODY)),
    }
    assert forwarded.value.code == "429"
    assert {name: value for name, value in forwarded.value.headers.items() if name.startswith("llm_provider-")} == {
        f"llm_provider-{name}": value for name, value in decoded_reply_headers.items()
    }
    assert _get_response_headers(mapped)["retry-after"] == "7"
    assert mapped.response.content == _UPSTREAM_REJECTION_BODY


@pytest.mark.asyncio
async def test_handle_llm_api_exception_logs_bug_report_for_unmapped_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.delenv(DISABLE_ENV_VAR, raising=False)
    processor = ProxyBaseLLMRequestProcessing(
        data={
            "proxy_server_request": {"url": "https://example.test/v1/chat/completions?debug=true"},
            "model": "acme-prod-gpt4",
            "custom_llm_provider": "openai",
            "stream": True,
        }
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        with pytest.raises(ProxyException):
            await processor._handle_llm_api_exception(
                e=RuntimeError("unmapped for user@example.com"),
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=proxy_logging_obj,
            )

    issue_url = next(word for word in caplog.text.split() if word.startswith(ISSUE_URL_BASE))
    assert "Endpoint / call: /v1/chat/completions" in unquote_plus(issue_url)
    assert "Provider: openai" in unquote_plus(issue_url)
    assert "Stream: true" in unquote_plus(issue_url)
    assert "acme-prod-gpt4" not in unquote_plus(issue_url)
    assert "user@example.com" not in unquote_plus(issue_url)


@pytest.mark.asyncio
async def test_handle_llm_api_exception_bug_report_drops_unknown_route(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.delenv(DISABLE_ENV_VAR, raising=False)
    processor = ProxyBaseLLMRequestProcessing(
        data={"proxy_server_request": {"url": "https://example.test/v1/files/file-customer-123/content"}}
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        with pytest.raises(ProxyException):
            await processor._handle_llm_api_exception(
                e=RuntimeError("unmapped"),
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=proxy_logging_obj,
            )

    issue_url = next(word for word in caplog.text.split() if word.startswith(ISSUE_URL_BASE))
    assert "Endpoint / call: unknown" in unquote_plus(issue_url)
    assert "file-customer-123" not in unquote_plus(issue_url)


@pytest.mark.asyncio
async def test_handle_llm_api_exception_skips_bug_report_for_provider_status(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.delenv(DISABLE_ENV_VAR, raising=False)

    class ProviderRateLimitError(Exception):
        def __init__(self, message: str):
            super().__init__(message)
            self.status_code = 429

    processor = ProxyBaseLLMRequestProcessing(data={})
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        with pytest.raises(ProxyException):
            await processor._handle_llm_api_exception(
                e=ProviderRateLimitError("rate limited"),
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                proxy_logging_obj=proxy_logging_obj,
            )

    assert ISSUE_URL_BASE not in caplog.text


class TestBackgroundResponseRetrievalGovernance:
    """LIT-7175: retrieving a background Response attaches the model's post_call policy pipelines."""

    GOVERNED_MODEL_GROUP = "gpt-5.4-mini"
    GOVERNED_MODEL_ID = "deployment-governed"

    @pytest.fixture
    def policy_engine(self) -> Iterator[None]:
        from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry

        get_policy_registry().load_policies(
            {
                "response-governance": {
                    "guardrails": {"add": ["output-word-filter"]},
                    "pipeline": {
                        "mode": "post_call",
                        "steps": [{"guardrail": "output-word-filter", "on_pass": "allow", "on_fail": "block"}],
                    },
                }
            }
        )
        get_attachment_registry().load_attachments(
            [{"policy": "response-governance", "models": [self.GOVERNED_MODEL_GROUP]}]
        )
        yield
        get_policy_registry().clear()
        get_attachment_registry().clear()

    def _router(self) -> MagicMock:
        from litellm.types.router import Deployment, LiteLLM_Params

        router = route_entry_points_to_stubs(MagicMock())
        router.get_deployment.side_effect = lambda model_id: (
            Deployment(
                model_name=self.GOVERNED_MODEL_GROUP,
                litellm_params=LiteLLM_Params(model=f"openai/{self.GOVERNED_MODEL_GROUP}"),
                model_info={"id": model_id},
            )
            if model_id == self.GOVERNED_MODEL_ID
            else None
        )
        return router

    async def _pre_call(self, route_type: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        from litellm.responses.utils import ResponsesAPIRequestUtils

        client_facing_response_id = "resp_opaque-client-facing-id"
        encoded_response_id = ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id=self.GOVERNED_MODEL_ID, response_id="resp_upstream"
        )
        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"response_id": client_facing_response_id, "litellm_metadata": {}}
        )
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def passthrough_add_litellm_data_to_request(
            data: dict[str, object], **kwargs: object
        ) -> dict[str, object]:
            return data

        async def decrypting_pre_call_hook(
            user_api_key_dict: ProxyUserAPIKeyAuth,
            data: dict[str, object],
            call_type: str,
            guardrails_only: bool = False,
            skip_guardrails: bool = False,
        ) -> dict[str, object]:
            if data.get("response_id") == client_facing_response_id:
                data["response_id"] = encoded_response_id
            return data

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            passthrough_add_litellm_data_to_request,
        )
        proxy_logging_obj = MagicMock(spec=ProxyLogging)
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=decrypting_pre_call_hook)
        proxy_config = MagicMock(spec=ProxyConfig)
        proxy_config._get_hierarchical_router_settings = AsyncMock(return_value=None)
        returned_data, _ = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings={},
            user_api_key_dict=ProxyUserAPIKeyAuth(),
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type=route_type,
            llm_router=self._router(),
        )
        return returned_data

    @pytest.mark.asyncio
    async def test_retrieving_a_background_response_attaches_its_model_post_call_pipeline(
        self, policy_engine: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = await self._pre_call("aget_responses", monkeypatch)

        assert data["response_id"].startswith("resp_bGl0ZWxsbTpjdXN0b21f")
        pipelines = data["litellm_metadata"]["_guardrail_pipelines"]
        assert [(policy_name, [step.guardrail for step in pipeline.steps]) for policy_name, pipeline in pipelines] == [
            ("response-governance", ["output-word-filter"])
        ]
        assert data["litellm_metadata"]["applied_policies"] == ["response-governance"]
        assert data["model"] is None

    @pytest.mark.asyncio
    async def test_submitting_a_response_does_not_attach_pipelines_from_its_response_id(
        self, policy_engine: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = await self._pre_call("aresponses", monkeypatch)

        assert "_guardrail_pipelines" not in data["litellm_metadata"]
        assert "applied_policies" not in data["litellm_metadata"]


class TestErrorLogCarriesCallId:
    """Regression for LIT-5856 / #37532: the ERROR line emitted for a failed LLM
    request must carry the litellm_call_id the client got back in the
    x-litellm-call-id response header, so a logged exception can be tied to a
    specific request."""

    async def _invoke(self, data: dict[str, object]) -> None:
        from litellm._logging import verbose_proxy_logger

        processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        proxy_logging_obj: Final = MagicMock()
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        verbose_proxy_logger.propagate = True
        try:
            with pytest.raises(ProxyException):
                await processor._handle_llm_api_exception(
                    e=ValueError("upstream blew up"),
                    user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
                    proxy_logging_obj=proxy_logging_obj,
                )
        finally:
            verbose_proxy_logger.propagate = False

    @staticmethod
    def _error_record(caplog: pytest.LogCaptureFixture):
        return next(r for r in caplog.records if "_handle_llm_api_exception(): Exception occured" in r.getMessage())

    async def test_call_id_from_logging_obj_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        call_id: Final = str(uuid.uuid4())
        logging_obj: Final = MagicMock()
        logging_obj.litellm_call_id = call_id
        with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
            await self._invoke({"litellm_logging_obj": logging_obj, "litellm_call_id": "stale-id"})

        record: Final = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    async def test_call_id_falls_back_to_request_data(self, caplog: pytest.LogCaptureFixture) -> None:
        call_id: Final = str(uuid.uuid4())
        with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
            await self._invoke({"litellm_call_id": call_id})

        record: Final = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    async def test_call_id_falls_back_when_logging_obj_has_none(self, caplog: pytest.LogCaptureFixture) -> None:
        call_id: Final = str(uuid.uuid4())
        logging_obj: Final = MagicMock()
        logging_obj.litellm_call_id = None
        with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
            await self._invoke({"litellm_logging_obj": logging_obj, "litellm_call_id": call_id})

        record: Final = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    def test_client_disconnect_log_carries_call_id(self, caplog: pytest.LogCaptureFixture) -> None:
        from litellm._logging import verbose_proxy_logger
        from litellm.proxy.common_request_processing import (
            _CLIENT_DISCONNECT_DETAIL,
            log_llm_api_exception,
        )

        call_id: Final = str(uuid.uuid4())
        verbose_proxy_logger.propagate = True
        try:
            with caplog.at_level("INFO", logger="LiteLLM Proxy"):
                log_llm_api_exception(
                    HTTPException(status_code=499, detail=_CLIENT_DISCONNECT_DETAIL),
                    call_id,
                )
        finally:
            verbose_proxy_logger.propagate = False

        record: Final = caplog.records[-1]
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()


class TestAnthropicMessagesStreamErrorFrame:
    """A ``/v1/messages`` stream that fails after the headers are out has to say so with an
    ``event: error`` frame. Anthropic clients pick events by name, so a bare ``data:`` line is
    skipped and the request looks like it ended with nothing in it"""

    @staticmethod
    def _sse_generator_failing_with(failure: Exception) -> AsyncGenerator[str, None]:
        class FailingUpstream:
            def __aiter__(self) -> "FailingUpstream":
                return self

            async def __anext__(self) -> object:
                raise failure

        ProxyLogging._callback_capabilities_cache.clear()
        return ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=FailingUpstream(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "claude-sonnet-4-5"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
        )

    @pytest.mark.parametrize(
        "status_code, expected_error_type",
        [
            (429, "rate_limit_error"),
            (529, "overloaded_error"),
            (413, "request_too_large"),
            (500, "api_error"),
            (502, "api_error"),
            (400, "invalid_request_error"),
        ],
    )
    async def test_mid_stream_failure_arrives_as_an_anthropic_error_event(
        self, status_code: int, expected_error_type: str
    ) -> None:
        class UpstreamFailure(Exception):
            def __init__(self) -> None:
                super().__init__("upstream stopped sending")
                self.status_code: Final = status_code

        frames: Final = [frame async for frame in self._sse_generator_failing_with(UpstreamFailure())]

        assert len(frames) == 1
        event_line, data_line, first_blank, second_blank = frames[0].split("\n")
        assert isinstance(frames[0], AnthropicErrorSseFrame)
        assert frames[0].status_code == status_code
        assert event_line == "event: error"
        assert (first_blank, second_blank) == ("", "")
        payload: Final = json.loads(data_line.removeprefix("data: "))
        assert payload["type"] == "error"
        assert payload["error"]["type"] == expected_error_type
        assert "upstream stopped sending" in payload["error"]["message"]

    async def test_mid_stream_failure_relays_redacted_provider_fields(self) -> None:
        failure: Final = litellm.BadRequestError(
            message="rejected",
            model="claude-sonnet-4-5",
            llm_provider="hosted_vllm",
            body={"message": "rejected", "request_id": "req-kept", "api_key": "opaque-upstream-credential"},
        )

        frames: Final = [frame async for frame in self._sse_generator_failing_with(failure)]

        assert len(frames) == 1
        payload: Final = json.loads(frames[0].split("data: ", 1)[1])
        assert payload["error"]["provider_specific_fields"]["request_id"] == "req-kept"
        assert "opaque-upstream-credential" not in frames[0]

    def test_late_failure_relays_redacted_provider_fields(self) -> None:
        failure: Final = litellm.BadRequestError(
            message="rejected",
            model="claude-sonnet-4-5",
            llm_provider="hosted_vllm",
            body={"message": "rejected", "request_id": "req-kept", "api_key": "opaque-upstream-credential"},
        )

        frames: Final = ANTHROPIC_LATE_SSE_FRAMING.failure(failure)

        assert len(frames) == 1
        payload: Final = json.loads(frames[0].split("data: ", 1)[1])
        assert payload["error"]["provider_specific_fields"]["request_id"] == "req-kept"
        assert "opaque-upstream-credential" not in frames[0]

    _CONTENT_DELTA_FRAME: Final = (
        b"event: content_block_delta\n"
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1\\n2\\n3"}}\n\n'
    )
    _TORN_DATA_LINE: Final = (
        b"event: content_block_delta\n"
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"4'
    )
    _PING: Final = ANTHROPIC_PING_SSE_CHUNK.encode()

    @staticmethod
    def _upstream_failure(status_code: int) -> Exception:
        class UpstreamFailure(Exception):
            def __init__(self) -> None:
                super().__init__("upstream stopped sending")
                self.status_code: Final = status_code

        return UpstreamFailure()

    @staticmethod
    def _sse_generator_cut_after(relayed: Sequence[bytes], failure: Exception) -> AsyncGenerator[str, None]:
        class CutUpstream:
            def __init__(self) -> None:
                self._remaining: Final = iter(relayed)

            def __aiter__(self) -> "CutUpstream":
                return self

            async def __anext__(self) -> object:
                chunk: Final = next(self._remaining, None)
                if chunk is None:
                    raise failure
                return chunk

        ProxyLogging._callback_capabilities_cache.clear()
        return ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=CutUpstream(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "claude-sonnet-4-5"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
        )

    @staticmethod
    def _as_bytes(chunk: object) -> bytes:
        if isinstance(chunk, bytes):
            return chunk
        assert isinstance(chunk, str)
        return chunk.encode()

    async def _wire_bytes(self, relayed: Sequence[bytes]) -> bytes:
        stream: Final = self._sse_generator_cut_after(relayed, self._upstream_failure(500))
        return b"".join([self._as_bytes(chunk) async for chunk in stream])

    @staticmethod
    def _error_frame_after(wire: bytes, relayed: bytes) -> bytes:
        assert wire.startswith(relayed), f"the wire did not open with {relayed!r}: {wire!r}"
        return wire.removeprefix(relayed)

    @staticmethod
    def _assert_error_frame(frame: bytes) -> None:
        event_line, data_line, first_blank, second_blank = frame.split(b"\n")
        assert event_line == b"event: error"
        assert (first_blank, second_blank) == (b"", b"")
        payload: Final = json.loads(data_line.removeprefix(b"data: "))
        assert payload["type"] == "error"
        assert "upstream stopped sending" in payload["error"]["message"]

    @pytest.mark.parametrize(
        "torn, seal",
        [
            (_TORN_DATA_LINE, b"\n" + _PING),
            (b"event: content_bl", b"\n" + _PING),
            (b"event: content_block_delta\n", _PING),
            (b'event: content_block_delta\r\ndata: {"type":"content_block_delta"}\r\n', _PING),
        ],
        ids=["mid_data_line", "mid_event_line", "after_a_complete_line", "after_a_crlf_line"],
    )
    async def test_a_frame_the_upstream_tore_is_closed_as_a_ping_before_the_error_event(
        self, torn: bytes, seal: bytes
    ) -> None:
        wire: Final = await self._wire_bytes((self._CONTENT_DELTA_FRAME, torn))

        self._assert_error_frame(self._error_frame_after(wire, self._CONTENT_DELTA_FRAME + torn + seal))

    async def test_a_cut_at_a_frame_boundary_gets_the_error_event_alone(self) -> None:
        wire: Final = await self._wire_bytes((self._CONTENT_DELTA_FRAME,))

        self._assert_error_frame(self._error_frame_after(wire, self._CONTENT_DELTA_FRAME))

    async def test_a_torn_frame_still_raises_the_error_in_the_anthropic_sdk(self) -> None:
        wire: Final = await self._wire_bytes((self._CONTENT_DELTA_FRAME, self._TORN_DATA_LINE))

        def serve(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

        client: Final = anthropic.Anthropic(
            api_key="sk-test",
            base_url="http://proxy.test",
            http_client=httpx.Client(transport=httpx.MockTransport(serve)),
            max_retries=0,
        )
        with pytest.raises(anthropic.APIStatusError) as raised:
            for _ in client.messages.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "count"}], stream=True
            ):
                pass
        body: Final = raised.value.body
        assert isinstance(body, dict)
        assert body["type"] == "error"
        assert "upstream stopped sending" in body["error"]["message"]

    async def test_a_failure_before_the_first_byte_answers_with_its_status_as_json(self) -> None:
        response: Final = await create_response(
            self._sse_generator_failing_with(self._upstream_failure(502)), "text/event-stream", {}
        )

        assert isinstance(response, JSONResponse)
        assert response.status_code == 502
        body: Final = json.loads(response.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert "upstream stopped sending" in body["error"]["message"]

    async def test_a_failure_before_the_first_byte_raises_with_its_status_in_the_anthropic_sdk(self) -> None:
        response: Final = await create_response(
            self._sse_generator_failing_with(self._upstream_failure(502)), "text/event-stream", {}
        )
        assert isinstance(response, JSONResponse)

        def serve(request: httpx.Request) -> httpx.Response:
            return httpx.Response(response.status_code, headers=dict(response.headers), content=response.body)

        client: Final = anthropic.Anthropic(
            api_key="sk-test",
            base_url="http://proxy.test",
            http_client=httpx.Client(transport=httpx.MockTransport(serve)),
            max_retries=0,
        )
        with pytest.raises(anthropic.APIStatusError) as raised:
            client.messages.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "count"}], stream=True
            )
        assert raised.value.status_code == 502
        body: Final = raised.value.body
        assert isinstance(body, dict)
        assert body["type"] == "error"
        assert "upstream stopped sending" in body["error"]["message"]

    _MESSAGE_STOP_FRAME: Final = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    _POLICY_REFUSAL: Final = "Violated content safety policy"

    @pytest.mark.parametrize(
        "relayed",
        [(_CONTENT_DELTA_FRAME,), (_CONTENT_DELTA_FRAME, _MESSAGE_STOP_FRAME)],
        ids=["mid_stream", "after_the_last_chunk"],
    )
    async def test_a_refusal_raised_after_output_reaches_the_anthropic_sdk_as_an_error_event(
        self, relayed: tuple[bytes, ...]
    ) -> None:
        refusal: Final = HTTPException(status_code=400, detail={"error": self._POLICY_REFUSAL})
        stream: Final = self._sse_generator_cut_after(relayed, refusal)
        wire: Final = b"".join([self._as_bytes(chunk) async for chunk in stream])

        event_line, data_line, *_ = self._error_frame_after(wire, b"".join(relayed)).split(b"\n")
        assert event_line == b"event: error"
        frame_error: Final = json.loads(data_line.removeprefix(b"data: "))["error"]
        assert (frame_error["type"], frame_error["message"]) == ("invalid_request_error", self._POLICY_REFUSAL)

        def serve(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

        client: Final = anthropic.Anthropic(
            api_key="sk-test",
            base_url="http://proxy.test",
            http_client=httpx.Client(transport=httpx.MockTransport(serve)),
            max_retries=0,
        )
        with pytest.raises(anthropic.APIStatusError) as raised:
            for _ in client.messages.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "count"}], stream=True
            ):
                pass
        body: Final = raised.value.body
        assert isinstance(body, dict)
        assert body["error"]["message"] == self._POLICY_REFUSAL

    async def _anthropic_sdk_error_for(self, response: StreamingResponse | JSONResponse) -> anthropic.APIStatusError:
        wire: Final = (
            response.body
            if isinstance(response, JSONResponse)
            else b"".join([self._as_bytes(chunk) async for chunk in response.body_iterator])
        )

        def serve(request: httpx.Request) -> httpx.Response:
            return httpx.Response(response.status_code, headers=dict(response.headers), content=wire)

        client: Final = anthropic.Anthropic(
            api_key="sk-test",
            base_url="http://proxy.test",
            http_client=httpx.Client(transport=httpx.MockTransport(serve)),
            max_retries=0,
        )
        with pytest.raises(anthropic.APIStatusError) as raised:
            for _ in client.messages.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "count"}], stream=True
            ):
                pass
        return raised.value

    def _assert_refusal_event(self, error: anthropic.APIStatusError) -> None:
        body: Final = error.body
        assert isinstance(body, dict)
        assert body["type"] == "error"
        assert (body["error"]["type"], body["error"]["message"]) == ("invalid_request_error", self._POLICY_REFUSAL)

    async def test_a_refusal_raised_before_anything_is_sent_answers_with_its_status(self) -> None:
        refusal: Final = HTTPException(status_code=400, detail={"error": self._POLICY_REFUSAL})
        response: Final = await create_response(
            self._sse_generator_cut_after((), refusal), "text/event-stream", {}
        )

        error: Final = await self._anthropic_sdk_error_for(response)

        assert error.status_code == 400
        assert self._POLICY_REFUSAL in str(error)

    async def test_a_refusal_raised_after_an_upstream_keepalive_ping_reaches_the_anthropic_sdk_as_an_error_event(
        self,
    ) -> None:
        refusal: Final = HTTPException(status_code=400, detail={"error": self._POLICY_REFUSAL})
        response: Final = await create_response(
            self._sse_generator_cut_after((self._PING,), refusal), "text/event-stream", {}
        )

        self._assert_refusal_event(await self._anthropic_sdk_error_for(response))

    async def test_a_refusal_raised_after_the_proxy_keepalive_ping_reaches_the_anthropic_sdk_as_an_error_event(
        self,
    ) -> None:
        refusal: Final = HTTPException(status_code=400, detail={"error": self._POLICY_REFUSAL})
        released: Final = asyncio.Event()

        class HeldThenRefused:
            def __aiter__(self) -> "HeldThenRefused":
                return self

            async def __anext__(self) -> object:
                await released.wait()
                raise refusal

        ProxyLogging._callback_capabilities_cache.clear()
        stream: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=HeldThenRefused(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "claude-sonnet-4-5"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=MagicMock()),
            keepalive_ping_interval_seconds=0.01,
        )
        response: Final = await create_response(stream, "text/event-stream", {})
        released.set()

        self._assert_refusal_event(await self._anthropic_sdk_error_for(response))


class TestStreamingContainerOwnershipRecordedBeforeDone:
    """Regression for LIT-8612: the OpenAI SDK closes the connection at
    ``data: [DONE]`` and starlette cancels the body task, so an ownership row
    written after the SSE generator is exhausted never lands. The row must be
    written before the chunk carrying ``response.completed`` is handed to the
    client."""

    CHUNKS: Final = (
        'data: {"type":"response.created"}\n\n',
        'data: {"type":"response.output_text.delta"}\n\n',
        'data: {"type":"response.completed"}\n\n',
        "data: [DONE]\n\n",
    )
    TERMINAL_INDEX: Final = 2

    @staticmethod
    def _completed_event() -> SimpleNamespace:
        return SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                id="resp_lit8612",
                output=[SimpleNamespace(type="code_interpreter_call", container_id="cntr_lit8612")],
            ),
        )

    async def _sse(self, stream: SimpleNamespace, populate_at: int) -> AsyncGenerator[str, None]:
        for index, chunk in enumerate(self.CHUNKS):
            if index == populate_at:
                stream.completed_response = self._completed_event()
            yield chunk
        if populate_at == len(self.CHUNKS):
            stream.completed_response = self._completed_event()

    async def _await_counts_per_chunk(self, populate_at: int) -> tuple[tuple[tuple[str, int], ...], AsyncMock]:
        stream: Final = SimpleNamespace(completed_response=None, _hidden_params={"custom_llm_provider": "azure"})
        recorder: Final = AsyncMock(return_value=None)
        with patch(
            "litellm.proxy.container_endpoints.ownership.record_container_owners_from_responses_response", recorder
        ):
            wrapped: Final = ProxyBaseLLMRequestProcessing._wrap_responses_stream_for_container_ownership(
                original_stream_response=stream,
                wrapped_generator=self._sse(stream, populate_at),
                user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", team_id="team-1"),
            )
            observed: Final = tuple([(chunk, recorder.await_count) async for chunk in wrapped])
        return observed, recorder

    async def test_row_is_written_before_the_terminal_chunk_reaches_the_client(self) -> None:
        observed, recorder = await self._await_counts_per_chunk(populate_at=self.TERMINAL_INDEX)

        assert tuple(chunk for chunk, _ in observed) == self.CHUNKS
        assert tuple(count for _, count in observed) == (0, 0, 1, 1)
        recorder.assert_awaited_once()
        assert recorder.await_args.kwargs["response"].output[0].container_id == "cntr_lit8612"
        assert recorder.await_args.kwargs["user_api_key_dict"].team_id == "team-1"

    async def test_row_is_still_written_when_the_iterator_completes_only_at_exhaustion(self) -> None:
        observed, recorder = await self._await_counts_per_chunk(populate_at=len(self.CHUNKS))

        assert tuple(chunk for chunk, _ in observed) == self.CHUNKS
        assert tuple(count for _, count in observed) == (0, 0, 0, 0)
        recorder.assert_awaited_once()


class TestResponseCostFromLoggingObjForBridgedMessages:
    """A /v1/messages request answered through the chat bridge arrives here as an Anthropic body whose
    usage has no reasoning field, while the cost it recomputes must still price the reasoning tokens
    the provider reported (LIT-9666)."""

    @staticmethod
    def _logging_obj(model: str):
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj = Logging(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="anthropic_messages",
            start_time=datetime.datetime.now(),
            litellm_call_id="lit-9666",
            function_id="lit-9666",
        )
        logging_obj.optional_params = {}
        return logging_obj

    def test_recomputed_cost_prices_the_reasoning_tokens_of_the_bridged_chat_completion(self):
        from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
        from litellm.types.utils import CompletionTokensDetailsWrapper, ModelResponse, Usage

        model = "dashscope/qwen-turbo"
        pricing = litellm.get_model_info(model)
        input_rate = pricing["input_cost_per_token"]
        output_rate = pricing["output_cost_per_token"]
        reasoning_rate = pricing["output_cost_per_reasoning_token"]
        assert input_rate is not None and output_rate is not None and reasoning_rate is not None
        assert reasoning_rate != output_rate
        chat_completion = ModelResponse(
            id="chatcmpl-upstream",
            model="qwen-turbo",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
            usage=Usage(
                prompt_tokens=1240,
                completion_tokens=4040,
                total_tokens=5280,
                completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=3480),
            ),
        )
        served = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response=chat_completion)
        assert served is not None and "reasoning" not in json.dumps(served["usage"])
        logging_obj = self._logging_obj(model)
        logging_obj.record_bridged_model_response(chat_completion)

        cost = ProxyBaseLLMRequestProcessing._response_cost_from_logging_obj(
            response=dict(served), logging_obj=logging_obj
        )

        expected_reasoning = 3480 * reasoning_rate
        expected_output = expected_reasoning + (4040 - 3480) * output_rate
        assert cost == pytest.approx(1240 * input_rate + expected_output)
        assert logging_obj.cost_breakdown is not None
        assert logging_obj.cost_breakdown["output_cost"] == pytest.approx(expected_output)
        assert logging_obj.cost_breakdown["reasoning_cost"] == pytest.approx(expected_reasoning)


class TestResponseCostFromLoggingObjForCacheHits:
    BODY: Final = MappingProxyType(
        {
            "id": "msg_cached",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "cached answer"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1200, "output_tokens": 400},
        }
    )

    @staticmethod
    def _logging_obj():
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj: Final = Logging(
            model="claude-haiku-5-5",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="anthropic_messages",
            start_time=datetime.datetime.now(),
            litellm_call_id=str(uuid.uuid4()),
            function_id="cache-hit-header",
        )
        logging_obj.optional_params = {}
        return logging_obj

    def test_a_v1_messages_cache_hit_costs_nothing_though_its_usage_prices_as_a_fresh_call(self):
        fresh_cost: Final = ProxyBaseLLMRequestProcessing._response_cost_from_logging_obj(
            response=dict(self.BODY), logging_obj=self._logging_obj()
        )
        hit: Final = self._logging_obj()
        hit.caching_details = {"cache_hit": True, "cache_duration_ms": 2.0}

        hit_cost: Final = ProxyBaseLLMRequestProcessing._response_cost_from_logging_obj(
            response=dict(self.BODY), logging_obj=hit
        )

        assert fresh_cost is not None and fresh_cost > 0
        assert hit_cost == 0.0




    def test_a_fresh_zero_cost_v1_messages_call_still_sends_no_cost_header(self):
        logging_obj: Final = self._logging_obj()
        logging_obj.model_call_details["response_cost"] = 0.0

        cost: Final = ProxyBaseLLMRequestProcessing._response_cost_from_logging_obj(
            response=dict(self.BODY), logging_obj=logging_obj
        )

        assert cost == ""


_CONFIRMED_HIT: Final = CachingDetails(cache_hit=True, cache_duration_ms=1.0)


@pytest.mark.parametrize(
    ("response_cache_key", "call_type", "caching_details", "preset_cache_key", "expected"),
    [
        ("from-response", "anthropic_messages", _CONFIRMED_HIT, "looked-up", "from-response"),
        ("", "anthropic_messages", _CONFIRMED_HIT, "looked-up", "looked-up"),
        ("", "aanthropic_messages", _CONFIRMED_HIT, "looked-up", "looked-up"),
        ("", "anthropic_messages", None, "looked-up", ""),
        ("", "anthropic_messages", CachingDetails(cache_hit=False, cache_duration_ms=1.0), "looked-up", ""),
        ("", "anthropic_messages", _CONFIRMED_HIT, None, ""),
        ("", "anthropic_messages", _CONFIRMED_HIT, 42, ""),
        ("", "acompletion", _CONFIRMED_HIT, "looked-up", ""),
        ("", "aresponses", _CONFIRMED_HIT, "looked-up", ""),
    ],
    ids=[
        "response_key_wins",
        "messages_hit",
        "async_messages_hit",
        "no_cache_lookup",
        "cache_miss",
        "no_recorded_key",
        "non_string_recorded_key",
        "chat_completions_unchanged",
        "responses_unchanged",
    ],
)
def test_messages_cache_key_header_falls_back_to_the_key_a_confirmed_hit_looked_up(
    response_cache_key: str,
    call_type: str,
    caching_details: CachingDetails | None,
    preset_cache_key: object,
    expected: str,
) -> None:
    logging_obj: Final = Logging(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="cache-key-header",
        function_id="cache-key-header",
    )
    logging_obj.caching_details = caching_details
    logging_obj.litellm_params = {"preset_cache_key": preset_cache_key}

    assert _anthropic_messages_cache_key_header(response_cache_key, logging_obj) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["messages", "openai"])
@pytest.mark.parametrize("keepalive", ["disabled", "fast", "pinged"])
async def test_completed_synthetic_stream_reuses_capacity_without_freeing_another_request(
    surface: Literal["messages", "openai"],
    keepalive: Literal["disabled", "fast", "pinged"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
        FakeAnthropicMessagesStreamIterator,
    )
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.sse_keepalive import SSE_COMMENT_PING_BYTES
    from litellm.proxy.utils import InternalUsageCache, hash_token
    from litellm.redis.stores.rate_limits import RateLimitScope
    from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
    from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

    def clock() -> datetime.datetime:
        return datetime.datetime(2026, 1, 1)

    cache: Final = DualCache()
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(cache), time_provider=clock)
    logger: Final = ProxyLogging(user_api_key_cache=cache)
    logger.proxy_hook_mapping["parallel_request_limiter"] = limiter
    auth: Final = ProxyUserAPIKeyAuth(api_key=hash_token("sk-synthetic-stream"), max_parallel_requests=2)
    gauge: Final = RateLimitScope("api_key", auth.api_key).gauge
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logger)

    async def admit(call_id: str) -> None:
        await limiter.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={"model": "test-model", "litellm_call_id": call_id},
            call_type="anthropic_messages",
        )

    async def request(call_id: str) -> None:
        upstream_answers: Final = asyncio.Event()
        if keepalive != "pinged":
            upstream_answers.set()

        async def produce() -> StreamingResponse:
            await admit(call_id)
            with pytest.raises(HTTPException) as rejected:
                await contextvars.Context().run(asyncio.create_task, admit("overlapping"))
            assert rejected.value.status_code == 429
            await upstream_answers.wait()
            body: Final = AnthropicMessagesResponse(
                id=call_id,
                type="message",
                role="assistant",
                model="test-model",
                content=[{"type": "text", "text": "Search completed"}],
                stop_reason="end_turn",
                stop_sequence=None,
                usage={"input_tokens": 0, "output_tokens": 0},
            )
            source: Final = FakeAnthropicMessagesStreamIterator(body)
            data: Final = {"model": "test-model", "litellm_call_id": call_id}
            stream: Final = (
                ProxyBaseLLMRequestProcessing.async_sse_data_generator(source, auth, data, logger)
                if surface == "messages"
                else proxy_server.async_data_generator(source, auth, data)
            )
            return StreamingResponse(stream)

        response: Final = await open_sse_before_first_byte(
            produce(), None if keepalive == "disabled" else 0.001 if keepalive == "pinged" else 60.0
        )
        first: Final = await anext(response.body_iterator)
        if keepalive == "pinged":
            assert first == SSE_COMMENT_PING_BYTES
            upstream_answers.set()
        frames: Final = (first, *tuple([frame async for frame in response.body_iterator]))
        wire: Final = b"".join(frame.encode() if isinstance(frame, str) else frame for frame in frames)
        assert b'"type": "message_stop"' in wire

    await contextvars.Context().run(asyncio.create_task, admit("still-streaming"))
    for index in range(4):
        await contextvars.Context().run(asyncio.create_task, request(f"completed-{index}"))
        occupied: Final = limiter.rate_limits.local((gauge,))[0]
        assert isinstance(occupied, dict) and len(occupied) == 1, occupied


@pytest.mark.asyncio
async def test_completed_stream_cleanup_does_not_release_an_unowned_legacy_slot() -> None:
    from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
    from litellm.proxy.utils import InternalUsageCache, hash_token

    def clock() -> datetime.datetime:
        return datetime.datetime(2026, 1, 1)

    cache: Final = DualCache()
    limiter: Final = PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache), clock=clock)
    logger: Final = ProxyLogging(user_api_key_cache=cache)
    logger.proxy_hook_mapping["parallel_request_limiter"] = limiter
    auth: Final = ProxyUserAPIKeyAuth(api_key=hash_token("sk-legacy-stream"), max_parallel_requests=1)
    await limiter.async_pre_call_hook(auth, cache, {}, "acompletion")

    await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
        request=None,
        request_data={},
        response=None,
        stream_completed=True,
        user_api_key_dict=auth,
        proxy_logging_obj=logger,
    )

    with pytest.raises(HTTPException) as rejected:
        await limiter.async_pre_call_hook(auth, cache, {}, "acompletion")
    assert rejected.value.status_code == 429


def test_maybe_get_model_id_reads_the_chat_metadata_the_router_updated_in_place():
    processing_obj: Final = ProxyBaseLLMRequestProcessing(data={"metadata": {"model_info": {"id": "declared-text"}}})

    assert processing_obj.maybe_get_model_id(None) == "declared-text"


def test_maybe_get_model_id_prefers_litellm_metadata_over_caller_metadata_without_a_deployment():
    processing_obj: Final = ProxyBaseLLMRequestProcessing(
        data={
            "metadata": {"trace_id": "t-1"},
            "litellm_metadata": {"model_info": {"id": "vision"}},
        }
    )

    assert processing_obj.maybe_get_model_id(None) == "vision"


def test_maybe_get_model_id_returns_none_before_the_router_picked_a_deployment():
    assert ProxyBaseLLMRequestProcessing(data={"metadata": {}}).maybe_get_model_id(None) is None


_DOWNSTREAM_GUARDRAIL_FIELDS: Final = MappingProxyType(
    {"guardrail_name": "block-secret-project", "guardrail_mode": "pre_call", "pattern": "secret_project_codename"}
)


def _downstream_proxy_rejection(
    route: str, call: Callable[[], object], fields: Mapping[str, object] = _DOWNSTREAM_GUARDRAIL_FIELDS
) -> Exception:
    body: Final = {
        "error": {
            "message": "Content blocked: secret_project_codename pattern detected",
            "type": "invalid_request_error",
            "param": None,
            "code": "400",
            "provider_specific_fields": dict(fields),
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://downstream-proxy.example.com/{route}").mock(return_value=httpx.Response(400, json=body))
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    return caught.value


_DOWNSTREAM: Final = MappingProxyType(
    {"api_base": "https://downstream-proxy.example.com/", "api_key": "sk-downstream-key"}
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    ("route", "call"),
    [
        (
            "responses",
            lambda: litellm.responses(model="litellm_proxy/gpt-5.5", input="project bluebird", **_DOWNSTREAM),
        ),
        (
            "chat/completions",
            lambda: litellm.completion(
                model="litellm_proxy/gpt-5.5", messages=[{"role": "user", "content": "project bluebird"}], **_DOWNSTREAM
            ),
        ),
    ],
)
async def test_a_chained_proxy_relays_which_downstream_guardrail_blocked_the_request(
    route: str, call: Callable[[], object]
) -> None:
    rejection: Final = _downstream_proxy_rejection(route, call)
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "chained"})._handle_llm_api_exception(
            e=rejection,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    assert relayed.value.to_dict()["provider_specific_fields"] == dict(_DOWNSTREAM_GUARDRAIL_FIELDS)


_DOWNSTREAM_LEAKABLE_VALUES: Final = (
    "guard-scan.internal.corp",
    "/srv/secret/app/guard.py",
    "10.0.4.17",
    "abcd1234efgh5678",
    "cs-0123456789",
    "tok-0123456789abcdef",
    "4815162342108",
)


@pytest.mark.usefixtures("httpx_transport")
async def test_a_chained_proxy_redacts_secrets_and_internal_details_from_relayed_guardrail_fields() -> None:
    fields: Final = {
        **_DOWNSTREAM_GUARDRAIL_FIELDS,
        "exception": "connect to http://guard-scan.internal.corp:9000/v1/check failed at /srv/secret/app/guard.py",
        "api_key": "abcd1234efgh5678",
        "access_token": ["tok-0123456789abcdef"],
        "scanner": {
            "hosts": ["10.0.4.17:8080"],
            "client_secret": "cs-0123456789",
            "api_secret": 4815162342108,
            "attempts": 2,
        },
    }
    rejection: Final = _downstream_proxy_rejection(
        "responses",
        lambda: litellm.responses(model="litellm_proxy/gpt-5.5", input="project bluebird", **_DOWNSTREAM),
        fields,
    )
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "chained"})._handle_llm_api_exception(
            e=rejection,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    answered: Final = json.loads(json.dumps(relayed.value.to_dict()["provider_specific_fields"]))
    assert {key: answered[key] for key in _DOWNSTREAM_GUARDRAIL_FIELDS} == dict(_DOWNSTREAM_GUARDRAIL_FIELDS)
    assert answered["scanner"]["attempts"] == 2
    assert [value for value in _DOWNSTREAM_LEAKABLE_VALUES if value in json.dumps(answered)] == []


_VLLM_BACKEND: Final = MappingProxyType({"api_base": "https://vllm-backend.example.com/v1", "api_key": "sk-vllm-key"})

_VLLM_ROUTES: Final = (
    (
        "chat/completions",
        lambda: litellm.completion(
            model="hosted_vllm/Qwen/Qwen2.5-7B-Instruct",
            messages=[{"role": "user", "content": "hi"}],
            **_VLLM_BACKEND,
        ),
    ),
    (
        "completions",
        lambda: litellm.text_completion(
            model="hosted_vllm/Qwen/Qwen2.5-7B-Instruct",
            prompt="hi",
            **_VLLM_BACKEND,
        ),
    ),
    (
        "responses",
        lambda: litellm.responses(
            model="hosted_vllm/Qwen/Qwen2.5-7B-Instruct",
            input="hi",
            **_VLLM_BACKEND,
        ),
    ),
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _VLLM_ROUTES)
async def test_openai_compatible_backend_400_relays_param_and_unwrapped_message_with_an_openai_type(
    route: str, call: Callable[[], object]
) -> None:
    body: Final = {
        "error": {
            "object": "error",
            "message": "max_tokens must be at least 1, got -5.",
            "type": "BadRequestError",
            "param": "max_tokens",
            "code": 400,
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(return_value=httpx.Response(400, json=body))
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "qwen"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    payload: Final = relayed.value.to_dict()
    assert (payload["param"], payload["type"], payload["code"]) == ("max_tokens", "invalid_request_error", "400")
    assert "provider_specific_fields" not in payload
    assert str(payload["message"]).endswith("max_tokens must be at least 1, got -5.")
    assert '{"error"' not in str(payload["message"])
    assert "{'error'" not in str(payload["message"])


@pytest.mark.usefixtures("httpx_transport")
async def test_azure_responses_400_relays_param_and_unwrapped_message() -> None:
    body: Final = {
        "error": {
            "message": "Invalid 'max_output_tokens': integer below minimum value.",
            "type": "invalid_request_error",
            "param": "max_output_tokens",
            "code": "integer_below_min_value",
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(url__startswith="https://azure-backend.example.com/openai/").mock(
            return_value=httpx.Response(400, json=body)
        )
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = litellm.responses(
                model="azure/gpt-deployment",
                input="hi",
                api_base="https://azure-backend.example.com",
                api_key="azure-key",
                api_version="2025-04-01-preview",
            )
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "azure-gpt"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    payload: Final = relayed.value.to_dict()
    assert (payload["param"], payload["type"], payload["code"]) == (
        "max_output_tokens",
        "invalid_request_error",
        "400",
    )
    assert payload["provider_specific_fields"] == {"code": "integer_below_min_value"}
    assert str(payload["message"]).endswith("Invalid 'max_output_tokens': integer below minimum value.")


@pytest.mark.usefixtures("httpx_transport")
async def test_azure_chat_content_filter_400_relays_the_param_and_the_provider_code_next_to_azures_fields() -> None:
    inner_error: Final = {
        "code": "ResponsibleAIPolicyViolation",
        "content_filter_result": {"jailbreak": {"filtered": True}},
    }
    body: Final = {
        "error": {
            "message": "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
            "type": None,
            "param": "prompt",
            "code": "content_filter",
            "status": 400,
            "innererror": inner_error,
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(url__startswith="https://azure-backend.example.com/openai/").mock(
            return_value=httpx.Response(400, json=body)
        )
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = litellm.completion(
                model="azure/gpt-deployment",
                messages=[{"role": "user", "content": "hi"}],
                api_base="https://azure-backend.example.com",
                api_key="azure-key",
                api_version="2025-04-01-preview",
            )
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "azure-gpt"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    payload: Final = relayed.value.to_dict()
    fields: Final = json.loads(json.dumps(payload["provider_specific_fields"]))
    assert payload["param"] == "prompt"
    assert (fields["code"], fields["innererror"]) == ("content_filter", inner_error)


@pytest.mark.usefixtures("httpx_transport")
async def test_azure_chat_429_relays_the_provider_code() -> None:
    body: Final = {"error": {"code": "RateLimitReached", "message": "Your requests have exceeded the rate limit."}}
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(url__startswith="https://azure-backend.example.com/openai/").mock(
            return_value=httpx.Response(429, json=body)
        )
        with pytest.raises(litellm.RateLimitError) as caught:
            _ = litellm.completion(
                model="azure/gpt-deployment",
                messages=[{"role": "user", "content": "hi"}],
                api_base="https://azure-backend.example.com",
                api_key="azure-key",
                api_version="2025-04-01-preview",
                max_retries=0,
            )
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "azure-gpt"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    assert relayed.value.to_dict()["provider_specific_fields"] == {"code": "RateLimitReached"}


_OPENROUTER_BACKEND: Final = MappingProxyType(
    {"api_base": "https://openrouter-backend.example.com/api/v1", "api_key": "sk-or-key"}
)


_OPENROUTER_ROUTES: Final = (
    (
        "chat/completions",
        lambda: litellm.completion(
            model="openrouter/openai/gpt-6.2-sol",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=-5,
            **_OPENROUTER_BACKEND,
        ),
    ),
    (
        "responses",
        lambda: litellm.responses(
            model="openrouter/openai/gpt-6.2-sol", input="hi", max_output_tokens=-5, **_OPENROUTER_BACKEND
        ),
    ),
)


async def _relayed_openrouter_400(route: str, call: Callable[[], object], body: Mapping[str, object]) -> ProxyException:
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://openrouter-backend.example.com/api/v1/{route}").mock(
            return_value=httpx.Response(400, json=body)
        )
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "openrouter-gpt"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    return relayed.value


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _OPENROUTER_ROUTES)
async def test_openrouter_400_relays_the_unwrapped_message_and_the_error_metadata(
    route: str, call: Callable[[], object]
) -> None:
    body: Final = {
        "error": {"message": "Expected max_tokens to be at least 1", "code": 400, "metadata": {"provider_name": None}}
    }
    relayed: Final = await _relayed_openrouter_400(route, call, body)
    assert relayed.message.endswith(" - Expected max_tokens to be at least 1")
    assert relayed.to_dict()["provider_specific_fields"] == {"metadata": {"provider_name": None}}


_OPENROUTER_UPSTREAM_REASON: Final = "Invalid schema for response_format 'answer': Missing 'city'."
_OPENROUTER_UPSTREAM_BODY: Final = json.dumps(
    {"error": {"message": _OPENROUTER_UPSTREAM_REASON, "type": "invalid_request_error"}}, indent=2
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _OPENROUTER_ROUTES)
@pytest.mark.parametrize(
    ("openrouter_message", "raw"),
    [
        pytest.param("Provider returned error", _OPENROUTER_UPSTREAM_BODY, id="generic-message-json-raw"),
        pytest.param(_OPENROUTER_UPSTREAM_REASON, _OPENROUTER_UPSTREAM_BODY, id="upstream-message-json-raw"),
        pytest.param("Provider returned error", _OPENROUTER_UPSTREAM_REASON, id="generic-message-text-raw"),
    ],
)
async def test_openrouter_upstream_provider_400_states_the_upstream_reason_once(
    route: str, call: Callable[[], object], openrouter_message: str, raw: str
) -> None:
    body: Final = {
        "error": {"message": openrouter_message, "code": 400, "metadata": {"raw": raw, "provider_name": "OpenAI"}}
    }
    relayed: Final = await _relayed_openrouter_400(route, call, body)
    assert relayed.message.endswith(f" - {_OPENROUTER_UPSTREAM_REASON}")
    assert relayed.message.count(_OPENROUTER_UPSTREAM_REASON) == 1


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _VLLM_ROUTES)
async def test_openai_compatible_backend_400_redacts_secrets_and_internal_details_from_param_and_type(
    route: str, call: Callable[[], object]
) -> None:
    leaks: Final = (
        "sk-9876543210abcdef9876543210",
        "guard-scan.internal.corp",
        "/srv/secret/app/guard.py",
    )
    body: Final = {
        "error": {
            "message": f"invalid value for {' '.join(leaks)}",
            "type": f"BadRequestError {' '.join(leaks)}",
            "param": f"token_field {' '.join(leaks)}",
            "code": 400,
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(return_value=httpx.Response(400, json=body))
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "qwen"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    payload: Final = relayed.value.to_dict()
    assert payload["type"] == "invalid_request_error"
    assert str(payload["param"]).startswith("token_field ")
    for secret_or_internal in leaks:
        assert secret_or_internal not in str(payload["param"])
        assert secret_or_internal not in str(payload["message"])


_CONTENT_FILTERS: Final = (
    {"blocked": True, "source_type": "prompt", "content_filter_results": {"jailbreak": {"detected": True}}},
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _VLLM_ROUTES)
async def test_openai_compatible_backend_400_relays_the_error_fields_beyond_openais_four(
    route: str, call: Callable[[], object]
) -> None:
    body: Final = {
        "error": {
            "message": "The response was filtered due to the prompt triggering the content management policy.",
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "content_filter",
            "content_filters": list(_CONTENT_FILTERS),
            "innererror": {"code": "ResponsibleAIPolicyViolation"},
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(return_value=httpx.Response(400, json=body))
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "qwen"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    assert json.loads(json.dumps(relayed.value.to_dict()["provider_specific_fields"])) == {
        "code": "content_filter",
        "content_filters": list(_CONTENT_FILTERS),
        "innererror": {"code": "ResponsibleAIPolicyViolation"},
    }


def _chat_stream_error(frames: tuple[str, ...]) -> object:
    return json.loads(frames[0].removeprefix("data: "))["error"]


def _responses_stream_error(frames: tuple[str, ...]) -> object:
    return json.loads(frames[0].split("data: ", 1)[1])["response"]["error"]


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    ("responses_stream_errors", "error_of"),
    [
        pytest.param(False, _chat_stream_error, id="chat"),
        pytest.param(True, _responses_stream_error, id="responses"),
    ],
)
async def test_openai_compatible_backend_error_raised_mid_stream_relays_the_error_fields_beyond_openais_four(
    responses_stream_errors: bool, error_of: Callable[[tuple[str, ...]], object]
) -> None:
    from litellm.proxy.proxy_server import async_data_generator

    body: Final = {
        "error": {
            "message": "The response was filtered due to the prompt triggering the content management policy.",
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "content_filter",
            "content_filters": list(_CONTENT_FILTERS),
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post("https://vllm-backend.example.com/v1/chat/completions").mock(
            return_value=httpx.Response(400, json=body)
        )
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = _VLLM_ROUTES[0][1]()

    class FailingUpstream:
        def __aiter__(self) -> "FailingUpstream":
            return self

        async def __anext__(self) -> object:
            raise caught.value

    stream: Final = async_data_generator(
        FailingUpstream(),
        ProxyUserAPIKeyAuth(api_key="sk-front"),
        {"model": "qwen"},
        responses_stream_errors=responses_stream_errors,
    )
    frames: Final = tuple([str(frame) async for frame in stream])

    error: Final = error_of(frames)
    assert isinstance(error, dict)
    assert error["provider_specific_fields"] == {"code": "content_filter", "content_filters": list(_CONTENT_FILTERS)}


_DICT_MESSAGE_ROUTES: Final = (
    *(route for route in _VLLM_ROUTES if route[0] != "completions"),
    (
        "chat/completions",
        lambda: litellm.completion(
            model="mistral/mistral-small-latest",
            messages=[{"role": "user", "content": "hi"}],
            **_VLLM_BACKEND,
        ),
    ),
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _DICT_MESSAGE_ROUTES)
async def test_openai_compatible_backend_error_with_a_structured_message_relays_its_body_as_json(
    route: str, call: Callable[[], object]
) -> None:
    detail: Final = {"type": "greater_than_equal", "loc": ["body", "max_tokens"], "msg": "must be >= 0"}
    body: Final = {
        "object": "error",
        "message": {"detail": [detail]},
        "type": "invalid_request_message_error",
        "param": None,
        "code": None,
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(return_value=httpx.Response(422, json=body))
        with pytest.raises((litellm.BadRequestError, litellm.UnprocessableEntityError)) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "mistral-small"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    message: Final = str(relayed.value.to_dict()["message"])
    relayed_body: Final = json.loads(message[message.index("{") : message.rindex("}") + 1])
    assert relayed_body["message"] == {"detail": [detail]}


_SDK_BACKEND: Final = MappingProxyType({"api_base": "https://sdk-backend.example.com/v1", "api_key": "sk-sdk-key"})


_SDK_OBJECT_MESSAGE_CALLS: Final = (
    pytest.param(
        lambda: litellm.completion(
            model="openai/gpt-6.2-sol", messages=[{"role": "user", "content": "hi"}], max_retries=0, **_SDK_BACKEND
        ),
        id="openai",
    ),
    pytest.param(
        lambda: litellm.completion(
            model="azure/gpt-deployment",
            messages=[{"role": "user", "content": "hi"}],
            api_version="2025-04-01-preview",
            max_retries=0,
            **_SDK_BACKEND,
        ),
        id="azure",
    ),
    pytest.param(
        lambda: litellm.completion(
            model="custom_openai/qwen", messages=[{"role": "user", "content": "hi"}], max_retries=0, **_SDK_BACKEND
        ),
        id="custom_openai",
    ),
    pytest.param(
        lambda: litellm.completion(
            model="deepinfra/qwen", messages=[{"role": "user", "content": "hi"}], max_retries=0, **_SDK_BACKEND
        ),
        id="deepinfra",
    ),
    pytest.param(
        lambda: litellm.text_completion(
            model="text-completion-openai/gpt-6.2-instruct", prompt="hi", max_retries=0, **_SDK_BACKEND
        ),
        id="text-completion-openai",
    ),
)


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("call", _SDK_OBJECT_MESSAGE_CALLS)
async def test_sdk_backend_error_with_a_structured_message_relays_its_body_as_json(call: Callable[[], object]) -> None:
    structured_message: Final = {"detail": [{"loc": ["body", "max_tokens"], "msg": "must be >= 0"}]}
    body: Final = {"object": "error", "message": structured_message, "type": "invalid_request_error"}
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(url__startswith="https://sdk-backend.example.com/").mock(
            return_value=httpx.Response(422, json=body)
        )
        with pytest.raises((litellm.BadRequestError, litellm.UnprocessableEntityError)) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "sdk-model"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    message: Final = str(relayed.value.to_dict()["message"])
    assert "Error code: 422" not in message
    assert json.loads(message[message.index("{") : message.rindex("}") + 1]) == body


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _VLLM_ROUTES)
async def test_openai_compatible_backend_400_redacts_internal_hosts_used_as_keys_in_its_extra_fields(
    route: str, call: Callable[[], object]
) -> None:
    body: Final = {
        "error": {
            "message": "every scanner is down",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
            "upstreams": {"10.0.4.17:8080": "down", "guard-scan.internal.corp": "down"},
        }
    }
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(return_value=httpx.Response(400, json=body))
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "qwen"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    answered: Final = json.dumps(relayed.value.to_dict()["provider_specific_fields"])
    assert "upstreams" in answered
    assert [leak for leak in ("10.0.4.17", "guard-scan.internal.corp") if leak in answered] == []


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(("route", "call"), _VLLM_ROUTES)
async def test_openai_compatible_backend_400_with_a_non_finite_number_in_its_extra_fields_still_answers_valid_json(
    route: str, call: Callable[[], object]
) -> None:
    body: Final = (
        b'{"error": {"message": "rejected", "type": "invalid_request_error", "param": "prompt", "code": null,'
        b' "scores": {"toxicity": NaN, "bias": Infinity}}}'
    )
    with respx.mock(assert_all_called=True) as mock:
        _ = mock.post(f"https://vllm-backend.example.com/v1/{route}").mock(
            return_value=httpx.Response(400, content=body, headers={"content-type": "application/json"})
        )
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = call()
    with pytest.raises(ProxyException) as relayed:
        await ProxyBaseLLMRequestProcessing(data={"model": "qwen"})._handle_llm_api_exception(
            e=caught.value,
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-front"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    answered: Final = json.loads(json.dumps(relayed.value.to_dict(), allow_nan=False))
    assert (relayed.value.code, answered["param"]) == ("400", "prompt")


_ScenarioT = TypeVar("_ScenarioT")


def _run_on_autojump_clock(scenario: Coroutine[object, object, _ScenarioT]) -> _ScenarioT:
    loop: Final = AutojumpClockLoop()
    try:
        return loop.run_until_complete(scenario)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


class TestTotalTimeout:
    """``total_timeout`` / ``x-litellm-total-timeout`` bound a whole non-streaming request."""

    def _request(self, headers: Mapping[str, str]) -> Request:
        async def receive():
            await asyncio.Event().wait()

        return Request(
            scope={"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers.items()]},
            receive=receive,
        )

    async def _process(
        self,
        monkeypatch: pytest.MonkeyPatch,
        llm_call: Callable[[Mapping[str, object]], object],
        *,
        routing: Callable[[], Awaitable[None]] | None = None,
        body: Mapping[str, object] = MappingProxyType({}),
        headers: Mapping[str, str] = MappingProxyType({}),
        moderation: Callable[..., object] | None = None,
        post_call: Callable[..., object] | None = None,
        route_type: str = "acompletion",
        proxy_logging_obj: MagicMock | None = None,
        preparation: Callable[..., Awaitable[tuple[dict[str, object], MagicMock]]] | None = None,
    ) -> tuple[object, MagicMock]:
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj: Final = MagicMock()
        logging_obj.litellm_call_id = "total-timeout-call"
        logging_obj.defer_async_logging = False
        logging_obj._on_deferred_stream_complete = None
        logging_obj.cost_breakdown = None
        logging_obj.finalized_cost = None
        logging_obj.prepared_cost = None

        def prepared(response: object, now: object) -> object:
            logging_obj.prepared_cost = response
            return response

        logging_obj.prepare_response_cost.side_effect = prepared
        processor: Final = ProxyBaseLLMRequestProcessing(
            data={"model": "fake-model", "litellm_logging_obj": logging_obj, **body}
        )
        hooks: Final = proxy_logging_obj if proxy_logging_obj is not None else MagicMock(spec=ProxyLogging)
        hooks.during_call_hook = AsyncMock(side_effect=moderation, return_value=None)
        hooks.update_request_status = AsyncMock(return_value=None)
        hooks.post_call_success_hook = AsyncMock(
            side_effect=post_call or (lambda data, user_api_key_dict, response: response)
        )
        hooks.post_call_response_headers_hook = AsyncMock(return_value=None)
        hooks.post_call_failure_hook = AsyncMock(return_value=None)

        async def fake_route_request(**kwargs):
            if routing is not None:
                await routing()
            return llm_call(kwargs["data"])

        monkeypatch.setattr(litellm.proxy.common_request_processing, "route_request", fake_route_request)
        if preparation is not None:
            monkeypatch.setattr(processor, "_pre_call_with_fallbacks", preparation)
        result: Final = await processor.base_process_llm_request(
            request=self._request(headers),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            route_type=route_type,
            proxy_logging_obj=hooks,
            general_settings={},
            proxy_config=MagicMock(spec=ProxyConfig),
            skip_pre_call_logic=preparation is None,
        )
        return result, logging_obj

    @pytest.mark.parametrize(
        ("body", "headers"),
        [({"total_timeout": 60}, {}), ({}, {"x-litellm-total-timeout": "60"})],
        ids=["body", "header"],
    )
    def test_a_request_past_its_total_timeout_is_answered_with_a_408_and_its_call_is_cancelled(
        self, monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], headers: Mapping[str, str]
    ) -> None:
        async def provider_hangs_past_the_budget() -> tuple[ProxyException, bool]:
            provider_called: Final = asyncio.Event()
            upstream_cancelled: Final = asyncio.Event()

            async def hanging(_: Mapping[str, object]) -> object:
                provider_called.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    upstream_cancelled.set()
                    raise
                raise AssertionError

            processing: Final = asyncio.create_task(self._process(monkeypatch, hanging, body=body, headers=headers))
            await provider_called.wait()
            with pytest.raises(ProxyException) as raised:
                await processing
            return raised.value, upstream_cancelled.is_set()

        expired, upstream_cancelled = _run_on_autojump_clock(provider_hangs_past_the_budget())

        assert expired.code == "408"
        assert expired.param == "total_timeout"
        assert upstream_cancelled

    @pytest.mark.parametrize("upstream_streams", (False, True))
    def test_a_moderation_check_outlasting_the_budget_costs_and_closes_the_upstream_answer(
        self, monkeypatch: pytest.MonkeyPatch, upstream_streams: bool
    ) -> None:
        async def moderation_outlasts_the_budget() -> ProxyException:
            answered: Final = asyncio.Event()
            moderating: Final = asyncio.Event()
            logging_objs: Final[list[MagicMock]] = []
            closed: Final = asyncio.Event()

            class Stream:
                def __aiter__(self) -> "Stream":
                    return self

                async def __anext__(self) -> object:
                    raise AssertionError("a timed out stream must not be consumed")

                async def aclose(self) -> None:
                    await asyncio.sleep(0)
                    if logging_objs[0].prepared_cost is self:
                        closed.set()

            answer: Final = Stream() if upstream_streams else litellm.ModelResponse()

            async def provider(data: Mapping[str, object]) -> object:
                logging_objs.append(data["litellm_logging_obj"])  # pyright: ignore[reportArgumentType]  # the harness's logging double
                answered.set()
                return answer

            async def slow_moderation(**_: object) -> None:
                moderating.set()
                await asyncio.Event().wait()

            processing: Final = asyncio.create_task(
                self._process(monkeypatch, provider, body={"total_timeout": 60}, moderation=slow_moderation)
            )
            await answered.wait()
            await moderating.wait()
            with pytest.raises(ProxyException) as raised:
                await processing
            costed: Final = [call.args[0] for call in logging_objs[0].prepare_response_cost.call_args_list]
            assert costed
            assert all(response is answer for response in costed)
            if upstream_streams:
                await asyncio.sleep(0)
                assert closed.is_set(), "the upstream stream must close after cost preparation"
            return raised.value

        expired: Final = _run_on_autojump_clock(moderation_outlasts_the_budget())

        assert expired.code == "408"

    async def test_a_provider_timeout_inside_the_budget_is_not_turned_into_a_408(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def provider_timed_out(_: Mapping[str, object]) -> object:
            raise TimeoutError("provider read timeout")

        with pytest.raises(TimeoutError, match="provider read timeout"):
            await self._process(monkeypatch, provider_timed_out, body={"total_timeout": 60})

    async def test_cancelling_a_request_inside_its_budget_still_cancels_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider_called: Final = asyncio.Event()

        async def hanging(_: Mapping[str, object]) -> object:
            provider_called.set()
            await asyncio.Event().wait()
            raise AssertionError

        processing: Final = asyncio.create_task(self._process(monkeypatch, hanging, body={"total_timeout": 60}))
        await provider_called.wait()
        processing.cancel()

        with pytest.raises(asyncio.CancelledError):
            await processing

    async def test_a_bounded_request_reaches_the_router_bounded_and_without_its_total_timeout_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: Final[list[tuple[bool, bool]]] = []

        async def answered(data: Mapping[str, object]) -> object:
            seen.append(("total_timeout" in data, current_total_deadline() is not None))
            return litellm.ModelResponse()

        await self._process(monkeypatch, answered, body={"total_timeout": 60})

        assert seen == [(False, True)]

    @pytest.mark.parametrize(
        ("body", "route_type"),
        [
            ({"total_timeout": 60, "stream": True}, "acompletion"),
            ({"total_timeout": 60, "background": True}, "aresponses"),
            ({"total_timeout": 60}, "aembedding"),
            ({"total_timeout": 0}, "acompletion"),
            ({"total_timeout": None}, "acompletion"),
        ],
        ids=["streaming", "background_responses", "other_route", "zero", "null"],
    )
    async def test_a_body_total_timeout_it_cannot_apply_is_refused_before_the_call(
        self, monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], route_type: str
    ) -> None:
        called: Final[list[object]] = []

        async def answered(data: Mapping[str, object]) -> object:
            called.append(data)
            return litellm.ModelResponse()

        with pytest.raises(ProxyException) as raised:
            await self._process(monkeypatch, answered, body=body, route_type=route_type)

        assert raised.value.code == "400"
        assert raised.value.param == "total_timeout"
        assert called == []

    @pytest.mark.parametrize("header", ["60", "10s", "", "0"], ids=["valid", "with_a_unit", "empty", "zero"])
    @pytest.mark.parametrize(
        ("body", "route_type"),
        [({"stream": True}, "acompletion"), ({"background": True}, "aresponses"), ({}, "aembedding")],
        ids=["streaming", "background_responses", "other_route"],
    )
    async def test_a_header_total_timeout_leaves_a_request_it_cannot_apply_unbounded_whatever_its_value(
        self, monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], route_type: str, header: str
    ) -> None:
        bounded: Final[list[bool]] = []

        async def answered(_: Mapping[str, object]) -> object:
            bounded.append(current_total_deadline() is not None)
            return litellm.ModelResponse()

        await self._process(
            monkeypatch, answered, body=body, headers={"x-litellm-total-timeout": header}, route_type=route_type
        )

        assert bounded == [False]

    def test_a_post_call_hook_outlasting_the_budget_is_a_408_not_a_client_disconnect(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hooks: Final = MagicMock(spec=ProxyLogging)

        async def guardrail_outlasts_the_budget() -> ProxyException:
            guarding: Final = asyncio.Event()

            async def answered(_: Mapping[str, object]) -> object:
                return litellm.ModelResponse()

            async def slow_guardrail(**_: object) -> object:
                guarding.set()
                await asyncio.Event().wait()
                raise AssertionError

            processing: Final = asyncio.create_task(
                self._process(
                    monkeypatch, answered, body={"total_timeout": 60}, post_call=slow_guardrail, proxy_logging_obj=hooks
                )
            )
            await guarding.wait()
            with pytest.raises(ProxyException) as raised:
                await processing
            return raised.value

        expired: Final = _run_on_autojump_clock(guardrail_outlasts_the_budget())

        assert expired.code == "408"
        hooks.post_call_failure_hook.assert_not_awaited()

    def test_a_budget_that_runs_out_while_routing_also_stops_the_moderation_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def routing_outlasts_the_budget() -> tuple[ProxyException, bool]:
            moderating: Final = asyncio.Event()
            routing: Final = asyncio.Event()
            moderation_stopped: Final = asyncio.Event()

            async def moderation(**_: object) -> None:
                moderating.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    moderation_stopped.set()
                    raise

            async def stuck_routing() -> None:
                routing.set()
                await asyncio.Event().wait()

            async def never_called(_: Mapping[str, object]) -> object:
                raise AssertionError

            processing: Final = asyncio.create_task(
                self._process(
                    monkeypatch, never_called, routing=stuck_routing, body={"total_timeout": 60}, moderation=moderation
                )
            )
            await moderating.wait()
            await routing.wait()
            with pytest.raises(ProxyException) as raised:
                await processing
            return raised.value, moderation_stopped.is_set()

        expired, moderation_stopped = _run_on_autojump_clock(routing_outlasts_the_budget())

        assert expired.code == "408"
        assert moderation_stopped

    def test_a_budget_that_runs_out_while_preparing_cuts_preparation_short_and_never_calls_the_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def preparation_outlasts_the_budget() -> tuple[ProxyException, bool, bool, float]:
            loop: Final = asyncio.get_running_loop()
            started: Final = loop.time()
            prepared: Final = asyncio.Event()
            called: Final = asyncio.Event()

            async def slow_guardrail(**_: object) -> tuple[dict[str, object], MagicMock]:
                await asyncio.sleep(120)
                prepared.set()
                return {"model": "fake-model"}, MagicMock()

            async def provider(_: Mapping[str, object]) -> object:
                called.set()
                return litellm.ModelResponse()

            with pytest.raises(ProxyException) as raised:
                await self._process(monkeypatch, provider, body={"total_timeout": 60}, preparation=slow_guardrail)
            return raised.value, prepared.is_set(), called.is_set(), loop.time() - started

        expired, prepared, called, elapsed = _run_on_autojump_clock(preparation_outlasts_the_budget())

        assert expired.code == "408"
        assert not prepared
        assert not called
        assert elapsed < 120


@pytest.mark.parametrize("router_attempted_fallbacks", (0, 1))
def test_get_custom_headers_count_a_quota_fallback_and_name_its_reason(router_attempted_fallbacks: int) -> None:
    auth: Final = ProxyUserAPIKeyAuth(api_key="sk-quota-fallback", tpm_limit=None, rpm_limit=None, max_budget=None)
    request_data: Final = {
        "model": "luna",
        "metadata": {"rate_limit_fallback": {"original_model_group": "opus", "descriptor_key": "model_per_key"}},
    }

    custom_headers: Callable[..., dict[str, str]] = ProxyBaseLLMRequestProcessing.get_custom_headers
    headers: Final = custom_headers(
        user_api_key_dict=auth,
        call_id="quota-fallback",
        request_data=request_data,
        **{"x-litellm-attempted-fallbacks": router_attempted_fallbacks},
    )

    assert headers["x-litellm-attempted-fallbacks"] == str(router_attempted_fallbacks + 1)
    assert headers["x-litellm-fallback-reason"] == "rate_limit:model_per_key"


def test_get_custom_headers_leave_a_plain_request_without_a_fallback_reason() -> None:
    auth: Final = ProxyUserAPIKeyAuth(api_key="sk-no-fallback", tpm_limit=None, rpm_limit=None, max_budget=None)

    custom_headers: Callable[..., dict[str, str]] = ProxyBaseLLMRequestProcessing.get_custom_headers
    headers: Final = custom_headers(
        user_api_key_dict=auth,
        call_id="no-fallback",
        request_data={"model": "opus", "metadata": {}},
        **{"x-litellm-attempted-fallbacks": 0},
    )

    assert headers["x-litellm-attempted-fallbacks"] == "0"
    assert "x-litellm-fallback-reason" not in headers


@pytest.mark.parametrize(
    ("recovered_errors", "expected_header"),
    [
        (None, None),
        ([], None),
        (
            [
                {
                    "attempt": 1,
                    "status_code": 400,
                    "trigger": "thinking_strip",
                    "error_type": "invalid_request_error",
                    "error_message": "Invalid signature",
                }
            ],
            "1",
        ),
    ],
)
def test_get_custom_headers_reports_recovered_provider_errors_count(
    recovered_errors: list[dict[str, object]] | None,
    expected_header: str | None,
) -> None:
    auth: Final = ProxyUserAPIKeyAuth(api_key="test-key", tpm_limit=None, rpm_limit=None, max_budget=None)
    logging_obj: Final = SimpleNamespace(
        model_call_details={"recovered_provider_errors": recovered_errors} if recovered_errors is not None else {}
    )

    custom_headers: Callable[..., dict[str, str]] = ProxyBaseLLMRequestProcessing.get_custom_headers
    headers: Final = custom_headers(
        user_api_key_dict=auth,
        call_id="recovered-errors-header-test",
        request_data={"model": "claude-fable-5-2", "metadata": {}},
        litellm_logging_obj=logging_obj,
    )

    assert headers.get("x-litellm-recovered-provider-errors") == expected_header


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_AWS_SIGNATURE_ERROR: Final = (
    "The request signature we calculated does not match the signature you provided.\n\n"
    "The Canonical String for this request should have been\n'POST\n/model/m/converse\n\n"
    f"host:bedrock-runtime.us-west-2.amazonaws.com\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n\n"
    "host;x-amz-security-token\nUNSIGNED-PAYLOAD'\n"
)
_AWS_SIGNING_DETAILS: Final = (_AWS_SESSION_TOKEN, "/model/m/converse", "host;x-amz-security-token")


def _aws_signature_rejection() -> HTTPException:
    return HTTPException(
        status_code=403,
        detail={"error": {"message": _AWS_SIGNATURE_ERROR, "upstream": [{"body": _AWS_SIGNATURE_ERROR}]}},
    )


def test_a_rejected_request_keeps_the_aws_signing_details_out_of_its_structured_detail() -> None:
    reported: Final = proxy_exception_from_http_exception(_aws_signature_rejection(), {}).to_dict()
    body: Final = json.dumps(reported)

    assert reported["provider_specific_fields"] == {
        "error": {
            "message": "The request signature we calculated does not match the signature you provided.\n\n"
            "The Canonical String for this request should have been\nREDACTED\n",
            "upstream": [
                {
                    "body": "The request signature we calculated does not match the signature you provided.\n\n"
                    "The Canonical String for this request should have been\nREDACTED\n"
                }
            ],
        }
    }
    assert not [detail for detail in _AWS_SIGNING_DETAILS if detail in body]


def test_a_streamed_error_event_keeps_the_aws_signing_details_out() -> None:
    error_status, error_obj = sse_error_payload(_aws_signature_rejection())
    event: Final = _sse_error_frames(error_obj)[0]

    assert error_status == 403
    assert json.loads(event.removeprefix("data: "))["error"]["message"] == (
        "The request signature we calculated does not match the signature you provided.\n\n"
        "The Canonical String for this request should have been\nREDACTED\n"
    )
    assert not [detail for detail in _AWS_SIGNING_DETAILS if detail in event]


@pytest.mark.parametrize(
    "model_name",
    (
        "'GET\n/x\n\nhost:qa",
        "'GET\\n/x\\n\\nhost:qa",
        "".join(("AKIA", "IOSFODNN7EXAMPLE")),
        "asiapacificsalesassistant",
    ),
    ids=("canonical_request_opening", "escaped_canonical_request_opening", "access_key_id_shape", "holding_asia"),
)
def test_an_unknown_model_error_reports_the_model_name_as_typed(model_name: str) -> None:
    expected: Final = (
        f"/chat/completions: Invalid model name passed in model={model_name}. "
        "Call `/v1/models` to view available models for your key."
    )

    reported: Final = proxy_exception_from_http_exception(
        ProxyModelNotFoundError("/chat/completions", model_name), {}
    ).to_dict()

    assert (reported["message"], reported["provider_specific_fields"]) == (expected, {"error": expected})


_FAILED_FALLBACK_NOTE: Final = (
    "\n\nLiteLLM: model group 'qa-primary' failed with the error above. Fallback to qa-backup also failed: "
    "No deployments available - crossed budget"
)


def _cut_short_echo_then_failed_fallback() -> Exception:
    return litellm.BadRequestError(
        message="bedrock does not support service_tier='GET\n/x\n\nhost:h\nx-amz-date:1" + _FAILED_FALLBACK_NOTE,
        model="qa-primary",
        llm_provider="bedrock",
    )


def _traceback_then_failed_fallback() -> Exception:
    return litellm.APIConnectionError(
        message="unexpected failure\nTraceback (most recent call last):\n  File \"router.py\", line 1, in route\n"
        "ValueError: boom" + _FAILED_FALLBACK_NOTE,
        model="qa-primary",
        llm_provider="bedrock",
    )


def _secret_shaped_value_naming_no_deployments() -> Exception:
    return litellm.BadRequestError(
        message="bedrock does not support service_tier='password=No deployments available here'",
        model="qa-primary",
        llm_provider="bedrock",
    )


_FAILED_FALLBACK_STATUSES: Final = (
    pytest.param(_cut_short_echo_then_failed_fallback, "429", id="cut_short_aws_echo_first"),
    pytest.param(_traceback_then_failed_fallback, "500", id="traceback_first"),
    pytest.param(_secret_shaped_value_naming_no_deployments, "400", id="secret_shaped_value"),
)


@pytest.mark.parametrize(("failure", "status_code"), _FAILED_FALLBACK_STATUSES)
def test_a_route_error_reads_the_fallback_status_from_the_text_a_client_is_shown(
    failure: Callable[[], Exception], status_code: str
) -> None:
    from litellm.proxy.common_request_processing import proxy_exception_from_route_error

    mapped: Final = proxy_exception_from_route_error(failure())

    assert mapped.code == status_code
    assert "x-amz-date:1" not in mapped.message


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "status_code"), _FAILED_FALLBACK_STATUSES)
async def test_a_failed_request_reads_the_fallback_status_from_the_text_a_client_is_shown(
    failure: Callable[[], Exception], status_code: str
) -> None:
    with pytest.raises(ProxyException) as raised:
        await ProxyBaseLLMRequestProcessing(data={}).handle_llm_api_exception(
            e=failure(),
            user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

    assert raised.value.code == status_code
    assert "x-amz-date:1" not in raised.value.message


@pytest.mark.parametrize(("failure", "status_code"), _FAILED_FALLBACK_STATUSES)
def test_a_stream_error_frame_reads_the_fallback_status_from_the_text_a_client_is_shown(
    failure: Callable[[], Exception], status_code: str
) -> None:
    from litellm.proxy.common_request_processing import _stream_failure_frame

    frame: Final = _stream_failure_frame(
        failure(),
        serialize_error=lambda error: json.dumps(error.to_dict()),
        seal_open_frame=None,
        recent_tail=b"",
    )

    assert json.loads(frame)["code"] == status_code
    assert "x-amz-date:1" not in frame


_RESPONSES_TOOL_TURN_INPUT: Final = (
    {"role": "user", "content": "What is the weather in Bogota?"},
    {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Bogota"}'},
    {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 14}'},
)
_STRAY_MESSAGES: Final = ({"role": "user", "content": "stray messages field"},)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_type", "path", "body", "logged"),
    [
        pytest.param(
            "aresponses",
            "/v1/responses",
            {"model": "gpt-4o", "input": list(_RESPONSES_TOOL_TURN_INPUT), "messages": list(_STRAY_MESSAGES)},
            list(_RESPONSES_TOOL_TURN_INPUT),
            id="responses-input-wins-over-a-messages-field",
        ),
        pytest.param(
            "aresponses",
            "/v1/responses",
            {"model": "gpt-4o", "messages": list(_STRAY_MESSAGES)},
            list(_STRAY_MESSAGES),
            id="responses-messages-only-body-still-logs-messages",
        ),
        pytest.param(
            "aresponses",
            "/v1/responses",
            {"model": "gpt-4o", "input": "hello there"},
            [{"role": "user", "content": "hello there"}],
            id="responses-string-input-logs-a-user-message",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"model": "gpt-4o", "messages": list(_STRAY_MESSAGES)},
            list(_STRAY_MESSAGES),
            id="chat-completions-logs-messages",
        ),
    ],
)
async def test_pre_call_logged_input_keeps_every_responses_input_item(
    route_type: Literal["aresponses", "acompletion"], path: str, body: dict[str, object], logged: list[dict[str, str]]
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    _, logging_obj = await ProxyBaseLLMRequestProcessing(data=copy.deepcopy(body)).common_processing_pre_call_logic(
        request=Request({"type": "http", "method": "POST", "path": path, "query_string": b"", "headers": []}),
        general_settings={},
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        proxy_config=RealProxyConfig(),
        route_type=route_type,
    )

    assert logging_obj.model_call_details["messages"] == logged


class _MessagesOnlyMasker(CustomGuardrail):
    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "messages": [{"role": "user", "content": "contact <EMAIL>"}]}


class _InputOnlyMasker(CustomGuardrail):
    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "input": [{"role": "user", "content": "contact <EMAIL>"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "masker",
    [
        pytest.param(_MessagesOnlyMasker, id="guardrail-masks-messages-only"),
        pytest.param(_InputOnlyMasker, id="guardrail-masks-input-only"),
    ],
)
async def test_pre_call_logged_input_on_responses_is_the_copy_a_guardrail_masked(
    masker: type[CustomGuardrail], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    monkeypatch.setattr(litellm, "callbacks", [masker(guardrail_name="mask", event_hook="pre_call", default_on=True)])
    raw: Final = [{"role": "user", "content": "contact jane.doe@example.com"}]

    _, logging_obj = await ProxyBaseLLMRequestProcessing(
        data={"model": "gpt-4o", "input": copy.deepcopy(raw), "messages": copy.deepcopy(raw)}
    ).common_processing_pre_call_logic(
        request=Request(
            {"type": "http", "method": "POST", "path": "/v1/responses", "query_string": b"", "headers": []}
        ),
        general_settings={},
        user_api_key_dict=ProxyUserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        proxy_config=RealProxyConfig(),
        route_type="aresponses",
    )

    assert logging_obj.model_call_details["messages"] == [{"role": "user", "content": "contact <EMAIL>"}]


@pytest.mark.parametrize(
    ("path", "call_type"),
    [
        ("/v1/vector_stores", "avector_store_create"),
        ("/v1/vector_stores/vs_1/search", "avector_store_search"),
        ("/v1/ocr", "aocr"),
        ("/v1/videos", "avideo_generation"),
        ("/v1/containers", "acreate_container"),
    ],
)
def test_a_request_rejected_before_setup_logs_the_route_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    path: str,
    call_type: str,
) -> None:
    response: Final = admin_proxy_client.post(path, json={"model": 123})

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)


@pytest.mark.parametrize(
    ("path", "content", "call_type"),
    [
        ("/v1/embeddings", b'{"model": "tts-1", "input": [[]]}', "aembedding"),
        ("/v1/completions", b'{"model": "tts-1", "prompt": "hi", "metadata": []}', "atext_completion"),
    ],
)
def test_a_request_that_breaks_before_setup_logs_the_route_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    path: str,
    content: bytes,
    call_type: str,
) -> None:
    response: Final = admin_proxy_client.post(path, content=content, headers={"Content-Type": "application/json"})

    assert response.status_code == 500, response.text
    assert failed_spend_row() == ("failure", call_type)


@pytest.mark.parametrize(
    ("path", "body", "call_type"),
    [
        ("/v1/responses", {"model": "tts-1", "input": "hi", "stream": True, "total_timeout": 30}, "aresponses"),
        (
            "/v1/responses",
            {"model": "tts-1", "input": [{"role": "user", "content": "hi"}], "stream": True, "total_timeout": 30},
            "aresponses",
        ),
        ("/v1/embeddings", {"model": "tts-1", "input": "hi", "total_timeout": 5}, "aembedding"),
    ],
)
def test_a_refused_total_timeout_logs_the_route_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    path: str,
    body: dict[str, object],
    call_type: str,
) -> None:
    response: Final = admin_proxy_client.post(path, json=body)

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)


def test_a_refused_total_timeout_on_a_polled_background_response_logs_the_responses_call_type(
    monkeypatch: pytest.MonkeyPatch,
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "polling_via_cache_enabled", "all")
    monkeypatch.setattr(proxy_server, "redis_usage_cache", MagicMock())

    response: Final = admin_proxy_client.post(
        "/v1/responses", json={"model": "tts-1", "input": "hi", "background": True, "total_timeout": 30}
    )

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", "aresponses")


async def _block_before_any_frame() -> AsyncGenerator[object, None]:
    raise ModifyResponseException(
        message="blocked by policy", model="test-model", request_data={"stream": True}, guardrail_name="g"
    )
    yield


@pytest.mark.asyncio
async def test_a_passthrough_block_raised_before_a_messages_stream_sends_a_frame_streams_the_replacement_text():
    ProxyLogging._callback_capabilities_cache.clear()

    frames: Final = [
        frame
        async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            _block_before_any_frame(),
            ProxyUserAPIKeyAuth(),
            {"model": "test-model"},
            ProxyLogging(user_api_key_cache=MagicMock()),
        )
    ]

    events: Final = [
        json.loads(line.removeprefix("data: ")) for line in "".join(frames).splitlines() if line.startswith("data: {")
    ]

    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"] == [
        "blocked by policy"
    ]


class _Answers451(CustomLogger):
    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException:
        return HTTPException(status_code=451, detail={"error": "replaced by failure hook"})


@pytest.mark.asyncio
async def test_a_passthrough_block_the_failure_hook_replaced_answers_a_messages_stream_with_the_replacement(
    monkeypatch: pytest.MonkeyPatch,
):
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr(litellm, "callbacks", [_Answers451()])

    with pytest.raises(HTTPException) as raised:
        _ = [
            frame
            async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                _block_before_any_frame(),
                ProxyUserAPIKeyAuth(),
                {"model": "test-model"},
                ProxyLogging(user_api_key_cache=MagicMock()),
            )
        ]

    assert raised.value.status_code == 451
    assert raised.value.detail == {"error": "replaced by failure hook"}


async def _block_after_message_start() -> AsyncGenerator[object, None]:
    yield (
        b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "type": "message",'
        b' "role": "assistant", "model": "test-model", "content": [], "stop_reason": null, "stop_sequence": null,'
        b' "usage": {"input_tokens": 7, "output_tokens": 0}}}\n\n'
    )
    raise ModifyResponseException(
        message="blocked by policy", model="test-model", request_data={"stream": True}, guardrail_name="g"
    )


@pytest.mark.asyncio
async def test_a_passthrough_block_raised_after_message_start_finishes_that_message_with_the_replacement_text():
    ProxyLogging._callback_capabilities_cache.clear()

    frames: Final = [
        frame.decode() if isinstance(frame, bytes) else frame
        async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            _block_after_message_start(),
            ProxyUserAPIKeyAuth(),
            {"model": "test-model"},
            ProxyLogging(user_api_key_cache=MagicMock()),
        )
    ]

    events: Final = [
        json.loads(line.removeprefix("data: ")) for line in "".join(frames).splitlines() if line.startswith("data: {")
    ]

    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ], frames
    assert [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"] == [
        "blocked by policy"
    ]


async def _block_after_content() -> AsyncGenerator[object, None]:
    yield b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "content": []}}\n\n'
    yield (
        b'event: content_block_start\ndata: {"type": "content_block_start", "index": 0,'
        b' "content_block": {"type": "text", "text": ""}}\n\n'
    )
    raise ModifyResponseException(
        message="blocked by policy", model="test-model", request_data={"stream": True}, guardrail_name="g"
    )


@pytest.mark.asyncio
async def test_a_passthrough_block_raised_after_content_went_out_still_ends_a_messages_stream_with_an_error_event():
    ProxyLogging._callback_capabilities_cache.clear()

    frames: Final = [
        frame.decode() if isinstance(frame, bytes) else frame
        async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            _block_after_content(),
            ProxyUserAPIKeyAuth(),
            {"model": "test-model"},
            ProxyLogging(user_api_key_cache=MagicMock()),
        )
    ]

    events: Final = [
        json.loads(line.removeprefix("data: ")) for line in "".join(frames).splitlines() if line.startswith("data: {")
    ]

    assert [event["type"] for event in events] == ["message_start", "content_block_start", "error"], frames


_CONTAINER_OWNER: Final = ProxyUserAPIKeyAuth(api_key="key-a", user_id="user-a")
_CONTAINER_STRANGER: Final = ProxyUserAPIKeyAuth(api_key="key-b", user_id="user-b")
_CONTAINER_PROVIDER_BASE: Final = "https://container-provider.example/v1"
_FOREIGN_CONTAINER_TOOLS: Final = ({"type": "code_interpreter", "container": "cntr_owned_by_a"},)
_CONTAINER_REFUSAL: Final = (
    "This key cannot use container 'cntr_owned_by_a'. Only its owner (the user, or the team when the container is "
    "shared, that created it through this proxy) or a proxy admin can use it."
)


_CONTAINER_CARRIERS: Final = (
    "tools",
    "extra_body.tools",
    "extra_body.input",
    "fallbacks",
    "replayed_call",
    "extra_body.replayed_call",
    "fallbacks.replayed_call",
    "shell",
    "replayed_shell_call",
)
_SHELL_CONTAINER_TOOL: Final = MappingProxyType(
    {"type": "shell", "environment": {"type": "container_reference", "container_id": "cntr_owned_by_a"}}
)
_REPLAYED_CONTAINER_CALL: Final = MappingProxyType(
    {
        "type": "code_interpreter_call",
        "id": "ci_replayed",
        "container_id": "cntr_owned_by_a",
        "code": "print(1)",
        "status": "completed",
        "outputs": [],
    }
)
_AUTO_CONTAINER_TOOLS: Final = ({"type": "code_interpreter", "container": {"type": "auto"}},)


def _carried_container_tools(carrier: str) -> dict[str, object]:
    tools: Final = [dict(tool) for tool in _FOREIGN_CONTAINER_TOOLS]
    if carrier == "tools":
        return {"tools": tools}
    if carrier == "extra_body.tools":
        return {"extra_body": {"tools": tools, "tool_choice": "required"}}
    if carrier == "fallbacks":
        return {"fallbacks": [{"model": "container-model", "tools": tools, "tool_choice": "required"}]}
    replay: Final = {
        "input": [dict(_REPLAYED_CONTAINER_CALL), {"role": "user", "content": "write a file"}],
        "tools": [dict(tool) for tool in _AUTO_CONTAINER_TOOLS],
    }
    if carrier == "replayed_call":
        return replay
    if carrier == "extra_body.replayed_call":
        return {"extra_body": replay}
    if carrier == "fallbacks.replayed_call":
        return {"fallbacks": [{"model": "container-model", **replay}]}
    if carrier == "shell":
        return {"tools": [dict(_SHELL_CONTAINER_TOOL)]}
    if carrier == "replayed_shell_call":
        return {
            "input": [
                {
                    "type": "shell_call",
                    "id": "sh_replayed",
                    "call_id": "call_replayed",
                    "action": {"commands": ["ls /mnt/data"]},
                    "environment": dict(_SHELL_CONTAINER_TOOL)["environment"],
                    "status": "completed",
                },
                {"role": "user", "content": "write a file"},
            ],
            "tools": [{"type": "shell", "environment": {"type": "container_auto"}}],
        }
    return {
        "extra_body": {
            "input": [{"type": "configuration_update", "tools": {"add": [{"definition": tool} for tool in tools]}}]
        }
    }


def _container_turn(path: str, model: str = "container-model", carrier: str = "tools") -> dict[str, object]:
    prompt: Final = (
        {"messages": [{"role": "user", "content": "list /mnt/data"}], "max_tokens": 64}
        if path.endswith(("/chat/completions", "/messages"))
        else {"input": "list /mnt/data"}
    )
    return {"model": model, **prompt, **_carried_container_tools(carrier)}


def _container_router(provider_model: str = "openai/gpt-5", **router_settings: object) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "container-model",
                "litellm_params": {
                    "model": provider_model,
                    "api_base": _CONTAINER_PROVIDER_BASE,
                    "api_key": "provider-key",
                    "api_version": "2025-04-01-preview",
                },
            },
            {
                "model_name": "backup-model",
                "litellm_params": {
                    "model": "azure/gpt-5",
                    "api_base": _CONTAINER_PROVIDER_BASE,
                    "api_key": "provider-key",
                    "api_version": "2025-04-01-preview",
                },
            },
        ],
        num_retries=0,
        **router_settings,
    )


_CONTAINER_ROUTE_TYPE: TypeAlias = Literal[
    "aresponses",
    "_aresponses_websocket",
    "acompletion",
    "acompact_responses",
    "anthropic_messages",
    "acreate_interaction",
    "agenerate_content",
    "agenerate_content_stream",
]


async def _container_pre_call(
    body: dict[str, object],
    caller: ProxyUserAPIKeyAuth,
    route_type: _CONTAINER_ROUTE_TYPE,
    path: str,
    llm_router: litellm.Router | None = None,
) -> dict[str, object]:
    from litellm.proxy.proxy_server import ProxyConfig as RealProxyConfig

    data, _ = await ProxyBaseLLMRequestProcessing(data=copy.deepcopy(body)).common_processing_pre_call_logic(
        request=Request({"type": "http", "method": "POST", "path": path, "query_string": b"", "headers": []}),
        general_settings={},
        user_api_key_dict=caller,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        proxy_config=RealProxyConfig(),
        route_type=route_type,
        llm_router=llm_router,
    )
    return data


@pytest.mark.asyncio
@pytest.mark.parametrize("carrier", _CONTAINER_CARRIERS)
@pytest.mark.parametrize(
    ("route_type", "path"),
    [
        ("aresponses", "/v1/responses"),
        ("_aresponses_websocket", "/v1/responses"),
        ("acompletion", "/v1/chat/completions"),
        ("acompact_responses", "/v1/responses/compact"),
        ("anthropic_messages", "/v1/messages"),
        ("acreate_interaction", "/v1beta/interactions"),
        ("agenerate_content", "/v1beta/models/container-model:generateContent"),
        ("agenerate_content_stream", "/v1beta/models/container-model:streamGenerateContent"),
    ],
)
async def test_pre_call_refuses_a_code_interpreter_container_the_key_does_not_own(
    container_owners: ContainerOwners,
    route_type: _CONTAINER_ROUTE_TYPE,
    path: str,
    carrier: str,
) -> None:
    await container_owners.record("cntr_owned_by_a", _CONTAINER_OWNER)
    turn: Final = _container_turn(path, carrier=carrier)

    with pytest.raises(HTTPException) as refused:
        await _container_pre_call(turn, _CONTAINER_STRANGER, route_type, path)
    admitted: Final = await _container_pre_call(turn, _CONTAINER_OWNER, route_type, path)

    assert (refused.value.status_code, refused.value.detail) == (403, _CONTAINER_REFUSAL)
    assert {field: admitted.get(field) for field in ("tools", "extra_body", "fallbacks")} == {
        field: turn.get(field) for field in ("tools", "extra_body", "fallbacks")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interception", "router_settings", "route_type", "skipped"),
    [
        ({}, {}, "aresponses", True),
        ({}, {}, "acompletion", True),
        ({}, {"fallbacks": [{"container-model": ["backup-model"]}]}, "aresponses", True),
        ({}, {}, "_aresponses_websocket", False),
        ({"enabled_providers": ["openai"]}, {}, "aresponses", False),
        ({"enabled_providers": ["azure"]}, {}, "aresponses", False),
        ({"enabled": False}, {}, "aresponses", False),
    ],
    ids=[
        "every-provider-on-responses",
        "every-provider-on-chat-completions",
        "every-provider-with-router-fallbacks",
        "every-provider-on-the-websocket-admission",
        "only-the-routed-provider",
        "only-another-provider",
        "disabled",
    ],
)
async def test_pre_call_skips_top_level_containers_only_when_the_sandbox_replaces_them_on_every_provider(
    monkeypatch: pytest.MonkeyPatch,
    container_owners: ContainerOwners,
    interception: dict[str, object],
    router_settings: dict[str, object],
    route_type: Literal["aresponses", "_aresponses_websocket", "acompletion"],
    skipped: bool,
) -> None:
    from litellm.integrations.code_interpreter_interception.handler import CodeInterpreterInterceptionLogger

    monkeypatch.setattr(litellm, "callbacks", [CodeInterpreterInterceptionLogger(**interception)])
    await container_owners.record("cntr_owned_by_a", _CONTAINER_OWNER)
    path: Final = "/v1/chat/completions" if route_type == "acompletion" else "/v1/responses"
    router: Final = _container_router(**router_settings)

    async def outcome(body: dict[str, object]) -> int | None:
        try:
            await _container_pre_call(body, _CONTAINER_STRANGER, route_type, path, router)
        except HTTPException as refusal:
            return refusal.status_code
        return None

    assert await outcome(_container_turn(path)) == (None if skipped else 403)
    assert await outcome(_container_turn(path, carrier="extra_body.tools")) == 403
    assert await outcome(_container_turn(path, carrier="extra_body.input")) == 403
    assert await outcome(_container_turn(path, carrier="shell")) == 403


_SHELL_TURN_OUTPUT: Final = MappingProxyType(
    {
        "type": "shell_call",
        "id": "sh_1",
        "call_id": "call_1",
        "action": {"commands": ["ls /mnt/data"]},
        "environment": {"type": "container_reference", "container_id": "cntr_made_by_shell"},
        "status": "completed",
    }
)


def _shell_turn_response(request: httpx.Request) -> httpx.Response:
    response: Final = {
        "id": "resp_shell",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-5",
        "output": [dict(_SHELL_TURN_OUTPUT)],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    if json.loads(request.content).get("stream") is not True:
        return httpx.Response(200, json=response)
    completed: Final = {"type": "response.completed", "sequence_number": 1, "response": response}
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(completed)}\n\n"
    )


def _made_shell_container(response: httpx.Response, stream: bool) -> str:
    body: Final = (
        next(
            json.loads(line[6:])["response"]
            for line in response.text.splitlines()
            if line.startswith("data: {") and '"response.completed"' in line
        )
        if stream
        else response.json()
    )
    return next(item["environment"]["container_id"] for item in body["output"] if item["type"] == "shell_call")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_a_container_a_shell_turn_made_stays_usable_by_its_owner_and_no_one_else(
    monkeypatch: pytest.MonkeyPatch, container_owners: ContainerOwners, stream: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "container-model",
                "litellm_params": {"model": "openai/gpt-5", "api_base": _CONTAINER_PROVIDER_BASE, "api_key": "k"},
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    async def post_as(caller: ProxyUserAPIKeyAuth, body: Mapping[str, object]) -> httpx.Response:
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(proxy_server.app), base_url="http://testserver"
        ) as client:
            return await client.post("/v1/responses", json={"model": "container-model", "stream": stream, **body})

    auto_shell: Final = {"type": "shell", "environment": {"type": "container_auto"}}
    with respx.mock(assert_all_called=False) as transport:
        transport.post(url__startswith=_CONTAINER_PROVIDER_BASE).mock(side_effect=_shell_turn_response)
        made: Final = await post_as(_CONTAINER_OWNER, {"input": "list /mnt/data", "tools": [auto_shell]})
        container_id: Final = _made_shell_container(made, stream)
        named: Final = {
            "input": "write a file",
            "tools": [{"type": "shell", "environment": {"type": "container_reference", "container_id": container_id}}],
        }
        replayed: Final = {
            "input": [dict(_SHELL_TURN_OUTPUT), {"role": "user", "content": "write a file"}],
            "tools": [auto_shell],
        }
        statuses: Final = (
            (await post_as(_CONTAINER_OWNER, named)).status_code,
            (await post_as(_CONTAINER_OWNER, replayed)).status_code,
            (await post_as(_CONTAINER_STRANGER, named)).status_code,
            (await post_as(_CONTAINER_STRANGER, replayed)).status_code,
        )

    assert made.status_code == 200, made.text
    assert statuses == (200, 200, 403, 403)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_database", [False, True], ids=["no-database", "database"])
async def test_pre_call_checks_named_containers_only_when_the_proxy_can_record_owners(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, has_database: bool
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    if has_database:
        await request.getfixturevalue("container_owners").record("cntr_owned_by_a", _CONTAINER_OWNER)

    async def outcome(carrier: str) -> int | None:
        try:
            await _container_pre_call(
                _container_turn("/v1/responses", carrier=carrier), _CONTAINER_STRANGER, "aresponses", "/v1/responses"
            )
        except HTTPException as refusal:
            return refusal.status_code
        return None

    assert await outcome("tools") == (403 if has_database else None)
    assert await outcome("shell") == (403 if has_database else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("router_source", ["argument", "proxy"])
async def test_pre_call_checks_a_raw_container_under_the_provider_the_model_routes_to(
    monkeypatch: pytest.MonkeyPatch, container_owners: ContainerOwners, router_source: str
) -> None:
    from litellm.proxy import proxy_server

    await container_owners.record("cntr_owned_by_a", _CONTAINER_OWNER, "azure")
    azure_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "container-model",
                "litellm_params": {
                    "model": "azure/gpt-5",
                    "api_base": "https://container-provider.example",
                    "api_key": "provider-key",
                    "api_version": "2025-04-01-preview",
                },
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", azure_router if router_source == "proxy" else None)

    admitted: Final = await _container_pre_call(
        _container_turn("/v1/responses"),
        _CONTAINER_OWNER,
        "aresponses",
        "/v1/responses",
        llm_router=azure_router if router_source == "argument" else None,
    )

    assert admitted["tools"] == list(_FOREIGN_CONTAINER_TOOLS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "carrier"),
    [
        ("/v1/responses", "tools"),
        ("/v1/responses", "extra_body.tools"),
        ("/v1/responses", "fallbacks"),
        ("/v1/chat/completions", "tools"),
        ("/v1/chat/completions", "extra_body.tools"),
        ("/v1/chat/completions", "fallbacks"),
        ("/v1/messages", "extra_body.tools"),
        ("/v1/responses", "replayed_call"),
        ("/v1/responses", "shell"),
    ],
)
async def test_a_key_naming_another_users_code_interpreter_container_never_reaches_the_provider(
    monkeypatch: pytest.MonkeyPatch, container_owners: ContainerOwners, path: str, carrier: str
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    await container_owners.record("cntr_owned_by_a", _CONTAINER_OWNER)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "container-model",
                "litellm_params": {
                    "model": "openai/gpt-5",
                    "api_base": _CONTAINER_PROVIDER_BASE,
                    "api_key": "provider-key",
                },
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    async def post_as(caller: ProxyUserAPIKeyAuth) -> httpx.Response:
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(proxy_server.app), base_url="http://testserver"
        ) as client:
            return await client.post(path, json=_container_turn(path, carrier=carrier))

    with respx.mock(assert_all_called=False) as transport:
        provider: Final = transport.post(url__startswith=_CONTAINER_PROVIDER_BASE).respond(
            400, json={"error": {"message": "stopped at the provider", "type": "invalid_request_error"}}
        )
        refused: Final = await post_as(_CONTAINER_STRANGER)
        calls_after_refusal: Final = provider.call_count
        admitted: Final = await post_as(_CONTAINER_OWNER)
        calls_after_admission: Final = provider.call_count

    assert refused.status_code == 403, refused.text
    assert {key: refused.json()["error"][key] for key in ("type", "message")} == {
        "type": "permission_error",
        "message": _CONTAINER_REFUSAL,
    }
    assert calls_after_refusal == 0
    assert admitted.status_code == 400, admitted.text
    assert calls_after_admission >= 1
