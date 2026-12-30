"""
Tests for litellm.litellm_core_utils.redact_messages.should_redact_message_logging

Covers the proxy flow where headers arrive in litellm_params["metadata"]["headers"]
but litellm_params["litellm_metadata"] is None.
"""

import asyncio
import copy
import importlib
import json
import logging
import os
import pickle
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import partial, reduce
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Final, NoReturn, Optional, Protocol, Union, runtime_checkable
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from fastapi.encoders import jsonable_encoder
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as MCPTool
from openai import AsyncOpenAI
from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import BaseModel, JsonValue, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import LOGGING_WORKER_MAX_TIME_PER_COROUTINE, REDACTED_BY_LITELLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import Field, Patch
from litellm.integrations.opentelemetry import OpenTelemetry
from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot, ShadowEvalLogger
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.redact_messages import (
    TokenDataCheckedFields,
    _redact_responses_api_output,
    _redacted_responses_api_response,
    fully_redacted_response_obj_for_custom_logger,
    perform_redaction,
    redacted_model_call_details_for_custom_logger,
    redacted_standard_logging_payload,
    should_redact_message_logging,
)
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRPageDimensions, OCRResponse, OCRUsageInfo
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.proxy.spend_tracking.compression_savings import extract_compression_saved_tokens
from litellm.responses.main import mock_responses_api_response
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.decisions import (
    ChoiceAnswer,
    DecisionsResponse,
    DecisionsUsage,
    OpenAIChoiceAnswer,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
)
from litellm.types.extraction import ExtractionAnswer, ExtractionResponse, ExtractionUsage
from litellm.types.interactions.generated import InteractionsAPIResponse
from litellm.types.llms.openai import (
    HttpxBinaryResponseContent,
    OpenAIFileObject,
    OutputTextDeltaEvent,
    ResponseCompletedEvent,
)
from litellm.types.rerank import RerankResponse
from litellm.types.responses.main import build_web_search_call
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import (
    ChatCompletionAudioResponse,
    ImageResponse,
    LiteLLMBatch,
    LiteLLMRealtimeStreamLoggingObject,
    ModelResponse,
    ModelResponseStream,
    ResponsesAPIResponse,
    StandardLoggingPayload,
    TextCompletionResponse,
    TranscriptionResponse,
    Usage,
)
from litellm.types.videos.main import VideoObject
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

SECRET: Final = "private-redaction-canary"
SIGNATURE: Final = "opaque-thought-signature"


def _provider_fields() -> dict[str, object]:
    return {
        "reasoning_content": SECRET,
        "reasoning": SECRET,
        "reasoning_text": SECRET,
        "json_mode_preamble_text": SECRET,
        "reasoning_details": [{"type": "reasoning.text", "text": SECRET, "index": 0, "format": "unknown"}],
        "thinking_blocks": [{"type": "thinking", "thinking": SECRET}],
        "reasoningContentBlocks": [{"reasoningText": {"text": SECRET}}],
        "reasoningContent": {"reasoningText": {"text": SECRET}},
        "annotations": [{"type": "file", "file": {"name": "notes.pdf", "content": [{"type": "text", "text": SECRET}]}}],
        "citations": [{"cited_text": SECRET}],
        "citationsContent": [{"citations": [{"location": {}}], "content": [{"text": SECRET}]}],
        "citation": {"type": "char_location", "cited_text": SECRET},
        "web_search_calls": [{"type": "web_search_call", "action": {"type": "search", "query": SECRET}}],
        "web_search_results": [{"type": "web_search_tool_result", "content": [{"title": SECRET}]}],
        "tool_results": [{"type": "web_fetch_tool_result", "content": {"text": SECRET}}],
        "code_interpreter_results": [{"stdout": SECRET}],
        "search_results": [{"object": "vector_store.search_results.page", "data": [{"content": [{"text": SECRET}]}]}],
        "rerank_results": {"results": [{"document": {"text": SECRET}}]},
        "executed_tools": [{"type": "search", "search_results": {"results": [{"content": SECRET}]}}],
        "custom_outputs": {"answer": SECRET},
        "tool_search_items": [{"type": "tool_search_output", "tools": [{"description": SECRET}]}],
        "compaction_blocks": [{"type": "compaction", "content": SECRET, "signature": "compaction-signature"}],
        "compaction_start": {"type": "compaction", "content": SECRET},
        "compaction_delta": {"type": "compaction_delta", "content": SECRET},
        "thought_signatures": [SIGNATURE],
    }


def _request_params(metadata: dict[str, object]) -> dict[str, object]:
    return {
        "metadata": metadata,
        "proxy_server_request": {
            "url": "http://localhost/v1/chat/completions",
            "body": {
                "model": "redaction-model",
                "system": "kept-system",
                "messages": [{"role": "user", "content": SECRET}],
                "metadata": metadata,
            },
        },
    }


@pytest.mark.parametrize("shape", ["object", "dict_message", "dict_delta"])
def test_redaction_reuses_message_rules_for_request_body_and_provider_fields(shape: str) -> None:
    response: Final = ModelResponse(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": SECRET, "provider_specific_fields": _provider_fields()},
            }
        ]
    )
    result: Final = (
        response
        if shape == "object"
        else {"choices": [{"index": 0, "delta": {"content": SECRET, "provider_specific_fields": _provider_fields()}}]}
        if shape == "dict_delta"
        else response.model_dump()
    )
    original_result: Final = copy.deepcopy(result)
    params: Final = _request_params({"session_id": "session"})
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    redacted: Final = perform_redaction(details, result)

    assert SECRET not in str(redacted) and SECRET not in str(details), (redacted, details)
    assert SIGNATURE in str(redacted)
    body: Final = details["litellm_params"]["proxy_server_request"]["body"]
    assert body["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert body["system"] == "kept-system" and body["model"] == "redaction-model"
    assert body["metadata"] is params["metadata"]
    assert result == original_result and params == original_params


@pytest.mark.parametrize("shape", ["object", "stream_object", "dict_message", "dict_delta"])
def test_redaction_drops_citation_annotations(shape: str) -> None:
    annotation: Final = {
        "type": "url_citation",
        "url_citation": {
            "start_index": 0,
            "end_index": 6,
            "title": SECRET,
            "url": f"https://intranet.example.com/{SECRET}",
        },
    }
    body: Final = {"role": "assistant", "content": SECRET, "annotations": [annotation]}
    result: Final = (
        ModelResponse(choices=[{"index": 0, "message": body}])
        if shape == "object"
        else ModelResponseStream(choices=[{"index": 0, "delta": body}])
        if shape == "stream_object"
        else ModelResponse(choices=[{"index": 0, "message": body}]).model_dump()
        if shape == "dict_message"
        else {"choices": [{"index": 0, "delta": copy.deepcopy(body)}]}
    )
    original_result: Final = copy.deepcopy(result)

    redacted: Final = perform_redaction({"litellm_params": _request_params({})}, result)

    assert SECRET not in str(redacted), redacted
    assert result == original_result


@pytest.mark.parametrize("shape", ["object", "dict"])
def test_redaction_drops_citation_annotations_in_responses_api_output(shape: str) -> None:
    annotation: Final = {
        "type": "url_citation",
        "start_index": 0,
        "end_index": 6,
        "title": SECRET,
        "url": f"https://intranet.example.com/{SECRET}",
    }
    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        model="us.amazon.nova-2-lite-v1:0",
        object="response",
        status="completed",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": SECRET, "annotations": [annotation]}],
            }
        ],
    )
    result: Final = response if shape == "object" else response.model_dump()
    original_result: Final = copy.deepcopy(result)

    redacted: Final = perform_redaction({}, result)

    assert SECRET not in str(redacted), redacted
    assert result == original_result


def _reasoning_items() -> list[dict[str, object]]:
    return [{"type": "reasoning", "id": "rs_redaction", "summary": [{"type": "summary_text", "text": SECRET}]}]


def _message_response() -> ModelResponse:
    return ModelResponse(
        choices=[
            {"index": 0, "message": {"role": "assistant", "content": "answer", "reasoning_items": _reasoning_items()}}
        ]
    )


def _delta_choices() -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": {"content": "answer", "reasoning_items": _reasoning_items()}}]}


@pytest.mark.parametrize(
    ("details", "result"),
    [
        pytest.param({}, _message_response(), id="message_object"),
        pytest.param({}, _message_response().model_dump(), id="message_dict"),
        pytest.param({}, _delta_choices(), id="delta_dict"),
        pytest.param(
            {"stream": True, "complete_streaming_response": ModelResponseStream(**_delta_choices())},
            None,
            id="stream_chunk",
        ),
        pytest.param({"standard_logging_object": {"response": _message_response().model_dump()}}, None, id="logged"),
        pytest.param({"standard_logging_object": {"response": _delta_choices()}}, None, id="logged_delta"),
    ],
)
def test_redaction_hides_reasoning_item_summaries(details: dict[str, object], result: object) -> None:
    assert SECRET in str(details) + str(result)

    redacted: Final = perform_redaction(details, result)

    assert SECRET not in str(redacted) and SECRET not in str(details), (redacted, details)


def test_an_opted_out_callback_gets_a_text_completion_with_its_answer_redacted() -> None:
    logprobs: Final = {
        "tokens": [SECRET],
        "token_logprobs": [-0.1],
        "text_offset": [0],
        "top_logprobs": [{SECRET: -0.1}],
    }
    response: Final = TextCompletionResponse(
        choices=[{"index": 0, "text": SECRET, "logprobs": logprobs, "finish_reason": "stop"}]
    )

    redacted: Final = fully_redacted_response_obj_for_custom_logger(response, CustomLogger(message_logging=False))

    assert isinstance(redacted, TextCompletionResponse)
    assert redacted.choices[0].text == "redacted-by-litellm"
    assert SECRET not in redacted.model_dump_json()
    assert response.choices[0].text == SECRET, "the caller's own response is not redacted"


def _as_plain_data(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return {key: _as_plain_data(item) for key, item in value.items()}
    return [_as_plain_data(item) for item in value] if isinstance(value, list) else value


def _nested_values(value: object) -> list[object]:
    children: Final = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [value, *chain.from_iterable(map(_nested_values, children))]


def _logprob_tokens() -> list[dict[str, object]]:
    token: Final[dict[str, object]] = {"token": SECRET, "bytes": list(SECRET.encode()), "logprob": -0.1}
    return [{**token, "top_logprobs": [token]}]


def _chat_choice_with_logprobs(body: str) -> dict[str, object]:
    return {
        "index": 0,
        body: {"role": "assistant", "content": SECRET},
        "logprobs": {"content": _logprob_tokens(), "refusal": None},
    }


@pytest.mark.parametrize("shape", ["object", "dict", "standard", "stream_chunk", "opted_out_callback"])
def test_redaction_drops_the_answer_tokens_in_chat_logprobs_from_the_logged_response_only(shape: str) -> None:
    response: Final = ModelResponse(choices=[_chat_choice_with_logprobs("message")])
    chunk: Final = ModelResponseStream(choices=[_chat_choice_with_logprobs("delta")])
    details: Final[dict[str, object]] = (
        {"stream": True, "complete_streaming_response": chunk}
        if shape == "stream_chunk"
        else {"standard_logging_object": {"response": response.model_dump()}}
        if shape == "standard"
        else {}
    )

    redacted: Final = (
        fully_redacted_response_obj_for_custom_logger(response, CustomLogger(message_logging=False))
        if shape == "opted_out_callback"
        else perform_redaction(details, response.model_dump() if shape == "dict" else response)
    )

    logged: Final = _as_plain_data([redacted, details])
    assert SECRET not in json.dumps(logged), logged
    assert list(SECRET.encode()) not in _nested_values(logged), logged
    assert response.choices[0].logprobs.content[0].token == SECRET, "the caller's own response keeps its logprobs"


@pytest.mark.parametrize("shape", ["object", "dict", "standard", "stream"])
def test_redaction_drops_the_answer_tokens_in_responses_api_logprobs_from_the_logged_response_only(shape: str) -> None:
    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        model="gpt-5.6",
        object="response",
        status="completed",
        output=[
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": SECRET, "annotations": [], "logprobs": _logprob_tokens()}],
            }
        ],
    )
    details: Final[dict[str, object]] = (
        {"stream": True, "complete_streaming_response": copy.deepcopy(response)} if shape == "stream" else {}
    )

    redacted: Final = (
        redacted_standard_logging_payload({"response": response.model_dump()})
        if shape == "standard"
        else perform_redaction(details, response.model_dump() if shape == "dict" else response)
    )

    logged: Final = _as_plain_data([redacted, details])
    assert SECRET not in json.dumps(logged), logged
    assert list(SECRET.encode()) not in _nested_values(logged), logged
    assert REDACTED_BY_LITELLM in json.dumps(logged), logged
    assert response.output[0].content[0].logprobs[0].token == SECRET, "the caller's own response keeps its logprobs"


def test_redaction_hides_the_answer_of_a_responses_api_reply_the_client_gets_as_sent() -> None:
    served: Final = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-5.6",
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_1",
                "created_at": 1,
                "model": "gpt-5.6",
                "object": "response",
                "status": "completed",
                "truncation": "",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": SECRET, "annotations": []}],
                    }
                ],
            },
        ),
        logging_obj=Logging(
            model="gpt-5.6",
            messages=[],
            stream=False,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        ),
    )

    logged: Final = _as_plain_data(perform_redaction({}, served))

    assert SECRET not in json.dumps(logged), logged
    assert REDACTED_BY_LITELLM in json.dumps(logged), logged
    assert jsonable_encoder(served)["output"][0]["content"][0]["text"] == SECRET


def test_redaction_logs_a_responses_api_reply_whose_tool_choice_lists_allowed_tools() -> None:
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": "required",
        "tools": [{"type": "function", "name": "get_weather"}, {"type": "clock"}],
    }
    served: Final = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-5.6",
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_1",
                "created_at": 1,
                "model": "gpt-5.6",
                "object": "response",
                "status": "completed",
                "tool_choice": tool_choice,
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": SECRET, "annotations": []}],
                    }
                ],
            },
        ),
        logging_obj=Logging(
            model="gpt-5.6",
            messages=[],
            stream=False,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        ),
    )

    logged: Final = _as_plain_data(perform_redaction({}, served))

    assert SECRET not in json.dumps(logged), logged
    assert isinstance(logged, dict) and logged["tool_choice"] == tool_choice
    assert jsonable_encoder(served)["tool_choice"] == tool_choice


def test_an_opted_out_callback_gets_neither_the_prompt_nor_the_answer_of_a_stream_chunk() -> None:
    prompt_fields: Final = {"prompt_token_ids": [151644, 872], "prompt_text": f"<|im_start|>user\n{SECRET}"}
    chunk: Final = ModelResponseStream(
        choices=[litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content=SECRET))], **prompt_fields
    )

    redacted: Final = fully_redacted_response_obj_for_custom_logger(chunk, CustomLogger(message_logging=False))

    assert SECRET not in str(redacted)
    assert "151644" not in str(redacted)
    assert chunk.model_dump(include=set(prompt_fields)) == prompt_fields, "the caller's own chunk is not redacted"


def test_an_opted_out_callback_gets_no_result_when_there_is_none() -> None:
    assert fully_redacted_response_obj_for_custom_logger(None, CustomLogger(message_logging=False)) is None


@pytest.mark.parametrize("shape", ["object", "dict_message", "dict_delta"])
def test_redaction_redacts_a_chat_refusal(shape: str) -> None:
    response: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": None, "refusal": SECRET}}]
    )
    result: Final = (
        response
        if shape == "object"
        else {"choices": [{"index": 0, "delta": {"refusal": SECRET}}]}
        if shape == "dict_delta"
        else response.model_dump()
    )

    redacted: Final = perform_redaction({"litellm_params": _request_params({})}, result)

    assert SECRET not in str(redacted), redacted


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_redacts_a_delta_refusal(key: str) -> None:
    response: Final = ModelResponseStream(
        choices=[litellm.utils.StreamingChoices(delta=litellm.utils.Delta(refusal=SECRET))]
    )

    perform_redaction({"stream": True, key: response}, None)

    assert SECRET not in str(response.choices[0].delta), response


def test_redaction_redacts_reasoning_copied_into_hidden_params_in_place() -> None:
    hidden_params: Final = {"model_id": "deployment", "provider_specific_fields": _provider_fields()}
    original_hidden_params: Final = copy.deepcopy(hidden_params)
    metadata: Final[dict[str, object]] = {"session_id": "session", "hidden_params": hidden_params}
    params: Final = _request_params(metadata)
    details: Final[dict[str, object]] = {"litellm_params": params}

    perform_redaction(details, None)

    assert details["litellm_params"]["metadata"] is metadata
    assert SECRET not in str(details), details
    assert metadata["hidden_params"]["model_id"] == "deployment"
    assert metadata["hidden_params"]["provider_specific_fields"]["thought_signatures"] == [SIGNATURE]
    assert hidden_params == original_hidden_params


def test_per_callback_redaction_leaves_shared_request_body_and_hidden_params() -> None:
    metadata: Final[dict[str, object]] = {"hidden_params": {"provider_specific_fields": _provider_fields()}}
    params: Final = _request_params(metadata)
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    perform_redaction(details, None, redact_streaming_responses=False)

    assert details["litellm_params"] == original_params


def _hidden_web_search_fields() -> dict[str, object]:
    return {
        "web_search_calls": [{"id": "ws_1", "type": "web_search_call", "action": {"type": "search", "query": SECRET}}],
        "server_tool_calls": [
            {
                "id": "srvtoolu_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": json.dumps({"query": SECRET})},
            }
        ],
        "web_search_results": [{"title": SECRET, "url": "https://example.com"}],
    }


def test_an_opted_out_callback_gets_no_search_query_in_the_response_hidden_params() -> None:
    response: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": "answer"}}])
    response._hidden_params = {"model_id": "deployment", "provider_specific_fields": _hidden_web_search_fields()}

    redacted: Final = fully_redacted_response_obj_for_custom_logger(response, CustomLogger(message_logging=False))

    assert isinstance(redacted, ModelResponse)
    assert SECRET not in str(redacted._hidden_params), redacted._hidden_params
    assert redacted._hidden_params["model_id"] == "deployment"
    assert SECRET in str(response._hidden_params), "the caller's response must keep its fields"


def test_an_opted_out_callback_gets_no_search_query_in_its_metadata_hidden_params() -> None:
    metadata: Final[dict[str, object]] = {
        "hidden_params": {"model_id": "deployment", "provider_specific_fields": _hidden_web_search_fields()}
    }
    details: Final[dict[str, object]] = {"litellm_params": _request_params(metadata)}
    shared: Final = copy.deepcopy(details)

    redacted: Final = redacted_model_call_details_for_custom_logger(details, CustomLogger(message_logging=False))

    assert SECRET not in str(redacted["litellm_params"]["metadata"]["hidden_params"]), redacted
    assert redacted["litellm_params"]["metadata"]["hidden_params"]["model_id"] == "deployment"
    assert details == shared, "the spend log and the other callbacks read the shared details"


def test_logger_level_redaction_redacts_its_copy_of_the_request_body() -> None:
    params: Final = _request_params({"session_id": "session"})
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    redacted: Final = CustomLogger(
        turn_off_message_logging=True
    ).redact_standard_logging_payload_from_model_call_details(details)

    assert SECRET not in str(redacted["litellm_params"]), redacted
    assert details["litellm_params"] == original_params


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_redacts_delta_provider_fields_without_touching_the_chunk_dict(key: str) -> None:
    fields: Final = _provider_fields()
    response: Final = ModelResponseStream(
        choices=[
            litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content=SECRET, provider_specific_fields=fields))
        ]
    )
    details: Final[dict[str, object]] = {"stream": True, key: response}

    perform_redaction(details, None)

    assert SECRET not in str(response.choices[0].delta), response
    assert response.choices[0].delta.provider_specific_fields["thought_signatures"] == [SIGNATURE]
    assert fields == _provider_fields()


def _audio_response() -> ModelResponse:
    return ModelResponse(
        choices=[
            litellm.Choices(
                message=litellm.Message(
                    content=None,
                    audio=ChatCompletionAudioResponse(data=SECRET, expires_at=1, transcript="", id="audio_1"),
                )
            )
        ]
    )


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_redaction_drops_audio_from_logged_response_objects_without_touching_the_client_response(key: str) -> None:
    client_response: Final = _audio_response()
    details: Final[dict[str, object]] = {"stream": True, key: _audio_response()}

    redacted: Final = perform_redaction(details, client_response)

    assert SECRET not in str(redacted), redacted
    assert SECRET not in str(details[key]), details[key]
    assert client_response.choices[0].message.audio is not None
    assert client_response.choices[0].message.audio.data == SECRET


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_drops_delta_audio(key: str) -> None:
    response: Final = ModelResponseStream(
        choices=[litellm.utils.StreamingChoices(delta=litellm.utils.Delta(audio={"data": SECRET}))]
    )
    details: Final[dict[str, object]] = {"stream": True, key: response}

    perform_redaction(details, None)

    assert SECRET not in str(response.choices[0].delta), response


_IMAGE_URL: Final = f"https://example.com/generated.png?signature={SECRET}"


def _image_response() -> ModelResponse:
    return ModelResponse(
        choices=[
            litellm.Choices(
                message=litellm.Message(
                    content=None,
                    images=[{"index": 0, "type": "image_url", "image_url": {"url": _IMAGE_URL}}],
                )
            )
        ]
    )


@pytest.mark.parametrize("shape", ["object", "dict", "standard"])
def test_redaction_drops_generated_images_from_the_logged_chat_response_only(shape: str) -> None:
    client_response: Final = _image_response()

    redacted: Final = (
        redacted_standard_logging_payload({"response": client_response.model_dump()})
        if shape == "standard"
        else perform_redaction({}, client_response if shape == "object" else client_response.model_dump())
    )

    assert SECRET not in str(redacted), redacted
    assert client_response.choices[0].message.images == [
        {"index": 0, "type": "image_url", "image_url": {"url": _IMAGE_URL}}
    ]


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_drops_delta_images(key: str) -> None:
    response: Final = ModelResponseStream(
        choices=[
            litellm.utils.StreamingChoices(
                delta=litellm.utils.Delta(images=[{"index": 0, "type": "image_url", "image_url": {"url": _IMAGE_URL}}])
            )
        ]
    )

    perform_redaction({"stream": True, key: response}, None)

    assert SECRET not in str(response.choices[0].delta), response


@pytest.mark.parametrize("shape", ["object", "dict", "standard"])
def test_redaction_hides_the_image_generation_result_in_responses_api_output(shape: str) -> None:
    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        model="gpt-5.6",
        object="response",
        status="completed",
        output=[{"id": "ig_1", "type": "image_generation_call", "status": "completed", "result": SECRET}],
    )

    redacted: Final = (
        redacted_standard_logging_payload({"response": response.model_dump()})["response"]
        if shape == "standard"
        else perform_redaction({}, response if shape == "object" else response.model_dump())
    )

    item: Final = redacted.output[0].model_dump() if shape == "object" else redacted["output"][0]
    assert (item["id"], item["status"], item["result"]) == ("ig_1", "completed", REDACTED_BY_LITELLM)
    assert response.output[0].result == SECRET


_SECRET_URL: Final = f"https://example.com/?q={SECRET}"
_WEB_SEARCH_CALL: Final = TypeAdapter(ResponseFunctionWebSearch)


def _claude_fetch_call() -> ResponseFunctionWebSearch:
    return build_web_search_call(
        "srvtoolu_01Fetch", {"url": _SECRET_URL}, {"content": []}, status="in_progress", tool_name="web_fetch"
    )


def _web_call_summaries(
    calls: Mapping[str, object] | Iterable[object],
) -> list[tuple[str, str | None, dict[str, object]]]:
    items: Final = calls.values() if isinstance(calls, dict) else calls
    return [
        (call.id, call.status, call.action.model_dump(exclude_none=True))
        for call in (_WEB_SEARCH_CALL.validate_python(item) for item in items)
    ]


@pytest.mark.parametrize("shape", ["object", "dict"])
def test_redaction_hides_claude_server_call_inputs_but_keeps_the_calls(shape: str) -> None:
    response: Final = ModelResponse(
        model="claude-opus-5-5",
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01Fetch",
                                "type": "function",
                                "function": {"name": "web_fetch", "arguments": json.dumps({"url": _SECRET_URL})},
                            }
                        ],
                        "web_search_calls": [
                            _claude_fetch_call(),
                            build_web_search_call(
                                "srvtoolu_01Search", {"query": SECRET}, {"content": []}, status="in_progress"
                            ),
                        ],
                    },
                }
            }
        ],
    )
    result: Final = response if shape == "object" else response.model_dump()

    redacted: Final = perform_redaction({}, result)

    message: Final = (
        redacted.choices[0].message if shape == "object" else SimpleNamespace(**redacted["choices"][0]["message"])
    )
    fields: Final = message.provider_specific_fields
    assert fields["server_tool_calls"][0]["id"] == "srvtoolu_01Fetch"
    assert fields["server_tool_calls"][0]["function"] == {"name": "web_fetch", "arguments": REDACTED_BY_LITELLM}
    assert _web_call_summaries(fields["web_search_calls"]) == [
        ("ws_srvtoolu_01Fetch", "in_progress", {"type": "open_page", "url": REDACTED_BY_LITELLM}),
        ("ws_srvtoolu_01Search", "in_progress", {"type": "search", "query": REDACTED_BY_LITELLM}),
    ]
    assert SECRET not in str(redacted), redacted
    assert SECRET in str(result)


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_hides_the_hosted_copy_of_a_claude_web_fetch(key: str) -> None:
    response: Final = ModelResponseStream(
        choices=[
            litellm.utils.StreamingChoices(
                delta=litellm.utils.Delta(
                    provider_specific_fields={"web_search_calls": {"srvtoolu_01Fetch": _claude_fetch_call()}}
                )
            )
        ]
    )

    perform_redaction({"stream": True, key: response}, None)

    assert _web_call_summaries(response.choices[0].delta.provider_specific_fields["web_search_calls"]) == [
        ("ws_srvtoolu_01Fetch", "in_progress", {"type": "open_page", "url": REDACTED_BY_LITELLM})
    ]


@pytest.mark.parametrize("shape", ["object", "dict"])
def test_redaction_hides_web_search_call_actions_in_responses_api_output(shape: str) -> None:
    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        model="claude-opus-5-5",
        object="response",
        status="completed",
        output=[
            build_web_search_call("srvtoolu_01Fetch", {"url": _SECRET_URL}, {"content": []}, tool_name="web_fetch"),
            build_web_search_call("srvtoolu_01Search", {"query": SECRET}, {"content": []}),
        ],
    )
    result: Final = response if shape == "object" else response.model_dump()

    redacted: Final = perform_redaction({}, result)

    output: Final = redacted.output if shape == "object" else redacted["output"]
    assert _web_call_summaries(output) == [
        ("ws_srvtoolu_01Fetch", "completed", {"type": "open_page", "url": REDACTED_BY_LITELLM}),
        ("ws_srvtoolu_01Search", "completed", {"type": "search", "query": REDACTED_BY_LITELLM}),
    ]
    assert SECRET in str(result)


@pytest.mark.parametrize("shape", ["object", "dict"])
def test_redaction_hides_a_compaction_summary_in_responses_api_output(shape: str) -> None:
    response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        model="claude-sonnet-5-5",
        object="response",
        status="completed",
        output=[
            {
                "type": "compaction",
                "id": "cmp_1",
                "encrypted_content": json.dumps({"type": "compaction", "content": SECRET}),
            }
        ],
    )
    result: Final = response if shape == "object" else response.model_dump()

    redacted: Final = perform_redaction({}, result)

    assert SECRET not in str(redacted), redacted
    assert SECRET in str(result)


@pytest.mark.parametrize("surface", ("typed", "dict", "standard", "callback", "helper"))
def test_responses_redaction_removes_instructions_without_changing_the_response(surface: str) -> None:
    response: Final = litellm.ResponsesAPIResponse.model_validate(
        {
            **mock_responses_api_response("private answer").model_dump(),
            "instructions": "private system instructions",
            "reasoning": {"effort": "low", "summary": "auto"},
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_test",
                    "summary": [{"type": "summary_text", "text": "private reasoning"}],
                },
                {
                    "type": "function_call",
                    "id": "fc_test",
                    "call_id": "call_test",
                    "name": "lookup",
                    "arguments": "private arguments",
                },
            ],
        }
    )
    original: Final = response.model_dump()
    payload: Final = {"response": copy.deepcopy(original), "model": "test-model"}
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True

    surfaces: Final = {
        "typed": lambda: perform_redaction({}, response).model_dump(),
        "dict": lambda: perform_redaction({}, original),
        "helper": lambda: _redacted_responses_api_response(original),
        "standard": lambda: redacted_standard_logging_payload(payload)["response"],
        "callback": lambda: logger.redact_standard_logging_payload_from_model_call_details(
            {"standard_logging_object": payload}
        )["standard_logging_object"]["response"],
    }
    redacted: Final = surfaces[surface]()

    assert redacted == {
        **original,
        "instructions": "redacted-by-litellm",
        **({"reasoning": None} if surface == "typed" else {}),
        "output": [
            {**original["output"][0], "summary": [{"type": "summary_text", "text": "redacted-by-litellm"}]},
            {**original["output"][1], "arguments": "redacted-by-litellm"},
        ],
    }
    assert "private" not in json.dumps(redacted)
    assert response.model_dump() == original
    assert payload["response"] == original


@pytest.mark.parametrize("key", ("complete_streaming_response", "async_complete_streaming_response"))
@pytest.mark.parametrize("redaction", ("global", "custom_logger"))
def test_streaming_responses_redact_instructions_without_changing_the_client_response(key: str, redaction: str) -> None:
    response: Final = mock_responses_api_response("private answer").model_copy(
        update={"instructions": "private system instructions"}
    )
    original: Final = response.model_dump()
    details: Final = {"stream": True, key: response}
    if redaction == "global":
        perform_redaction(details, result=None)
    redacted_details: Final = (
        redacted_model_call_details_for_custom_logger(details, CustomLogger(message_logging=False))
        if redaction == "custom_logger"
        else details
    )

    assert redacted_details[key].instructions == "redacted-by-litellm"
    assert "private" not in json.dumps(redacted_details[key].model_dump())
    assert response.model_dump() == original


@pytest.fixture(autouse=True)
def _reset_global_redaction():
    """Ensure the global setting is off for every test."""
    original = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = False
    yield
    litellm.turn_off_message_logging = original


def _make_model_call_details(
    metadata_headers=None,
    litellm_metadata=None,
    metadata=None,
    standard_callback_dynamic_params=None,
):
    """Build a model_call_details dict that mimics real proxy/SDK flows."""
    litellm_params = {}
    if metadata is not None:
        litellm_params["metadata"] = metadata
    elif metadata_headers is not None:
        litellm_params["metadata"] = {"headers": metadata_headers}
    else:
        litellm_params["metadata"] = {}

    # get_litellm_params always sets this key (even when value is None)
    litellm_params["litellm_metadata"] = litellm_metadata

    details = {"litellm_params": litellm_params}
    if standard_callback_dynamic_params is not None:
        details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    return details


class TestShouldRedactMessageLogging:
    """Unit tests for should_redact_message_logging()."""

    # ---- proxy flow: headers in metadata, litellm_metadata is None ----

    def test_enable_redaction_via_x_header_proxy_flow(self):
        """x-litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_enable_redaction_via_old_header_proxy_flow(self):
        """litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_disable_redaction_via_header_proxy_flow(self):
        """Core helper still honors the explicit disable-redaction header."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_disable_redaction_via_header_when_global_off(self):
        """litellm-disable-message-redaction is still honored when global redaction is off."""
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    # ---- SDK direct-call flow: headers in litellm_metadata ----

    def test_enable_redaction_via_header_in_litellm_metadata(self):
        """Headers inside litellm_metadata (SDK direct call) should work."""
        details = _make_model_call_details(
            litellm_metadata={"headers": {"x-litellm-enable-message-redaction": "true"}},
        )
        assert should_redact_message_logging(details) is True

    # ---- no headers at all ----

    def test_no_headers_defaults_to_global_off(self):
        """Without headers, falls back to global setting (False)."""
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_no_headers_global_on(self):
        """Without headers, respects global turn_off_message_logging=True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    # ---- dynamic params take precedence ----

    def test_dynamic_param_enables_redaction(self):
        """Dynamic turn_off_message_logging=True should enable redaction."""
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": True},
        )
        assert should_redact_message_logging(details) is True

    def test_dynamic_param_false_overrides_header(self):
        """Dynamic turn_off_message_logging=False should take precedence over enable header."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    def test_dynamic_param_false_overrides_global_redaction(self):
        """Dynamic turn_off_message_logging=False should take precedence."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    # ---- non-dict metadata safety ----

    def test_both_metadata_fields_none(self):
        """When both litellm_metadata and metadata are None, should not raise."""
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_both_metadata_fields_none_global_on(self):
        """When both metadata fields are None but global is on, should still return True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True


class TestPerformRedaction:
    def test_redacts_standard_logging_and_responses_api_dicts(self):
        details = {
            "messages": [{"role": "user", "content": "sensitive input"}],
            "prompt": "sensitive prompt",
            "input": "sensitive input",
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive input"}],
                "response": {
                    "output": [
                        {"text": "top-level text"},
                        {"content": [{"text": "nested text"}]},
                        {"type": "reasoning", "summary": [{"text": "reasoning"}]},
                    ],
                    "usage": {"total_tokens": 1},
                },
            },
        }
        result = {
            "output": [
                {"text": "top-level result"},
                {"content": [{"text": "nested result"}, "non-dict content item"]},
                {"type": "reasoning", "summary": [{"text": "reasoning result"}]},
            ],
            "usage": {"total_tokens": 1},
        }

        redacted = perform_redaction(details, result)

        assert details["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
        assert details["prompt"] == ""
        assert details["input"] == ""

        logged_response = details["standard_logging_object"]["response"]
        assert logged_response["usage"] == {"total_tokens": 1}
        assert logged_response["output"][0]["text"] == "redacted-by-litellm"
        assert logged_response["output"][1]["content"][0]["text"] == ("redacted-by-litellm")
        assert logged_response["output"][2]["summary"][0]["text"] == ("redacted-by-litellm")

        assert redacted["usage"] == {"total_tokens": 1}
        assert redacted["output"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][1]["content"][1] == "non-dict content item"
        assert redacted["output"][2]["summary"][0]["text"] == "redacted-by-litellm"
        assert result["output"][0]["text"] == "top-level result"

    def test_redacts_model_response_dict_choices(self):
        result = {
            "choices": [
                {
                    "message": {
                        "content": "message content",
                        "reasoning_content": "message reasoning",
                        "thinking_blocks": ["thinking"],
                        "audio": {"data": "audio"},
                    }
                },
                {
                    "delta": {
                        "content": "delta content",
                        "reasoning_content": "delta reasoning",
                        "thinking_blocks": ["delta thinking"],
                        "audio": {"data": "audio"},
                    }
                },
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = redacted["choices"][1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_standard_logging_model_response_dict_choices(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "message content",
                                "reasoning_content": "message reasoning",
                                "thinking_blocks": ["thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                        {
                            "delta": {
                                "content": "delta content",
                                "reasoning_content": "delta reasoning",
                                "thinking_blocks": ["delta thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                    ]
                }
            }
        }

        perform_redaction(details, None)

        choices = details["standard_logging_object"]["response"]["choices"]
        message = choices[0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = choices[1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_text_completion_choices_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "object": "text_completion",
                    "choices": [
                        {"text": " Paris.", "finish_reason": "stop", "index": 0},
                        {"text": "\n\nBlue", "finish_reason": "length", "index": 1},
                    ],
                }
            }
        }

        perform_redaction(details, None)

        assert details["standard_logging_object"]["response"]["choices"] == [
            {"text": "redacted-by-litellm", "finish_reason": "stop", "index": 0},
            {"text": "redacted-by-litellm", "finish_reason": "length", "index": 1},
        ]

    def test_redacts_token_ids_that_decode_to_the_completion(self):
        details = {
            "stream": True,
            "complete_streaming_response": litellm.ModelResponse(
                choices=[
                    litellm.Choices(message=litellm.Message(content="secret", role="assistant"), token_ids=[20, 11])
                ]
            ),
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "token_ids": [20, 11],
                            "message": {"content": "secret", "provider_specific_fields": {"token_ids": [20, 11]}},
                        },
                        {"text": " Paris.", "token_ids": [20, 11], "index": 1},
                    ]
                }
            },
        }

        perform_redaction(details, None)

        logged_choices = details["standard_logging_object"]["response"]["choices"]
        assert [choice["token_ids"] for choice in logged_choices] == [None, None]
        assert logged_choices[0]["message"]["provider_specific_fields"]["token_ids"] is None
        assert details["complete_streaming_response"].choices[0].get("token_ids") is None

    def test_drops_the_vllm_prompt_fields_that_carry_the_prompt(self):
        prompt_fields = {
            "prompt_token_ids": [151644, 872],
            "prompt_text": "<|im_start|>user\nsecret",
            "prompt_logprobs": [None, {"872": {"logprob": -1.5, "rank": 1, "decoded_token": "secret"}}],
        }

        def response():
            return litellm.ModelResponse(
                choices=[litellm.Choices(message=litellm.Message(content="ok", role="assistant"))], **prompt_fields
            )

        details = {
            "stream": True,
            "complete_streaming_response": response(),
            "standard_logging_object": {"response": {"choices": [{"message": {"content": "ok"}}], **prompt_fields}},
        }

        redacted = perform_redaction(details, response())

        assert details["complete_streaming_response"].model_dump(include=set(prompt_fields)) == dict.fromkeys(
            prompt_fields
        )
        assert redacted.model_dump(include=set(prompt_fields)) == dict.fromkeys(prompt_fields)
        assert prompt_fields.keys().isdisjoint(details["standard_logging_object"]["response"])

    def test_drops_the_vllm_prompt_fields_a_text_completion_carries_on_each_choice(self):
        prompt_fields = {
            "prompt_token_ids": [45764, 59249],
            "prompt_logprobs": [None, {"59249": {"logprob": -1.5, "rank": 1, "decoded_token": SECRET}}],
        }

        def response():
            return litellm.TextCompletionResponse(
                choices=[litellm.utils.TextChoices(index=0, text="ok", finish_reason="stop", **prompt_fields)]
            )

        details = {
            "stream": True,
            "complete_streaming_response": response(),
            "standard_logging_object": {"response": {"choices": [{"index": 0, "text": "ok", **prompt_fields}]}},
        }
        client_response = response()

        redacted = perform_redaction(details, client_response)

        assert redacted.choices[0].model_dump(include=set(prompt_fields)) == dict.fromkeys(prompt_fields)
        assert details["complete_streaming_response"].choices[0].model_dump(
            include=set(prompt_fields)
        ) == dict.fromkeys(prompt_fields)
        assert prompt_fields.keys().isdisjoint(details["standard_logging_object"]["response"]["choices"][0])
        assert client_response.choices[0].model_dump(include=set(prompt_fields)) == prompt_fields

    def test_redacts_text_completion_stream_text_and_the_token_ids_that_decode_to_it(self):
        details = {
            "stream": True,
            "async_complete_streaming_response": litellm.TextCompletionResponse(
                choices=[
                    litellm.utils.TextChoices(
                        index=0, text=" Paris.", reasoning_content="thinking", token_ids=[20, 11], finish_reason="stop"
                    )
                ]
            ),
        }

        perform_redaction(details, None)

        logged_choice = details["async_complete_streaming_response"].choices[0]
        assert (logged_choice.text, logged_choice.reasoning_content) == ("redacted-by-litellm", "redacted-by-litellm")
        assert logged_choice.get("token_ids") is None
        assert logged_choice.finish_reason == "stop"

    def test_redacts_token_ids_a_cache_hit_keeps_on_the_choice_provider_specific_fields(self):
        result = litellm.ModelResponse(
            choices=[
                litellm.Choices(
                    message=litellm.Message(content="secret", role="assistant"),
                    provider_specific_fields={"token_ids": [20, 11], "stop_reason": "END"},
                )
            ]
        )
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {"content": "secret"},
                            "provider_specific_fields": {"token_ids": [20, 11], "stop_reason": "END"},
                        }
                    ]
                }
            }
        }

        redacted = perform_redaction(details, result)

        logged_fields = details["standard_logging_object"]["response"]["choices"][0]["provider_specific_fields"]
        assert logged_fields == {"token_ids": None, "stop_reason": "END"}
        assert redacted.choices[0].provider_specific_fields["token_ids"] is None
        assert redacted.choices[0].provider_specific_fields["stop_reason"] == "END"
        assert result.choices[0].provider_specific_fields["token_ids"] == [20, 11]

    def test_redacts_object_choices_inside_model_response_dict(self):
        result = {
            "choices": [
                litellm.Choices(
                    message=litellm.Message(
                        content="message content",
                        role="assistant",
                        reasoning_content="message reasoning",
                    )
                )
            ]
        }

        redacted = perform_redaction({}, result)

        choice = redacted["choices"][0]
        assert choice.message.content == "redacted-by-litellm"
        assert choice.message.reasoning_content == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_model_response_dict(self):
        """Assistant tool call arguments must not leak when redaction is on."""
        result = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                        "function_call": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] is None
        tool_call = message["tool_calls"][0]
        assert tool_call["function"]["arguments"] == "redacted-by-litellm"
        assert tool_call["function"]["name"] == "get_weather"
        assert message["function_call"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_streaming_delta_dict(self):
        result = {
            "choices": [
                {
                    "delta": {
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        delta = redacted["choices"][0]["delta"]
        assert delta["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_on_model_response_object(self):
        result = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_call = redacted.choices[0].message.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"
        assert tool_call.function.name == "get_weather"
        assert result.choices[0].message.tool_calls[0].function.arguments == ('{"city": "sensitive-city"}')

    def test_redacts_tool_call_arguments_on_streaming_response_object(self):
        """Reproduces the Stream=True path where tool calls arrive as deltas."""
        streaming_choice = litellm.utils.StreamingChoices(
            delta=litellm.utils.Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                ],
            )
        )
        streaming_response = SimpleNamespace(choices=[streaming_choice])
        details = {
            "stream": True,
            "complete_streaming_response": streaming_response,
        }

        perform_redaction(details, None)

        tool_call = streaming_response.choices[0].delta.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "sensitive-city"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        }

        perform_redaction(details, None)

        message = details["standard_logging_object"]["response"]["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_responses_api_function_call_arguments_dict(self):
        result = {
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"city": "sensitive-city"}',
                    "call_id": "call_1",
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["arguments"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "get_weather"

    def test_redacts_responses_api_custom_tool_call_input_dict(self):
        result = {
            "output": [
                {"type": "custom_tool_call", "name": "grep", "input": "-r secret-token", "call_id": "call_1"},
                {"type": "function_call", "name": "get_weather", "input": "not-a-custom-input", "call_id": "call_2"},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["input"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "grep"
        assert redacted["output"][1]["input"] == "not-a-custom-input"

    def test_redacts_responses_api_refusal_parts_dict(self):
        result = {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "refusal", "refusal": "I cannot share the secret"},
                        {"type": "output_text", "text": "ok"},
                    ],
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["content"][0]["refusal"] == "redacted-by-litellm"
        assert redacted["output"][0]["content"][0]["type"] == "refusal"
        assert redacted["output"][0]["content"][1]["text"] == "redacted-by-litellm"

    def test_redacts_every_tool_call_in_multi_element_list(self):
        result = litellm.ModelResponse(
            id="resp-multi",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"tz": "b"}'},
                            },
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_calls = redacted.choices[0].message.tool_calls
        assert tool_calls[0].function.arguments == "redacted-by-litellm"
        assert tool_calls[1].function.arguments == "redacted-by-litellm"

    def test_preserves_none_content_on_tool_call_only_message(self):
        result = litellm.ModelResponse(
            id="resp-none",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        assert redacted.choices[0].message.content is None

    def test_redacts_responses_api_function_call_arguments_object(self):
        output_item = SimpleNamespace(
            type="function_call",
            name="get_weather",
            arguments='{"city": "sensitive-city"}',
            call_id="call_1",
        )

        _redact_responses_api_output([output_item])

        assert output_item.arguments == "redacted-by-litellm"
        assert output_item.name == "get_weather"

    def test_redacts_responses_api_custom_tool_call_input_object(self):
        output_item = SimpleNamespace(type="custom_tool_call", name="grep", input="-r secret-token", call_id="call_1")

        _redact_responses_api_output([output_item])

        assert output_item.input == "redacted-by-litellm"
        assert output_item.name == "grep"

    def test_redacts_responses_api_refusal_parts_object(self):
        refusal = SimpleNamespace(type="refusal", refusal="I cannot share the secret")
        output_item = SimpleNamespace(type="message", role="assistant", content=[refusal])

        _redact_responses_api_output([output_item])

        assert refusal.refusal == "redacted-by-litellm"
        assert refusal.type == "refusal"

    def test_redacts_response_output_objects_with_top_level_text(self):
        output_items = [
            SimpleNamespace(text="top-level output"),
            "non-dict output item",
        ]

        _redact_responses_api_output(output_items)

        assert output_items[0].text == "redacted-by-litellm"
        assert output_items[1] == "non-dict output item"

    def test_preserves_none_text_in_responses_output(self):
        from litellm.litellm_core_utils.redact_messages import _redact_responses_api_output_dict

        none_item = SimpleNamespace(type="output_text", text=None, content=[SimpleNamespace(text=None)])
        real_item = SimpleNamespace(type="output_text", text="real answer", content=[SimpleNamespace(text="real part")])

        _redact_responses_api_output([none_item, real_item])

        assert none_item.text is None
        assert none_item.content[0].text is None
        assert real_item.text == "redacted-by-litellm"
        assert real_item.content[0].text == "redacted-by-litellm"

        none_dict = {"type": "output_text", "text": None, "content": [{"text": None}]}
        real_dict = {"type": "output_text", "text": "real answer", "content": [{"text": "real part"}]}

        redacted: Final = _redact_responses_api_output_dict([none_dict, real_dict], "redacted-by-litellm")

        assert redacted == [
            {"type": "output_text", "text": None, "content": [{"text": None}]},
            {"type": "output_text", "text": "redacted-by-litellm", "content": [{"text": "redacted-by-litellm"}]},
        ]
        assert none_dict == {"type": "output_text", "text": None, "content": [{"text": None}]}
        assert real_dict == {"type": "output_text", "text": "real answer", "content": [{"text": "real part"}]}

    def test_skips_non_dict_response_output_items(self):
        result = {
            "output": [
                "non-dict output item",
                {"content": [{"text": "nested result"}]},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0] == "non-dict output item"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"

    def test_redacts_responses_api_response_object(self):
        response = mock_responses_api_response("sensitive output")

        redacted = perform_redaction({}, response)

        assert redacted.output[0].content[0].text == "redacted-by-litellm"
        assert response.output[0].content[0].text == "sensitive output"

    def test_redacts_vertex_provider_metadata_in_standard_logging_response(self):
        details = {
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive prompt"}],
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "sensitive answer",
                                "role": "assistant",
                            }
                        }
                    ],
                    "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                    "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                },
            }
        }

        perform_redaction(details, None)

        response = details["standard_logging_object"]["response"]
        assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
        assert response["vertex_ai_grounding_metadata"] == []
        assert response["vertex_ai_url_context_metadata"] == []

    def test_redacts_vertex_provider_metadata_on_streaming_model_response(self):
        response = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content="sensitive answer",
                        role="assistant",
                    )
                )
            ],
            model="gemini-2.5-flash",
        )
        setattr(
            response,
            "vertex_ai_grounding_metadata",
            [{"webSearchQueries": ["sensitive search term"]}],
        )
        response._hidden_params["vertex_ai_grounding_metadata"] = [{"webSearchQueries": ["sensitive search term"]}]

        details = {
            "stream": True,
            "complete_streaming_response": response,
        }

        perform_redaction(details, response)

        assert response.choices[0].message.content == "redacted-by-litellm"
        assert getattr(response, "vertex_ai_grounding_metadata") == []
        assert "vertex_ai_grounding_metadata" not in response._hidden_params

    def test_redacts_vertex_provider_metadata_from_metadata_hidden_params(self):
        """Streaming success_handler copies _hidden_params into metadata before redaction."""
        details = {
            "stream": True,
            "litellm_params": {
                "metadata": {
                    "hidden_params": {
                        "response_cost": 0.01,
                        "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                        "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                        "vertex_ai_safety_ratings": [{"category": "HARM"}],
                        "vertex_ai_citation_metadata": [{"citations": ["source"]}],
                    }
                }
            },
        }

        perform_redaction(details, None)

        hidden_params = details["litellm_params"]["metadata"]["hidden_params"]
        assert hidden_params["response_cost"] == 0.01
        assert "vertex_ai_grounding_metadata" not in hidden_params
        assert "vertex_ai_url_context_metadata" not in hidden_params
        assert "vertex_ai_safety_ratings" not in hidden_params
        assert "vertex_ai_citation_metadata" not in hidden_params

    def test_vertex_metadata_redaction_leaves_the_response_hidden_params_it_was_copied_from(self):
        """Non-streamed success_handler stores the response's own _hidden_params dict in metadata, and the
        proxy still reads that response after logging."""
        grounding: Final = [{"webSearchQueries": ["sensitive search term"]}]
        response_hidden_params: Final = {"response_cost": 0.01, "vertex_ai_grounding_metadata": grounding}
        details: Final[dict[str, object]] = {"litellm_params": {"metadata": {"hidden_params": response_hidden_params}}}

        perform_redaction(details, None)

        assert details["litellm_params"]["metadata"]["hidden_params"] == {"response_cost": 0.01}
        assert response_hidden_params == {"response_cost": 0.01, "vertex_ai_grounding_metadata": grounding}

    def test_redact_async_complete_streaming_response(self):
        """Test that async_complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["async_complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_redact_complete_streaming_response(self):
        """Test that complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_streaming_responses_untouched_when_disabled(self):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None, redact_streaming_responses=False)

        assert response_obj.choices[0].message.content == "secret content"

    def test_unredactable_result_is_not_deepcopied(self):
        """A result shape no branch can redact must not be deepcopied.

        Binary/HTTP response bodies (batch output, file content, audio) hold an
        unpicklable ``_thread.lock``. Copying one raises TypeError inside
        ``Logging.success_handler``, which aborts the handler body at the redaction call so
        everything after it is skipped. The copy is also pointless: an unrecognized shape
        returns the placeholder and the copy is discarded.

        The lock is the assertion. If a deepcopy is ever reintroduced ahead of the type
        check, this raises instead of returning.
        """

        class _BinaryResponseBody:
            def __init__(self) -> None:
                self.text = "batch output bytes"
                self._client_lock = threading.Lock()

        body = _BinaryResponseBody()

        redacted = perform_redaction({"litellm_params": {}}, body)

        assert redacted == {"text": "redacted-by-litellm"}

    def test_recognized_shapes_still_redact_a_copy(self):
        """The type gate must not change behaviour for shapes that were already handled."""
        original = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        redacted = perform_redaction({"litellm_params": {}}, original)

        assert redacted.choices[0].message.content == "redacted-by-litellm"
        assert original.choices[0].message.content == "secret content"

        embedding = litellm.EmbeddingResponse(data=[{"embedding": [1.0, 2.0]}])
        assert perform_redaction({"litellm_params": {}}, embedding).data == []

        as_dict = {"choices": [{"message": {"role": "assistant", "content": "secret content"}}]}
        assert (
            perform_redaction({"litellm_params": {}}, as_dict)["choices"][0]["message"]["content"]
            == "redacted-by-litellm"
        )


class TestRedactStreamingResponsesForCustomLogger:
    def _model_call_details(self, key: str = "async_complete_streaming_response"):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )
        return {
            "stream": True,
            key: response_obj,
        }, response_obj

    @pytest.mark.parametrize(
        "key", ["async_complete_streaming_response", "complete_streaming_response", "complete_response"]
    )
    def test_opted_out_logger_gets_redacted_copy(self, key: str):
        model_call_details, response_obj = self._model_call_details(key)
        opted_out_logger = CustomLogger(message_logging=False)

        redacted_details = redacted_model_call_details_for_custom_logger(
            model_call_details=model_call_details, custom_logger=opted_out_logger
        )

        redacted_response = redacted_details[key]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"
        assert response_obj.choices[0].message.content == "secret content"
        assert model_call_details[key] is response_obj

    def test_compliant_logger_gets_shared_response(self):
        model_call_details, response_obj = self._model_call_details()
        compliant_logger = CustomLogger()

        result_details = redacted_model_call_details_for_custom_logger(
            model_call_details=model_call_details, custom_logger=compliant_logger
        )

        assert result_details is model_call_details
        assert response_obj.choices[0].message.content == "secret content"


@pytest.mark.parametrize("callback_only", [False, True])
def test_classifier_audit_redaction_removes_both_fields_and_source_carrier(callback_only: bool) -> None:
    audit: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
    }
    standard_payload: Final = {
        **audit,
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    details: Final = {
        "standard_logging_object": standard_payload,
        "litellm_params": {
            "proxy_server_request": {"body": {}, "originating_request_masked": audit["originating_request_masked"]}
        },
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if callback_only:
        redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(details)
        assert "classifier_input" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["litellm_params"]["proxy_server_request"]
        assert details["standard_logging_object"]["classifier_input"] == audit["classifier_input"]
        assert (
            details["litellm_params"]["proxy_server_request"]["originating_request_masked"]
            == audit["originating_request_masked"]
        )
    else:
        perform_redaction(details, result=None)
        assert "classifier_input" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["litellm_params"]["proxy_server_request"]

    assert standard_payload["classifier_input"] == audit["classifier_input"]
    assert standard_payload["originating_request_masked"] == audit["originating_request_masked"]
    assert standard_payload["messages"][0]["content"] == "private prompt"
    assert standard_payload["response"]["choices"][0]["message"]["content"] == "private answer"


@pytest.mark.parametrize("excluded", [False, True])
def test_classifier_callback_redaction_preserves_exclusions(monkeypatch: pytest.MonkeyPatch, excluded: bool) -> None:
    monkeypatch.setattr(
        litellm, "standard_logging_payload_excluded_fields", ["messages", "response"] if excluded else []
    )
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )
    stored: Final = redacted["standard_logging_object"]
    assert "classifier_input" not in stored
    assert "originating_request_masked" not in stored
    assert stored["model"] == "classifier"
    assert ("messages" not in stored) is excluded
    assert ("response" not in stored) is excluded
    if not excluded:
        assert stored["messages"][0]["content"] == "redacted-by-litellm"
        assert stored["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"

    failure_payload: Final = redacted_standard_logging_payload(payload)
    assert "classifier_input" not in failure_payload
    assert "originating_request_masked" not in failure_payload
    assert failure_payload["messages"][0]["content"] == "redacted-by-litellm"
    assert failure_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert payload["classifier_input"] == {"system": "private rubric"}
    assert payload["response"]["choices"][0]["message"]["content"] == "private answer"


class _SelfRedactingLogger(CustomLogger):
    def redacts_messages_itself(self) -> bool:
        return True


@pytest.mark.parametrize("logger", [CustomLogger(), _SelfRedactingLogger()], ids=["default", "redacts_itself"])
def test_field_exclusion_alone_leaves_messages_and_responses_intact(
    monkeypatch: pytest.MonkeyPatch, logger: CustomLogger
) -> None:
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", ["model"])
    payload: Final = {
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert stored == {"messages": payload["messages"], "response": payload["response"]}


def test_a_callback_that_redacts_itself_keeps_its_messages_but_not_the_classifier_audit() -> None:
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
    }
    logger: Final = _SelfRedactingLogger()
    logger.turn_off_message_logging = True
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert "classifier_input" not in stored
    assert stored["messages"] == payload["messages"]
    assert stored["response"] == payload["response"]


def test_perform_redaction_drops_the_served_output_texts_from_the_callback_kwargs() -> None:
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY

    details: Final = {"litellm_params": {}, SERVED_OUTPUT_TEXTS_KEY: ("Card: <CREDIT_CARD>",)}
    perform_redaction(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details


_PROVIDER_REQUEST: Final = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "secret prompt"}],
    "tools": [{"type": "function", "function": {"name": "lookup"}}],
    "max_tokens": 5,
    "extra_body": {"tool_choice": "auto", "metadata": {"note": "secret prompt"}},
}
_PROVIDER_REQUEST_WITHOUT_CONTENT: Final = {
    "model": "gpt-4o",
    "messages": REDACTED_BY_LITELLM,
    "tools": [{"type": "function", "function": {"name": "lookup"}}],
    "max_tokens": REDACTED_BY_LITELLM,
    "extra_body": {"tool_choice": "auto", "metadata": REDACTED_BY_LITELLM},
}
_RAW_RESPONSE: Final = '{"choices": [{"message": {"content": "secret answer"}}]}'
_REQUEST_STR: Final = 'curl -X POST https://api.openai.com/v1 -d \'{"messages": "secret prompt"}\''
_HIDDEN_PARAMS: Final = MappingProxyType(
    {
        "model_id": "deployment",
        "response_cost": 0.25,
        "custom_llm_provider": "openai",
        "provider_response_model": "gpt-4o-2024-08-06",
        "litellm_call_id": "call-1",
        "_response_ms": 812.5,
        "callback_duration_ms": 0.0,
        "region_name": None,
        "original_response": _RAW_RESPONSE,
        "scaledown_response": {"summary": "secret answer"},
    }
)
_HIDDEN_PARAMS_WITHOUT_CONTENT: Final = {
    **_HIDDEN_PARAMS,
    "original_response": REDACTED_BY_LITELLM,
    "scaledown_response": REDACTED_BY_LITELLM,
}


@pytest.mark.parametrize(
    ("no_log_mode", "client_body", "provider_request", "logged"),
    [
        pytest.param(
            "redact",
            {"no-log": True},
            _PROVIDER_REQUEST,
            (
                _PROVIDER_REQUEST_WITHOUT_CONTENT,
                REDACTED_BY_LITELLM,
                REDACTED_BY_LITELLM,
                _HIDDEN_PARAMS_WITHOUT_CONTENT,
            ),
            id="redacted-no-log-request",
        ),
        pytest.param(
            "redact",
            {"no-log": True},
            json.dumps(_PROVIDER_REQUEST),
            ({}, REDACTED_BY_LITELLM, REDACTED_BY_LITELLM, _HIDDEN_PARAMS_WITHOUT_CONTENT),
            id="redacted-no-log-request-with-a-text-provider-request",
        ),
        pytest.param(
            "redact",
            {},
            _PROVIDER_REQUEST,
            (_PROVIDER_REQUEST, _RAW_RESPONSE, _REQUEST_STR, _HIDDEN_PARAMS),
            id="request-without-no-log",
        ),
        pytest.param(
            "skip",
            {"no-log": True},
            _PROVIDER_REQUEST,
            (_PROVIDER_REQUEST, _RAW_RESPONSE, _REQUEST_STR, _HIDDEN_PARAMS),
            id="skip-mode",
        ),
    ],
)
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
def test_redaction_drops_the_raw_provider_request_and_response_of_a_no_log_request_that_redact_mode_logs(
    monkeypatch: pytest.MonkeyPatch,
    no_log_mode: str,
    client_body: Mapping[str, object],
    provider_request: object,
    logged: tuple[object, str, str, Mapping[str, object]],
    metadata_field: str,
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    metadata: Final[dict[str, object]] = {"hidden_params": {**_HIDDEN_PARAMS}}
    details: Final[dict[str, object]] = {
        "litellm_params": {
            "no-log": False,
            metadata_field: metadata,
            "proxy_server_request": {"body": {"model": "gpt-4o", metadata_field: metadata, **client_body}},
        },
        "additional_args": {
            "api_base": "https://api.openai.com/v1",
            "complete_input_dict": provider_request,
            "request_str": _REQUEST_STR,
        },
        "original_response": _RAW_RESPONSE,
        "raw_request_typed_dict": {
            "raw_request_api_base": "https://api.openai.com/v1",
            "raw_request_body": provider_request,
        },
    }

    perform_redaction(details, None)

    assert (
        details["additional_args"],
        details["original_response"],
        details["raw_request_typed_dict"],
        metadata["hidden_params"],
    ) == (
        {"api_base": "https://api.openai.com/v1", "complete_input_dict": logged[0], "request_str": logged[2]},
        logged[1],
        {"raw_request_api_base": "https://api.openai.com/v1", "raw_request_body": logged[0]},
        logged[3],
    )


_RESPONSE_HIDDEN_PARAMS: Final = MappingProxyType(
    {
        "model_id": "deployment",
        "provider_response_model": "gpt-4o-2024-08-06",
        "response_cost": 0.25,
        "region_name": None,
        "original_response": _RAW_RESPONSE,
        "scaledown_response": {"summary": "secret answer"},
        "provider_native_response": {"pages": [{"markdown": "secret answer"}]},
    }
)


@pytest.mark.parametrize(
    ("no_log_mode", "client_body", "logged"),
    [
        pytest.param(
            "redact",
            {"no-log": True},
            {
                **_RESPONSE_HIDDEN_PARAMS,
                "original_response": REDACTED_BY_LITELLM,
                "scaledown_response": REDACTED_BY_LITELLM,
                "provider_native_response": REDACTED_BY_LITELLM,
            },
            id="redacted-no-log-request",
        ),
        pytest.param("redact", {}, _RESPONSE_HIDDEN_PARAMS, id="request-without-no-log"),
        pytest.param("skip", {"no-log": True}, _RESPONSE_HIDDEN_PARAMS, id="skip-mode"),
    ],
)
@pytest.mark.parametrize(
    "make_response",
    [
        lambda: ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": SECRET}}]),
        lambda: TextCompletionResponse(choices=[{"index": 0, "text": SECRET, "finish_reason": "stop"}]),
    ],
    ids=["chat", "text-completion"],
)
def test_redaction_drops_the_raw_provider_payloads_a_logged_no_log_response_keeps_in_its_hidden_params(
    monkeypatch: pytest.MonkeyPatch,
    no_log_mode: str,
    client_body: Mapping[str, object],
    logged: Mapping[str, object],
    make_response: Callable[[], ModelResponse | TextCompletionResponse],
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    response: Final = make_response()
    set_hidden_params(response, {**_RESPONSE_HIDDEN_PARAMS})
    details: Final[dict[str, object]] = {
        "litellm_params": {
            "no-log": False,
            "metadata": {},
            "proxy_server_request": {"body": {"model": "gpt-4o", **client_body}},
        },
    }

    redacted: Final = perform_redaction(details, response)

    assert (dict(get_hidden_params(redacted) or {}), dict(get_hidden_params(response) or {})) == (
        logged,
        _RESPONSE_HIDDEN_PARAMS,
    ), "only the logged copy loses the raw provider payloads"


_OTHER_FORMAT_PROMPT_FIELDS: Final = MappingProxyType(
    {
        "document": {"type": "document_url", "document_url": "https://example.com/secret.pdf"},
        "contents": [{"role": "user", "parts": [{"text": "secret prompt"}]}],
        "systemInstruction": {"parts": [{"text": "secret system prompt"}]},
        "system_instruction": {"parts": [{"text": "secret system prompt"}]},
    }
)


def _logged_proxy_request_body(body: dict[str, object]) -> Mapping[str, object]:
    details: Final[dict[str, object]] = {"litellm_params": {"proxy_server_request": {"body": body}}}
    perform_redaction(details, None)
    return TypeAdapter(dict[str, dict[str, dict[str, object]]]).validate_python(details["litellm_params"])[
        "proxy_server_request"
    ]["body"]


def _logged_failure_row_body(body: dict[str, object]) -> Mapping[str, object]:
    stored: Final = {**body}
    perform_redaction(stored, None)
    return stored


@pytest.mark.parametrize(
    ("no_log_mode", "client_body", "redacted"),
    [
        pytest.param("redact", {"no-log": True}, True, id="redacted-no-log-request"),
        pytest.param("redact", {}, False, id="request-without-no-log"),
        pytest.param("skip", {"no-log": True}, False, id="skip-mode"),
    ],
)
@pytest.mark.parametrize(
    "logged_body", [_logged_proxy_request_body, _logged_failure_row_body], ids=["stored-request", "failure-row"]
)
def test_redaction_drops_the_ocr_document_and_gemini_prompt_from_the_stored_body_of_a_no_log_request(
    monkeypatch: pytest.MonkeyPatch,
    no_log_mode: str,
    client_body: Mapping[str, object],
    redacted: bool,
    logged_body: Callable[[dict[str, object]], Mapping[str, object]],
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    body: Final[dict[str, object]] = {
        "model": "gemini-3.8-flash",
        **copy.deepcopy(dict(_OTHER_FORMAT_PROMPT_FIELDS)),
        **client_body,
    }

    logged: Final = logged_body(body)

    assert (
        {field: logged[field] for field in _OTHER_FORMAT_PROMPT_FIELDS},
        {field: body[field] for field in _OTHER_FORMAT_PROMPT_FIELDS},
    ) == (
        {field: REDACTED_BY_LITELLM if redacted else value for field, value in _OTHER_FORMAT_PROMPT_FIELDS.items()},
        dict(_OTHER_FORMAT_PROMPT_FIELDS),
    ), "only the logged copy of the request body loses the prompt fields"


@pytest.mark.parametrize("callback_only", (False, True))
@pytest.mark.parametrize("with_standard_payload", (False, True))
def test_baseline_snapshots_are_redacted_without_mutating_request_state(
    callback_only: bool, with_standard_payload: bool
) -> None:
    snapshot: Final[Mapping[str, JsonValue]] = MappingProxyType({"system": "private system"})
    route: Final = BaselineRouteStamp("router", "baseline", "deployment", snapshot)
    metadata: Final = {"_autorouter_baseline_route": route, "session_id": "session"}
    params: Final = {"metadata": metadata, "litellm_metadata": metadata}
    details: Final = {
        "litellm_params": params,
        **({"standard_logging_object": {"model": "model"}} if with_standard_payload else {}),
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if not callback_only:
        perform_redaction(details, None)
    redacted: Final = (
        logger.redact_standard_logging_payload_from_model_call_details(details) if callback_only else details
    )
    expected: Final = BaselineRouteStamp(route.router_name, route.baseline_model, route.baseline_deployment_id)
    assert redacted["litellm_params"] == {
        key: {"_autorouter_baseline_route": expected, "session_id": "session"}
        for key in ("metadata", "litellm_metadata")
    }
    assert route.request_parameters is snapshot
    assert params["metadata"]["_autorouter_baseline_route"] is route
    assert params["litellm_metadata"]["_autorouter_baseline_route"] is route
    if callback_only:
        assert details["litellm_params"] is params


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest_asyncio.fixture(loop_scope="function")
async def drain_logging_worker(isolate_litellm_state: None) -> AsyncIterator[None]:
    yield
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)


LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm state to the true defaults captured at conftest import time,
    then restores after the test. This prevents module-level mutations (e.g.
    `litellm.num_retries = 3` at the top of test_langfuse_e2e_test.py) from
    leaking across tests within the same xdist worker.
    """
    from litellm.litellm_core_utils import litellm_logging as ll_logging
    from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])


_LIST_ATTRS = (
    "callbacks",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
    "service_callback",
    "pre_call_rules",
    "post_call_rules",
)

_SCALAR_ATTRS = (
    "set_verbose",
    "cache",
    "num_retries",
    "num_retries_per_request",
    "turn_off_message_logging",
    "redact_messages_in_exceptions",
    "redact_user_api_key_info",
    "s3_callback_params",
    "s3_audit_callback_params",
    "datadog_params",
    "vector_store_registry",
)

_DEFAULTS: dict = {}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


class TestCustomLogger(CustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_standard_logging_payload: Optional[StandardLoggingPayload] = None
        self.response_obj: Optional[Union[ModelResponse, TextCompletionResponse, ResponsesAPIResponse]] = None
        self.logged_kwargs: Optional[dict] = None
        self.logged = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        standard_logging_payload = kwargs.get("standard_logging_object", None)
        self.logged_standard_logging_payload = standard_logging_payload
        self.response_obj = response_obj
        self.logged_kwargs = kwargs
        self.logged.set()


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_global_redaction_on():
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_on(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_off(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = False
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_custom_logger_streaming():
    """Test redaction of responses for custom logger callbacks"""
    from litellm.litellm_core_utils.litellm_logging import Logging

    class LoggingWithoutSyncSuccessHandler(Logging):
        def success_handler(self, result=None, start_time=None, end_time=None, cache_hit=None, **kwargs):
            pass

    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()

    try:
        litellm_logging_obj = LoggingWithoutSyncSuccessHandler(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="acompletion",
            litellm_call_id="1234",
            start_time=datetime.now(),
            function_id="1234",
            dynamic_async_success_callbacks=[test_custom_logger],
        )

        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
            litellm_logging_obj=litellm_logging_obj,
        )

        # Consume the stream to trigger logging
        chunks = []
        async for chunk in response:
            chunks.append(chunk)

        await asyncio.sleep(1)
        async_complete_streaming_response = test_custom_logger.response_obj
        assert async_complete_streaming_response is not None
        assert async_complete_streaming_response.choices[0].message.content == "redacted-by-litellm"
    finally:
        litellm.turn_off_message_logging = False


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_streaming_redaction_scoped_to_opted_out_logger():
    """One logger opting out of message logging must not blank the response for other loggers"""
    litellm.turn_off_message_logging = False
    opted_out_logger = TestCustomLogger(message_logging=False)
    compliant_logger = TestCustomLogger()
    litellm.callbacks = [opted_out_logger, compliant_logger]

    try:
        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
        )
        async for _ in response:
            pass

        await asyncio.sleep(1)
        assert opted_out_logger.response_obj is not None
        assert opted_out_logger.response_obj.choices[0].message.content == "redacted-by-litellm"
        assert compliant_logger.response_obj is not None
        assert compliant_logger.response_obj.choices[0].message.content == "hello"
    finally:
        litellm.callbacks = []


_MESSAGES: Final = TypeAdapter(list[dict[str, object]])


def _prompt_and_answer(kwargs: Mapping[str, object], result: object) -> tuple[object, object]:
    assert isinstance(result, litellm.ModelResponse)
    choice: Final = result.choices[0]
    assert isinstance(choice, litellm.Choices)
    return _MESSAGES.validate_python(kwargs["messages"])[0]["content"], choice.message.content


class _PromptAndAnswerRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.hooked: tuple[tuple[object, object], ...] = ()
        self.seen: tuple[tuple[object, object], ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.hooked = (*self.hooked, _prompt_and_answer(kwargs, result))
        return kwargs, result

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen = (*self.seen, _prompt_and_answer(kwargs, response_obj))
        self.logged.set()


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_leaves_the_next_logger_its_prompt_and_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _PromptAndAnswerRecorder(message_logging=False)
    compliant_logger: Final = _PromptAndAnswerRecorder()
    monkeypatch.setattr(litellm, "callbacks", [opted_out_logger, compliant_logger])

    _ = await litellm.acompletion(
        model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    _ = await asyncio.wait_for(
        asyncio.gather(opted_out_logger.logged.wait(), compliant_logger.logged.wait()), timeout=5
    )

    assert (opted_out_logger.hooked, opted_out_logger.seen, compliant_logger.hooked, compliant_logger.seen) == (
        ((REDACTED_BY_LITELLM, REDACTED_BY_LITELLM),),
        ((REDACTED_BY_LITELLM, REDACTED_BY_LITELLM),),
        (("hi", "hello"),),
        (("hi", "hello"),),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "echoed",
    [
        pytest.param({}, id="no_tool_choice"),
        pytest.param(
            {
                "output": [],
                "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "f"}]},
            },
            id="allowed_tools_tool_choice",
        ),
    ],
)
async def test_responses_api_reply_without_output_still_reaches_callbacks_when_message_logging_is_off(
    monkeypatch: pytest.MonkeyPatch, echoed: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    recorder: Final = TestCustomLogger()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id="no-output",
        function_id="no-output",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "no-output", "metadata": {}},
        custom_llm_provider="openai",
    )
    served: Final = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-5.6",
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_no_output",
                "created_at": 1,
                "model": "gpt-5.6",
                "object": "response",
                "status": "completed",
                "usage": {"input_tokens": 15, "output_tokens": 2, "total_tokens": 17},
                **echoed,
            },
        ),
        logging_obj=logging_obj,
    )

    await logging_obj.async_success_handler(result=served, start_time=datetime.now(), end_time=datetime.now())

    assert recorder.response_obj is not None
    assert recorder.response_obj.model_dump(exclude={"usage"}) == served.model_dump(exclude={"usage"})
    assert recorder.logged_standard_logging_payload is not None
    assert (
        recorder.logged_standard_logging_payload["prompt_tokens"],
        recorder.logged_standard_logging_payload["completion_tokens"],
    ) == (15, 2)


class _HookAndSuccessRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.results: tuple[tuple[str, object], ...] = ()

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.results = (*self.results, ("hook", result))
        return kwargs, result

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.results = (*self.results, ("delivered", response_obj))

    async def async_log_stream_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.results = (*self.results, ("delivered", response_obj))


_LOGGED_AT: Final = datetime(2026, 1, 1)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "served", "stream"),
    [
        pytest.param(
            "call_mcp_tool", CallToolResult(content=[TextContent(type="text", text=SECRET)]), False, id="mcp_tool"
        ),
        pytest.param(
            "pass_through_endpoint", {"content": [{"type": "text", "text": SECRET}]}, False, id="passthrough_body"
        ),
        pytest.param(
            "pass_through_endpoint", httpx.Response(200, json={"text": SECRET}), False, id="passthrough_response"
        ),
        pytest.param(
            "aanthropic_messages",
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": SECRET}]},
            False,
            id="anthropic_messages",
        ),
        pytest.param(
            "acreate_file",
            OpenAIFileObject(
                id="file", bytes=1, created_at=1, filename=SECRET, object="file", purpose="batch", status="processed"
            ),
            False,
            id="file",
        ),
        pytest.param(
            "avector_store_search",
            {"object": "vector_store.search_results.page", "data": [{"content": [{"type": "text", "text": SECRET}]}]},
            False,
            id="vector_store_search",
        ),
        pytest.param(
            "aresponses",
            OutputTextDeltaEvent(
                type="response.output_text.delta", item_id="item", output_index=0, content_index=0, delta=SECRET
            ),
            True,
            id="responses_stream_event",
        ),
        pytest.param("acompletion", {"delta": SECRET}, True, id="stream_chunk_dict"),
    ],
)
async def test_an_opted_out_callback_gets_a_result_without_usage_fully_redacted_and_the_next_gets_it_as_served(
    call_type: str, served: object, stream: bool
) -> None:
    opted_out: Final = _HookAndSuccessRecorder(message_logging=False)
    next_logger: Final = _HookAndSuccessRecorder()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=_LOGGED_AT,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_async_success_callbacks=[opted_out, next_logger],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )

    await logging_obj.async_success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)

    assert opted_out.results == (("hook", {"text": REDACTED_BY_LITELLM}), ("delivered", {"text": REDACTED_BY_LITELLM}))
    assert next_logger.results == (("hook", served), ("delivered", served))


@runtime_checkable
class _HasHiddenParams(Protocol):
    hidden_params: dict[str, object]


class _SuccessRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.delivered: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.delivered = (*self.delivered, response_obj)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.delivered = (*self.delivered, response_obj)


async def _deliver_success(
    call_type: str,
    served: object,
    loggers: list[CustomLogger],
    *,
    sync: bool,
    request_kwargs: dict[str, object] | None = None,
) -> None:
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": SECRET}],
        stream=False,
        call_type=call_type,
        start_time=_LOGGED_AT,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=loggers if sync else None,
        dynamic_async_success_callbacks=None if sync else loggers,
        kwargs=request_kwargs,
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    if sync:
        logging_obj.success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)
        return
    await logging_obj.async_success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)


def _image_result() -> ImageResponse:
    return ImageResponse(
        created=1,
        data=[{"b64_json": SECRET, "revised_prompt": SECRET}, {"url": f"https://images.example/{SECRET}"}],
        usage={
            "input_tokens": 14,
            "output_tokens": 824,
            "total_tokens": 838,
            "input_tokens_details": {"text_tokens": 14, "image_tokens": 0},
        },
        hidden_params={"response_cost": 0.02479},
        size="1024x1024",
        quality="low",
    )


def _image_metadata(result: object) -> object:
    assert isinstance(result, ImageResponse)
    return (result.created, result.usage, len(result.data or ()), result.size, result.quality, result.hidden_params)


def _transcription_result() -> TranscriptionResponse:
    served: Final = TranscriptionResponse(
        text=SECRET,
        task="transcribe",
        language="english",
        duration=3.2,
        segments=[{"id": 0, "text": SECRET}],
        words=[{"word": SECRET}],
        usage={
            "type": "tokens",
            "input_tokens": 50,
            "output_tokens": 9,
            "total_tokens": 59,
            "input_token_details": {"text_tokens": 0, "audio_tokens": 50},
        },
    )
    served.hidden_params = {"response_cost": 0.0012}
    return served


def _transcription_metadata(result: object) -> object:
    assert isinstance(result, TranscriptionResponse)
    return (result.model_dump(include={"usage", "task", "language", "duration"}), result.hidden_params)


def _rerank_result() -> RerankResponse:
    served: Final = RerankResponse(
        id="rerank",
        results=[
            {"index": 1, "relevance_score": 0.9, "document": {"text": SECRET}},
            {"index": 0, "relevance_score": 0.1},
        ],
        meta={"billed_units": {"search_units": 1}},
        usage={"search_units": 1},
    )
    served.hidden_params = {"response_cost": 0.002}
    return served


def _rerank_metadata(result: object) -> object:
    assert isinstance(result, RerankResponse)
    scores: Final = tuple((item["index"], item["relevance_score"], "document" in item) for item in result.results or ())
    return (result.id, result.meta, result.provider_usage, scores, result.hidden_params)


def _speech_result() -> HttpxBinaryResponseContent[httpx.Response]:
    served: Final = HttpxBinaryResponseContent(
        httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=SECRET.encode()),
        usage=Usage(prompt_tokens=12, completion_tokens=0, total_tokens=12),
    )
    served.hidden_params = {"response_cost": 0.0003}
    return served


def _ocr_result() -> OCRResponse:
    served: Final = OCRResponse(
        pages=[OCRPage(index=0, markdown=SECRET, dimensions=OCRPageDimensions(dpi=72, height=10, width=10))],
        model="mistral-ocr-latest",
        usage_info=OCRUsageInfo(pages_processed=1, doc_size_bytes=10),
        document_annotation=SECRET,
    )
    served.hidden_params = {"response_cost": 0.001}
    return served


def _search_result() -> SearchResponse:
    served: Final = SearchResponse(
        results=[SearchResult(title=SECRET, url=f"https://search.example/{SECRET}", snippet=SECRET)]
    )
    served.hidden_params = {"response_cost": 0.005}
    return served


def _realtime_result() -> LiteLLMRealtimeStreamLoggingObject:
    served: Final = LiteLLMRealtimeStreamLoggingObject(
        results=[{"type": "response.done", "response": {"output": [{"text": SECRET}]}}],
        usage=Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
        id="realtime-session",
    )
    served.hidden_params = {"response_cost": 0.004}
    return served


def _realtime_metadata(result: object) -> object:
    assert isinstance(result, LiteLLMRealtimeStreamLoggingObject)
    return (result.usage, result.id, result.service_tier, result.hidden_params)


def _interaction_result() -> InteractionsAPIResponse:
    served: Final = InteractionsAPIResponse.model_validate(
        {
            "id": "interaction",
            "model": "gemini-3.5-flash",
            "status": "completed",
            "outputs": [{"type": "text", "text": SECRET}],
            "usage": {"total_input_tokens": 3, "total_output_tokens": 4},
        }
    )
    served.hidden_params = {"response_cost": 0.006}
    return served


def _interaction_metadata(result: object) -> object:
    assert isinstance(result, InteractionsAPIResponse)
    return (result.model_dump(include={"id", "model", "status", "usage"}), result.hidden_params)


def _agent_message_result() -> LiteLLMSendMessageResponse:
    served: Final = LiteLLMSendMessageResponse(
        id="agent-message", result={"parts": [{"kind": "text", "text": SECRET}]}, usage={"total_tokens": 7}
    )
    served.hidden_params = {"response_cost": 0.007}
    return served


def _batch_result() -> LiteLLMBatch:
    served: Final = LiteLLMBatch(
        id="batch",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-input",
        object="batch",
        status="completed",
        metadata={"note": SECRET},
        usage={"input_tokens": 5, "output_tokens": 6, "total_tokens": 11},
    )
    served.hidden_params = {"response_cost": 0.01}
    return served


def _batch_metadata(result: object) -> object:
    assert isinstance(result, LiteLLMBatch)
    return (result.model_dump(exclude={"metadata", "errors"}), result.hidden_params)


_TYPED_RESULTS: Final = (
    pytest.param("image_generation", _image_result, _image_metadata, id="image"),
    pytest.param("transcription", _transcription_result, _transcription_metadata, id="transcription"),
    pytest.param("rerank", _rerank_result, _rerank_metadata, id="rerank"),
    pytest.param("_arealtime", _realtime_result, _realtime_metadata, id="realtime"),
    pytest.param("create_interaction", _interaction_result, _interaction_metadata, id="interaction"),
    pytest.param("create_batch", _batch_result, _batch_metadata, id="batch"),
)

_RESULTS_WITHOUT_DICT_ACCESS: Final = (
    pytest.param("speech", _speech_result, id="speech"),
    pytest.param("ocr", _ocr_result, id="ocr"),
    pytest.param("search", _search_result, id="search"),
    pytest.param("send_message", _agent_message_result, id="agent_message"),
)


def _video_result() -> VideoObject:
    return VideoObject(id="video", object="video", status="completed", seconds="4", usage={"seconds": 4})


_TYPED_RESULTS_AND_VIDEO: Final = (
    *(pytest.param(*typed.values[:2], id=typed.id) for typed in _TYPED_RESULTS),
    pytest.param("video_generation", _video_result, id="video"),
)

_EVERY_RESULT: Final = (*_TYPED_RESULTS_AND_VIDEO, *_RESULTS_WITHOUT_DICT_ACCESS)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served", "metadata"), _TYPED_RESULTS)
async def test_an_opted_out_callback_gets_the_result_type_with_usage_and_cost_kept_and_the_next_gets_it_as_served(
    call_type: str, build_served: Callable[[], object], metadata: Callable[[object], object], sync: bool
) -> None:
    opted_out: Final = _SuccessRecorder(message_logging=False)
    next_logger: Final = _SuccessRecorder()

    await _deliver_success(call_type, build_served(), [opted_out, next_logger], sync=sync)

    (redacted,) = opted_out.delivered
    (as_served,) = next_logger.delivered
    assert type(redacted) is type(as_served)
    assert metadata(redacted) == metadata(as_served)
    assert SECRET in repr(as_served)
    assert SECRET not in repr(redacted)
    assert isinstance(redacted, _HasHiddenParams)
    assert isinstance(as_served, _HasHiddenParams)
    redacted.hidden_params["set_by_the_opted_out_logger"] = True
    assert "set_by_the_opted_out_logger" not in as_served.hidden_params


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
async def test_an_opted_out_callback_gets_its_own_copy_of_a_video_job_with_its_usage(sync: bool) -> None:
    opted_out: Final = _SuccessRecorder(message_logging=False)
    next_logger: Final = _SuccessRecorder()
    served: Final = _video_result()

    await _deliver_success("video_generation", served, [opted_out, next_logger], sync=sync)

    (redacted,) = opted_out.delivered
    assert redacted == served
    assert isinstance(redacted, VideoObject)
    assert next_logger.delivered == (served,)
    redacted.hidden_params["set_by_the_opted_out_logger"] = True
    assert "set_by_the_opted_out_logger" not in served.hidden_params


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _TYPED_RESULTS_AND_VIDEO)
async def test_an_opted_out_callback_gets_the_cost_but_not_the_provider_body_kept_in_hidden_params(
    call_type: str, build_served: Callable[[], object], sync: bool
) -> None:
    served: Final = build_served()
    assert isinstance(served, _HasHiddenParams)
    served.hidden_params["results"] = {"channels": [{"alternatives": [{"transcript": SECRET}]}]}
    opted_out: Final = _SuccessRecorder(message_logging=False)
    next_logger: Final = _SuccessRecorder()

    await _deliver_success(call_type, served, [opted_out, next_logger], sync=sync)

    (redacted,) = opted_out.delivered
    (as_served,) = next_logger.delivered
    assert isinstance(redacted, _HasHiddenParams)
    assert isinstance(as_served, _HasHiddenParams)
    assert SECRET in repr(as_served.hidden_params)
    assert SECRET not in repr(redacted.hidden_params)
    assert redacted.hidden_params.get("response_cost") == as_served.hidden_params.get("response_cost")


class _AddsAHiddenParamWhileCopied:
    def __init__(self, hidden_params: dict[str, object]) -> None:
        self.hidden_params = hidden_params

    def __deepcopy__(self, memo: dict[int, object]) -> "_AddsAHiddenParamWhileCopied":
        self.hidden_params[f"added_by_another_thread_{len(self.hidden_params)}"] = True
        return self


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _TYPED_RESULTS_AND_VIDEO)
async def test_every_callback_gets_a_result_whose_hidden_params_change_while_the_opted_out_copy_is_taken(
    call_type: str, build_served: Callable[[], object], sync: bool
) -> None:
    served: Final = build_served()
    assert isinstance(served, _HasHiddenParams)
    served.hidden_params["changes_while_copied"] = _AddsAHiddenParamWhileCopied(served.hidden_params)
    opted_out: Final = _SuccessRecorder(message_logging=False)
    next_logger: Final = _SuccessRecorder()

    await _deliver_success(call_type, served, [opted_out, next_logger], sync=sync)

    (redacted,) = opted_out.delivered
    (as_served,) = next_logger.delivered
    assert type(redacted) is type(as_served) is type(served)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _RESULTS_WITHOUT_DICT_ACCESS)
async def test_an_opted_out_callback_gets_a_result_without_dict_access_fully_redacted_and_the_next_gets_it_as_served(
    call_type: str, build_served: Callable[[], object], sync: bool
) -> None:
    opted_out: Final = _SuccessRecorder(message_logging=False)
    next_logger: Final = _SuccessRecorder()
    served: Final = build_served()

    await _deliver_success(call_type, served, [opted_out, next_logger], sync=sync)

    assert opted_out.delivered == ({"text": REDACTED_BY_LITELLM},)
    assert next_logger.delivered == (served,)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _EVERY_RESULT)
async def test_turning_off_message_logging_gives_every_callback_only_the_redacted_text_for_a_typed_result(
    call_type: str, build_served: Callable[[], object], sync: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    logged: Final = _SuccessRecorder()

    await _deliver_success(call_type, build_served(), [logged], sync=sync)

    assert logged.delivered == ({"text": REDACTED_BY_LITELLM},)


class _StandardLoggingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, kwargs.get("standard_logging_object"))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, kwargs.get("standard_logging_object"))


def _responses_result_nested_past_the_recursion_limit() -> litellm.ResponsesAPIResponse:
    nested: Final = reduce(lambda inner, _: {"next": inner}, range(sys.getrecursionlimit()), {})
    return litellm.ResponsesAPIResponse.model_validate(
        {**mock_responses_api_response(SECRET).model_dump(), "metadata": nested}
    )


def _chat_result_carrying(uncopyable: object) -> ModelResponse:
    served: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": SECRET}}],
        usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    )
    served._hidden_params = {**served._hidden_params, "session": uncopyable}
    return served


def _chat_result_carrying_a_mappingproxy() -> ModelResponse:
    return _chat_result_carrying(MappingProxyType({"id": "rt"}))


@dataclass(frozen=True, slots=True)
class _RefusesCopying:
    refusal: type[Exception]

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise self.refusal("this value refuses copying")


def _chat_result_holding_a_response_that_points_back_at_itself() -> ModelResponse:
    looped: Final = ModelResponse()
    looped._hidden_params = {"response": looped}
    served: Final = _chat_result_carrying_a_mappingproxy()
    served._hidden_params = {**served._hidden_params, "looped": looped}
    return served


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(
    ("call_type", "build_served"),
    [
        pytest.param("acompletion", partial(_chat_result_carrying, (item for item in ())), id="iterator"),
        pytest.param("acompletion", _chat_result_carrying_a_mappingproxy, id="mappingproxy"),
        pytest.param("acompletion", _chat_result_holding_a_response_that_points_back_at_itself, id="cycle"),
        pytest.param("aresponses", _responses_result_nested_past_the_recursion_limit, id="too-deep"),
        *(
            pytest.param("acompletion", partial(_chat_result_carrying, _RefusesCopying(refusal)), id=refusal.__name__)
            for refusal in (pickle.PicklingError, AttributeError, NotImplementedError)
        ),
        pytest.param(
            "acompletion", partial(_chat_result_carrying, {(key for key in ()): "rt"}), id="uncopyable-dict-key"
        ),
    ],
)
@pytest.mark.timeout(30)
async def test_turning_off_message_logging_still_logs_a_response_deepcopy_refuses(
    call_type: str,
    build_served: Callable[[], litellm.ResponsesAPIResponse | ModelResponse],
    sync: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    served: Final = build_served()
    logged: Final = _StandardLoggingRecorder()

    await _deliver_success(call_type, served, [logged], sync=sync)

    (standard_logging_object,) = logged.logged
    assert isinstance(standard_logging_object, dict)
    assert served.usage is not None
    assert standard_logging_object["total_tokens"] == served.usage.total_tokens
    assert SECRET not in str(standard_logging_object["response"])
    assert SECRET in served.model_dump_json(exclude={"metadata"})


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_an_opted_out_callback_gets_a_redacted_copy_of_a_streamed_response_deepcopy_refuses(key: str) -> None:
    streamed: Final = _chat_result_carrying_a_mappingproxy()

    redacted: Final = redacted_model_call_details_for_custom_logger(
        {"stream": True, key: streamed}, CustomLogger(message_logging=False)
    )

    logged_response: Final = redacted[key]
    assert isinstance(logged_response, ModelResponse)
    assert SECRET not in logged_response.model_dump_json()
    assert logged_response.usage == streamed.usage
    assert SECRET in streamed.model_dump_json()


class _ErrorLogRecorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: tuple[str, ...] = ()

    def emit(self, record: logging.LogRecord) -> None:
        self.messages = (*self.messages, record.getMessage())


async def _otel_request_span_and_errors(
    call_type: str,
    served: object,
    message_logging: bool,
    *,
    sync: bool,
    request_kwargs: dict[str, object] | None = None,
) -> tuple[Mapping[str, object], tuple[str, ...]]:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_logger: Final = OpenTelemetry(tracer_provider=provider, message_logging=message_logging)
    errors: Final = _ErrorLogRecorder()
    verbose_logger.addHandler(errors)
    try:
        await _deliver_success(call_type, served, [otel_logger], sync=sync, request_kwargs=request_kwargs)
    finally:
        verbose_logger.removeHandler(errors)
    (request_span,) = (span for span in exporter.get_finished_spans() if span.name == "litellm_request")
    return (request_span.attributes or {}, errors.messages)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _EVERY_RESULT)
async def test_an_opted_out_otel_logger_records_the_call_id_and_response_id_of_every_result(
    call_type: str, build_served: Callable[[], object], sync: bool
) -> None:
    attributes, errors = await _otel_request_span_and_errors(
        call_type, build_served(), message_logging=False, sync=sync
    )

    assert attributes.get("litellm.call_id") == call_type
    assert attributes.get("gen_ai.response.id")
    assert errors == ()


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served"), _EVERY_RESULT)
async def test_turning_off_message_logging_for_a_request_keeps_its_otel_call_id_response_id_and_operation(
    call_type: str, build_served: Callable[[], object], sync: bool
) -> None:
    attributes, errors = await _otel_request_span_and_errors(
        call_type, build_served(), message_logging=True, sync=sync, request_kwargs={"turn_off_message_logging": True}
    )

    assert attributes.get("litellm.call_id") == call_type
    assert attributes.get("gen_ai.response.id")
    assert attributes.get("gen_ai.operation.name") == call_type
    assert errors == ()


class _OptedOutShadowEvalRecorder(ShadowEvalLogger):
    message_logging = False

    def __init__(self) -> None:
        super().__init__(prisma_provider=lambda: None, jobs_cache=InMemoryCache())
        self.delivered: tuple[object, ...] = ()

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
        *,
        guardrail_snapshot: GuardrailRequestSnapshot | None = None,
    ) -> None:
        self.delivered = (*self.delivered, response_obj)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_an_opted_out_shadow_eval_logger_gets_an_mcp_tool_result_redacted() -> None:
    served: Final = CallToolResult(content=[TextContent(type="text", text=SECRET)])
    shadow_logger: Final = _OptedOutShadowEvalRecorder()
    next_logger: Final = _HookAndSuccessRecorder()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="call_mcp_tool",
        start_time=_LOGGED_AT,
        litellm_call_id="call_mcp_tool",
        function_id="call_mcp_tool",
        dynamic_async_success_callbacks=[shadow_logger, next_logger],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "call_mcp_tool", "metadata": {}},
        custom_llm_provider="openai",
    )

    await logging_obj.async_success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)

    assert shadow_logger.delivered == ({"text": REDACTED_BY_LITELLM},)
    assert next_logger.results == (("hook", served), ("delivered", served))


class _SyncHookAndSuccessRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.results: tuple[tuple[str, object], ...] = ()
        self.hook_messages: tuple[object, ...] = ()
        self.delivered = threading.Event()

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.results = (*self.results, ("hook", result))
        self.hook_messages = (*self.hook_messages, kwargs.get("messages"))
        return kwargs, result

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.results = (*self.results, ("delivered", response_obj))
        self.delivered.set()

    def log_stream_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.results = (*self.results, ("streamed", response_obj))


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "served"),
    [
        pytest.param("call_mcp_tool", CallToolResult(content=[TextContent(type="text", text=SECRET)]), id="mcp_tool"),
        pytest.param(
            "list_mcp_tools", [MCPTool(name="echo", description=SECRET, input_schema={})], id="mcp_tool_listing"
        ),
    ],
)
async def test_an_opted_out_sync_only_callback_gets_an_mcp_result_redacted_and_the_next_callback_gets_it_as_served(
    call_type: str, served: object
) -> None:
    opted_out: Final = _SyncHookAndSuccessRecorder(message_logging=False)
    next_logger: Final = _SyncHookAndSuccessRecorder()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": SECRET}],
        stream=False,
        call_type=call_type,
        start_time=_LOGGED_AT,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=[opted_out, next_logger],
        dynamic_async_success_callbacks=[opted_out, next_logger],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )

    await logging_obj.async_success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)

    assert await asyncio.to_thread(next_logger.delivered.wait, 10)
    assert opted_out.results == (("hook", {"text": REDACTED_BY_LITELLM}), ("delivered", {"text": REDACTED_BY_LITELLM}))
    assert opted_out.hook_messages == ([{"role": "user", "content": REDACTED_BY_LITELLM}],)
    assert next_logger.results == (("hook", served), ("delivered", served))
    assert next_logger.hook_messages == ([{"role": "user", "content": SECRET}],)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_an_opted_out_sync_callback_gets_a_streamed_chunk_redacted_and_the_next_callback_gets_it_as_served() -> None:
    opted_out: Final = _SyncHookAndSuccessRecorder(message_logging=False)
    next_logger: Final = _SyncHookAndSuccessRecorder()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=_LOGGED_AT,
        litellm_call_id="sync-stream-chunk",
        function_id="sync-stream-chunk",
        dynamic_success_callbacks=[opted_out, next_logger],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "sync-stream-chunk", "metadata": {}},
        custom_llm_provider="openai",
    )
    chunk: Final = ModelResponseStream(
        choices=[litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content=SECRET))]
    )

    logging_obj.success_handler(result=chunk, start_time=_LOGGED_AT, end_time=_LOGGED_AT)

    assert opted_out.results == (("hook", {"text": REDACTED_BY_LITELLM}), ("streamed", {"text": REDACTED_BY_LITELLM}))
    assert next_logger.results == (("hook", chunk), ("streamed", chunk))


class _HookRewritingRecorder(CustomLogger):
    def __init__(self, name: str, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.name: Final = name
        self.delivered: tuple[tuple[object, object, object], ...] = ()

    def _rewritten(self, kwargs: dict[str, object], result: object) -> tuple[dict[str, object], object]:
        return {**kwargs, "hooked_by": self.name}, {"hooked_by": self.name, "hooked_result": result}

    def _record(self, kwargs: dict[str, object], response_obj: object) -> None:
        self.delivered = (*self.delivered, (kwargs.get("hooked_by"), kwargs.get("messages"), response_obj))

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self._rewritten(kwargs, result)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self._rewritten(kwargs, result)

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._record(kwargs, response_obj)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._record(kwargs, response_obj)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
async def test_an_opted_out_callback_gets_what_its_own_logging_hook_returned_and_no_other_callback_does(
    sync: bool,
) -> None:
    served: Final = CallToolResult(content=[TextContent(type="text", text=SECRET)])
    opted_out: Final = _HookRewritingRecorder("opted_out", message_logging=False)
    next_logger: Final = _HookRewritingRecorder("next")

    await _deliver_success("call_mcp_tool", served, [opted_out, next_logger], sync=sync)

    assert opted_out.delivered == (
        (
            "opted_out",
            [{"role": "user", "content": REDACTED_BY_LITELLM}],
            {"hooked_by": "opted_out", "hooked_result": {"text": REDACTED_BY_LITELLM}},
        ),
    )
    assert next_logger.delivered == (
        ("next", [{"role": "user", "content": SECRET}], {"hooked_by": "next", "hooked_result": served}),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_an_opted_out_sync_callback_gets_its_own_hook_output_with_the_finished_stream_redacted() -> None:
    finished_stream: Final = _transcription_result()
    finished_stream.hidden_params["results"] = {"channels": [{"alternatives": [{"transcript": SECRET}]}]}
    opted_out: Final = _HookRewritingRecorder("opted_out", message_logging=False)
    next_logger: Final = _HookRewritingRecorder("next")
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": SECRET}],
        stream=True,
        call_type="transcription",
        start_time=_LOGGED_AT,
        litellm_call_id="sync-finished-stream",
        function_id="sync-finished-stream",
        dynamic_success_callbacks=[opted_out, next_logger],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "sync-finished-stream", "metadata": {}},
        custom_llm_provider="openai",
    )

    logging_obj.success_handler(result=finished_stream, start_time=_LOGGED_AT, end_time=_LOGGED_AT)

    ((hooked_by, _, own_output),) = opted_out.delivered
    ((next_hooked_by, _, as_served),) = next_logger.delivered
    assert isinstance(own_output, dict)
    redacted: Final = own_output["hooked_result"]
    assert isinstance(redacted, TranscriptionResponse)
    assert isinstance(as_served, TranscriptionResponse)
    assert (hooked_by, own_output["hooked_by"]) == ("opted_out", "opted_out")
    assert SECRET not in repr((redacted, redacted.hidden_params))
    assert (next_hooked_by, SECRET in repr(as_served.hidden_params)) == ("next", True)


HOOK_NOTE: Final = "added-by-hook"
METADATA_KEYS: Final = ("metadata", "litellm_metadata")
STREAMED_REPLY_KEYS: Final = ("complete_streaming_response", "async_complete_streaming_response", "complete_response")


def _logging_with_callbacks(call_type: str, *, stream: bool, callbacks: list[CustomLogger]) -> Logging:
    is_async: Final = call_type.startswith("a")
    return Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=_LOGGED_AT,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )


async def _log_success(logging_obj: Logging, call_type: str, result: object) -> None:
    if call_type.startswith("a"):
        await logging_obj.async_success_handler(result=result, start_time=_LOGGED_AT, end_time=_LOGGED_AT)
        return
    logging_obj.success_handler(result=result, start_time=_LOGGED_AT, end_time=_LOGGED_AT)


def _metadata_by_location(kwargs: Mapping[str, object]) -> Mapping[str, dict[str, object]]:
    params: Final = kwargs.get("litellm_params")
    nested: Final[Mapping[str, object]] = params if isinstance(params, dict) else {}
    return {
        **{key: metadata for key in METADATA_KEYS if isinstance(metadata := kwargs.get(key), dict)},
        **{
            f"litellm_params.{key}": nested_metadata
            for key in METADATA_KEYS
            if isinstance(nested_metadata := nested.get(key), dict)
        },
    }


def _carries_hook_note(metadata: Mapping[str, object]) -> bool:
    tags: Final = metadata.get("tags")
    return metadata.get("hook_note") == HOOK_NOTE or (isinstance(tags, list) and HOOK_NOTE in tags)


def _noted_locations(kwargs: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        sorted(location for location, metadata in _metadata_by_location(kwargs).items() if _carries_hook_note(metadata))
    )


class _MetadataNoteRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[str, ...], ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen = (*self.seen, _noted_locations(kwargs))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _MetadataNotingRecorder(_MetadataNoteRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        for metadata in _metadata_by_location(kwargs).values():
            metadata["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_metadata_writes_from_the_next_logger(
    call_type: str,
) -> None:
    opted_out_logger: Final = _MetadataNotingRecorder(message_logging=False)
    plain_logger: Final = _MetadataNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"user_api_key_alias": "team-key"},
            "litellm_metadata": {"user_api_key_alias": "team-key"},
        },
        custom_llm_provider="openai",
        metadata={"request_tag": "nightly"},
        litellm_metadata={"request_tag": "nightly"},
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.seen, plain_logger.seen) == (
        (("litellm_metadata", "litellm_params.litellm_metadata", "litellm_params.metadata", "metadata"),),
        ((),),
    )


class _MetadataTagAppendingRecorder(_MetadataNoteRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        for tags in (metadata.get("tags") for metadata in _metadata_by_location(kwargs).values()):
            if isinstance(tags, list):
                tags.append(HOOK_NOTE)
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_tag_appends_from_the_next_logger(
    call_type: str,
) -> None:
    opted_out_logger: Final = _MetadataTagAppendingRecorder(message_logging=False)
    plain_logger: Final = _MetadataNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"tags": ["nightly"]},
            "litellm_metadata": {"tags": ["nightly"]},
        },
        custom_llm_provider="openai",
        metadata={"tags": ["nightly"]},
        litellm_metadata={"tags": ["nightly"]},
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.seen, plain_logger.seen) == (
        (("litellm_metadata", "litellm_params.litellm_metadata", "litellm_params.metadata", "metadata"),),
        ((),),
    )


class _ResultChangingMetadataNoter(_MetadataNotingRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        noted_kwargs, _ = super().logging_hook(kwargs, result, call_type)
        return noted_kwargs, result.model_copy(update={"id": HOOK_NOTE}) if isinstance(
            result, ModelResponse
        ) else result


class _HookResultAndMetadataRecorder(_MetadataNoteRecorder):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.hook_result_ids: tuple[object, ...] = ()

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.hook_result_ids = (*self.hook_result_ids, getattr(result, "id", None))
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_what_a_later_registered_hook_wrote(call_type: str) -> None:
    opted_out_logger: Final = _HookResultAndMetadataRecorder()
    plain_logger: Final = _ResultChangingMetadataNoter()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {"user_api_key_alias": "team-key"}},
        custom_llm_provider="openai",
        metadata={"request_tag": "nightly"},
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.hook_result_ids, opted_out_logger.seen) == (
        (HOOK_NOTE,),
        (("litellm_params.metadata", "metadata"),),
    )


def _optional_params(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    optional_params: Final = kwargs.get("optional_params")
    return optional_params if isinstance(optional_params, dict) else {}


def _body_metadata(kwargs: Mapping[str, object]) -> dict[str, object]:
    return reduce(_dict_at, ("proxy_server_request", "body", "metadata"), _dict_at(kwargs, "litellm_params"))


class _RequestNoteRecorder(_MetadataNoteRecorder):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.optional_param_notes: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        super().log_success_event(kwargs, response_obj, start_time, end_time)
        self.optional_param_notes = (*self.optional_param_notes, _optional_params(kwargs).get("hook_note"))


class _RequestBodyWritingRecorder(_RequestNoteRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        tags: Final = _body_metadata(kwargs)["tags"]
        assert isinstance(tags, list)
        tags.append(HOOK_NOTE)
        _dict_at(kwargs, "optional_params")["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_writes_through_the_request_body_to_itself(
    call_type: str,
) -> None:
    opted_out_logger: Final = _RequestBodyWritingRecorder(message_logging=False)
    plain_logger: Final = _RequestNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    tags: Final = ["nightly"]
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"tags": tags},
            "proxy_server_request": {"body": {"metadata": {"tags": tags}}},
        },
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (
        (opted_out_logger.seen, opted_out_logger.optional_param_notes),
        (plain_logger.seen, plain_logger.optional_param_notes),
    ) == (((("litellm_params.metadata",),), (HOOK_NOTE,)), (((),), (None,)))


class _BodyMetadataRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[object, object], ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        metadata: Final = kwargs["litellm_params"]["proxy_server_request"]["body"]["metadata"]
        self.seen = (*self.seen, (metadata.get("hook_note"), metadata["payload"]))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _BodyMetadataWritingRecorder(_BodyMetadataRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        _body_metadata(kwargs)["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_body_metadata_writes_without_copying_the_payload_below(
    call_type: str,
) -> None:
    opted_out_logger: Final = _BodyMetadataWritingRecorder(message_logging=False)
    plain_logger: Final = _BodyMetadataRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    payload: Final = [{"row": row, "labels": ["a", "b"]} for row in range(3)]
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {},
            "proxy_server_request": {"body": {"metadata": {"payload": payload}}},
        },
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert len(opted_out_logger.seen) == len(plain_logger.seen) == 1
    assert (opted_out_logger.seen[0][0], plain_logger.seen[0][0]) == (HOOK_NOTE, None)
    assert opted_out_logger.seen[0][1] is payload
    assert plain_logger.seen[0][1] is payload


class _ParentSpan:
    pass


class _ParentSpanRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.seen: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen = (*self.seen, _dict_at(_dict_at(kwargs, "litellm_params"), "metadata")["litellm_parent_otel_span"])

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_request_parent_span_itself(call_type: str) -> None:
    opted_out_logger: Final = _ParentSpanRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger])
    parent_span: Final = _ParentSpan()
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {"litellm_parent_otel_span": parent_span}},
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert len(opted_out_logger.seen) == 1
    assert opted_out_logger.seen[0] is parent_span


class _StreamedReplyRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen = (*self.seen, getattr(response_obj, "id", None))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _StreamedReplyTaggingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.returned: tuple[object, ...] = ()
        self.seen: tuple[frozenset[int], ...] = ()

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        if not isinstance(result, (ModelResponse, ResponsesAPIResponse)):
            return kwargs, result
        tagged: Final = result.model_copy(update={"id": HOOK_NOTE})
        self.returned = (*self.returned, tagged)
        return kwargs, tagged

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        streamed_replies: Final = (kwargs[key] for key in STREAMED_REPLY_KEYS if key in kwargs)
        self.seen = (*self.seen, frozenset(map(id, (response_obj, *streamed_replies))))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


def _chat_stream_end() -> tuple[object, str]:
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )
    return reply, reply.id


def _responses_stream_end() -> tuple[object, str]:
    reply: Final = mock_responses_api_response("hello")
    return ResponseCompletedEvent(type="response.completed", response=reply), reply.id


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    ("call_type", "stream_end"),
    [
        ("completion", _chat_stream_end),
        ("acompletion", _chat_stream_end),
        ("responses", _responses_stream_end),
        ("aresponses", _responses_stream_end),
    ],
)
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_streamed_reply_its_hook_returned(
    call_type: str, stream_end: Callable[[], tuple[object, str]]
) -> None:
    opted_out_logger: Final = _StreamedReplyTaggingRecorder()
    plain_loggers: Final = (_StreamedReplyRecorder(), _StreamedReplyRecorder())
    logging_obj: Final = _logging_with_callbacks(
        call_type, stream=True, callbacks=[plain_loggers[0], opted_out_logger, plain_loggers[1]]
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    last_event, served_id = stream_end()

    await _log_success(logging_obj, call_type, last_event)

    assert len(opted_out_logger.returned) == 1
    assert (opted_out_logger.seen, tuple(logger.seen for logger in plain_loggers)) == (
        (frozenset({id(opted_out_logger.returned[0])}),),
        ((served_id,), (served_id,)),
    )


WRITTEN_COST: Final = 0.000315
WRITTEN_AT_DELIVERY: Final = "written-at-delivery"


def _dict_at(holder: Mapping[str, object], key: str) -> dict[str, object]:
    value: Final = holder.get(key)
    assert isinstance(value, dict)
    return value


def _request_metadata(kwargs: Mapping[str, object]) -> dict[str, object]:
    return _dict_at(_dict_at(kwargs, "litellm_params"), "metadata")


class _DeliveryWriter(CustomLogger):
    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        _request_metadata(kwargs)["delivery_note"] = WRITTEN_AT_DELIVERY
        _dict_at(kwargs, "standard_logging_object")["response_cost"] = WRITTEN_COST

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _DeliveryRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[object, object, object, object], ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        metadata: Final = _request_metadata(kwargs)
        self.seen = (
            *self.seen,
            (
                _dict_at(kwargs, "standard_logging_object").get("response_cost"),
                metadata.get("delivery_note"),
                metadata.get("hook_note"),
                kwargs.get("messages"),
            ),
        )

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _HookNotingDeliveryRecorder(_DeliveryRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        _request_metadata(kwargs)["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


class _RaisingHookDeliveryRecorder(_DeliveryRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        raise RuntimeError(HOOK_NOTE)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        raise RuntimeError(HOOK_NOTE)


def _logging_after_deliveries(call_type: str, *, stream: bool, callbacks: list[CustomLogger]) -> Logging:
    logging_obj: Final = _logging_with_callbacks(call_type, stream=stream, callbacks=callbacks)
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    return logging_obj


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_cost_an_earlier_callback_wrote_into_a_streamed_call(
    call_type: str,
) -> None:
    opted_out_loggers: Final = (
        _DeliveryRecorder(message_logging=False),
        _HookNotingDeliveryRecorder(message_logging=False),
    )
    logging_obj: Final = _logging_after_deliveries(
        call_type, stream=True, callbacks=[_DeliveryWriter(), *opted_out_loggers]
    )
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(cost for cost, *_ in logger.seen) for logger in opted_out_loggers) == (
        (WRITTEN_COST,),
        (WRITTEN_COST,),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_metadata_an_earlier_callback_wrote_and_keeps_its_hook_note(
    call_type: str, stream: bool
) -> None:
    opted_out_logger: Final = _HookNotingDeliveryRecorder(message_logging=False)
    plain_logger: Final = _DeliveryRecorder()
    logging_obj: Final = _logging_after_deliveries(
        call_type, stream=stream, callbacks=[_DeliveryWriter(), opted_out_logger, plain_logger]
    )
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(seen[1:3] for seen in logger.seen) for logger in (opted_out_logger, plain_logger)) == (
        ((WRITTEN_AT_DELIVERY, HOOK_NOTE),),
        ((WRITTEN_AT_DELIVERY, None),),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_whose_hook_raises_still_gets_its_redacted_event(
    call_type: str,
) -> None:
    opted_out_logger: Final = _RaisingHookDeliveryRecorder(message_logging=False)
    plain_logger: Final = _DeliveryRecorder()
    logging_obj: Final = _logging_after_deliveries(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(seen[3] for seen in logger.seen) for logger in (opted_out_logger, plain_logger)) == (
        ([{"role": "user", "content": REDACTED_BY_LITELLM}],),
        ([{"role": "user", "content": "hi"}],),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The response is now the full ResponsesAPIResponse object with transformed usage
    assert isinstance(standard_logging_payload["response"], dict)
    assert "usage" in standard_logging_payload["response"]
    # Check that usage has been transformed to chat completion format
    assert "prompt_tokens" in standard_logging_payload["response"]["usage"]
    assert "completion_tokens" in standard_logging_payload["response"]["usage"]

    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that output content is redacted
    assert "output" in standard_logging_payload["response"]
    output_items = standard_logging_payload["response"]["output"]
    for output_item in output_items:
        if "content" in output_item and isinstance(output_item["content"], list):
            for content_item in output_item["content"]:
                if "text" in content_item:
                    assert content_item["text"] == "redacted-by-litellm", (
                        f"Expected redacted text but got: {content_item['text']}"
                    )
    assert "This is a test response" not in json.dumps(standard_logging_payload)
    print(
        "logged standard logging payload for ResponsesAPIResponse",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "redaction, logged_keys",
    [
        ("global", ("instructions", "optional_params", "litellm_params", "standard_logging_object")),
        ("custom_logger", ("litellm_params", "standard_logging_object")),
    ],
)
@pytest.mark.asyncio
async def test_responses_redaction_removes_request_instructions_from_logged_kwargs(
    redaction: str, logged_keys: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_custom_logger: Final = TestCustomLogger(turn_off_message_logging=redaction == "custom_logger")
    monkeypatch.setattr(litellm, "turn_off_message_logging", redaction == "global")
    monkeypatch.setattr(litellm, "callbacks", [test_custom_logger])
    provider_reply: Final = {**mock_responses_api_response("private answer").model_dump(), "instructions": SECRET}

    await litellm.aresponses(
        model="openai/gpt-5-mini",
        input="hi",
        instructions=SECRET,
        api_key="fake-key",
        client=AsyncHTTPHandler(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=provider_reply, request=request))
        ),
    )

    await asyncio.wait_for(test_custom_logger.logged.wait(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    kwargs: Final = test_custom_logger.logged_kwargs
    assert kwargs is not None
    assert kwargs["standard_logging_object"]["model_parameters"]["instructions"] == "redacted-by-litellm"
    assert SECRET not in json.dumps({key: kwargs.get(key) for key in logged_keys}, default=str)


_REFUSAL_PIECES: Final = ("I can't share ", SECRET)


def _chat_chunk(delta: Mapping[str, object], finish_reason: str | None) -> str:
    chunk: Final = {
        "id": "chatcmpl-refusal",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4.1",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _openai_refusal_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        deltas: Final = ({"role": "assistant", "refusal": ""}, *({"refusal": piece} for piece in _REFUSAL_PIECES))
        sse: Final = (
            "".join(_chat_chunk(delta, None) for delta in deltas) + _chat_chunk({}, "stop") + "data: [DONE]\n\n"
        )
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, content=sse)
    message: Final = {"role": "assistant", "content": None, "refusal": "".join(_REFUSAL_PIECES)}
    return httpx.Response(
        200,
        request=request,
        json={
            "id": "chatcmpl-refusal",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4.1",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        },
    )


async def _caller_refusal(response: object) -> str | None:
    if isinstance(response, litellm.CustomStreamWrapper):
        return "".join([getattr(chunk.choices[0].delta, "refusal", None) or "" async for chunk in response])
    assert isinstance(response, ModelResponse)
    return getattr(response.choices[0].message, "refusal", None)  # pyright: ignore[reportAttributeAccessIssue]  # choices is a Choices | StreamingChoices union


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_redaction_hides_a_refusal_from_loggers_but_not_from_the_caller(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_custom_logger: Final = TestCustomLogger()
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    monkeypatch.setattr(litellm, "callbacks", [test_custom_logger])
    client: Final = AsyncOpenAI(
        api_key="fake-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_openai_refusal_reply))
    )

    response: Final = await litellm.acompletion(
        model="openai/gpt-4.1", messages=[{"role": "user", "content": "hi"}], stream=stream, client=client
    )
    caller_refusal: Final = await _caller_refusal(response)

    await asyncio.wait_for(test_custom_logger.logged.wait(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    logged: Final = test_custom_logger.logged_standard_logging_payload
    assert caller_refusal == "".join(_REFUSAL_PIECES)
    assert logged is not None
    assert logged["response"]["choices"][0]["message"]["refusal"] == "redacted-by-litellm"
    assert SECRET not in json.dumps(logged["response"], default=str)


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_one_callback_opting_out_redacts_instructions_only_for_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opted_out: Final = TestCustomLogger(message_logging=False)
    sibling: Final = TestCustomLogger()
    monkeypatch.setattr(litellm, "callbacks", [opted_out, sibling])
    provider_reply: Final = {**mock_responses_api_response("private answer").model_dump(), "instructions": SECRET}

    await litellm.aresponses(
        model="openai/gpt-5-mini",
        input="hi",
        instructions=SECRET,
        api_key="fake-key",
        client=AsyncHTTPHandler(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=provider_reply, request=request))
        ),
    )

    await asyncio.wait_for(
        asyncio.gather(sibling.logged.wait(), opted_out.logged.wait()), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS
    )
    assert _logged_instructions(sibling) == (SECRET,) * 6
    assert _logged_instructions(opted_out) == ("redacted-by-litellm",) * 6


class SyncTestCustomLogger(TestCustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_in_thread = threading.Event()

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.response_obj = response_obj
        self.logged_kwargs = kwargs
        self.logged_in_thread.set()


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
def test_one_callback_opting_out_on_a_sync_call_gets_a_redacted_copy_only_for_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opted_out: Final = SyncTestCustomLogger(message_logging=False)
    sibling: Final = SyncTestCustomLogger()
    monkeypatch.setattr(litellm, "callbacks", [opted_out, sibling])
    provider_reply: Final = {**mock_responses_api_response("private answer").model_dump(), "instructions": SECRET}

    litellm.responses(
        model="openai/gpt-5-mini",
        input="private question",
        instructions=SECRET,
        api_key="fake-key",
        client=HTTPHandler(
            client=httpx.Client(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=provider_reply, request=request))
            )
        ),
    )

    assert sibling.logged_in_thread.wait(LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    assert opted_out.logged_in_thread.wait(LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)
    assert _logged_instructions(sibling) == (SECRET,) * 6
    assert _logged_instructions(opted_out) == ("redacted-by-litellm",) * 6
    assert _logged_question_and_answer(sibling) == (True, True)
    assert _logged_question_and_answer(opted_out) == (False, False)


def _logged_question_and_answer(logger: TestCustomLogger) -> tuple[bool, bool]:
    kwargs: Final = logger.logged_kwargs
    assert kwargs is not None
    assert isinstance(logger.response_obj, ResponsesAPIResponse)
    request_text: Final = json.dumps([kwargs.get(key) for key in ("messages", "input", "prompt")], default=str)
    return "private question" in request_text, "private answer" in logger.response_obj.model_dump_json()


def _logged_instructions(logger: TestCustomLogger) -> tuple[object, ...]:
    kwargs: Final = logger.logged_kwargs
    assert kwargs is not None
    assert isinstance(logger.response_obj, ResponsesAPIResponse)
    return (
        kwargs["instructions"],
        kwargs["optional_params"]["instructions"],
        kwargs["litellm_params"]["instructions"],
        kwargs["standard_logging_object"]["model_parameters"]["instructions"],
        kwargs["standard_logging_object"]["response"]["instructions"],
        logger.response_obj.instructions,
    )


def test_request_body_redaction_replaces_instructions_only_when_sent() -> None:
    responses_body: Final = {"model": "gpt-5-mini", "input": SECRET, "instructions": SECRET}
    chat_body: Final = {"model": "gpt-5-mini", "messages": [{"role": "user", "content": SECRET}]}

    perform_redaction(responses_body, result=None)
    perform_redaction(chat_body, result=None)

    assert responses_body["instructions"] == "redacted-by-litellm"
    assert SECRET not in json.dumps(responses_body)
    assert "instructions" not in chat_body


def _vector_store_search_details(query_image: Mapping[str, str]) -> dict[str, object]:
    return {
        "query_image": query_image,
        "optional_params": {"query_image": query_image},
        "litellm_params": {"proxy_server_request": {"body": {"query_image": query_image}}},
        "standard_logging_object": {"model_parameters": {"query_image": query_image}, "messages": [], "response": {}},
    }


def test_redaction_removes_a_vector_store_query_image_from_every_logged_copy() -> None:
    details: Final = _vector_store_search_details({"type": "base64", "media_type": "image/jpeg", "data": SECRET})

    perform_redaction(details, result=None)

    assert details["query_image"] == REDACTED_BY_LITELLM
    assert SECRET not in json.dumps(details, default=str)


def test_redaction_removes_a_query_image_sent_inside_extra_body() -> None:
    image: Final = {"type": "base64", "media_type": "image/jpeg", "data": SECRET}
    details: Final[dict[str, object]] = {
        "optional_params": {"extra_body": {"query_image": image}},
        "litellm_params": {"proxy_server_request": {"body": {"extra_body": {"query_image": image}}}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)


@pytest.mark.parametrize("retrieval_query_param", ["retrievalQuery", "retrieval_query"])
def test_redaction_removes_a_raw_retrieval_query_sent_inside_extra_body(retrieval_query_param: str) -> None:
    retrieval_query: Final = {"type": "IMAGE", "image": {"format": "jpeg", "inlineContent": SECRET}}
    details: Final[dict[str, object]] = {
        "litellm_params": {"proxy_server_request": {"body": {"extra_body": {retrieval_query_param: retrieval_query}}}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)


def test_redaction_removes_the_image_from_the_provider_request_copy() -> None:
    retrieval_query: Final = {"type": "IMAGE", "image": {"format": "jpeg", "inlineContent": SECRET}}
    details: Final[dict[str, object]] = {
        "additional_args": {"complete_input_dict": {"retrievalQuery": retrieval_query, "knowledgeBaseId": "kb"}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)
    assert details["additional_args"]["complete_input_dict"]["knowledgeBaseId"] == "kb"


def test_one_callback_opting_out_redacts_a_query_image_only_for_itself() -> None:
    details: Final = _vector_store_search_details({"type": "base64", "media_type": "image/jpeg", "data": SECRET})

    redacted: Final = redacted_model_call_details_for_custom_logger(details, TestCustomLogger(message_logging=False))

    assert SECRET not in json.dumps(redacted, default=str)
    assert SECRET in json.dumps(details, default=str)


def _search_query_details(call_type: str, query: str | list[str]) -> dict[str, object]:
    return {
        "call_type": call_type,
        "optional_params": {"vector_store_id": "vs_1", "query": query, "max_num_results": 2},
        "litellm_params": {"proxy_server_request": {"body": {"query": query, "max_num_results": 2}}},
        "additional_args": {"complete_input_dict": {"query": query, "max_num_results": 2}},
        "standard_logging_object": {
            "call_type": call_type,
            "model_parameters": {"vector_store_id": "vs_1", "query": query, "max_num_results": 2},
            "messages": [],
            "response": {},
        },
    }


_SEARCH_QUERIES: Final = pytest.mark.parametrize("query", [SECRET, [SECRET, SECRET]], ids=["text", "list"])
_SEARCH_CALL_TYPES: Final = pytest.mark.parametrize(
    "call_type", ["vector_store_search", "avector_store_search", "search", "asearch"]
)


@_SEARCH_CALL_TYPES
@_SEARCH_QUERIES
def test_redaction_removes_a_search_query_from_every_logged_copy(call_type: str, query: str | list[str]) -> None:
    details: Final = _search_query_details(call_type, query)

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)
    assert (
        details["optional_params"],
        details["additional_args"]["complete_input_dict"],
        details["standard_logging_object"]["model_parameters"],
    ) == (
        {"vector_store_id": "vs_1", "query": REDACTED_BY_LITELLM, "max_num_results": 2},
        {"query": REDACTED_BY_LITELLM, "max_num_results": 2},
        {"vector_store_id": "vs_1", "query": REDACTED_BY_LITELLM, "max_num_results": 2},
    )


@_SEARCH_CALL_TYPES
@_SEARCH_QUERIES
def test_one_callback_opting_out_redacts_a_search_query_only_for_itself(call_type: str, query: str | list[str]) -> None:
    details: Final = _search_query_details(call_type, query)

    redacted: Final = redacted_model_call_details_for_custom_logger(details, TestCustomLogger(message_logging=False))

    assert SECRET not in json.dumps(redacted, default=str)
    assert details == _search_query_details(call_type, query)


@_SEARCH_CALL_TYPES
@_SEARCH_QUERIES
def test_logger_that_turned_off_message_logging_receives_no_search_query(call_type: str, query: str | list[str]) -> None:
    details: Final = _search_query_details(call_type, query)

    redacted: Final = CustomLogger(
        turn_off_message_logging=True
    ).redact_standard_logging_payload_from_model_call_details(details)

    assert SECRET not in json.dumps(redacted, default=str)
    assert details == _search_query_details(call_type, query)


@_SEARCH_CALL_TYPES
def test_opted_out_callback_gets_a_redacted_search_query_when_call_type_is_an_excluded_field(call_type: str) -> None:
    details: Final = _search_query_details(call_type, SECRET)
    logged_without_call_type: Final = {
        **details,
        "standard_logging_object": {
            "model_parameters": {"vector_store_id": "vs_1", "query": SECRET, "max_num_results": 2},
            "messages": [],
            "response": {},
        },
    }

    redacted: Final = redacted_model_call_details_for_custom_logger(
        logged_without_call_type, TestCustomLogger(message_logging=False)
    )

    assert redacted["standard_logging_object"]["model_parameters"] == {
        "vector_store_id": "vs_1",
        "query": REDACTED_BY_LITELLM,
        "max_num_results": 2,
    }


def _rerank_request() -> dict[str, object]:
    return {"query": SECRET, "documents": [SECRET, {"text": SECRET}], "instruction": SECRET, "top_n": 3}


def _provider_rerank_request() -> dict[str, object]:
    return {
        "query": {"text": SECRET},
        "queries": [SECRET],
        "texts": [SECRET],
        "passages": [{"text": SECRET}],
        "inputs": [{"text": SECRET}],
        "records": [{"id": "0", "content": SECRET}],
        "sources": [{"inlineDocumentSource": {"textDocument": {"text": SECRET}}}],
        "task": SECRET,
        "top_n": 3,
    }


def _logged_request_details(call_type: str, provider_request: Mapping[str, object]) -> dict[str, object]:
    sent: Final = _rerank_request()
    return {
        "call_type": call_type,
        "optional_params": dict(provider_request),
        "litellm_params": {"proxy_server_request": {"body": {"model": "some-model", **sent}}},
        "additional_args": {"complete_input_dict": {"model": "some-model", **provider_request}},
        "standard_logging_object": {
            "call_type": call_type,
            "model_parameters": dict(sent),
            "messages": [],
            "response": {},
        },
    }


@pytest.mark.parametrize("call_type", ["rerank", "arerank"])
@pytest.mark.parametrize("provider_request", [_rerank_request(), _provider_rerank_request()], ids=["cohere", "renamed"])
def test_redaction_removes_rerank_query_and_documents_from_every_logged_copy(
    call_type: str, provider_request: Mapping[str, object]
) -> None:
    details: Final = _logged_request_details(call_type, provider_request)
    redacted_provider_request: Final = {
        field: value if field == "top_n" else REDACTED_BY_LITELLM for field, value in provider_request.items()
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)
    assert details["optional_params"] == redacted_provider_request
    assert details["additional_args"]["complete_input_dict"] == {"model": "some-model", **redacted_provider_request}
    assert details["standard_logging_object"]["model_parameters"] == {
        "query": REDACTED_BY_LITELLM,
        "documents": REDACTED_BY_LITELLM,
        "instruction": REDACTED_BY_LITELLM,
        "top_n": 3,
    }


def _details_with_request_copy_in_provider_params() -> dict[str, object]:
    request_copy: Final = {"proxy_server_request": {"body": {"model": "some-model", **_rerank_request()}}}
    details: Final = _logged_request_details("arerank", _rerank_request())
    return {
        **details,
        "optional_params": {**_rerank_request(), **request_copy},
        **request_copy,
        "query": SECRET,
        "documents": [SECRET],
        "input": SECRET,
        "messages": SECRET,
    }


def test_redaction_covers_the_request_copy_a_rerank_provider_keeps_in_its_params() -> None:
    details: Final = _details_with_request_copy_in_provider_params()

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)


def test_logger_that_turned_off_message_logging_receives_no_rerank_request_text() -> None:
    details: Final = _details_with_request_copy_in_provider_params()

    redacted: Final = CustomLogger(
        turn_off_message_logging=True
    ).redact_standard_logging_payload_from_model_call_details(details)

    assert SECRET not in json.dumps(redacted, default=str)
    assert details == _details_with_request_copy_in_provider_params()


def test_opted_out_callback_gets_redacted_rerank_parameters_when_call_type_is_an_excluded_field() -> None:
    details: Final = _logged_request_details("arerank", _rerank_request())
    logged_without_call_type: Final = {
        **details,
        "standard_logging_object": {"model_parameters": _rerank_request(), "messages": [], "response": {}},
    }

    redacted: Final = redacted_model_call_details_for_custom_logger(
        logged_without_call_type, TestCustomLogger(message_logging=False)
    )

    assert redacted["standard_logging_object"]["model_parameters"] == {
        "query": REDACTED_BY_LITELLM,
        "documents": REDACTED_BY_LITELLM,
        "instruction": REDACTED_BY_LITELLM,
        "top_n": 3,
    }


def test_redaction_ignores_a_call_type_that_is_not_a_string() -> None:
    details: Final = {**_logged_request_details("arerank", _rerank_request()), "call_type": ["arerank"]}

    perform_redaction(details, result=None)

    assert details["optional_params"] == _rerank_request()


def test_redaction_reads_the_payload_call_type_when_the_request_one_is_unusable() -> None:
    details: Final = {**_logged_request_details("arerank", _rerank_request()), "call_type": ["arerank"]}

    perform_redaction(details, result=None)

    assert details["standard_logging_object"]["model_parameters"] == {
        "query": REDACTED_BY_LITELLM,
        "documents": REDACTED_BY_LITELLM,
        "instruction": REDACTED_BY_LITELLM,
        "top_n": 3,
    }


def test_redaction_keeps_query_and_documents_on_calls_that_are_not_rerank() -> None:
    details: Final = _logged_request_details("aocr", _rerank_request())

    perform_redaction(details, result=None)

    assert {
        "optional_params": details["optional_params"],
        "body": details["litellm_params"]["proxy_server_request"]["body"],
        "complete_input_dict": details["additional_args"]["complete_input_dict"],
        "model_parameters": details["standard_logging_object"]["model_parameters"],
    } == {
        "optional_params": _rerank_request(),
        "body": {
            "model": "some-model",
            **_rerank_request(),
            "messages": [{"role": "user", "content": REDACTED_BY_LITELLM}],
            "prompt": "",
            "input": "",
        },
        "complete_input_dict": {"model": "some-model", **_rerank_request()},
        "model_parameters": _rerank_request(),
    }


@pytest.mark.parametrize("provider_request", [_rerank_request(), _provider_rerank_request()], ids=["cohere", "renamed"])
def test_one_callback_opting_out_redacts_a_rerank_request_only_for_itself(
    provider_request: Mapping[str, object],
) -> None:
    details: Final = _logged_request_details("arerank", provider_request)

    redacted: Final = redacted_model_call_details_for_custom_logger(details, TestCustomLogger(message_logging=False))

    assert SECRET not in json.dumps(redacted, default=str)
    assert details == _logged_request_details("arerank", provider_request)


@pytest.mark.parametrize(
    "call_type,logged_request",
    [
        pytest.param("arerank", dict.fromkeys(("query", "documents", "instruction"), REDACTED_BY_LITELLM), id="rerank"),
        pytest.param("asearch", {**_rerank_request(), "query": REDACTED_BY_LITELLM}, id="search"),
    ],
)
def test_logger_level_redaction_redacts_documents_only_on_rerank_calls(
    call_type: str, logged_request: Mapping[str, object]
) -> None:
    details: Final = _logged_request_details(call_type, _rerank_request())

    redacted: Final = CustomLogger(
        turn_off_message_logging=True
    ).redact_standard_logging_payload_from_model_call_details(details)

    body: Final = redacted["litellm_params"]["proxy_server_request"]["body"]
    model_parameters: Final = redacted["standard_logging_object"]["model_parameters"]
    assert ({field: body[field] for field in _rerank_request()}, model_parameters) == (
        {**logged_request, "top_n": 3},
        {**logged_request, "top_n": 3},
    )
    assert details == _logged_request_details(call_type, _rerank_request())


def _provider_response_echoing_documents() -> str:
    return json.dumps({"results": [{"index": 0, "relevance_score": 0.9, "document": {"text": SECRET}}]})


def _cached_rerank_response() -> str:
    return str(
        litellm.RerankResponse(
            id="cached", results=[{"index": 0, "relevance_score": 0.9, "document": {"text": SECRET}}]
        )
    )


@pytest.mark.parametrize("call_type", ["rerank", "arerank"])
@pytest.mark.parametrize(
    "original_response",
    [_provider_response_echoing_documents(), _cached_rerank_response()],
    ids=["provider_echoes_documents", "cache_hit"],
)
def test_redaction_removes_the_raw_rerank_response_that_carries_document_text(
    call_type: str, original_response: str
) -> None:
    assert SECRET in original_response
    details: Final = {**_logged_request_details(call_type, _rerank_request()), "original_response": original_response}

    perform_redaction(details, result=None)

    assert details["original_response"] == REDACTED_BY_LITELLM


@pytest.mark.parametrize("call_type", ["acompletion", "aembedding", "asearch", "avector_store_search", "aocr"])
def test_redaction_keeps_the_raw_response_on_calls_that_are_not_rerank(call_type: str) -> None:
    original_response: Final = _provider_response_echoing_documents()
    details: Final = {**_logged_request_details(call_type, _rerank_request()), "original_response": original_response}

    perform_redaction(details, result=None)

    assert details["original_response"] is original_response


def test_redaction_leaves_a_rerank_call_without_a_raw_response_without_one() -> None:
    details: Final = {**_logged_request_details("arerank", _rerank_request()), "original_response": None}

    perform_redaction(details, result=None)

    assert details["original_response"] is None


@pytest.mark.parametrize(
    "original_response",
    [_provider_response_echoing_documents(), _cached_rerank_response()],
    ids=["provider_echoes_documents", "cache_hit"],
)
def test_one_callback_opting_out_gets_no_raw_rerank_response_only_for_itself(original_response: str) -> None:
    details: Final = {**_logged_request_details("arerank", _rerank_request()), "original_response": original_response}

    redacted: Final = redacted_model_call_details_for_custom_logger(details, TestCustomLogger(message_logging=False))

    assert (redacted["original_response"], details["original_response"]) == (REDACTED_BY_LITELLM, original_response)


_LOGGED_MCP_TOOL_CALL: Final = MappingProxyType(
    {
        "name": "lookup",
        "mcp_server_name": "records",
        "namespaced_tool_name": "records/lookup",
        "mcp_session_id": "session-1",
        "mcp_server_cost_info": {"default_cost_per_query": 0.25},
    }
)


def _mcp_call_details(call_type: str = "call_mcp_tool") -> dict[str, object]:
    tool_call: Final = {**_LOGGED_MCP_TOOL_CALL, "arguments": {"note": SECRET}, "result": {"note": SECRET}}
    return {
        "call_type": call_type,
        "mcp_tool_call_metadata": tool_call,
        "litellm_params": {"proxy_server_request": {"body": {"name": "lookup", "arguments": {"note": SECRET}}}},
        "standard_logging_object": {
            "call_type": call_type,
            "messages": [],
            "response": {},
            "metadata": {"user_api_key_alias": "some-key", "mcp_tool_call_metadata": dict(tool_call)},
        },
    }


@pytest.mark.parametrize("opt_out", [{"message_logging": False}, {"turn_off_message_logging": True}], ids=str)
def test_one_callback_turning_message_logging_off_loses_mcp_tool_content_only_for_itself(
    opt_out: Mapping[str, bool],
) -> None:
    details: Final = _mcp_call_details()
    callback: Final = CustomLogger(**opt_out)

    redacted: Final = redacted_model_call_details_for_custom_logger(
        callback.redact_standard_logging_payload_from_model_call_details(details), callback
    )

    assert SECRET not in json.dumps(redacted, default=str)
    assert redacted["mcp_tool_call_metadata"] == _LOGGED_MCP_TOOL_CALL
    assert redacted["standard_logging_object"]["metadata"] == {
        "user_api_key_alias": "some-key",
        "mcp_tool_call_metadata": _LOGGED_MCP_TOOL_CALL,
    }
    assert details == _mcp_call_details()


def test_redaction_keeps_the_shared_tool_arguments_for_the_guardrails_that_run_after_it() -> None:
    details: Final = _mcp_call_details()

    perform_redaction(details, result=None)

    assert details["mcp_tool_call_metadata"] == _mcp_call_details()["mcp_tool_call_metadata"]
    assert SECRET not in json.dumps({**details, "mcp_tool_call_metadata": None}, default=str)


@pytest.mark.parametrize("call_type", ["acompletion", "aresponses", "list_mcp_tools", "allm_passthrough_route"])
def test_redaction_keeps_a_field_named_arguments_in_the_request_body_of_other_calls(call_type: str) -> None:
    details: Final = _mcp_call_details(call_type)

    perform_redaction(details, result=None)

    assert details["litellm_params"]["proxy_server_request"]["body"]["arguments"] == {"note": SECRET}


def test_one_callback_opting_out_redacts_an_image_sent_to_apply_guardrail_only_for_itself() -> None:
    details: Final[dict[str, object]] = {
        "litellm_params": {"proxy_server_request": {"body": {"images": [f"data:image/png;base64,{SECRET}"]}}},
    }

    redacted: Final = redacted_model_call_details_for_custom_logger(details, TestCustomLogger(message_logging=False))

    assert SECRET not in json.dumps(redacted, default=str)
    assert SECRET in json.dumps(details, default=str)


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_stream():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    mocked_response_payload = mock_responses_api_response("This is a test response").model_dump()

    async def mock_post(self, url, headers, timeout, stream=False, **kwargs):
        stream_content = (
            "data: "
            + json.dumps(
                {
                    "type": "response.completed",
                    "response": mocked_response_payload,
                }
            )
            + "\n\ndata: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            content=stream_content,
            request=httpx.Request("POST", url),
        )

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new=mock_post,
    ):
        response = await litellm.aresponses(
            model="gpt-5-mini",
            input="hi",
            stream=True,
        )

    # Consume the stream
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    # Wait for async success callback to fire (streaming logs run via asyncio.create_task)
    await asyncio.sleep(0.5)  # Let event loop schedule the create_task'd success handler
    for _ in range(100):  # Up to 10 seconds total
        if test_custom_logger.logged_standard_logging_payload is not None:
            break
        await asyncio.sleep(0.1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The streaming response is in ModelResponse format (choices), not ResponsesAPIResponse format (output)
    assert isinstance(standard_logging_payload["response"], dict)
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that response content is redacted (ModelResponse format)
    if "choices" in standard_logging_payload["response"]:
        # ModelResponse format
        assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    elif "output" in standard_logging_payload["response"]:
        # ResponsesAPIResponse format
        output_items = standard_logging_payload["response"]["output"]
        for output_item in output_items:
            if "content" in output_item and isinstance(output_item["content"], list):
                for content_item in output_item["content"]:
                    if "text" in content_item:
                        assert content_item["text"] == "redacted-by-litellm", (
                            f"Expected redacted text but got: {content_item['text']}"
                        )
    print(
        "logged standard logging payload for ResponsesAPIResponse stream",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_with_reasoning_summary():
    """Test that reasoning summary in ResponsesAPIResponse output is properly redacted"""
    import litellm
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    response = litellm.ResponsesAPIResponse(
        id="resp_123",
        created_at=1234567890,
        output=[
            {
                "type": "reasoning",
                "id": "rs_123",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "This is a detailed reasoning summary that should be redacted",
                    }
                ],
            },
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "This is the actual message content",
                        "annotations": [],
                    }
                ],
            },
        ],
        reasoning={"effort": "low", "summary": "auto"},
    )

    model_call_details = {
        "messages": [{"role": "user", "content": "test"}],
        "prompt": "test prompt",
        "input": "test input",
    }

    redacted_result = perform_redaction(model_call_details, response)

    assert isinstance(redacted_result, litellm.ResponsesAPIResponse), (
        "Redaction should preserve the ResponsesAPIResponse type"
    )

    reasoning_item = redacted_result.output[0]
    assert reasoning_item.summary[0].text == "redacted-by-litellm", "Reasoning summary text should be redacted"

    message_item = redacted_result.output[1]
    assert message_item.content[0].text == "redacted-by-litellm", "Message content text should be redacted"

    assert redacted_result.reasoning is None, "Top-level reasoning field should be None"

    assert model_call_details["messages"][0]["content"] == "redacted-by-litellm", "Input messages should be redacted"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_coroutine_objects():
    """Test that redaction handles coroutine objects correctly without pickle errors"""
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    # Test with a coroutine object (simulating streaming response)
    async def mock_async_generator():
        yield {"text": "test response"}

    coroutine = mock_async_generator()

    # This should not raise a pickle error
    result = perform_redaction({}, coroutine)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an async function
    async def mock_async_function():
        return "test"

    async_func = mock_async_function()
    result = perform_redaction({}, async_func)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __aiter__ method (async generator)
    class MockAsyncGenerator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    mock_gen = MockAsyncGenerator()
    result = perform_redaction({}, mock_gen)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __anext__ method (async iterator)
    class MockAsyncIterator:
        def __anext__(self):
            raise StopAsyncIteration

    mock_iter = MockAsyncIterator()
    result = perform_redaction({}, mock_iter)
    assert result == {"text": "redacted-by-litellm"}


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_streaming_response():
    """Test that redaction works correctly with streaming responses that return coroutines"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # This simulates the scenario where a streaming response returns a coroutine
    # that would normally cause the pickle error
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="hello",
    )

    # Consume the stream to trigger logging
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that redaction worked without pickle errors
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload for streaming with coroutine handling",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_disable_redaction_header_responses_api():
    """
    Test that LiteLLM-Disable-Message-Redaction header works for Responses API.

    This test verifies the fix for the issue where the header wasn't respected
    because Responses API uses 'litellm_metadata' instead of 'metadata'.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # Pass the header via litellm_metadata (as the proxy does for Responses API)
    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
        litellm_metadata={"headers": {"litellm-disable-message-redaction": "true"}},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that the direct SDK path still honors the explicit header.
    print(
        "logged standard logging payload for ResponsesAPI with disable header",
        json.dumps(standard_logging_payload, indent=2, default=str),
    )

    response = standard_logging_payload["response"]
    assert response["output"][0]["content"][0]["text"] == "This is a test response"
    assert standard_logging_payload["messages"][0]["content"] == "hi"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_metadata_completion_api():
    """
    Test redaction behavior with metadata field for Completion API.

    This test verifies that get_metadata_variable_name_from_kwargs properly
    selects the appropriate metadata field for header detection.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # When metadata is passed, the system uses get_metadata_variable_name_from_kwargs
    # to determine which field to check. No headers means redaction should happen
    # based on the global setting (litellm.turn_off_message_logging = True)
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
        metadata={},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    print(
        "logged standard logging payload for Completion API with metadata",
        json.dumps(standard_logging_payload, indent=2),
    )

    # Verify the helper function works correctly - with get_metadata_variable_name_from_kwargs,
    # the system checks the appropriate field for headers
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"


def test_perform_redaction_strips_the_matched_text_from_the_bedrock_guardrail_traces() -> None:
    finding = {
        "guardrail": {
            "inputAssessment": {
                "gid": {
                    "sensitiveInformationPolicy": {
                        "piiEntities": [{"type": "US_SSN", "match": "123-45-6789", "action": "ANONYMIZED"}]
                    }
                }
            }
        }
    }
    response = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "hi"}}], model="x")
    setattr(response, "trace", copy.deepcopy(finding))
    setattr(response, "amazon-bedrock-trace", copy.deepcopy(finding))
    opted_out: Final = CustomLogger(message_logging=False)

    redacted: Final = fully_redacted_response_obj_for_custom_logger(response, opted_out)
    redacted_dict: Final = fully_redacted_response_obj_for_custom_logger(
        {"choices": [], "trace": copy.deepcopy(finding)}, opted_out
    )

    assert isinstance(redacted, litellm.ModelResponse)
    assert "123-45-6789" not in redacted.model_dump_json()
    assert "US_SSN" in redacted.model_dump_json(), "the finding stays, only its matched text goes"
    assert "123-45-6789" not in str(redacted_dict)
    assert "123-45-6789" in response.model_dump_json(), "the caller's own response is not redacted"


_GUARDRAIL_RECORD: Final = MappingProxyType(
    {
        "guardrail_name": "bedrock-guard",
        "guardrail_status": "guardrail_intervened",
        "guardrail_request": {"texts": ["my card is 4111 1111 1111 1111"]},
        "guardrail_response": {"outputs": [{"text": "my card is 4111 1111 1111 1111"}]},
        "match_details": [{"snippet": "4111 1111 1111 1111"}],
        "classification": {"reason": "card 4111 1111 1111 1111"},
        "guardrail_cost": 0.00075,
        "duration": 0.4,
    }
)


@pytest.mark.parametrize(
    "guardrail_information",
    [[dict(_GUARDRAIL_RECORD)], dict(_GUARDRAIL_RECORD)],
    ids=["list", "bare_record"],
)
def test_redaction_keeps_the_guardrail_verdict_and_drops_the_prompt_it_quotes(
    guardrail_information: object,
) -> None:
    payload: Final = {"messages": [{"role": "user", "content": "x"}], "guardrail_information": guardrail_information}

    redacted: Final = redacted_standard_logging_payload(payload)["guardrail_information"]

    records: Final = redacted if isinstance(redacted, list) else [redacted]
    assert "4111" not in str(records)
    assert [
        (record["guardrail_name"], record["guardrail_status"], record["guardrail_cost"], record["duration"])
        for record in records
    ] == [("bedrock-guard", "guardrail_intervened", 0.00075, 0.4)]
    assert "4111" in str(payload["guardrail_information"]), "the caller's payload is not redacted in place"


def test_redaction_keeps_the_compression_savings_a_guardrail_reports() -> None:
    payload: Final = {
        "messages": [{"role": "user", "content": "x"}],
        "guardrail_information": [
            {
                "guardrail_name": "headroom",
                "guardrail_provider": "headroom",
                "guardrail_status": "success",
                "guardrail_response": {
                    "tokens_before": 1000,
                    "tokens_after": 400,
                    "tokens_saved": 600,
                    "compression_ratio": 0.4,
                    "compressed_text": "my card is 4111 1111 1111 1111",
                },
            }
        ],
    }

    redacted: Final = redacted_standard_logging_payload(payload)

    assert "4111" not in str(redacted["guardrail_information"])
    assert extract_compression_saved_tokens(redacted) == extract_compression_saved_tokens(payload) == 600


def _token_ids_answer(content: str) -> dict[str, object]:
    return {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "token_ids": [785, 6722, 12095, 13]}
        ]
    }


@pytest.mark.parametrize(
    ("patched_answer", "served_token_ids"),
    [("The capital of France is [MASKED].", None), ("The capital of France is Paris. Enjoy!", [785, 6722, 12095, 13])],
    ids=["masked", "extended"],
)
def test_token_data_checked_fields_checks_each_patch_on_a_plain_mapping(
    patched_answer: str, served_token_ids: object
) -> None:
    fields = TokenDataCheckedFields(
        MappingProxyType({Field.response: _token_ids_answer("The capital of France is Paris.")})
    )

    patched = fields.apply(Patch().set(Field.response, _token_ids_answer(patched_answer)))

    choice = patched[Field.response]["choices"][0]
    assert choice["message"]["content"] == patched_answer
    assert choice["token_ids"] == served_token_ids
    assert dict(patched) == {Field.response: patched[Field.response]}
    assert len(patched) == 1


def _decisions_response() -> DecisionsResponse:
    return DecisionsResponse(
        model="decision-model",
        answers={"intent": ChoiceAnswer(type="choice", choice=SECRET, probabilities={SECRET: 1.0})},
        usage=DecisionsUsage(input_tokens=11, output_tokens=2),
        citations=[{"excerpt": SECRET}],
    )


def _openai_decision_response() -> OpenAIDecisionResponse:
    return OpenAIDecisionResponse(
        model="decision-model",
        answers=(OpenAIChoiceAnswer(name="intent", choice=SECRET, probabilities=()),),
        usage=OpenAIDecisionUsage(input_tokens=11, output_tokens=2, total_tokens=13),
        citations=[{"excerpt": SECRET}],
    )


def _extraction_response() -> ExtractionResponse:
    return ExtractionResponse(
        model="extraction-model",
        answers={"customer": ExtractionAnswer(type="text", value=SECRET, span=(0, len(SECRET)))},
        truncated=False,
        state_text=SECRET,
        usage=ExtractionUsage(input_tokens=11, output_tokens=2),
        citations=[{"excerpt": SECRET}],
    )


ANSWER_RESPONSES: Final = MappingProxyType(
    {
        "decisions": _decisions_response,
        "openai_decision": _openai_decision_response,
        "extraction": _extraction_response,
    }
)


@pytest.mark.parametrize("make_response", ANSWER_RESPONSES.values(), ids=tuple(ANSWER_RESPONSES))
@pytest.mark.parametrize("via_custom_logger", [False, True], ids=["perform_redaction", "custom_logger"])
def test_answer_responses_keep_their_type_and_usage_but_drop_answer_content(
    make_response: Callable[[], DecisionsResponse | OpenAIDecisionResponse | ExtractionResponse],
    via_custom_logger: bool,
) -> None:
    response: Final = make_response()
    response.set_hidden_params({"response_cost": 0.25})
    redacted: Final = (
        fully_redacted_response_obj_for_custom_logger(response, CustomLogger(message_logging=False))
        if via_custom_logger
        else perform_redaction({}, response)
    )

    assert type(redacted) is type(response)
    assert SECRET not in redacted.model_dump_json()
    assert redacted.usage == response.usage
    assert redacted.model == response.model
    assert redacted.hidden_params["response_cost"] == 0.25
    assert SECRET in response.model_dump_json()


@pytest.mark.parametrize(
    "mode",
    ["perform_redaction", "perform_redaction_opted_out_hook", "custom_logger"],
)
def test_retried_request_body_is_redacted_when_message_logging_is_off(mode: str) -> None:
    recovered: Final[list[dict[str, object]]] = [
        {
            "attempt": 1,
            "status_code": 400,
            "trigger": "thinking_strip",
            "error_type": "invalid_request_error",
            "error_message": f"provider echoed {SECRET}",
        }
    ]
    details: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": SECRET}],
        "retried_request_body": {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": SECRET}],
        },
        "recovered_provider_errors": recovered,
        "standard_logging_object": {
            "messages": [{"role": "user", "content": SECRET}],
            "recovered_provider_errors": recovered,
        },
    }
    expected_recovered: Final[list[dict[str, object]]] = [
        {
            "attempt": 1,
            "status_code": 400,
            "trigger": "thinking_strip",
            "error_type": "invalid_request_error",
            "error_message": REDACTED_BY_LITELLM,
        }
    ]
    if mode == "custom_logger":
        redacted: Final = redacted_model_call_details_for_custom_logger(details, CustomLogger(message_logging=False))
        assert redacted["retried_request_body"] == REDACTED_BY_LITELLM
        assert SECRET not in str(redacted["retried_request_body"])
        assert SECRET in str(details["retried_request_body"])
        assert redacted["recovered_provider_errors"] == expected_recovered
        slo: Final = redacted["standard_logging_object"]
        assert isinstance(slo, Mapping)
        assert slo["recovered_provider_errors"] == expected_recovered
        assert SECRET in str(details["recovered_provider_errors"])
    elif mode == "perform_redaction_opted_out_hook":
        perform_redaction(details, None, redact_streaming_responses=False)
        assert SECRET in str(details["retried_request_body"])
        assert details["recovered_provider_errors"] == recovered
        slo_shared: Final = details["standard_logging_object"]
        assert isinstance(slo_shared, Mapping)
        assert slo_shared["recovered_provider_errors"] == recovered
    else:
        perform_redaction(details, None, redact_streaming_responses=True)
        assert details["retried_request_body"] == REDACTED_BY_LITELLM
        assert SECRET not in str(details["retried_request_body"])
        assert details["recovered_provider_errors"] == expected_recovered
        slo_in_place: Final = details["standard_logging_object"]
        assert isinstance(slo_in_place, Mapping)
        assert slo_in_place["recovered_provider_errors"] == expected_recovered


def test_redact_standard_logging_payload_redacts_error_provider_specific_fields() -> None:
    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    echoed: Final = "Provider returned error - {'messages': [{'role': 'user', 'content': 'secret prompt'}], 'model': 'm'}"
    kept: Final = "Provider returned error - {'messages': \"redacted-by-litellm\", 'model': 'm'}"
    payload: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "secret prompt"}],
        "error_str": echoed,
        "error_information": {
            "error_code": "400",
            "error_class": "BadRequestError",
            "error_message": echoed,
            "traceback": f"Traceback (most recent call last):\nBadRequestError: {echoed}",
            "provider_specific_fields": {
                "innererror": {"code": "ContentFiltered"},
                "input": [{"content": "secret prompt"}],
                "request": '{"Messages":[{"role":"user","content":"secret prompt"}],"model":"m"}',
                "metadata": {"raw": echoed, "note": '{"system": "secret prompt"}'},
            },
        },
    }
    redacted: Final = redacted_standard_logging_payload(payload)
    assert "secret prompt" not in json.dumps(redacted)
    assert redacted["error_str"] == kept
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["error_code"] == "400"
    assert error_info["error_message"] == kept
    assert error_info["traceback"] == f"Traceback (most recent call last):\nBadRequestError: {kept}"
    assert error_info["provider_specific_fields"] == {
        "innererror": {"code": "ContentFiltered"},
        "input": "redacted-by-litellm",
        "request": '{"Messages":"redacted-by-litellm","model":"m"}',
        "metadata": {"raw": kept, "note": '{"system": "redacted-by-litellm"}'},
    }


@pytest.mark.parametrize(
    ("echoed", "kept"),
    [
        (
            'Provider returned error {"messages": [{"role": "user", "content": "secret prompt"}',
            'Provider returned error {"messages": "redacted-by-litellm"',
        ),
        ('Provider returned error {"input": ', 'Provider returned error {"input": '),
        (
            'Provider returned error {"messages": [{"role": "user", "content": "secret prompt cut\nmore secret prompt'
            "\n\nLiteLLM: model group 'openrouter-mistral' failed with the error above. No fallback was attempted.",
            'Provider returned error {"messages": "redacted-by-litellm"'
            "\n\nLiteLLM: model group 'openrouter-mistral' failed with the error above. No fallback was attempted.",
        ),
    ],
    ids=["unterminated_value", "key_at_end", "cut_before_litellm_lines"],
)
def test_redaction_handles_a_provider_error_cut_off_inside_the_echoed_prompt(echoed: str, kept: str) -> None:
    payload: Final[dict[str, object]] = {
        "error_str": echoed,
        "error_information": {
            "error_message": echoed,
            "provider_specific_fields": {"errors": [echoed, "rate limited"]},
        },
    }
    redacted: Final = redacted_standard_logging_payload(payload)
    assert "secret prompt" not in json.dumps(redacted)
    assert redacted["error_str"] == kept
    assert redacted["error_information"] == {
        "error_message": kept,
        "provider_specific_fields": {"errors": [kept, "rate limited"]},
    }


def test_redact_standard_logging_payload_redacts_every_prompt_key_and_escaped_keys_in_error_text() -> None:
    upstream_body: Final = json.dumps({"Input": "secret prompt", "contents": ["secret prompt"], "model": "m"})
    echoed: Final = (
        "Input should be <Roles.system: 'system'> - "
        f"{{'system': 'secret prompt', \"flagged_input\": \"secret prompt\", 'body': {json.dumps(upstream_body)}}}"
    )
    kept_body: Final = json.dumps({"Input": REDACTED_BY_LITELLM, "contents": REDACTED_BY_LITELLM, "model": "m"})
    kept: Final = (
        "Input should be <Roles.system: 'system'> - "
        f"{{'system': \"{REDACTED_BY_LITELLM}\", \"flagged_input\": \"{REDACTED_BY_LITELLM}\", "
        f"'body': {json.dumps(kept_body)}}}"
    )
    payload: Final[dict[str, object]] = {
        "error_str": echoed,
        "error_information": {
            "error_message": echoed,
            "traceback": f"Traceback (most recent call last):\nBadRequestError: {echoed}",
            "provider_specific_fields": {"raw": json.dumps({"error": upstream_body})},
        },
    }

    redacted: Final = redacted_standard_logging_payload(payload)

    assert "secret prompt" not in json.dumps(redacted)
    assert redacted["error_str"] == kept
    assert redacted["error_information"] == {
        "error_message": kept,
        "traceback": f"Traceback (most recent call last):\nBadRequestError: {kept}",
        "provider_specific_fields": {"raw": json.dumps({"error": kept_body})},
    }


def _failure_payload_with_provider_fields(provider_fields: dict[str, object]) -> dict[str, object]:
    return {
        "messages": [{"role": "user", "content": "secret prompt"}],
        "error_information": {
            "error_code": "403",
            "error_class": "PermissionDeniedError",
            "error_message": "Input was flagged",
            "provider_specific_fields": provider_fields,
        },
    }


def test_redact_standard_logging_payload_redacts_moderation_flagged_input() -> None:
    redacted: Final = redacted_standard_logging_payload(
        _failure_payload_with_provider_fields(
            {"metadata": {"reasons": ["harassment"], "flagged_input": "secret prompt", "model_slug": "m"}}
        )
    )
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == {
        "metadata": {"reasons": ["harassment"], "flagged_input": "redacted-by-litellm", "model_slug": "m"}
    }


@pytest.mark.parametrize(
    "raw",
    [
        '{"detail":[{"type":"enum","msg":"Rôle invalide","input":"secret prompt"}]}',
        '{"detail": [{"type": "enum", "msg": "R\\u00f4le invalide", "input": "secret prompt"}]}',
    ],
)
def test_redact_standard_logging_payload_keeps_provider_json_string_format(raw: str) -> None:
    redacted: Final = redacted_standard_logging_payload(_failure_payload_with_provider_fields({"metadata": {"raw": raw}}))
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == {
        "metadata": {"raw": raw.replace('"secret prompt"', '"redacted-by-litellm"')}
    }
