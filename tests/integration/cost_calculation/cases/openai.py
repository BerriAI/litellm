"""openai cost tracking cases, one CostTrackingTestCase literal per request shape (moved from cost_tracking_cases.json).

PARITY pairs the streamed case with its plain twin where both bill the same row."""

from collections.abc import Mapping
from typing import Final, cast

from integration.cost_calculation.cost_tracking_case import (
    with_response_usage,
    with_usage,
    COST_MAP,
    BinaryResponse,
    CostTrackingTestCase,
    Deployment,
    ExactExpected,
    FailureDetails,
    FailureExpected,
    JsonResponse,
    PngUpload,
    RecountExpected,
    RecountRates,
    SseResponse,
    UnsizedFlacUpload,
    WavUpload,
)
from pydantic import JsonValue
from integration.cost_calculation.stream_parity.case import StreamParityTestCase, sse_frames
from integration.cost_calculation.bridge_cost_parity.case import BridgeCostParityTestCase, bridge_pairs


def _response_for_model(response: JsonResponse, model: str) -> JsonResponse:
    return response.model_copy(update={"body": {**response.body, "model": model}})


def _stream_for_model(response: SseResponse, model: str) -> SseResponse:
    return response.model_copy(update={"frames": tuple(frame.replace("gpt-6-luna", model) for frame in response.frames)})


def _responses_json_body(
    model: str,
    *,
    include_content_filters: bool = False,
    content_filters: JsonValue = None,
    include_reasoning: bool = True,
    cache_write_ttl_details: bool = False,
) -> dict[str, JsonValue]:
    reasoning_item: Final[dict[str, JsonValue]] = {
        "content": [],
        "encrypted_content": "$ENCRYPTED_CONTENT",
        "id": "rs_$REQUEST_ID",
        "summary": [],
        "type": "reasoning",
    }
    message_item: Final[dict[str, JsonValue]] = {
        "content": [
            {
                "annotations": [],
                "logprobs": [],
                "text": "scripted response",
                "type": "output_text",
            }
        ],
        "id": "msg_$REQUEST_ID",
        "phase": "final_answer",
        "role": "assistant",
        "status": "completed",
        "type": "message",
    }
    output: Final = [reasoning_item, message_item] if include_reasoning else [message_item]
    body: Final[dict[str, JsonValue]] = {
        "access_programs": [],
        "background": False,
        "completed_at": 1791855453,
        "created_at": 1791855452,
        "error": None,
        "frequency_penalty": None,
        "id": "resp_$REQUEST_ID",
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "metadata": {},
        "moderation": None,
        "model": model,
        "object": "response",
        "output": output,
        "parallel_tool_calls": True,
        "presence_penalty": None,
        "previous_response_id": None,
        "prompt_cache_key": None,
        "prompt_cache_retention": None,
        "reasoning": {"effort": "medium"},
        "safety_identifier": None,
        "service_tier": "default",
        "status": "completed",
        "store": True,
        "temperature": 1.0,
        "text": None,
        "tool_choice": "auto",
        "tool_usage": None,
        "tools": [],
        "top_logprobs": None,
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 1840,
            "input_tokens_details": {
                "cache_write_tokens": 0,
                **(
                    {"cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 0}}
                    if cache_write_ttl_details
                    else {}
                ),
                "cached_tokens": 0,
            },
            "output_tokens": 412,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 2252,
        },
        "user": None,
    }
    return {**body, "content_filters": content_filters} if include_content_filters else body


def _responses_stream_response(
    model: str,
    delta_count: int,
    *,
    include_content_filters: bool = False,
    content_filters: JsonValue = None,
    include_reasoning: bool = True,
    cache_write_ttl_details: bool = False,
) -> SseResponse:
    response_body: Final = _responses_json_body(
        model,
        include_content_filters=include_content_filters,
        content_filters=content_filters,
        include_reasoning=include_reasoning,
        cache_write_ttl_details=cache_write_ttl_details,
    )
    in_progress_body: Final = {
        **response_body,
        "output": [],
        "status": "in_progress",
        "usage": None,
    }
    reasoning_item: Final = {
        "content": [],
        "encrypted_content": "$ENCRYPTED_CONTENT",
        "id": "rs_$REQUEST_ID",
        "summary": [],
        "type": "reasoning",
    }
    message_item: Final = {
        "content": [],
        "id": "msg_$REQUEST_ID",
        "role": "assistant",
        "status": "in_progress",
        "type": "message",
    }
    delta_events: Final = tuple(
        {
            "content_index": 0,
            "delta": "scripted response" if index == 0 else "",
            "item_id": "msg_$REQUEST_ID",
            "logprobs": [],
            "obfuscation": None,
            "output_index": 1 if include_reasoning else 0,
            "sequence_number": (6 if include_reasoning else 4) + index,
            "type": "response.output_text.delta",
        }
        for index in range(delta_count)
    )
    delta_start: Final = 6 if include_reasoning else 4
    message_output_index: Final = 1 if include_reasoning else 0
    reasoning_events: Final = (
        (
            {
                "item": reasoning_item,
                "output_index": 0,
                "sequence_number": 2,
                "type": "response.output_item.added",
            },
            {
                "item": reasoning_item,
                "output_index": 0,
                "sequence_number": 3,
                "type": "response.output_item.done",
            },
        )
        if include_reasoning
        else ()
    )
    completed_message_item: Final = {
        "content": [
            {
                "annotations": [],
                "logprobs": [],
                "text": "scripted response",
                "type": "output_text",
            }
        ],
        "id": "msg_$REQUEST_ID",
        "phase": "final_answer",
        "role": "assistant",
        "status": "completed",
        "type": "message",
    }
    return SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "response": in_progress_body,
                "sequence_number": 0,
                "type": "response.created",
            },
            {
                "response": in_progress_body,
                "sequence_number": 1,
                "type": "response.in_progress",
            },
            *reasoning_events,
            {
                "item": message_item,
                "output_index": message_output_index,
                "sequence_number": 4 if include_reasoning else 2,
                "type": "response.output_item.added",
            },
            {
                "content_index": 0,
                "item_id": "msg_$REQUEST_ID",
                "output_index": message_output_index,
                "part": {"annotations": [], "logprobs": [], "text": "", "type": "output_text"},
                "sequence_number": 5 if include_reasoning else 3,
                "type": "response.content_part.added",
            },
            *delta_events,
            {
                "content_index": 0,
                "item_id": "msg_$REQUEST_ID",
                "logprobs": [],
                "output_index": message_output_index,
                "sequence_number": delta_start + delta_count,
                "text": "scripted response",
                "type": "response.output_text.done",
            },
            {
                "content_index": 0,
                "item_id": "msg_$REQUEST_ID",
                "output_index": message_output_index,
                "part": {
                    "annotations": [],
                    "logprobs": [],
                    "text": "scripted response",
                    "type": "output_text",
                },
                "sequence_number": delta_start + delta_count + 1,
                "type": "response.content_part.done",
            },
            {
                "item": completed_message_item,
                "output_index": message_output_index,
                "sequence_number": delta_start + delta_count + 2,
                "type": "response.output_item.done",
            },
            {
                "response": response_body,
                "sequence_number": delta_start + delta_count + 3,
                "type": "response.completed",
            },
        ),
    )


def _responses_stream_case(
    base: CostTrackingTestCase,
    name: str,
    response_model: str,
    delta_count: int,
    *,
    include_content_filters: bool = False,
    content_filters: JsonValue = None,
    include_reasoning: bool = True,
    cache_write_ttl_details: bool = False,
) -> CostTrackingTestCase:
    return base.model_copy(
        update={
            "name": name,
            "request": {**base.request, "stream": True},
            "response": _responses_stream_response(
                response_model,
                delta_count,
                include_content_filters=include_content_filters,
                content_filters=content_filters,
                include_reasoning=include_reasoning,
                cache_write_ttl_details=cache_write_ttl_details,
            ),
        }
    )


# gpt-5.3-codex
GPT_5_3_CODEX_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0bb211ce54ec summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788253,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 0bb211ce54ec", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "a1f465df7d59 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788253,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer a1f465df7d59", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 12928,
                "output_tokens": 380,
                "total_tokens": 13308,
                "input_tokens_details": {"cached_tokens": 12288},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0073632, input_cost=0.0028032, output_cost=0.00456, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_5_3_CODEX_REASONING: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d47bef2ddfda summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788254,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer d47bef2ddfda", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1240,
                "output_tokens": 4040,
                "total_tokens": 5280,
                "output_tokens_details": {"reasoning_tokens": 3480},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.05382, input_cost=0.00186, output_cost=0.05196, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_5_3_CODEX_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c6c8dc8b11ca summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788255,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer c6c8dc8b11ca", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.003852, input_cost=0.00138, output_cost=0.002472, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "807b82ab682a summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788256,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 807b82ab682a", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.015408, input_cost=0.00552, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "7c4724f24131 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "medium"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788256,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "web_search_call", "id": "ws_2", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 7c4724f24131", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.045204, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_WEB_SEARCH_LOW: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-web_search_low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "dfd08d79f164 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "low"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788257,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer dfd08d79f164", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.017704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_WEB_SEARCH_HIGH: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-web_search_high",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "401e61950557 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "high"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788253,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 401e61950557", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.022704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_FILE_SEARCH: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-file_search",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8ebc31c05806 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_cost_calc_fixture"]}],
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788253,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "file_search_call",
                    "id": "fs_0",
                    "status": "completed",
                    "queries": ["query 0"],
                    "results": [],
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 8ebc31c05806", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.010204,
        input_cost=0.00276,
        output_cost=0.004944,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0025,
    ),
)

GPT_5_3_CODEX_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "75b82927ffe4 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788254,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 75b82927ffe4", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 75b82927ffe4",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788254,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 75b82927ffe4", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "430855aa14e3 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 430855aa14e3", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 430855aa14e3",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 430855aa14e3", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-06, output_cost_per_token=1.2e-05)),
)

GPT_5_3_CODEX_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "5e8dac751b8d summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": "",
                    "status": "in_progress",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-06, output_cost_per_token=1.2e-05)),
)

GPT_5_3_CODEX_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0245ffd5ae0f summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAMK0lEQVR4nAEgDN/zAM0HLNi+b59irEwJwoIG5+NVlKprNC9dCjpeSEL6tCj3YubiguXBZXx4w6lns2cR6zkGp8hgPXHUCeelTYe9wfcEQgJ6rx+pW3+GWJV430PkExZ66Nnc6zd2KDOBGnGnIwBzhiZIL2HGI3lifMEk1EYYPG5NnqGlpcz3LiFAwwS9/Goh5egSF1aINdSX+yErhrSeZWrPBkEWmgtZ9OYpQ58l2dRlT+yNSBn7QNa6ssjgEhxEGuYUp7jZKpIZrx7Oh1QAV1jeeB7zT4/0jccZhxGSWqLiJW9VRPJQuRZjnL/J8qO8F7vpSKdYNMGDc/cEMXKNBlAdehNaVHGe84Tdmm53hcOfr0ICjvEPuk0WzuaDIOumjneMSZ1+6qg8mAM8quAXAOyQPrjRNxDXsUwZZhYr07VMCinT0OP4yIEWDKvlaxGgReVKAJ1JpZx/Hlt+evT70yo3G94iWEhVavFwPnqJ87rKl0BT6+ohtOgz197MvB8QzMXpME/BwepPYkiRLpbBOAD37hU9bAWozdK3sPczg3okfSudzcFjAYtEIq5yw+1ZF9EYmBSexEP+IhnvUWC4BeDWZQiCjhF7/4syzu4C5kF9ETfrG+udK0232R+NA+uESn014bRJmPMfahYljDojL1UAbuaA0PuOGOzBBlCKXAkFNHIfvvZHQafMkl9qmqdFF4x3Em6WDuijSQXN6nFtM3UXbUGmmCF4Rcyl4YhifPspUXLdXZMIvPo9zAhTSlQFEi8m83sw5KxL0rWBzS9c4XAIAOaz3py4dTb7d9QaqDMLk0J87/15PZKvEaC6/hZ62sCtuFTywatjViHrBXTgOO5IJsiyYuzmaeQJKHmr11gnixR2rO7lqNEGs3shT+xK/lDUucFkigvA+a5C+itk/VV+1gDxc420UHpKhj31j0YnCZSFJebGz2/XSTyT6XfZhG4XNwZGIeUGCPKt0DX9lpB0RNN0yiPzQVJfa3LkZpRBN3RGgRpYc8WpHn5Q1wWpmnklpPHACv/N+kGz0Ki86g2GgvsAWloXy5pwfFtwZRYV9fMGU4Za35yfj4cddJuHfAyHSpYHVlGhNknUVQIBV9gOq7wwLZU3Pl5GJgSy4EK7f75iRVKD/B0ItpC0FBpwODhWP184ymnLgLGkK90WIVUY7hZtAEOu39BF2OsPDWrBGWN0esj6v3clX2z22gaLmrJHiwE4sXWUC8TLLtFp4uiS/VlbojLP9uiewb/vrTLBiFjYJ5rsFjuu/3XxEuiZ1QYyi9sfsFqPoiXjQjCA/jibX4aA1AAfp3GT1lykHtVMJmSxoW4Xvn3BXhXUdtWhIwP7NDO1HRP9UAlEUgKbd/iJBWS20DFBJQb2/UN/+CpSWi97Rta3+pe3H4kOr3qaV+g1Udgmupu6/cxmQqMP+DXd77Sy6a0AMxTVBR0DU4sVW/Vs2qPfnh3r+xlqt/3VIhyKQknN6xF5RIg4j7xsEpjsnKV/XhJNmN2sWekxom9lUCkuP3qgD25S7oCG6ZV3CrkUCm48s5hw+dUZANcGs4H6/PxIrSpkAC77CDPFF5hCvkfKWzerhufLBkq7AhZgeMKRnNboaP3m9qMh6+9Z3JEyaV8rfUacshIsMqwS/BI0uL9v9+fwcMQrbdwOstrkyWCPG61dXIAoEb9t2HnSdSlxy6FXa5+LhwCvCy1ANKkBHgVSx5hoE+LrBX47caskZapZ+MAsTFJhA3VxvHgKaWiuX4/vaG7TbOZdX7GRSzPz3yOeM4JeAuLqwOy6T0OBIKbnSm5b3A5+Y2j2cNYMiVmogx89QCIPRicA936Dj6rC2bDKBi8DmXw8dZvR170ELj4UjqD+VRopML3ww7ILyoVYi5P150ekt4QioS95PZdaHcPXSAD0GwVZe1t0K1qy2TGc7V2ySUwrZKwEnPRbLXAcl6praPJ8aVbkAJ1MPaI09ZDaZOT+npRQ4SFv1DK3halvT/cYVWNFxZy/HEwXatv4MtSF+5ymHEWqFC/kYwCJMTaYtzI7Ma9Q1rJ1WZtVBP36KFFdSj1G8Bw5b5ssozn/uHJxFO9g937ZtQBQvxvgA4h8rApfcpEHs+HfrYkWalhdEwiJ+fpmF/Um3ywbq7MF3kWROuUQa4H2rcVhq4WpdGuBte/A+QvHrGkq45kCcmvaWhAAslxCV5CWs7QlXig29URyTAgPh//Ji+IAJXC9fNNMdeirO7iPEEOemj9zZ8FMiAQAYKRF4o8E9glP+Jx+Vw9xU5oM40/363XW5T+Gd4xtwwwQoR3P38Wd0uURAeDvp2P53Wz6zxpyRmpc2iAwN5BujDYD2v+lpIn2AMUaEqKkrYP6sRheFZ0EY9Yt7r25gt9pITZVoPxxTMUDlHfdZgyMFfPLKLOtUk3gaiv88FD1Wd4AdI2pNnmYqAMKjqK35Ys3wVuBmgAbUPH6k4ae0ku7/qyRrkGHwRewnAAVZQgZavvBMFJ8cB4Ndb2bXEI2phv40TLtxqffTyNrTfbyrEdKKESwv/h/+pkLpi4bcaUZx0fBeRewm9oUozrsfuGNZcn0rKC8DdMUtqqXBWClU0bAHPTp2GD2c1FNwcwAFOXWyuK3ox0nFYLckD+pQW3ZJyKBKlCnanFXhVDRONHgupmm89QapXZ32FhAzncd/Xcy34ljiSee3UVHJtnq2YJJwQQVBNQKjuhoCv0YqzT/zVWuTbF5QtRm8I7cC5FQANj9TfJqwOxdaoY98K6RRZGzAezoRsF02Q3PwAowC6vYqUzHv85kEfb7BYqzoXGLm4fLxafznJZ+JhJdtsmV5qQiAxjnFQdrdTtL4KNZCXlvtdVYXxLGFN9os7WJoU2kLQB5RTU1rvAlYHfbTZZTTYFKXxRHAizqcSNldKkms7p4RYVAWlUXIGdWTb4kym3qAF4clO+3Njf9F3zxl1b73YfH8pXbnk9fIQnHRowK9vQFRcfD8ikeIUAmZrhe+3cOXZUAt7EeSjZgZFxWFhFll/ZC/Y93aYwMJjAhvbgcS/zZaR0ucmJ663gDu7xgXT3tgQrvb4daDFM10U5HZ/kt2r9m26me5oXdgom65hEkEgfTe03ZFzZnPz7n1fzuGVThCppMAAAyK2pIlNAb40xyGcWNko8VyJ3oghsue2leWHkJ6UpWCdZB13x+QcxkLOr5a8X0zx6N+VcXwNMfGGqlelK0sh1MrRizk4drf0prMW3Q264J3IVJTZ3tx1ULpBi8CnnmrwBeYvfkI5rZJ2W6cOv3bKMqoCpyoNo+gpCZcSVgB8hdzlfMfPl67dL9/IqNo2mBQBaVitoQ4y7KzqHnrBWSxLIyznP3v/VNlzgF7qcPaQiDYhyGAgLfihsZE5nQZLcedY4Apm3dhEOyMUpdzNNyViCP6ykfFn35Ss3JDUS7lfZV47bpxeatoe2dNzU5TGxY9GoVYvhKXmP0WjgOpwv91XPF/x1ty0JRgNGVMwnwxk4PpSpDgGRu/k4jMev9x1vlc3EdAIz+WBCWU23SZoIT3WfyVNpXi7azEQkSB7e1K+fS25uGiNScc4/Nn8BVsUqtwtGhM5nncB7tH0F/k0ngZeGmqEGNJw01v2UYpLQoxwqhCz7/X5it8liVJMxk2kQ3iCGYnwDwfHcl7gLJGiAqrjLBOlp17bPGYIGTlFw+TOCLsGS103TZvSbyptAazsca/TY3o5hZLqX7SBvnfL6s/SU7BVyQY4PpZwHLa6PI2w+uFmJZbBsaruCVPW+FL+zSfvPO560ABJLD6nKsReNBwoxShnNi1XPSmX+C7Ij/ik2nfzubk6IFlomrI0bs386ztTMDifWKNO0ZnC+Oau6ZgwE4PwF8AqKtGFd5yqG0aMFq9rvwPb8DZCXmUHN5Uc40cNG5HWNSAK1yFAkCcG2GPV/7JYEi3t9ZA8NBeh9Dmvsjv8jiaeknPCij14x6BmGOFzyVNqRcS8x517fM39S0cC6bzu8wbnh96fwQ9z/JzCEsqxV9KjuES+xv3rYkX+r3JxcK7p78EACPip85gRBoIU7cZgrwLepMArrpA9YvR8Icag3YILzWcgXVoVRTs6Xc2PsiKasZ98y5CBkmP9Ri3lwZ9acgvPJ1fw729yDzDl/0qEeBOf7ZYZ7dreaPeaGHIymfgKAwmwhnjvAGaqLWhgAAAABJRU5ErkJggg==",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788256,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 0245ffd5ae0f", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 0245ffd5ae0f",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788256,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 0245ffd5ae0f", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-06, output_cost_per_token=1.2e-05)),
)

GPT_5_3_CODEX_STREAM_INCOMPLETE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_incomplete",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "15523b94e3fe summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 15523b94e3fe", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 15523b94e3fe",
            },
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 15523b94e3fe", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_NO_USAGE_INCOMPLETE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_no_usage_incomplete",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6dcd71cdfaa5 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 6dcd71cdfaa5", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 6dcd71cdfaa5",
            },
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788255,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 6dcd71cdfaa5", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-06, output_cost_per_token=1.2e-05)),
)

GPT_5_3_CODEX_STREAM_UNVALIDATED: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_unvalidated",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "2de88869bcff summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 2de88869bcff", "annotations": []}
                            ],
                        },
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 1,
                "content_index": 0,
                "delta": "scripted answer 2de88869bcff",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 2de88869bcff", "annotations": []}
                            ],
                        },
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_NO_USAGE_UNVALIDATED: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_no_usage_unvalidated",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "da22f5aa5869 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer da22f5aa5869", "annotations": []}
                            ],
                        },
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 1,
                "content_index": 0,
                "delta": "scripted answer da22f5aa5869",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer da22f5aa5869", "annotations": []}
                            ],
                        },
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-06, output_cost_per_token=1.2e-05)),
)

GPT_5_3_CODEX_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "5210d175a94f summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788258,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 5210d175a94f", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b7edc51cdfbe summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer b7edc51cdfbe", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer b7edc51cdfbe",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer b7edc51cdfbe", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6bf8aad8967c summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788257,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "01f141cd9d3b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": "",
                    "status": "in_progress",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_3_CODEX_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.3-codex",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8ef8970518fd summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 8ef8970518fd", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 8ef8970518fd",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788258,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 8ef8970518fd", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 7984,
                        "output_tokens": 1312,
                        "total_tokens": 9296,
                        "input_tokens_details": {"cached_tokens": 6144},
                        "output_tokens_details": {"reasoning_tokens": 900},
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0203256, input_cost=0.0036816, output_cost=0.016644, prompt_tokens=7984, completion_tokens=1312
    ),
)

GPT_5_3_CODEX_RESPONSES_FILE_SEARCH: Final = CostTrackingTestCase(
    name="gpt-5.3-codex-responses_file_search",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.3-codex",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "search files",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_scripted"]}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "file_search_call",
                    "id": "fs_$REQUEST_ID",
                    "status": "completed",
                    "queries": ["scripted query"],
                    "results": [],
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.010204,
        input_cost=0.00276,
        output_cost=0.004944,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0025,
    ),
)


# gpt-5.4-mini
GPT_5_4_MINI_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1157fc293d72 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788259,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 1157fc293d72"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "918d015fad34 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788260,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 918d015fad34"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12928,
                "completion_tokens": 380,
                "total_tokens": 13308,
                "prompt_tokens_details": {"cached_tokens": 12288},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.00171808, input_cost=0.00065408, output_cost=0.001064, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_5_4_MINI_STREAM_CACHE_READ_CHOICE_BEARING_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_cache_read_choice_bearing_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6c1f0b2a9d4e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 6c1f0b2a9d4e"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}}],
                "usage": {
                    "prompt_tokens": 12928,
                    "completion_tokens": 380,
                    "total_tokens": 13308,
                    "prompt_tokens_details": {"cached_tokens": 12288},
                },
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.00171808, input_cost=0.00065408, output_cost=0.001064, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_5_4_MINI_AUDIO_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-audio_input",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b1238d45e42d summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "UklGRmQGAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YUAGAAAAAA8I4A85F+EdpCNYKNkrCy7eLkwuWSwTKZUk/x59GEERgQl4AWb5hPER6kbjVd1t2LLUQdIu0X/RM9M81oTa6t9E5mPtD/UP/SQFEw2fFI0bqSHEJrgqZi27LqouNi1pKlkmJSH0GvUTXgxpBFP8WPS27KflYt8U2ujV/dJp0TjRbNL71NPY1d3b47nqOPIh+jUCOQrwER0ZjB8JJW0plCxoLtou5i2VK/cnKSNOHZUWLw9VB0T/OPdv7yToj+Hi20nX5tPT0SDR09Hm00nX4tuP4STob+8490T/VQcvD5UWTh0pI/cnlSvmLdouaC6ULG0pCSWMHx0Z8BE5CjUCIfo48rnq2+PV3dPY+9Rs0jjRadH90ujVFNpi36fltuxY9FP8aQReDPUT9BolIVkmaSo2Laouuy5mLbgqxCapIY0bnxQTDSQFD/0P9WPtRObq34TaPNYz03/RLtFB0rLUbdhV3UbjEeqE8Wb5eAGBCUERfRj/HpUkEylZLEwu3i4LLtkrWCikI+EdORfgDw8IAADx9yDwx+gf4lzcqNcn1PXRItG00afT7dZr2wHhg+e/7n/2iP6aBnwO7xW6HKsikydOK78t0i6BLs0sxCl8JRYgvBmdEvEK8QLc+u3yYetz5FfePNlI1ZrSRdFW0crSl9Wn2dveDOUL7KLzl/utA6gLShNZGp4g7CUYKgMtly7ILpQtBSstJysiJRxHFcgN3wXL/cf1EO7j5nTg99qT1mzTmNEm0RrSa9QJ2NfcsuJr6dHwq/i8AMgIkRDcF3EeHiS3KBosLS7gLi0uGiy3KB4kcR7cF5EQyAi8AKv40fBr6bLi19wJ2GvUGtIm0ZjRbNOT1vfadODj5hDux/XL/d8FyA1HFSUcKyItJwUrlC3ILpcuAy0YKuwlniBZGkoTqAutA5f7ovML7Azl296n2ZfVytJW0UXRmtJI1TzZV95z5GHr7fLc+vEC8QqdErwZFiB8JcQpzSyBLtIuvy1OK5MnqyK6HO8VfA6aBoj+f/a/7oPnAeFr2+3Wp9O00SLR9dEn1KjXXNwf4sfoIPDx9wAADwjgDzkX4R2kI1go2SsLLt4uTC5ZLBMplST/Hn0YQRGBCXgBZvmE8RHqRuNV3W3YstRB0i7Rf9Ez0zzWhNrq30TmY+0P9Q/9JAUTDZ8UjRupIcQmuCpmLbsuqi42LWkqWSYlIfQa9RNeDGkEU/xY9Lbsp+Vi3xTa6NX90mnRONFs0vvU09jV3dvjueo48iH6NQI5CvARHRmMHwklbSmULGgu2i7mLZUr9ycpI04dlRYvD1UHRP8492/vJOiP4eLbSdfm09PRINHT0ebTSdfi24/hJOhv7zj3RP9VBy8PlRZOHSkj9yeVK+Yt2i5oLpQsbSkJJYwfHRnwETkKNQIh+jjyuerb49Xd09j71GzSONFp0f3S6NUU2mLfp+W27Fj0U/xpBF4M9RP0GiUhWSZpKjYtqi67LmYtuCrEJqkhjRufFBMNJAUP/Q/1Y+1E5urfhNo81jPTf9Eu0UHSstRt2FXdRuMR6oTxZvl4AYEJQRF9GP8elSQTKVksTC7eLgsu2StYKKQj4R05F+APDwgAAPH3IPDH6B/iXNyo1yfU9dEi0bTRp9Pt1mvbAeGD57/uf/aI/poGfA7vFbocqyKTJ04rvy3SLoEuzSzEKXwlFiC8GZ0S8QrxAtz67fJh63PkV9482UjVmtJF0VbRytKX1afZ294M5QvsovOX+60DqAtKE1kaniDsJRgqAy2XLsgulC0FKy0nKyIlHEcVyA3fBcv9x/UQ7uPmdOD32pPWbNOY0SbRGtJr1AnY19yy4mvp0fCr+LwAyAiRENwXcR4eJLcoGiwtLuAuLS4aLLcoHiRxHtwXkRDICLwAq/jR8GvpsuLX3AnYa9Qa0ibRmNFs05PW99p04OPmEO7H9cv93wXIDUcVJRwrIi0nBSuULcguly4DLRgq7CWeIFkaShOoC60Dl/ui8wvsDOXb3qfZl9XK0lbRRdGa0kjVPNlX3nPkYevt8tz68QLxCp0SvBkWIHwlxCnNLIEu0i6/LU4rkyerIroc7xV8DpoGiP5/9r/ug+cB4Wvb7dan07TRItH10SfUqNdc3B/ix+gg8PH3",
                            "format": "wav",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "modalities": ["text"],
        "allowed_openai_params": ["modalities"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788261,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer b1238d45e42d"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1546,
                "completion_tokens": 210,
                "total_tokens": 1756,
                "prompt_tokens_details": {"audio_tokens": 1450},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0151216, input_cost=0.0145336, output_cost=0.000588, prompt_tokens=1546, completion_tokens=210
    ),
)

GPT_5_4_MINI_AUDIO_OUTPUT: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-audio_output",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "09073c011cb2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "pcm16"},
        "allowed_openai_params": ["modalities", "audio"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788257,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 09073c011cb2"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 220,
                "completion_tokens": 1300,
                "total_tokens": 1520,
                "completion_tokens_details": {"audio_tokens": 1120},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.022981, input_cost=7.7e-05, output_cost=0.022904, prompt_tokens=220, completion_tokens=1300
    ),
)

GPT_5_4_MINI_REASONING: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "cfc4c1747119 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788258,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer cfc4c1747119"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "completion_tokens_details": {"reasoning_tokens": 3480},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.013138, input_cost=0.000434, output_cost=0.012704, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_5_4_MINI_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "9bb4305a36a5 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788259,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 9bb4305a36a5"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            "service_tier": "flex",
        },
    ),
    expected=ExactExpected(
        spend=0.0008988, input_cost=0.000322, output_cost=0.0005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "4ebd6b6e27b7 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788260,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 4ebd6b6e27b7"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            "service_tier": "priority",
        },
    ),
    expected=ExactExpected(
        spend=0.0035952, input_cost=0.001288, output_cost=0.0023072, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "222c74ef3df5 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "medium"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788261,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 222c74ef3df5",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0142976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_WEB_SEARCH_LOW: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-web_search_low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "75b4bbcdb164 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "low"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788258,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 75b4bbcdb164",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0117976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_WEB_SEARCH_HIGH: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-web_search_high",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f2ded281685d summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "high"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788259,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer f2ded281685d",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0167976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "85a0f6230523 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 85a0f6230523"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788260,
                "model": "gpt-5.4-mini",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8e85cbc8b78c summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 8e85cbc8b78c"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=3.5e-07, output_cost_per_token=2.8e-06)),
)

GPT_5_4_MINI_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "24414e14870e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_$REQUEST_ID",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi"
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=3.5e-07, output_cost_per_token=2.8e-06)),
)

GPT_5_4_MINI_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "ddb683a1724a summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAMK0lEQVR4nAEgDN/zAM0HLNi+b59irEwJwoIG5+NVlKprNC9dCjpeSEL6tCj3YubiguXBZXx4w6lns2cR6zkGp8hgPXHUCeelTYe9wfcEQgJ6rx+pW3+GWJV430PkExZ66Nnc6zd2KDOBGnGnIwBzhiZIL2HGI3lifMEk1EYYPG5NnqGlpcz3LiFAwwS9/Goh5egSF1aINdSX+yErhrSeZWrPBkEWmgtZ9OYpQ58l2dRlT+yNSBn7QNa6ssjgEhxEGuYUp7jZKpIZrx7Oh1QAV1jeeB7zT4/0jccZhxGSWqLiJW9VRPJQuRZjnL/J8qO8F7vpSKdYNMGDc/cEMXKNBlAdehNaVHGe84Tdmm53hcOfr0ICjvEPuk0WzuaDIOumjneMSZ1+6qg8mAM8quAXAOyQPrjRNxDXsUwZZhYr07VMCinT0OP4yIEWDKvlaxGgReVKAJ1JpZx/Hlt+evT70yo3G94iWEhVavFwPnqJ87rKl0BT6+ohtOgz197MvB8QzMXpME/BwepPYkiRLpbBOAD37hU9bAWozdK3sPczg3okfSudzcFjAYtEIq5yw+1ZF9EYmBSexEP+IhnvUWC4BeDWZQiCjhF7/4syzu4C5kF9ETfrG+udK0232R+NA+uESn014bRJmPMfahYljDojL1UAbuaA0PuOGOzBBlCKXAkFNHIfvvZHQafMkl9qmqdFF4x3Em6WDuijSQXN6nFtM3UXbUGmmCF4Rcyl4YhifPspUXLdXZMIvPo9zAhTSlQFEi8m83sw5KxL0rWBzS9c4XAIAOaz3py4dTb7d9QaqDMLk0J87/15PZKvEaC6/hZ62sCtuFTywatjViHrBXTgOO5IJsiyYuzmaeQJKHmr11gnixR2rO7lqNEGs3shT+xK/lDUucFkigvA+a5C+itk/VV+1gDxc420UHpKhj31j0YnCZSFJebGz2/XSTyT6XfZhG4XNwZGIeUGCPKt0DX9lpB0RNN0yiPzQVJfa3LkZpRBN3RGgRpYc8WpHn5Q1wWpmnklpPHACv/N+kGz0Ki86g2GgvsAWloXy5pwfFtwZRYV9fMGU4Za35yfj4cddJuHfAyHSpYHVlGhNknUVQIBV9gOq7wwLZU3Pl5GJgSy4EK7f75iRVKD/B0ItpC0FBpwODhWP184ymnLgLGkK90WIVUY7hZtAEOu39BF2OsPDWrBGWN0esj6v3clX2z22gaLmrJHiwE4sXWUC8TLLtFp4uiS/VlbojLP9uiewb/vrTLBiFjYJ5rsFjuu/3XxEuiZ1QYyi9sfsFqPoiXjQjCA/jibX4aA1AAfp3GT1lykHtVMJmSxoW4Xvn3BXhXUdtWhIwP7NDO1HRP9UAlEUgKbd/iJBWS20DFBJQb2/UN/+CpSWi97Rta3+pe3H4kOr3qaV+g1Udgmupu6/cxmQqMP+DXd77Sy6a0AMxTVBR0DU4sVW/Vs2qPfnh3r+xlqt/3VIhyKQknN6xF5RIg4j7xsEpjsnKV/XhJNmN2sWekxom9lUCkuP3qgD25S7oCG6ZV3CrkUCm48s5hw+dUZANcGs4H6/PxIrSpkAC77CDPFF5hCvkfKWzerhufLBkq7AhZgeMKRnNboaP3m9qMh6+9Z3JEyaV8rfUacshIsMqwS/BI0uL9v9+fwcMQrbdwOstrkyWCPG61dXIAoEb9t2HnSdSlxy6FXa5+LhwCvCy1ANKkBHgVSx5hoE+LrBX47caskZapZ+MAsTFJhA3VxvHgKaWiuX4/vaG7TbOZdX7GRSzPz3yOeM4JeAuLqwOy6T0OBIKbnSm5b3A5+Y2j2cNYMiVmogx89QCIPRicA936Dj6rC2bDKBi8DmXw8dZvR170ELj4UjqD+VRopML3ww7ILyoVYi5P150ekt4QioS95PZdaHcPXSAD0GwVZe1t0K1qy2TGc7V2ySUwrZKwEnPRbLXAcl6praPJ8aVbkAJ1MPaI09ZDaZOT+npRQ4SFv1DK3halvT/cYVWNFxZy/HEwXatv4MtSF+5ymHEWqFC/kYwCJMTaYtzI7Ma9Q1rJ1WZtVBP36KFFdSj1G8Bw5b5ssozn/uHJxFO9g937ZtQBQvxvgA4h8rApfcpEHs+HfrYkWalhdEwiJ+fpmF/Um3ywbq7MF3kWROuUQa4H2rcVhq4WpdGuBte/A+QvHrGkq45kCcmvaWhAAslxCV5CWs7QlXig29URyTAgPh//Ji+IAJXC9fNNMdeirO7iPEEOemj9zZ8FMiAQAYKRF4o8E9glP+Jx+Vw9xU5oM40/363XW5T+Gd4xtwwwQoR3P38Wd0uURAeDvp2P53Wz6zxpyRmpc2iAwN5BujDYD2v+lpIn2AMUaEqKkrYP6sRheFZ0EY9Yt7r25gt9pITZVoPxxTMUDlHfdZgyMFfPLKLOtUk3gaiv88FD1Wd4AdI2pNnmYqAMKjqK35Ys3wVuBmgAbUPH6k4ae0ku7/qyRrkGHwRewnAAVZQgZavvBMFJ8cB4Ndb2bXEI2phv40TLtxqffTyNrTfbyrEdKKESwv/h/+pkLpi4bcaUZx0fBeRewm9oUozrsfuGNZcn0rKC8DdMUtqqXBWClU0bAHPTp2GD2c1FNwcwAFOXWyuK3ox0nFYLckD+pQW3ZJyKBKlCnanFXhVDRONHgupmm89QapXZ32FhAzncd/Xcy34ljiSee3UVHJtnq2YJJwQQVBNQKjuhoCv0YqzT/zVWuTbF5QtRm8I7cC5FQANj9TfJqwOxdaoY98K6RRZGzAezoRsF02Q3PwAowC6vYqUzHv85kEfb7BYqzoXGLm4fLxafznJZ+JhJdtsmV5qQiAxjnFQdrdTtL4KNZCXlvtdVYXxLGFN9os7WJoU2kLQB5RTU1rvAlYHfbTZZTTYFKXxRHAizqcSNldKkms7p4RYVAWlUXIGdWTb4kym3qAF4clO+3Njf9F3zxl1b73YfH8pXbnk9fIQnHRowK9vQFRcfD8ikeIUAmZrhe+3cOXZUAt7EeSjZgZFxWFhFll/ZC/Y93aYwMJjAhvbgcS/zZaR0ucmJ663gDu7xgXT3tgQrvb4daDFM10U5HZ/kt2r9m26me5oXdgom65hEkEgfTe03ZFzZnPz7n1fzuGVThCppMAAAyK2pIlNAb40xyGcWNko8VyJ3oghsue2leWHkJ6UpWCdZB13x+QcxkLOr5a8X0zx6N+VcXwNMfGGqlelK0sh1MrRizk4drf0prMW3Q264J3IVJTZ3tx1ULpBi8CnnmrwBeYvfkI5rZJ2W6cOv3bKMqoCpyoNo+gpCZcSVgB8hdzlfMfPl67dL9/IqNo2mBQBaVitoQ4y7KzqHnrBWSxLIyznP3v/VNlzgF7qcPaQiDYhyGAgLfihsZE5nQZLcedY4Apm3dhEOyMUpdzNNyViCP6ykfFn35Ss3JDUS7lfZV47bpxeatoe2dNzU5TGxY9GoVYvhKXmP0WjgOpwv91XPF/x1ty0JRgNGVMwnwxk4PpSpDgGRu/k4jMev9x1vlc3EdAIz+WBCWU23SZoIT3WfyVNpXi7azEQkSB7e1K+fS25uGiNScc4/Nn8BVsUqtwtGhM5nncB7tH0F/k0ngZeGmqEGNJw01v2UYpLQoxwqhCz7/X5it8liVJMxk2kQ3iCGYnwDwfHcl7gLJGiAqrjLBOlp17bPGYIGTlFw+TOCLsGS103TZvSbyptAazsca/TY3o5hZLqX7SBvnfL6s/SU7BVyQY4PpZwHLa6PI2w+uFmJZbBsaruCVPW+FL+zSfvPO560ABJLD6nKsReNBwoxShnNi1XPSmX+C7Ij/ik2nfzubk6IFlomrI0bs386ztTMDifWKNO0ZnC+Oau6ZgwE4PwF8AqKtGFd5yqG0aMFq9rvwPb8DZCXmUHN5Uc40cNG5HWNSAK1yFAkCcG2GPV/7JYEi3t9ZA8NBeh9Dmvsjv8jiaeknPCij14x6BmGOFzyVNqRcS8x517fM39S0cC6bzu8wbnh96fwQ9z/JzCEsqxV9KjuES+xv3rYkX+r3JxcK7p78EACPip85gRBoIU7cZgrwLepMArrpA9YvR8Icag3YILzWcgXVoVRTs6Xc2PsiKasZ98y5CBkmP9Ri3lwZ9acgvPJ1fw729yDzDl/0qEeBOf7ZYZ7dreaPeaGHIymfgKAwmwhnjvAGaqLWhgAAAABJRU5ErkJggg==",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer ddb683a1724a"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=3.5e-07, output_cost_per_token=2.8e-06)),
)

GPT_5_4_MINI_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "dbcf34530ce5 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788258,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer dbcf34530ce5"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "ec3873b5f576 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788259,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788259,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer ec3873b5f576"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788259,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788259,
                "model": "gpt-5.6",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "454b9573dcf5 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788260,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_$REQUEST_ID",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c3e8188e02bf summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_$REQUEST_ID",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi"
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788261,
                "model": "gpt-5.4-mini",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_4_MINI_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.4-mini-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.4-mini",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "3efb75339951 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 3efb75339951"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788258,
                "model": "gpt-5.4-mini",
                "choices": [],
                "usage": {
                    "prompt_tokens": 8314,
                    "completion_tokens": 1592,
                    "total_tokens": 9906,
                    "prompt_tokens_details": {"cached_tokens": 6144, "audio_tokens": 330},
                    "completion_tokens_details": {"reasoning_tokens": 900, "audio_tokens": 280},
                },
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.01379264, input_cost=0.00415904, output_cost=0.0096336, prompt_tokens=8314, completion_tokens=1592
    ),
)


# gpt-5.5-pro
GPT_5_5_PRO_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "eef4c5fe3dab summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788259,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer eef4c5fe3dab", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f6fd81220aad summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788260,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer f6fd81220aad", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 12928,
                "output_tokens": 380,
                "total_tokens": 13308,
                "input_tokens_details": {"cached_tokens": 12288},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.073632, input_cost=0.028032, output_cost=0.0456, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_5_5_PRO_REASONING: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "09757dcdc501 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788260,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 09757dcdc501", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1240,
                "output_tokens": 4040,
                "total_tokens": 5280,
                "output_tokens_details": {"reasoning_tokens": 3480},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.5382, input_cost=0.0186, output_cost=0.5196, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_5_5_PRO_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e21acaffe79b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788258,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer e21acaffe79b", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.03852, input_cost=0.0138, output_cost=0.02472, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "7fee6f8e184f summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788259,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 7fee6f8e184f", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.15408, input_cost=0.0552, output_cost=0.09888, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d04d4797f3d0 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "medium"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788260,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "web_search_call", "id": "ws_2", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer d04d4797f3d0", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.11454, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_WEB_SEARCH_LOW: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-web_search_low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "3ce53f3d07ab summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "low"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788261,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 3ce53f3d07ab", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.08704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_WEB_SEARCH_HIGH: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-web_search_high",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d084299afdbf summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "high"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788259,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {"type": "web_search_call", "id": "ws_0", "status": "completed"},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer d084299afdbf", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.09204, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_FILE_SEARCH: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-file_search",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0720f466abdc summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_cost_calc_fixture"]}],
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788260,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "file_search_call",
                    "id": "fs_0",
                    "status": "completed",
                    "queries": ["query 0"],
                    "results": [],
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer 0720f466abdc", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.07954, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1130d4d6e2dc summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788260,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 1130d4d6e2dc", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 1130d4d6e2dc",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788260,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 1130d4d6e2dc", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "62836f5d3fa3 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 62836f5d3fa3", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 62836f5d3fa3",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 62836f5d3fa3", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-05, output_cost_per_token=0.00012)),
)

GPT_5_5_PRO_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "12478a1a276d summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788260,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": "",
                    "status": "in_progress",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788260,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-05, output_cost_per_token=0.00012)),
)

GPT_5_5_PRO_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "be189bbbfebe summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAMK0lEQVR4nAEgDN/zAM0HLNi+b59irEwJwoIG5+NVlKprNC9dCjpeSEL6tCj3YubiguXBZXx4w6lns2cR6zkGp8hgPXHUCeelTYe9wfcEQgJ6rx+pW3+GWJV430PkExZ66Nnc6zd2KDOBGnGnIwBzhiZIL2HGI3lifMEk1EYYPG5NnqGlpcz3LiFAwwS9/Goh5egSF1aINdSX+yErhrSeZWrPBkEWmgtZ9OYpQ58l2dRlT+yNSBn7QNa6ssjgEhxEGuYUp7jZKpIZrx7Oh1QAV1jeeB7zT4/0jccZhxGSWqLiJW9VRPJQuRZjnL/J8qO8F7vpSKdYNMGDc/cEMXKNBlAdehNaVHGe84Tdmm53hcOfr0ICjvEPuk0WzuaDIOumjneMSZ1+6qg8mAM8quAXAOyQPrjRNxDXsUwZZhYr07VMCinT0OP4yIEWDKvlaxGgReVKAJ1JpZx/Hlt+evT70yo3G94iWEhVavFwPnqJ87rKl0BT6+ohtOgz197MvB8QzMXpME/BwepPYkiRLpbBOAD37hU9bAWozdK3sPczg3okfSudzcFjAYtEIq5yw+1ZF9EYmBSexEP+IhnvUWC4BeDWZQiCjhF7/4syzu4C5kF9ETfrG+udK0232R+NA+uESn014bRJmPMfahYljDojL1UAbuaA0PuOGOzBBlCKXAkFNHIfvvZHQafMkl9qmqdFF4x3Em6WDuijSQXN6nFtM3UXbUGmmCF4Rcyl4YhifPspUXLdXZMIvPo9zAhTSlQFEi8m83sw5KxL0rWBzS9c4XAIAOaz3py4dTb7d9QaqDMLk0J87/15PZKvEaC6/hZ62sCtuFTywatjViHrBXTgOO5IJsiyYuzmaeQJKHmr11gnixR2rO7lqNEGs3shT+xK/lDUucFkigvA+a5C+itk/VV+1gDxc420UHpKhj31j0YnCZSFJebGz2/XSTyT6XfZhG4XNwZGIeUGCPKt0DX9lpB0RNN0yiPzQVJfa3LkZpRBN3RGgRpYc8WpHn5Q1wWpmnklpPHACv/N+kGz0Ki86g2GgvsAWloXy5pwfFtwZRYV9fMGU4Za35yfj4cddJuHfAyHSpYHVlGhNknUVQIBV9gOq7wwLZU3Pl5GJgSy4EK7f75iRVKD/B0ItpC0FBpwODhWP184ymnLgLGkK90WIVUY7hZtAEOu39BF2OsPDWrBGWN0esj6v3clX2z22gaLmrJHiwE4sXWUC8TLLtFp4uiS/VlbojLP9uiewb/vrTLBiFjYJ5rsFjuu/3XxEuiZ1QYyi9sfsFqPoiXjQjCA/jibX4aA1AAfp3GT1lykHtVMJmSxoW4Xvn3BXhXUdtWhIwP7NDO1HRP9UAlEUgKbd/iJBWS20DFBJQb2/UN/+CpSWi97Rta3+pe3H4kOr3qaV+g1Udgmupu6/cxmQqMP+DXd77Sy6a0AMxTVBR0DU4sVW/Vs2qPfnh3r+xlqt/3VIhyKQknN6xF5RIg4j7xsEpjsnKV/XhJNmN2sWekxom9lUCkuP3qgD25S7oCG6ZV3CrkUCm48s5hw+dUZANcGs4H6/PxIrSpkAC77CDPFF5hCvkfKWzerhufLBkq7AhZgeMKRnNboaP3m9qMh6+9Z3JEyaV8rfUacshIsMqwS/BI0uL9v9+fwcMQrbdwOstrkyWCPG61dXIAoEb9t2HnSdSlxy6FXa5+LhwCvCy1ANKkBHgVSx5hoE+LrBX47caskZapZ+MAsTFJhA3VxvHgKaWiuX4/vaG7TbOZdX7GRSzPz3yOeM4JeAuLqwOy6T0OBIKbnSm5b3A5+Y2j2cNYMiVmogx89QCIPRicA936Dj6rC2bDKBi8DmXw8dZvR170ELj4UjqD+VRopML3ww7ILyoVYi5P150ekt4QioS95PZdaHcPXSAD0GwVZe1t0K1qy2TGc7V2ySUwrZKwEnPRbLXAcl6praPJ8aVbkAJ1MPaI09ZDaZOT+npRQ4SFv1DK3halvT/cYVWNFxZy/HEwXatv4MtSF+5ymHEWqFC/kYwCJMTaYtzI7Ma9Q1rJ1WZtVBP36KFFdSj1G8Bw5b5ssozn/uHJxFO9g937ZtQBQvxvgA4h8rApfcpEHs+HfrYkWalhdEwiJ+fpmF/Um3ywbq7MF3kWROuUQa4H2rcVhq4WpdGuBte/A+QvHrGkq45kCcmvaWhAAslxCV5CWs7QlXig29URyTAgPh//Ji+IAJXC9fNNMdeirO7iPEEOemj9zZ8FMiAQAYKRF4o8E9glP+Jx+Vw9xU5oM40/363XW5T+Gd4xtwwwQoR3P38Wd0uURAeDvp2P53Wz6zxpyRmpc2iAwN5BujDYD2v+lpIn2AMUaEqKkrYP6sRheFZ0EY9Yt7r25gt9pITZVoPxxTMUDlHfdZgyMFfPLKLOtUk3gaiv88FD1Wd4AdI2pNnmYqAMKjqK35Ys3wVuBmgAbUPH6k4ae0ku7/qyRrkGHwRewnAAVZQgZavvBMFJ8cB4Ndb2bXEI2phv40TLtxqffTyNrTfbyrEdKKESwv/h/+pkLpi4bcaUZx0fBeRewm9oUozrsfuGNZcn0rKC8DdMUtqqXBWClU0bAHPTp2GD2c1FNwcwAFOXWyuK3ox0nFYLckD+pQW3ZJyKBKlCnanFXhVDRONHgupmm89QapXZ32FhAzncd/Xcy34ljiSee3UVHJtnq2YJJwQQVBNQKjuhoCv0YqzT/zVWuTbF5QtRm8I7cC5FQANj9TfJqwOxdaoY98K6RRZGzAezoRsF02Q3PwAowC6vYqUzHv85kEfb7BYqzoXGLm4fLxafznJZ+JhJdtsmV5qQiAxjnFQdrdTtL4KNZCXlvtdVYXxLGFN9os7WJoU2kLQB5RTU1rvAlYHfbTZZTTYFKXxRHAizqcSNldKkms7p4RYVAWlUXIGdWTb4kym3qAF4clO+3Njf9F3zxl1b73YfH8pXbnk9fIQnHRowK9vQFRcfD8ikeIUAmZrhe+3cOXZUAt7EeSjZgZFxWFhFll/ZC/Y93aYwMJjAhvbgcS/zZaR0ucmJ663gDu7xgXT3tgQrvb4daDFM10U5HZ/kt2r9m26me5oXdgom65hEkEgfTe03ZFzZnPz7n1fzuGVThCppMAAAyK2pIlNAb40xyGcWNko8VyJ3oghsue2leWHkJ6UpWCdZB13x+QcxkLOr5a8X0zx6N+VcXwNMfGGqlelK0sh1MrRizk4drf0prMW3Q264J3IVJTZ3tx1ULpBi8CnnmrwBeYvfkI5rZJ2W6cOv3bKMqoCpyoNo+gpCZcSVgB8hdzlfMfPl67dL9/IqNo2mBQBaVitoQ4y7KzqHnrBWSxLIyznP3v/VNlzgF7qcPaQiDYhyGAgLfihsZE5nQZLcedY4Apm3dhEOyMUpdzNNyViCP6ykfFn35Ss3JDUS7lfZV47bpxeatoe2dNzU5TGxY9GoVYvhKXmP0WjgOpwv91XPF/x1ty0JRgNGVMwnwxk4PpSpDgGRu/k4jMev9x1vlc3EdAIz+WBCWU23SZoIT3WfyVNpXi7azEQkSB7e1K+fS25uGiNScc4/Nn8BVsUqtwtGhM5nncB7tH0F/k0ngZeGmqEGNJw01v2UYpLQoxwqhCz7/X5it8liVJMxk2kQ3iCGYnwDwfHcl7gLJGiAqrjLBOlp17bPGYIGTlFw+TOCLsGS103TZvSbyptAazsca/TY3o5hZLqX7SBvnfL6s/SU7BVyQY4PpZwHLa6PI2w+uFmJZbBsaruCVPW+FL+zSfvPO560ABJLD6nKsReNBwoxShnNi1XPSmX+C7Ij/ik2nfzubk6IFlomrI0bs386ztTMDifWKNO0ZnC+Oau6ZgwE4PwF8AqKtGFd5yqG0aMFq9rvwPb8DZCXmUHN5Uc40cNG5HWNSAK1yFAkCcG2GPV/7JYEi3t9ZA8NBeh9Dmvsjv8jiaeknPCij14x6BmGOFzyVNqRcS8x517fM39S0cC6bzu8wbnh96fwQ9z/JzCEsqxV9KjuES+xv3rYkX+r3JxcK7p78EACPip85gRBoIU7cZgrwLepMArrpA9YvR8Icag3YILzWcgXVoVRTs6Xc2PsiKasZ98y5CBkmP9Ri3lwZ9acgvPJ1fw729yDzDl/0qEeBOf7ZYZ7dreaPeaGHIymfgKAwmwhnjvAGaqLWhgAAAABJRU5ErkJggg==",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer be189bbbfebe", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer be189bbbfebe",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer be189bbbfebe", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-05, output_cost_per_token=0.00012)),
)

GPT_5_5_PRO_STREAM_INCOMPLETE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_incomplete",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "cad50498b33a summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer cad50498b33a", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer cad50498b33a",
            },
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer cad50498b33a", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_NO_USAGE_INCOMPLETE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_no_usage_incomplete",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "2f6f49c3d0f2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788262,
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 2f6f49c3d0f2", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 2f6f49c3d0f2",
            },
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788262,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 2f6f49c3d0f2", "annotations": []}
                            ],
                        }
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-05, output_cost_per_token=0.00012)),
)

GPT_5_5_PRO_STREAM_UNVALIDATED: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_unvalidated",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "9da2a01340b8 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 9da2a01340b8", "annotations": []}
                            ],
                        },
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 1,
                "content_index": 0,
                "delta": "scripted answer 9da2a01340b8",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 9da2a01340b8", "annotations": []}
                            ],
                        },
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_NO_USAGE_UNVALIDATED: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_no_usage_unvalidated",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d162da290b52 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer d162da290b52", "annotations": []}
                            ],
                        },
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 1,
                "content_index": 0,
                "delta": "scripted answer d162da290b52",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": "not-a-number",
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {"type": "scripted_future_item", "id": "fut_$REQUEST_ID", "status": "completed"},
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer d162da290b52", "annotations": []}
                            ],
                        },
                    ],
                },
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.5e-05, output_cost_per_token=0.00012)),
)

GPT_5_5_PRO_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d307e0210e1e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788262,
            "status": "completed",
            "model": "gpt-5.3-codex",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted answer d307e0210e1e", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "897338ee89fc summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 897338ee89fc", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer 897338ee89fc",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788261,
                    "status": "completed",
                    "model": "gpt-5.3-codex",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer 897338ee89fc", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.007704, input_cost=0.00276, output_cost=0.004944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "17d97c0f8b6e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1789788262,
            "status": "completed",
            "model": "gpt-5.5-pro",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "369677236d4b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788263,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_$REQUEST_ID",
                    "call_id": "call_$REQUEST_ID",
                    "name": "get_weather",
                    "arguments": "",
                    "status": "in_progress",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "delta": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_$REQUEST_ID",
                "output_index": 0,
                "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788263,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_$REQUEST_ID",
                            "call_id": "call_$REQUEST_ID",
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                            "status": "completed",
                        }
                    ],
                    "usage": {"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252},
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.07704, input_cost=0.0276, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_5_PRO_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.5-pro-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.5-pro",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c9d9cd92af28 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788262,
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer c9d9cd92af28", "annotations": []}
                            ],
                        }
                    ],
                    "status": "in_progress",
                    "usage": None,
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_$REQUEST_ID",
                "output_index": 0,
                "content_index": 0,
                "delta": "scripted answer c9d9cd92af28",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_$REQUEST_ID",
                    "object": "response",
                    "created_at": 1789788262,
                    "status": "completed",
                    "model": "gpt-5.5-pro",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_$REQUEST_ID",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "scripted answer c9d9cd92af28", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 7984,
                        "output_tokens": 1312,
                        "total_tokens": 9296,
                        "input_tokens_details": {"cached_tokens": 6144},
                        "output_tokens_details": {"reasoning_tokens": 900},
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.203256, input_cost=0.036816, output_cost=0.16644, prompt_tokens=7984, completion_tokens=1312
    ),
)


# gpt-5.6
GPT_5_6_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-5.6-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "ed318a18ec07 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$UNIQUE_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer ed318a18ec07"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        rollups=True,
    ),
)

GPT_5_6_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.6-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "2d376f5f39a0 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 2d376f5f39a0"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12928,
                "completion_tokens": 380,
                "total_tokens": 13308,
                "prompt_tokens_details": {"cached_tokens": 12288},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0085904, input_cost=0.0032704, output_cost=0.00532, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_5_6_AUDIO_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.6-audio_input",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1eed63f65da0 summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "UklGRmQGAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YUAGAAAAAA8I4A85F+EdpCNYKNkrCy7eLkwuWSwTKZUk/x59GEERgQl4AWb5hPER6kbjVd1t2LLUQdIu0X/RM9M81oTa6t9E5mPtD/UP/SQFEw2fFI0bqSHEJrgqZi27LqouNi1pKlkmJSH0GvUTXgxpBFP8WPS27KflYt8U2ujV/dJp0TjRbNL71NPY1d3b47nqOPIh+jUCOQrwER0ZjB8JJW0plCxoLtou5i2VK/cnKSNOHZUWLw9VB0T/OPdv7yToj+Hi20nX5tPT0SDR09Hm00nX4tuP4STob+8490T/VQcvD5UWTh0pI/cnlSvmLdouaC6ULG0pCSWMHx0Z8BE5CjUCIfo48rnq2+PV3dPY+9Rs0jjRadH90ujVFNpi36fltuxY9FP8aQReDPUT9BolIVkmaSo2Laouuy5mLbgqxCapIY0bnxQTDSQFD/0P9WPtRObq34TaPNYz03/RLtFB0rLUbdhV3UbjEeqE8Wb5eAGBCUERfRj/HpUkEylZLEwu3i4LLtkrWCikI+EdORfgDw8IAADx9yDwx+gf4lzcqNcn1PXRItG00afT7dZr2wHhg+e/7n/2iP6aBnwO7xW6HKsikydOK78t0i6BLs0sxCl8JRYgvBmdEvEK8QLc+u3yYetz5FfePNlI1ZrSRdFW0crSl9Wn2dveDOUL7KLzl/utA6gLShNZGp4g7CUYKgMtly7ILpQtBSstJysiJRxHFcgN3wXL/cf1EO7j5nTg99qT1mzTmNEm0RrSa9QJ2NfcsuJr6dHwq/i8AMgIkRDcF3EeHiS3KBosLS7gLi0uGiy3KB4kcR7cF5EQyAi8AKv40fBr6bLi19wJ2GvUGtIm0ZjRbNOT1vfadODj5hDux/XL/d8FyA1HFSUcKyItJwUrlC3ILpcuAy0YKuwlniBZGkoTqAutA5f7ovML7Azl296n2ZfVytJW0UXRmtJI1TzZV95z5GHr7fLc+vEC8QqdErwZFiB8JcQpzSyBLtIuvy1OK5MnqyK6HO8VfA6aBoj+f/a/7oPnAeFr2+3Wp9O00SLR9dEn1KjXXNwf4sfoIPDx9wAADwjgDzkX4R2kI1go2SsLLt4uTC5ZLBMplST/Hn0YQRGBCXgBZvmE8RHqRuNV3W3YstRB0i7Rf9Ez0zzWhNrq30TmY+0P9Q/9JAUTDZ8UjRupIcQmuCpmLbsuqi42LWkqWSYlIfQa9RNeDGkEU/xY9Lbsp+Vi3xTa6NX90mnRONFs0vvU09jV3dvjueo48iH6NQI5CvARHRmMHwklbSmULGgu2i7mLZUr9ycpI04dlRYvD1UHRP8492/vJOiP4eLbSdfm09PRINHT0ebTSdfi24/hJOhv7zj3RP9VBy8PlRZOHSkj9yeVK+Yt2i5oLpQsbSkJJYwfHRnwETkKNQIh+jjyuerb49Xd09j71GzSONFp0f3S6NUU2mLfp+W27Fj0U/xpBF4M9RP0GiUhWSZpKjYtqi67LmYtuCrEJqkhjRufFBMNJAUP/Q/1Y+1E5urfhNo81jPTf9Eu0UHSstRt2FXdRuMR6oTxZvl4AYEJQRF9GP8elSQTKVksTC7eLgsu2StYKKQj4R05F+APDwgAAPH3IPDH6B/iXNyo1yfU9dEi0bTRp9Pt1mvbAeGD57/uf/aI/poGfA7vFbocqyKTJ04rvy3SLoEuzSzEKXwlFiC8GZ0S8QrxAtz67fJh63PkV9482UjVmtJF0VbRytKX1afZ294M5QvsovOX+60DqAtKE1kaniDsJRgqAy2XLsgulC0FKy0nKyIlHEcVyA3fBcv9x/UQ7uPmdOD32pPWbNOY0SbRGtJr1AnY19yy4mvp0fCr+LwAyAiRENwXcR4eJLcoGiwtLuAuLS4aLLcoHiRxHtwXkRDICLwAq/jR8GvpsuLX3AnYa9Qa0ibRmNFs05PW99p04OPmEO7H9cv93wXIDUcVJRwrIi0nBSuULcguly4DLRgq7CWeIFkaShOoC60Dl/ui8wvsDOXb3qfZl9XK0lbRRdGa0kjVPNlX3nPkYevt8tz68QLxCp0SvBkWIHwlxCnNLIEu0i6/LU4rkyerIroc7xV8DpoGiP5/9r/ug+cB4Wvb7dan07TRItH10SfUqNdc3B/ix+gg8PH3",
                            "format": "wav",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "modalities": ["text"],
        "allowed_openai_params": ["modalities"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 1eed63f65da0"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1546,
                "completion_tokens": 210,
                "total_tokens": 1756,
                "prompt_tokens_details": {"audio_tokens": 1450},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.061108, input_cost=0.058168, output_cost=0.00294, prompt_tokens=1546, completion_tokens=210
    ),
)

GPT_5_6_AUDIO_OUTPUT: Final = CostTrackingTestCase(
    name="gpt-5.6-audio_output",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c2f69182025b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "pcm16"},
        "allowed_openai_params": ["modalities", "audio"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer c2f69182025b"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 220,
                "completion_tokens": 1300,
                "total_tokens": 1520,
                "completion_tokens_details": {"audio_tokens": 1120},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.092505, input_cost=0.000385, output_cost=0.09212, prompt_tokens=220, completion_tokens=1300
    ),
)

GPT_5_6_REASONING: Final = CostTrackingTestCase(
    name="gpt-5.6-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "839418b0b1da summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer 839418b0b1da"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "completion_tokens_details": {"reasoning_tokens": 3480},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.06569, input_cost=0.00217, output_cost=0.06352, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_5_6_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-5.6-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "fa273468c07b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer fa273468c07b"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            "service_tier": "flex",
        },
    ),
    expected=ExactExpected(
        spend=0.004494, input_cost=0.00161, output_cost=0.002884, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-5.6-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "dbb27812caea summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer dbb27812caea"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            "service_tier": "priority",
        },
    ),
    expected=ExactExpected(
        spend=0.017976, input_cost=0.00644, output_cost=0.011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gpt-5.6-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "2fc2074db6f0 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "medium"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 2fc2074db6f0",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            },
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.021488, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_WEB_SEARCH_LOW: Final = CostTrackingTestCase(
    name="gpt-5.6-web_search_low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8a1c27e0ad34 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "low"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 8a1c27e0ad34",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.018988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_WEB_SEARCH_HIGH: Final = CostTrackingTestCase(
    name="gpt-5.6-web_search_high",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "14ebe654d39f summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "web_search_options": {"search_context_size": "high"},
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 14ebe654d39f",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://scripted.example/source",
                                    "title": "scripted source",
                                    "start_index": 0,
                                    "end_index": 1,
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.023988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.6-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0d4dc45197bd summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788262,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788262,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 0d4dc45197bd"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788262,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788262,
                "model": "gpt-5.6",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d2437c6d35d6 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer d2437c6d35d6"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=1.75e-06, output_cost_per_token=1.4e-05),
        prompt_tokens=49,
        completion_tokens=12,
    ),
)

GPT_5_6_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "510682506548 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_fixture_0001",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi"
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=1.75e-06, output_cost_per_token=1.4e-05), min_completion_tokens=60
    ),
)

GPT_5_6_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "93ef594b4d91 summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAMK0lEQVR4nAEgDN/zAM0HLNi+b59irEwJwoIG5+NVlKprNC9dCjpeSEL6tCj3YubiguXBZXx4w6lns2cR6zkGp8hgPXHUCeelTYe9wfcEQgJ6rx+pW3+GWJV430PkExZ66Nnc6zd2KDOBGnGnIwBzhiZIL2HGI3lifMEk1EYYPG5NnqGlpcz3LiFAwwS9/Goh5egSF1aINdSX+yErhrSeZWrPBkEWmgtZ9OYpQ58l2dRlT+yNSBn7QNa6ssjgEhxEGuYUp7jZKpIZrx7Oh1QAV1jeeB7zT4/0jccZhxGSWqLiJW9VRPJQuRZjnL/J8qO8F7vpSKdYNMGDc/cEMXKNBlAdehNaVHGe84Tdmm53hcOfr0ICjvEPuk0WzuaDIOumjneMSZ1+6qg8mAM8quAXAOyQPrjRNxDXsUwZZhYr07VMCinT0OP4yIEWDKvlaxGgReVKAJ1JpZx/Hlt+evT70yo3G94iWEhVavFwPnqJ87rKl0BT6+ohtOgz197MvB8QzMXpME/BwepPYkiRLpbBOAD37hU9bAWozdK3sPczg3okfSudzcFjAYtEIq5yw+1ZF9EYmBSexEP+IhnvUWC4BeDWZQiCjhF7/4syzu4C5kF9ETfrG+udK0232R+NA+uESn014bRJmPMfahYljDojL1UAbuaA0PuOGOzBBlCKXAkFNHIfvvZHQafMkl9qmqdFF4x3Em6WDuijSQXN6nFtM3UXbUGmmCF4Rcyl4YhifPspUXLdXZMIvPo9zAhTSlQFEi8m83sw5KxL0rWBzS9c4XAIAOaz3py4dTb7d9QaqDMLk0J87/15PZKvEaC6/hZ62sCtuFTywatjViHrBXTgOO5IJsiyYuzmaeQJKHmr11gnixR2rO7lqNEGs3shT+xK/lDUucFkigvA+a5C+itk/VV+1gDxc420UHpKhj31j0YnCZSFJebGz2/XSTyT6XfZhG4XNwZGIeUGCPKt0DX9lpB0RNN0yiPzQVJfa3LkZpRBN3RGgRpYc8WpHn5Q1wWpmnklpPHACv/N+kGz0Ki86g2GgvsAWloXy5pwfFtwZRYV9fMGU4Za35yfj4cddJuHfAyHSpYHVlGhNknUVQIBV9gOq7wwLZU3Pl5GJgSy4EK7f75iRVKD/B0ItpC0FBpwODhWP184ymnLgLGkK90WIVUY7hZtAEOu39BF2OsPDWrBGWN0esj6v3clX2z22gaLmrJHiwE4sXWUC8TLLtFp4uiS/VlbojLP9uiewb/vrTLBiFjYJ5rsFjuu/3XxEuiZ1QYyi9sfsFqPoiXjQjCA/jibX4aA1AAfp3GT1lykHtVMJmSxoW4Xvn3BXhXUdtWhIwP7NDO1HRP9UAlEUgKbd/iJBWS20DFBJQb2/UN/+CpSWi97Rta3+pe3H4kOr3qaV+g1Udgmupu6/cxmQqMP+DXd77Sy6a0AMxTVBR0DU4sVW/Vs2qPfnh3r+xlqt/3VIhyKQknN6xF5RIg4j7xsEpjsnKV/XhJNmN2sWekxom9lUCkuP3qgD25S7oCG6ZV3CrkUCm48s5hw+dUZANcGs4H6/PxIrSpkAC77CDPFF5hCvkfKWzerhufLBkq7AhZgeMKRnNboaP3m9qMh6+9Z3JEyaV8rfUacshIsMqwS/BI0uL9v9+fwcMQrbdwOstrkyWCPG61dXIAoEb9t2HnSdSlxy6FXa5+LhwCvCy1ANKkBHgVSx5hoE+LrBX47caskZapZ+MAsTFJhA3VxvHgKaWiuX4/vaG7TbOZdX7GRSzPz3yOeM4JeAuLqwOy6T0OBIKbnSm5b3A5+Y2j2cNYMiVmogx89QCIPRicA936Dj6rC2bDKBi8DmXw8dZvR170ELj4UjqD+VRopML3ww7ILyoVYi5P150ekt4QioS95PZdaHcPXSAD0GwVZe1t0K1qy2TGc7V2ySUwrZKwEnPRbLXAcl6praPJ8aVbkAJ1MPaI09ZDaZOT+npRQ4SFv1DK3halvT/cYVWNFxZy/HEwXatv4MtSF+5ymHEWqFC/kYwCJMTaYtzI7Ma9Q1rJ1WZtVBP36KFFdSj1G8Bw5b5ssozn/uHJxFO9g937ZtQBQvxvgA4h8rApfcpEHs+HfrYkWalhdEwiJ+fpmF/Um3ywbq7MF3kWROuUQa4H2rcVhq4WpdGuBte/A+QvHrGkq45kCcmvaWhAAslxCV5CWs7QlXig29URyTAgPh//Ji+IAJXC9fNNMdeirO7iPEEOemj9zZ8FMiAQAYKRF4o8E9glP+Jx+Vw9xU5oM40/363XW5T+Gd4xtwwwQoR3P38Wd0uURAeDvp2P53Wz6zxpyRmpc2iAwN5BujDYD2v+lpIn2AMUaEqKkrYP6sRheFZ0EY9Yt7r25gt9pITZVoPxxTMUDlHfdZgyMFfPLKLOtUk3gaiv88FD1Wd4AdI2pNnmYqAMKjqK35Ys3wVuBmgAbUPH6k4ae0ku7/qyRrkGHwRewnAAVZQgZavvBMFJ8cB4Ndb2bXEI2phv40TLtxqffTyNrTfbyrEdKKESwv/h/+pkLpi4bcaUZx0fBeRewm9oUozrsfuGNZcn0rKC8DdMUtqqXBWClU0bAHPTp2GD2c1FNwcwAFOXWyuK3ox0nFYLckD+pQW3ZJyKBKlCnanFXhVDRONHgupmm89QapXZ32FhAzncd/Xcy34ljiSee3UVHJtnq2YJJwQQVBNQKjuhoCv0YqzT/zVWuTbF5QtRm8I7cC5FQANj9TfJqwOxdaoY98K6RRZGzAezoRsF02Q3PwAowC6vYqUzHv85kEfb7BYqzoXGLm4fLxafznJZ+JhJdtsmV5qQiAxjnFQdrdTtL4KNZCXlvtdVYXxLGFN9os7WJoU2kLQB5RTU1rvAlYHfbTZZTTYFKXxRHAizqcSNldKkms7p4RYVAWlUXIGdWTb4kym3qAF4clO+3Njf9F3zxl1b73YfH8pXbnk9fIQnHRowK9vQFRcfD8ikeIUAmZrhe+3cOXZUAt7EeSjZgZFxWFhFll/ZC/Y93aYwMJjAhvbgcS/zZaR0ucmJ663gDu7xgXT3tgQrvb4daDFM10U5HZ/kt2r9m26me5oXdgom65hEkEgfTe03ZFzZnPz7n1fzuGVThCppMAAAyK2pIlNAb40xyGcWNko8VyJ3oghsue2leWHkJ6UpWCdZB13x+QcxkLOr5a8X0zx6N+VcXwNMfGGqlelK0sh1MrRizk4drf0prMW3Q264J3IVJTZ3tx1ULpBi8CnnmrwBeYvfkI5rZJ2W6cOv3bKMqoCpyoNo+gpCZcSVgB8hdzlfMfPl67dL9/IqNo2mBQBaVitoQ4y7KzqHnrBWSxLIyznP3v/VNlzgF7qcPaQiDYhyGAgLfihsZE5nQZLcedY4Apm3dhEOyMUpdzNNyViCP6ykfFn35Ss3JDUS7lfZV47bpxeatoe2dNzU5TGxY9GoVYvhKXmP0WjgOpwv91XPF/x1ty0JRgNGVMwnwxk4PpSpDgGRu/k4jMev9x1vlc3EdAIz+WBCWU23SZoIT3WfyVNpXi7azEQkSB7e1K+fS25uGiNScc4/Nn8BVsUqtwtGhM5nncB7tH0F/k0ngZeGmqEGNJw01v2UYpLQoxwqhCz7/X5it8liVJMxk2kQ3iCGYnwDwfHcl7gLJGiAqrjLBOlp17bPGYIGTlFw+TOCLsGS103TZvSbyptAazsca/TY3o5hZLqX7SBvnfL6s/SU7BVyQY4PpZwHLa6PI2w+uFmJZbBsaruCVPW+FL+zSfvPO560ABJLD6nKsReNBwoxShnNi1XPSmX+C7Ij/ik2nfzubk6IFlomrI0bs386ztTMDifWKNO0ZnC+Oau6ZgwE4PwF8AqKtGFd5yqG0aMFq9rvwPb8DZCXmUHN5Uc40cNG5HWNSAK1yFAkCcG2GPV/7JYEi3t9ZA8NBeh9Dmvsjv8jiaeknPCij14x6BmGOFzyVNqRcS8x517fM39S0cC6bzu8wbnh96fwQ9z/JzCEsqxV9KjuES+xv3rYkX+r3JxcK7p78EACPip85gRBoIU7cZgrwLepMArrpA9YvR8Icag3YILzWcgXVoVRTs6Xc2PsiKasZ98y5CBkmP9Ri3lwZ9acgvPJ1fw729yDzDl/0qEeBOf7ZYZ7dreaPeaGHIymfgKAwmwhnjvAGaqLWhgAAAABJRU5ErkJggg==",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 93ef594b4d91"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            done=True,
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=1.75e-06, output_cost_per_token=1.4e-05),
        prompt_tokens=302,
        completion_tokens=11,
    ),
)

GPT_5_6_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.6-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e6d045b77d68 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.4-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "scripted answer e6d045b77d68"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "49c74a898360 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.4-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 49c74a898360"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.4-mini",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.0017976, input_cost=0.000644, output_cost=0.0011536, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.6-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8a209834c60c summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788263,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_$REQUEST_ID",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler "}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "77c2cb29e969 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "allowed_openai_params": ["tool_choice"],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_$REQUEST_ID",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi"
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}'
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788264,
                "model": "gpt-5.6",
                "choices": [],
                "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "66e5a1e22691 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "scripted answer 66e5a1e22691"},
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1789788263,
                "model": "gpt-5.6",
                "choices": [],
                "usage": {
                    "prompt_tokens": 8314,
                    "completion_tokens": 1592,
                    "total_tokens": 9906,
                    "prompt_tokens_details": {"cached_tokens": 6144, "audio_tokens": 330},
                    "completion_tokens_details": {"reasoning_tokens": 900, "audio_tokens": 280},
                },
            },
            done=True,
        ),
    ),
    expected=ExactExpected(
        spend=0.0600632, input_cost=0.0174952, output_cost=0.042568, prompt_tokens=8314, completion_tokens=1592
    ),
)

GPT_5_6_RESPONSES_NATIVE_JSON: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_native_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "status": "completed",
            "created_at": 1700000000,
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.00011725, input_cost=1.925e-05, output_cost=9.8e-05, prompt_tokens=11, completion_tokens=7
    ),
)

GPT_5_6_UPSTREAM_500_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream_500_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "scripted upstream failure 500"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure", "type": "server_error", "code": "500"}},
        status=500,
    ),
    expected=FailureExpected(failure=FailureDetails(status=500)),
)

GPT_5_6_UPSTREAM_429_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream_429_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "scripted upstream failure 429"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure", "type": "rate_limit_error", "code": "429"}},
        status=429,
    ),
    expected=FailureExpected(failure=FailureDetails(status=429)),
)

GPT_5_6_RESPONSES_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "summarize this text"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 12928,
                "output_tokens": 380,
                "total_tokens": 13308,
                "input_tokens_details": {"cached_tokens": 12288},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0085904,
        input_cost=0.0032704,
        output_cost=0.00532,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0021504,
    ),
)

GPT_5_6_RESPONSES_CACHE_WRITE_12H: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_cache_write_12h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "summarize this text",
        "prompt_cache_options": {"mode": "implicit", "ttl": "12h"},
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 12928,
                "output_tokens": 380,
                "total_tokens": 13308,
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 5000,
                    "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 2000},
                },
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0344865,
        input_cost=0.0291865,
        output_cost=0.00532,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_creation_cost=0.0153125,
    ),
)

GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H: Final = CostTrackingTestCase(
    name="gpt-6-luna-responses_cache_write_12h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "summarize this text",
        "prompt_cache_options": {"mode": "implicit", "ttl": "12h"},
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-6-luna",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 12928,
                "output_tokens": 380,
                "total_tokens": 13308,
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 5000,
                    "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 2000},
                },
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0018578,
        input_cost=0.0016678,
        output_cost=0.00019,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_creation_cost=0.000875,
    ),
)

GPT_5_6_RESPONSES_REASONING: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "reason about this text"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {"type": "reasoning", "id": "rs_$REQUEST_ID", "status": "completed", "summary": []},
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1240,
                "output_tokens": 4040,
                "total_tokens": 5280,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 3480},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.06569,
        input_cost=0.00217,
        output_cost=0.06352,
        prompt_tokens=1240,
        completion_tokens=4040,
        reasoning_cost=0.05568,
    ),
)

GPT_5_6_RESPONSES_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "stream this text", "stream": True},
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"in_progress","model":"gpt-5.6","output":[{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}],"usage":null}}',
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"in_progress","role":"assistant","content":[]}}',
            'event: response.content_part.added\ndata: {"type":"response.content_part.added","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"content_part","text":""}}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"scripted "}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"response"}',
            'event: response.output_text.done\ndata: {"type":"response.output_text.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"text":"scripted response"}',
            'event: response.content_part.done\ndata: {"type":"response.content_part.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"output_text","text":"scripted response","annotations":[]}}',
            'event: response.output_item.done\ndata: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}}',
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"completed","model":"gpt-5.6","output":[{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}],"usage":{"input_tokens":1840,"output_tokens":412,"total_tokens":2252,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}}',
        ),
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_RESPONSES_STREAM_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_stream_cache_read",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "stream cached text", "stream": True},
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"in_progress","model":"gpt-5.6","output":[{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}],"usage":null}}',
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"in_progress","role":"assistant","content":[]}}',
            'event: response.content_part.added\ndata: {"type":"response.content_part.added","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"content_part","text":""}}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"scripted "}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"response"}',
            'event: response.output_text.done\ndata: {"type":"response.output_text.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"text":"scripted response"}',
            'event: response.content_part.done\ndata: {"type":"response.content_part.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"output_text","text":"scripted response","annotations":[]}}',
            'event: response.output_item.done\ndata: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}}',
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"completed","model":"gpt-5.6","output":[{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}],"usage":{"input_tokens":12928,"output_tokens":380,"total_tokens":13308,"input_tokens_details":{"cached_tokens":12288},"output_tokens_details":{"reasoning_tokens":0}}}}',
        ),
    ),
    expected=ExactExpected(
        spend=0.0085904,
        input_cost=0.0032704,
        output_cost=0.00532,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0021504,
    ),
)

GPT_5_6_RESPONSES_INCOMPLETE: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_incomplete",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "truncate this text", "max_output_tokens": 100},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "incomplete",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 100,
                "total_tokens": 1940,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "incomplete_details": {"reason": "max_output_tokens"},
        },
    ),
    expected=ExactExpected(
        spend=0.00462, input_cost=0.00322, output_cost=0.0014, prompt_tokens=1840, completion_tokens=100
    ),
)

GPT_5_6_RESPONSES_PREVIOUS_RESPONSE_ID: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_previous_response_id",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "continue this text", "previous_response_id": "$PRIOR_RESPONSE_ID"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "search this text",
        "tools": [{"type": "web_search_preview", "search_context_size": "medium"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "search", "query": "scripted query"},
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.021488,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0125,
    ),
)

GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_MIXED_ACTIONS: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_web_search_reported_count_mixed_actions",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "search this text",
        "tools": [{"type": "web_search_preview", "search_context_size": "medium"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_0_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "search", "query": "scripted query"},
                },
                {
                    "type": "web_search_call",
                    "id": "ws_1_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "open_page", "url": "https://scripted.example/a"},
                },
                {
                    "type": "web_search_call",
                    "id": "ws_2_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "open_page", "url": "https://scripted.example/b"},
                },
                {
                    "type": "web_search_call",
                    "id": "ws_3_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "find_in_page", "pattern": "release", "url": "https://scripted.example/a"},
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 1},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.021488,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0125,
    ),
)

GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_OPEN_PAGE_ONLY: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_web_search_reported_count_open_page_only",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "search this text",
        "tools": [{"type": "web_search_preview", "search_context_size": "medium"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_0_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "open_page", "url": "https://scripted.example/a"},
                },
                {
                    "type": "web_search_call",
                    "id": "ws_1_$REQUEST_ID",
                    "status": "completed",
                    "action": {"type": "find_in_page", "pattern": "release", "url": "https://scripted.example/a"},
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.008988,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0,
    ),
)

GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_MIXED_ACTIONS_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_web_search_reported_count_mixed_actions_stream",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "search this text",
        "tools": [{"type": "web_search_preview", "search_context_size": "medium"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"in_progress","model":"gpt-5.6","output":[{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}],"usage":null}}',
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"in_progress","role":"assistant","content":[]}}',
            'event: response.content_part.added\ndata: {"type":"response.content_part.added","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"content_part","text":""}}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"scripted "}',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"delta":"response"}',
            'event: response.output_text.done\ndata: {"type":"response.output_text.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"text":"scripted response"}',
            'event: response.content_part.done\ndata: {"type":"response.content_part.done","item_id":"msg_$REQUEST_ID","output_index":0,"content_index":0,"part":{"type":"output_text","text":"scripted response","annotations":[]}}',
            'event: response.output_item.done\ndata: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}]}}',
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1700000000,"status":"completed","model":"gpt-5.6","output":[{"type":"web_search_call","id":"ws_0_$REQUEST_ID","status":"completed","action":{"type":"search","query":"scripted query"}},{"type":"web_search_call","id":"ws_1_$REQUEST_ID","status":"completed","action":{"type":"open_page","url":"https://scripted.example/a"}},{"type":"web_search_call","id":"ws_2_$REQUEST_ID","status":"completed","action":{"type":"open_page","url":"https://scripted.example/b"}},{"type":"web_search_call","id":"ws_3_$REQUEST_ID","status":"completed","action":{"type":"find_in_page","pattern":"release","url":"https://scripted.example/a"}},{"type":"message","id":"msg_$REQUEST_ID","status":"completed","role":"assistant","content":[{"type":"output_text","text":"scripted response","annotations":[]}] }],"usage":{"input_tokens":1840,"output_tokens":412,"total_tokens":2252,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}},"tool_usage":{"image_gen":{"input_tokens":0,"input_tokens_details":{"image_tokens":0,"text_tokens":0},"output_tokens":0,"output_tokens_details":{"image_tokens":0,"text_tokens":0},"total_tokens":0},"web_search":{"num_requests":1}}}}',
        ),
    ),
    expected=ExactExpected(
        spend=0.021488,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.0125,
    ),
)

GPT_5_6_RESPONSES_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "flex text", "service_tier": "flex"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
                "service_tier": "flex",
            },
            "service_tier": "flex",
        },
    ),
    expected=ExactExpected(
        spend=0.004494, input_cost=0.00161, output_cost=0.002884, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_RESPONSES_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "priority text", "service_tier": "priority"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
                "service_tier": "priority",
            },
            "service_tier": "priority",
        },
    ),
    expected=ExactExpected(
        spend=0.017976, input_cost=0.00644, output_cost=0.011536, prompt_tokens=1840, completion_tokens=412
    ),
)

OPENAI_DEPLOYMENT_PRICING_OVERRIDE: Final = CostTrackingTestCase(
    name="openai-deployment-pricing-override",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=7e-06, output_cost_per_token=2.1e-05),
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "openai-deployment-pricing-override"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "model": "$MODEL",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted response"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
            "service_tier": "default",
        },
    ),
    expected=ExactExpected(
        spend=0.021532, input_cost=0.01288, output_cost=0.008652, prompt_tokens=1840, completion_tokens=412
    ),
)

_CC_CUSTOM_MODEL_COST_HEADER_FRAMES: Final = sse_frames(
    {
        "id": "chatcmpl-$REQUEST_ID",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "cc-custom-model",
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": "scripted response"}, "finish_reason": None}
        ],
    },
    {
        "id": "chatcmpl-$REQUEST_ID",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "cc-custom-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        "id": "chatcmpl-$REQUEST_ID",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "cc-custom-model",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 253, "total_tokens": 263},
    },
    done=True,
)

_CC_CUSTOM_MODEL_RESPONSES_BODY: Final[dict[str, JsonValue]] = {
    "id": "resp_$REQUEST_ID",
    "object": "response",
    "status": "completed",
    "created_at": 1700000000,
    "model": "cc-custom-model",
    "output": [
        {
            "type": "message",
            "id": "msg_$REQUEST_ID",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 253,
        "total_tokens": 263,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}

OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER: Final = CostTrackingTestCase(
    name="openai-deployment-zero-pricing-bills-upstream-cost-header",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=0.0, output_cost_per_token=0.0),
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "openai-deployment-zero-pricing-bills-upstream-cost-header"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "model": "cc-custom-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted response"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 253, "total_tokens": 263},
        },
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413, input_cost=0.0, output_cost=0.000413, prompt_tokens=10, completion_tokens=253
    ),
)

OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_STREAM: Final = CostTrackingTestCase(
    name="openai-deployment-zero-pricing-bills-upstream-cost-header-stream",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=0.0, output_cost_per_token=0.0),
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "openai-deployment-zero-pricing-bills-upstream-cost-header"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=_CC_CUSTOM_MODEL_COST_HEADER_FRAMES,
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413, input_cost=0.0, output_cost=0.000413, prompt_tokens=10, completion_tokens=253
    ),
)

OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_MESSAGES: Final = CostTrackingTestCase(
    name="openai-deployment-zero-pricing-bills-upstream-cost-header-messages",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/messages",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=0.0, output_cost_per_token=0.0),
    request={
        "model": "$MODEL",
        "max_tokens": 300,
        "messages": [{"role": "user", "content": "openai-deployment-zero-pricing-bills-upstream-cost-header"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body=_CC_CUSTOM_MODEL_RESPONSES_BODY,
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413, input_cost=0.0, output_cost=0.000413, prompt_tokens=10, completion_tokens=253
    ),
)

OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_RESPONSES: Final = CostTrackingTestCase(
    name="openai-deployment-zero-pricing-bills-upstream-cost-header-responses",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=0.0, output_cost_per_token=0.0),
    request={
        "model": "$MODEL",
        "input": "openai-deployment-zero-pricing-bills-upstream-cost-header",
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body=_CC_CUSTOM_MODEL_RESPONSES_BODY,
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413, input_cost=0.0, output_cost=0.000413, prompt_tokens=10, completion_tokens=253
    ),
)

OPENAI_DEPLOYMENT_PRICING_BILLS_UPSTREAM_COST_HEADER: Final = CostTrackingTestCase(
    name="openai-deployment-pricing-bills-upstream-cost-header",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/cc-custom-model", input_cost_per_token=0.001, output_cost_per_token=0.002),
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "openai-deployment-pricing-bills-upstream-cost-header"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$UNIQUE_ID",
            "object": "chat.completion",
            "model": "cc-custom-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted response"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 253, "total_tokens": 263},
        },
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413, input_cost=0.0, output_cost=0.000413, prompt_tokens=10, completion_tokens=253, rollups=True
    ),
)

GPT_5_6_UPSTREAM_COST_HEADER_BILLS_HEADER_VALUE: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream-cost-header-bills-header-value",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "gpt-5.6-upstream-cost-header-bills-header-value"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted response"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 253, "total_tokens": 263},
        },
        headers={"x-litellm-response-cost": "0.000413"},
    ),
    expected=ExactExpected(
        spend=0.000413,
        input_cost=0.000413 * (10 * 1.75e-06) / (10 * 1.75e-06 + 253 * 1.4e-05),
        output_cost=0.000413 * (253 * 1.4e-05) / (10 * 1.75e-06 + 253 * 1.4e-05),
        prompt_tokens=10,
        completion_tokens=253,
        breakdown_persisted=False,
    ),
)

GPT_5_6_UPSTREAM_400_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream_400_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 400", "type": "server_error", "code": "400"}},
        status=400,
    ),
    expected=FailureExpected(failure=FailureDetails(status=400)),
)

GPT_5_6_UPSTREAM_401_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream_401_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 401", "type": "server_error", "code": "401"}},
        status=401,
    ),
    expected=FailureExpected(failure=FailureDetails(status=401)),
)

GPT_5_6_UPSTREAM_500_STREAM_REQUEST_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-upstream_500_stream_request_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": True},
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 500", "type": "server_error", "code": "500"}},
        status=500,
    ),
    expected=FailureExpected(failure=FailureDetails(status=500)),
)

GPT_5_6_RESPONSES_UPSTREAM_500_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_upstream_500_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "proxy behaviour probe", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 500", "type": "server_error", "code": "500"}},
        status=500,
    ),
    expected=FailureExpected(failure=FailureDetails(status=500)),
)

CLAUDE_SONNET_5_MESSAGES_UPSTREAM_500_ZERO_SPEND: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_upstream_500_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/messages",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "max_tokens": 412},
    response=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 500", "type": "server_error", "code": "500"}},
        status=500,
    ),
    expected=FailureExpected(failure=FailureDetails(status=500)),
)

GPT_5_6_FALLBACK_BILLED_TO_ANSWERING_DEPLOYMENT: Final = CostTrackingTestCase(
    name="gpt-5.6-fallback_billed_to_answering_deployment",
    covers="quota_management.spend_tracking.routing.fallback_billing",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted answer"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
    fallback_from=JsonResponse(
        content_type="application/json",
        body={"error": {"message": "scripted upstream failure 500", "type": "server_error", "code": "500"}},
        status=500,
    ),
)

GPT_5_6_N_2_CHOICES: Final = CostTrackingTestCase(
    name="gpt-5.6-n_2_choices",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted answer"}, "finish_reason": "stop"},
                {"index": 1, "message": {"role": "assistant", "content": "second choice"}, "finish_reason": "stop"},
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_FINISH_REASON_LENGTH: Final = CostTrackingTestCase(
    name="gpt-5.6-finish_reason_length",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "truncated"}, "finish_reason": "length"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_STREAM_USAGE_IN_EMPTY_CHOICES_CHUNK: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_usage_in_empty_choices_chunk",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "proxy behaviour probe"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"scripted answer"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[],"usage":{"prompt_tokens":1840,"completion_tokens":412,"total_tokens":2252}}',
            "data: [DONE]",
        ),
    ),
    expected=ExactExpected(
        spend=0.008988,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        cost_header=False,
    ),
)

GPT_5_6_STREAM_USAGE_IN_LAST_DELTA_CHUNK: Final = CostTrackingTestCase(
    name="gpt-5.6-stream_usage_in_last_delta_chunk",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "proxy behaviour probe"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"scripted answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1840,"completion_tokens":412,"total_tokens":2252}}',
            "data: [DONE]",
        ),
    ),
    expected=ExactExpected(
        spend=0.008988,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        cost_header=False,
    ),
)

GPT_5_6_UNKNOWN_MODEL_RESPONSE_MODEL_UNKNOWN: Final = CostTrackingTestCase(
    name="gpt-5.6-unknown_model_response_model_unknown",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/not-in-any-map-xyz"),
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "not-in-any-map-xyz",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted answer"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0, input_cost=0.0, output_cost=0.0, prompt_tokens=1840, completion_tokens=412, cost_header=False
    ),
)

GPT_5_6_UNKNOWN_MODEL_RESPONSE_MODEL_KNOWN: Final = CostTrackingTestCase(
    name="gpt-5.6-unknown_model_response_model_known",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    deployment=Deployment(model="openai/not-in-any-map-xyz"),
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "gpt-5.6",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted answer"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.008988, input_cost=0.00322, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_5_6_CLIENT_DISCONNECT_MID_STREAM: Final = CostTrackingTestCase(
    name="gpt-5.6-client_disconnect_mid_stream",
    covers="quota_management.spend_tracking.scripted_wire.client_disconnect",
    model="gpt-5.6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "proxy behaviour probe"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-0"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-1"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-2"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-3"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-4"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-5"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-6"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-7"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-8"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-9"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-10"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-11"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-12"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-13"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-14"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-15"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-16"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-17"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-18"},"finish_reason":null}],"usage":null}',
            'data: {"id":"chatcmpl-$REQUEST_ID","object":"chat.completion.chunk","created":1789788263,"model":"gpt-5.6","choices":[{"index":0,"delta":{"content":"frame-19"},"finish_reason":null}],"usage":null}',
            "data: [DONE]",
        ),
        frame_delay_ms=200,
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=1.75e-06, output_cost_per_token=1.4e-05),
        prompt_tokens=10,
        min_completion_tokens=9,
        max_completion_tokens=30,
    ),
    disconnect_after_frames=3,
)


# whisper-next
WHISPER_NEXT_TRANSCRIPTIONS_PER_SECOND: Final = CostTrackingTestCase(
    name="whisper-next-transcriptions-per-second",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="whisper-next",
    endpoint="/v1/audio/transcriptions",
    upload=WavUpload(kind="wav", seconds=3.5),
    request={"language": "en", "response_format": "json"},
    response=JsonResponse(content_type="application/json", body={"text": "hello"}),
    expected=ExactExpected(spend=0.00035, input_cost=0.00035, output_cost=0, prompt_tokens=0, completion_tokens=0),
)


WHISPER_NEXT_TRANSCRIPTIONS_UNSIZED_FLAC_NO_USAGE: Final = CostTrackingTestCase(
    name="whisper-next-transcriptions-unsized-flac-no-usage",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="whisper-next",
    endpoint="/v1/audio/transcriptions",
    upload=UnsizedFlacUpload(kind="unsized_flac"),
    request={"response_format": "json"},
    response=JsonResponse(content_type="application/json", body={"text": "hello"}),
    expected=ExactExpected(spend=0, input_cost=0, output_cost=0, prompt_tokens=0, completion_tokens=0),
)


# whisper-verbose-next
WHISPER_VERBOSE_NEXT_TRANSCRIPTIONS_DURATION: Final = CostTrackingTestCase(
    name="whisper-verbose-next-transcriptions-duration",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="whisper-verbose-next",
    endpoint="/v1/audio/transcriptions",
    upload=WavUpload(kind="wav", seconds=3.5),
    request={"response_format": "verbose_json"},
    response=JsonResponse(content_type="application/json", body={"text": "hello", "duration": 12.25}),
    expected=ExactExpected(spend=0.00245, input_cost=0.00245, output_cost=0, prompt_tokens=0, completion_tokens=0),
)


# gpt-4o-transcribe-next
GPT_4O_TRANSCRIBE_NEXT_TRANSCRIPTIONS_TOKENS: Final = CostTrackingTestCase(
    name="gpt-4o-transcribe-next-transcriptions-tokens",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-4o-transcribe-next",
    endpoint="/v1/audio/transcriptions",
    upload=WavUpload(kind="wav", seconds=1.0),
    request={"response_format": "json"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "text": "hello",
            "usage": {
                "type": "tokens",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "input_token_details": {"text_tokens": 2, "audio_tokens": 8},
            },
        },
    ),
    expected=ExactExpected(
        spend=9.044e-05, input_cost=8.422e-05, output_cost=6.22e-06, prompt_tokens=10, completion_tokens=2
    ),
)


# tts-next
TTS_NEXT_SPEECH_PER_CHARACTER: Final = CostTrackingTestCase(
    name="tts-next-speech-per-character",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="tts-next",
    endpoint="/v1/audio/speech",
    request={"input": "hello world", "voice": "alloy", "response_format": "mp3"},
    response=BinaryResponse(content_type="audio/mpeg", length=2048),
    expected=ExactExpected(spend=0.00011, input_cost=0.00011, output_cost=0, prompt_tokens=0, completion_tokens=0),
)


# tts-next-hd
TTS_NEXT_HD_SPEECH_PER_CHARACTER: Final = CostTrackingTestCase(
    name="tts-next-hd-speech-per-character",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="tts-next-hd",
    endpoint="/v1/audio/speech",
    request={"input": "hello world", "voice": "alloy", "response_format": "mp3"},
    response=BinaryResponse(content_type="audio/mpeg", length=2048),
    expected=ExactExpected(spend=0.00022, input_cost=0.00022, output_cost=0, prompt_tokens=0, completion_tokens=0),
)


# 1024-x-1024/dall-e-3-next
DALL_E_3_NEXT_IMAGES_STANDARD: Final = CostTrackingTestCase(
    name="dall-e-3-next-images-standard",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="1024-x-1024/dall-e-3-next",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/dall-e-3-next"),
    request={"prompt": "a deterministic square", "size": "1024x1024", "quality": "standard", "n": 1},
    response=JsonResponse(
        content_type="application/json", body={"created": 1700000000, "data": [{"url": "https://x/1.png"}]}
    ),
    expected=ExactExpected(
        spend=0.04, input_cost=0, output_cost=0.04, prompt_tokens=0, completion_tokens=0
    ),
)

DALL_E_3_NEXT_IMAGES_TWO: Final = CostTrackingTestCase(
    name="dall-e-3-next-images-two",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="1024-x-1024/dall-e-3-next",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/dall-e-3-next"),
    request={"prompt": "two deterministic squares", "size": "1024x1024", "quality": "standard", "n": 2},
    response=JsonResponse(
        content_type="application/json",
        body={"created": 1700000003, "data": [{"url": "https://x/1.png"}, {"url": "https://x/2.png"}]},
    ),
    expected=ExactExpected(
        spend=0.08, input_cost=0, output_cost=0.08, prompt_tokens=0, completion_tokens=0
    ),
)


# hd/1024-x-1024/dall-e-3-next
DALL_E_3_NEXT_IMAGES_HD: Final = CostTrackingTestCase(
    name="dall-e-3-next-images-hd",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="hd/1024-x-1024/dall-e-3-next",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/dall-e-3-next"),
    request={"prompt": "a deterministic square", "size": "1024x1024", "quality": "hd", "n": 1},
    response=JsonResponse(
        content_type="application/json", body={"created": 1700000001, "data": [{"url": "https://x/1.png"}]}
    ),
    expected=ExactExpected(
        spend=0.08, input_cost=0, output_cost=0.08, prompt_tokens=0, completion_tokens=0
    ),
)


# 1792-x-1024/dall-e-3-next
DALL_E_3_NEXT_IMAGES_WIDE: Final = CostTrackingTestCase(
    name="dall-e-3-next-images-wide",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="1792-x-1024/dall-e-3-next",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/dall-e-3-next"),
    request={"prompt": "a deterministic wide image", "size": "1792x1024", "quality": "standard", "n": 1},
    response=JsonResponse(
        content_type="application/json", body={"created": 1700000002, "data": [{"url": "https://x/1.png"}]}
    ),
    expected=ExactExpected(
        spend=0.06, input_cost=0, output_cost=0.06, prompt_tokens=0, completion_tokens=0
    ),
)


# gpt-image-next
GPT_IMAGE_NEXT_IMAGES_LOW: Final = CostTrackingTestCase(
    name="gpt-image-next-images-low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-image-next",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/gpt-image-next"),
    request={"prompt": "a deterministic generated image", "size": "1024x1024", "quality": "low", "n": 1},
    response=JsonResponse(
        content_type="application/json",
        body={
            "created": 1700000004,
            "data": [{"b64_json": "AA=="}],
            "usage": {
                "total_tokens": 30,
                "input_tokens": 10,
                "output_tokens": 20,
                "input_tokens_details": {"text_tokens": 10, "image_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0001191,
        input_cost=1.71e-05,
        output_cost=0.000102,
        prompt_tokens=10,
        completion_tokens=20,
        breakdown_persisted=False,
    ),
)


# low/1024-x-1024/gpt-image-next
GPT_IMAGE_NEXT_IMAGES_EDIT: Final = CostTrackingTestCase(
    name="gpt-image-next-images-edit",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="low/1024-x-1024/gpt-image-next",
    endpoint="/v1/images/edits",
    deployment=Deployment(model="openai/gpt-image-next"),
    upload=PngUpload(kind="png"),
    request={"prompt": "edit this deterministic image", "size": "1024x1024", "quality": "low", "n": 1},
    response=JsonResponse(
        content_type="application/json",
        body={
            "created": 1700000005,
            "data": [{"b64_json": "AA=="}],
            "usage": {
                "total_tokens": 30,
                "input_tokens": 10,
                "output_tokens": 20,
                "input_tokens_details": {"text_tokens": 10, "image_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.000119,
        input_cost=1.7e-05,
        output_cost=0.000102,
        prompt_tokens=10,
        completion_tokens=20,
        breakdown_persisted=False,
    ),
)


# text-embedding-4-small
TEXT_EMBEDDINGS_4_SMALL_SINGLE: Final = CostTrackingTestCase(
    name="text-embeddings-4-small-single",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-4-small",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": "one embedding"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
            "model": "text-embedding-4-small",
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        },
    ),
    expected=ExactExpected(spend=7.07e-06, input_cost=7.07e-06, output_cost=0.0, prompt_tokens=7, completion_tokens=0),
)

TEXT_EMBEDDINGS_4_SMALL_BATCH: Final = CostTrackingTestCase(
    name="text-embeddings-4-small-batch",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-4-small",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": ["one", "two", "three"]},
    response=JsonResponse(
        content_type="application/json",
        body={
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0},
                {"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 1},
                {"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 2},
            ],
            "model": "text-embedding-4-small",
            "usage": {"prompt_tokens": 21, "total_tokens": 21},
        },
    ),
    expected=ExactExpected(
        spend=2.1210000000000002e-05,
        input_cost=2.1210000000000002e-05,
        output_cost=0.0,
        prompt_tokens=21,
        completion_tokens=0,
    ),
)

TEXT_EMBEDDINGS_4_SMALL_TOKEN_ARRAY: Final = CostTrackingTestCase(
    name="text-embeddings-4-small-token-array",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-4-small",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": [1, 2, 3, 4]},
    response=JsonResponse(
        content_type="application/json",
        body={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
            "model": "text-embedding-4-small",
            "usage": {"prompt_tokens": 9, "total_tokens": 9},
        },
    ),
    expected=ExactExpected(
        spend=9.090000000000001e-06,
        input_cost=9.090000000000001e-06,
        output_cost=0.0,
        prompt_tokens=9,
        completion_tokens=0,
    ),
)


# text-embedding-3-large-next
TEXT_EMBEDDINGS_3_LARGE_DIMENSIONS: Final = CostTrackingTestCase(
    name="text-embeddings-3-large-dimensions",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-3-large-next",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": "large embedding", "dimensions": 3},
    response=JsonResponse(
        content_type="application/json",
        body={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
            "model": "text-embedding-3-large-next",
            "usage": {"prompt_tokens": 8, "total_tokens": 8},
        },
    ),
    expected=ExactExpected(spend=8.16e-06, input_cost=8.16e-06, output_cost=0.0, prompt_tokens=8, completion_tokens=0),
)


# omni-moderation-next
OMNI_MODERATIONS_NEXT_SINGLE: Final = CostTrackingTestCase(
    name="omni-moderations-next-single",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="omni-moderation-next",
    endpoint="/v1/moderations",
    request={"model": "$MODEL", "input": "safe text"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "modr-single-$REQUEST_ID",
            "model": "omni-moderation-next",
            "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
        },
    ),
    expected=ExactExpected(spend=0.0, input_cost=0.0, output_cost=0.0, prompt_tokens=0, completion_tokens=0),
)

OMNI_MODERATIONS_NEXT_LIST: Final = CostTrackingTestCase(
    name="omni-moderations-next-list",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="omni-moderation-next",
    endpoint="/v1/moderations",
    request={"model": "$MODEL", "input": ["safe text", "more safe text"]},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "modr-list-$REQUEST_ID",
            "model": "omni-moderation-next",
            "results": [
                {"flagged": False, "categories": {}, "category_scores": {}},
                {"flagged": False, "categories": {}, "category_scores": {}},
            ],
        },
    ),
    expected=ExactExpected(spend=0.0, input_cost=0.0, output_cost=0.0, prompt_tokens=0, completion_tokens=0),
)


# text-embedding-3-large
GPT_5_6_CHAT_REQUEST_TO_EMBEDDING_ENTRY: Final = CostTrackingTestCase(
    name="gpt-5.6-chat_request_to_embedding_entry",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-3-large",
    deployment=Deployment(model="openai/text-embedding-3-large"),
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "proxy behaviour probe"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1789788262,
            "model": "text-embedding-3-large",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "scripted answer"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1840, "completion_tokens": 412, "total_tokens": 2252},
        },
    ),
    expected=ExactExpected(
        spend=0.0002392, input_cost=0.0002392, output_cost=0.0, prompt_tokens=1840, completion_tokens=412
    ),
)


# gpt-6.1-sol
_PROVIDER_CACHEABLE_PROMPT: Final = (
    "The pricing harness keeps one stable instruction block so the provider can cache it. " * 220
)
_GPT_6_PROMPT_CACHE_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": "$MODEL",
    "messages": [
        {"role": "system", "content": _PROVIDER_CACHEABLE_PROMPT},
        {"role": "user", "content": "Reply with OK."},
    ],
    "reasoning_effort": "low",
    "stream": False,
}

GPT_6_1_SOL_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "Say hello."}],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-6.1-sol",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0078, input_cost=0.00368, output_cost=0.00412, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_SOL_CACHE_READ: Final = GPT_5_6_CACHE_READ.model_copy(
    update={
        "name": "gpt-6.1-sol-cache_read",
        "model": "gpt-6.1-sol",
        "request": _GPT_6_PROMPT_CACHE_REQUEST,
        "response": JsonResponse(
            content_type="application/json",
            body={
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion",
                "created": 1792042876,
                "model": "gpt-6.1-sol",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "scripted answer b770f5df16a2",
                            "refusal": None,
                            "annotations": [],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "service_tier": "default",
                "system_fingerprint": None,
                "usage": {
                    "completion_tokens": 380,
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": 0,
                        "audio_tokens": 0,
                        "reasoning_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                    "prompt_tokens": 12928,
                    "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 12288},
                    "total_tokens": 13308,
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.0063088,
            input_cost=0.0025088,
            output_cost=0.0038,
            prompt_tokens=12928,
            completion_tokens=380,
        ),
    }
)

GPT_6_LUNA_CACHE_READ: Final = GPT_5_6_CACHE_READ.model_copy(
    update={
        "name": "gpt-6-luna-cache_read",
        "model": "gpt-6-luna",
        "request": _GPT_6_PROMPT_CACHE_REQUEST,
        "response": JsonResponse(
            content_type="application/json",
            body={
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion",
                "created": 1792042880,
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "scripted answer a880e9da100c",
                            "refusal": None,
                            "annotations": [],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "service_tier": "default",
                "system_fingerprint": None,
                "usage": {
                    "completion_tokens": 380,
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": 0,
                        "audio_tokens": 0,
                        "reasoning_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                    "prompt_tokens": 12928,
                    "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 12288},
                    "total_tokens": 13308,
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.00037688,
            input_cost=0.00018688,
            output_cost=0.00019,
            prompt_tokens=12928,
            completion_tokens=380,
        ),
    }
)

GPT_6_ASTRA_CACHE_READ: Final = GPT_5_6_CACHE_READ.model_copy(
    update={
        "name": "gpt-6-astra-cache_read",
        "model": "gpt-6-astra",
        "request": _GPT_6_PROMPT_CACHE_REQUEST,
        "response": JsonResponse(
            content_type="application/json",
            body={
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion",
                "created": 1792042883,
                "model": "gpt-6-astra",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "scripted answer d45eefac915d",
                            "refusal": None,
                            "annotations": [],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "service_tier": "default",
                "system_fingerprint": None,
                "usage": {
                    "completion_tokens": 380,
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": 0,
                        "audio_tokens": 0,
                        "reasoning_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                    "prompt_tokens": 12928,
                    "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 12288},
                    "total_tokens": 13308,
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.0452256,
            input_cost=0.0224256,
            output_cost=0.0228,
            prompt_tokens=12928,
            completion_tokens=380,
        ),
    }
)


_OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS: Final = 367
_OPENAI_GPT_6_LUNA_DECISIONS_OUTPUT_TOKENS: Final = 3
_OPENAI_GPT_6_LUNA_DECISIONS_INPUT_RATE: Final = cast(
    float,
    COST_MAP["gpt-6-luna"].input_cost_per_token_decisions,
)
_OPENAI_GPT_6_LUNA_DECISIONS_SPEND: Final = (
    _OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS * _OPENAI_GPT_6_LUNA_DECISIONS_INPUT_RATE
)
_OPENAI_GPT_6_LUNA_DECISIONS_UPSTREAM_BODY: Final[dict[str, JsonValue]] = {
    "model": "gpt-6-luna",
    "input": "The package arrived broken.",
    "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
}
_OPENAI_GPT_6_LUNA_DECISIONS_RESPONSE: Final = JsonResponse(
    content_type="application/json",
    body={
        "model": "gpt-6-luna",
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.9}],
        "usage": {
            "input_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS,
            "input_tokens_details": {"cached_tokens": 256, "cache_write_tokens": 64},
            "output_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_OUTPUT_TOKENS,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS + _OPENAI_GPT_6_LUNA_DECISIONS_OUTPUT_TOKENS,
        },
    },
)

OPENAI_GPT_6_LUNA_DECISIONS: Final = CostTrackingTestCase(
    name="openai-gpt-6-luna-decisions-pricing",
    covers="quota_management.spend_tracking.decisions_costs",
    model="gpt-6-luna",
    endpoint="/v1/decisions",
    deployment=Deployment(model="openai/gpt-6-luna"),
    request={
        "model": "$MODEL",
        "input": "The package arrived broken.",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    },
    upstream_body=_OPENAI_GPT_6_LUNA_DECISIONS_UPSTREAM_BODY,
    response=_OPENAI_GPT_6_LUNA_DECISIONS_RESPONSE,
    expected=ExactExpected(
        spend=_OPENAI_GPT_6_LUNA_DECISIONS_SPEND,
        input_cost=_OPENAI_GPT_6_LUNA_DECISIONS_SPEND,
        output_cost=0.0,
        prompt_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS,
        completion_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_OUTPUT_TOKENS,
    ),
)

OPENAI_GPT_6_LUNA_SYSTEMONE: Final = CostTrackingTestCase(
    name="openai-gpt-6-luna-systemone-evaluation-pricing",
    covers="quota_management.spend_tracking.decisions_costs",
    model="gpt-6-luna",
    endpoint="/v1/systemone",
    deployment=Deployment(model="openai/gpt-6-luna"),
    request={
        "model": "$MODEL",
        "state": "The package arrived broken.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    },
    upstream_body=_OPENAI_GPT_6_LUNA_DECISIONS_UPSTREAM_BODY,
    response=_OPENAI_GPT_6_LUNA_DECISIONS_RESPONSE,
    expected=ExactExpected(
        spend=_OPENAI_GPT_6_LUNA_DECISIONS_SPEND,
        input_cost=_OPENAI_GPT_6_LUNA_DECISIONS_SPEND,
        output_cost=0.0,
        prompt_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_INPUT_TOKENS,
        completion_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_OUTPUT_TOKENS,
    ),
)


# Above 272k input tokens OpenAI bills the whole request at the long-context column. For decisions
# that column is the `_above_272k_tokens_decisions` fields: 2e-07 for input, cached and cache-write
# tokens alike, output still 0. Mirrors the live 320,162-token call that billed 0.0640324.
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS: Final = 320162
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHED_TOKENS: Final = 100000
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_TOKENS: Final = 10000
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_OUTPUT_TOKENS: Final = 3
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_RATE: Final = cast(
    float,
    COST_MAP["gpt-6-luna"].input_cost_per_token_above_272k_tokens_decisions,
)
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_READ_RATE: Final = cast(
    float,
    COST_MAP["gpt-6-luna"].cache_read_input_token_cost_above_272k_tokens_decisions,
)
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_RATE: Final = cast(
    float,
    COST_MAP["gpt-6-luna"].cache_creation_input_token_cost_above_272k_tokens_decisions,
)
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_SPEND: Final = (
    (
        _OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS
        - _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHED_TOKENS
        - _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_TOKENS
    )
    * _OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_RATE
    + _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHED_TOKENS * _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_READ_RATE
    + _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_TOKENS * _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_RATE
)
_OPENAI_GPT_6_LUNA_DECISIONS_LONG_RESPONSE: Final = JsonResponse(
    content_type="application/json",
    body={
        "model": "gpt-6-luna",
        "answers": [{"type": "predicate", "name": "is_defect", "probability": 0.84}],
        "usage": {
            "input_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS,
            "input_tokens_details": {
                "cached_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHED_TOKENS,
                "cache_write_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_LONG_CACHE_WRITE_TOKENS,
            },
            "output_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_LONG_OUTPUT_TOKENS,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": _OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS
            + _OPENAI_GPT_6_LUNA_DECISIONS_LONG_OUTPUT_TOKENS,
        },
    },
)

OPENAI_GPT_6_LUNA_DECISIONS_LONG_CONTEXT: Final = CostTrackingTestCase(
    name="openai-gpt-6-luna-decisions-above-272k-pricing",
    covers="quota_management.spend_tracking.decisions_costs",
    model="gpt-6-luna",
    endpoint="/v1/decisions",
    deployment=Deployment(model="openai/gpt-6-luna"),
    request={
        "model": "$MODEL",
        "input": "The package arrived broken.",
        "questions": [{"type": "predicate", "name": "is_defect", "instructions": "Is this a defect?"}],
    },
    upstream_body=_OPENAI_GPT_6_LUNA_DECISIONS_UPSTREAM_BODY,
    response=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_RESPONSE,
    expected=ExactExpected(
        spend=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_SPEND,
        input_cost=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_SPEND,
        output_cost=0.0,
        prompt_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS,
        completion_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_OUTPUT_TOKENS,
    ),
)

OPENAI_GPT_6_LUNA_SYSTEMONE_LONG_CONTEXT: Final = CostTrackingTestCase(
    name="openai-gpt-6-luna-systemone-above-272k-pricing",
    covers="quota_management.spend_tracking.decisions_costs",
    model="gpt-6-luna",
    endpoint="/v1/systemone",
    deployment=Deployment(model="openai/gpt-6-luna"),
    request={
        "model": "$MODEL",
        "state": "The package arrived broken.",
        "questions": {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}},
    },
    upstream_body=_OPENAI_GPT_6_LUNA_DECISIONS_UPSTREAM_BODY,
    response=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_RESPONSE,
    expected=ExactExpected(
        spend=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_SPEND,
        input_cost=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_SPEND,
        output_cost=0.0,
        prompt_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_INPUT_TOKENS,
        completion_tokens=_OPENAI_GPT_6_LUNA_DECISIONS_LONG_OUTPUT_TOKENS,
    ),
)


GPT_6_SOL_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-6-sol-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d36c648eb5c2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer d36c648eb5c2",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00858, input_cost=0.004048, output_cost=0.004532, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_STREAM: Final = CostTrackingTestCase(
    name="gpt-6-sol-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b807c011e149 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer b807c011e149"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1840,
                    "completion_tokens": 412,
                    "total_tokens": 2252,
                    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                    "completion_tokens_details": {
                        "reasoning_tokens": 0,
                        "audio_tokens": 0,
                        "accepted_prediction_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.00858, input_cost=0.004048, output_cost=0.004532, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-6-sol-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "42b013573e14 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 42b013573e14",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "flex",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-6-sol-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f4ef2ca58612 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer f4ef2ca58612",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "fast",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01716, input_cost=0.008096, output_cost=0.009064, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_RESPONSES_NATIVE_JSON: Final = CostTrackingTestCase(
    name="gpt-6-sol-responses_native_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1791851574,
            "status": "completed",
            "background": False,
            "billing": {"payer": "developer"},
            "completed_at": 1791851574,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "max_output_tokens": 412,
            "model": "gpt-6-sol",
            "output": [
                {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "annotations": [], "logprobs": [], "text": "scripted response"}
                    ],
                    "phase": "final_answer",
                    "role": "assistant",
                }
            ],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "prompt_cache_key": None,
            "prompt_cache_retention": "24h",
            "reasoning": {"context": "all_turns", "effort": "medium", "mode": "standard", "summary": None},
            "service_tier": "default",
            "store": True,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}, "verbosity": "medium"},
            "tool_choice": "auto",
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 0},
            },
            "tools": [],
            "top_logprobs": 0,
            "top_p": 0.98,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 1840,
                "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 2252,
            },
            "user": None,
            "metadata": {},
        },
    ),
    expected=ExactExpected(
        spend=0.00858, input_cost=0.004048, output_cost=0.004532, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_MESSAGES_BRIDGED_JSON: Final = GPT_6_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-sol-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)

GPT_6_LUNA_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-6-luna-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "694ee3f43b69 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 694ee3f43b69",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00039, input_cost=0.000184, output_cost=0.000206, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_LUNA_STREAM: Final = CostTrackingTestCase(
    name="gpt-6-luna-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f3f11b8d2818 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer f3f11b8d2818"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1840,
                    "completion_tokens": 412,
                    "total_tokens": 2252,
                    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                    "completion_tokens_details": {
                        "reasoning_tokens": 0,
                        "audio_tokens": 0,
                        "accepted_prediction_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.00039, input_cost=0.000184, output_cost=0.000206, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_LUNA_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-6-luna-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "dd297fa791f8 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer dd297fa791f8",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "flex",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.000195, input_cost=0.000092, output_cost=0.000103, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_LUNA_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-6-luna-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c6908010aebc summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer c6908010aebc",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "fast",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00078, input_cost=0.000368, output_cost=0.000412, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_LUNA_RESPONSES_NATIVE_JSON: Final = CostTrackingTestCase(
    name="gpt-6-luna-responses_native_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1791851574,
            "status": "completed",
            "background": False,
            "billing": {"payer": "developer"},
            "completed_at": 1791851574,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "max_output_tokens": 412,
            "model": "gpt-6-luna",
            "output": [
                {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "annotations": [], "logprobs": [], "text": "scripted response"}
                    ],
                    "phase": "final_answer",
                    "role": "assistant",
                }
            ],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "prompt_cache_key": None,
            "prompt_cache_retention": "24h",
            "reasoning": {"context": "all_turns", "effort": "medium", "mode": "standard", "summary": None},
            "service_tier": "default",
            "store": True,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}, "verbosity": "medium"},
            "tool_choice": "auto",
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 0},
            },
            "tools": [],
            "top_logprobs": 0,
            "top_p": 0.98,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 1840,
                "input_tokens_details": {
                    "cache_write_tokens": 0,
                    "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 0},
                    "cached_tokens": 0,
                },
                "output_tokens": 412,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 2252,
            },
            "user": None,
            "metadata": {},
        },
    ),
    expected=ExactExpected(
        spend=0.00039, input_cost=0.000184, output_cost=0.000206, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_ASTRA_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gpt-6-astra-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "682dbc7dce00 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 682dbc7dce00",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0468, input_cost=0.02208, output_cost=0.02472, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_ASTRA_STREAM: Final = CostTrackingTestCase(
    name="gpt-6-astra-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "867507e67c53 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer 867507e67c53"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1840,
                    "completion_tokens": 412,
                    "total_tokens": 2252,
                    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                    "completion_tokens_details": {
                        "reasoning_tokens": 0,
                        "audio_tokens": 0,
                        "accepted_prediction_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0468, input_cost=0.02208, output_cost=0.02472, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_ASTRA_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-6-astra-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "72512aa3c14a summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 72512aa3c14a",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "flex",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0234, input_cost=0.01104, output_cost=0.01236, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_ASTRA_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-6-astra-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "53b84772ae29 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 53b84772ae29",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "fast",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0936, input_cost=0.04416, output_cost=0.04944, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_ASTRA_RESPONSES_NATIVE_JSON: Final = CostTrackingTestCase(
    name="gpt-6-astra-responses_native_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-astra",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1791851574,
            "status": "completed",
            "background": False,
            "billing": {"payer": "developer"},
            "completed_at": 1791851574,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "max_output_tokens": 412,
            "model": "gpt-6-astra",
            "output": [
                {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "annotations": [], "logprobs": [], "text": "scripted response"}
                    ],
                    "phase": "final_answer",
                    "role": "assistant",
                }
            ],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "prompt_cache_key": None,
            "prompt_cache_retention": "24h",
            "reasoning": {"context": "all_turns", "effort": "medium", "mode": "standard", "summary": None},
            "service_tier": "default",
            "store": True,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}, "verbosity": "medium"},
            "tool_choice": "auto",
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 0},
            },
            "tools": [],
            "top_logprobs": 0,
            "top_p": 0.98,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 1840,
                "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 2252,
            },
            "user": None,
            "metadata": {},
        },
    ),
    expected=ExactExpected(
        spend=0.0468, input_cost=0.02208, output_cost=0.02472, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_SOL_STREAM: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "fe2e0078a155 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer fe2e0078a155"}, "finish_reason": None}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791851658,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1840,
                    "completion_tokens": 412,
                    "total_tokens": 2252,
                    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                    "completion_tokens_details": {
                        "reasoning_tokens": 0,
                        "audio_tokens": 0,
                        "accepted_prediction_tokens": 0,
                        "rejected_prediction_tokens": 0,
                    },
                },
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0078, input_cost=0.00368, output_cost=0.00412, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_SOL_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "28201777a291 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "flex",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6.1-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 28201777a291",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "flex",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_SOL_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "27c98f26478e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "service_tier": "priority",
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791851507,
            "model": "gpt-6.1-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 27c98f26478e",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "fast",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_SOL_RESPONSES_NATIVE_JSON: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-responses_native_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-sol",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1791851574,
            "status": "completed",
            "background": False,
            "billing": {"payer": "developer"},
            "completed_at": 1791851574,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "max_output_tokens": 412,
            "model": "gpt-6.1-sol",
            "output": [
                {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "annotations": [], "logprobs": [], "text": "scripted response"}
                    ],
                    "phase": "final_answer",
                    "role": "assistant",
                }
            ],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "prompt_cache_key": None,
            "prompt_cache_retention": "24h",
            "reasoning": {"context": "all_turns", "effort": "medium", "mode": "standard", "summary": None},
            "service_tier": "default",
            "store": True,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}, "verbosity": "medium"},
            "tool_choice": "auto",
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 0,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
                    "total_tokens": 0,
                },
                "web_search": {"num_requests": 0},
            },
            "tools": [],
            "top_logprobs": 0,
            "top_p": 0.98,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 1840,
                "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 2252,
            },
            "user": None,
            "metadata": {},
        },
    ),
    expected=ExactExpected(
        spend=0.0078, input_cost=0.00368, output_cost=0.00412, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-6-sol-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b2ce2f555743 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "reasoning_effort": "none",
        "allowed_openai_params": ["tool_choice", "reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_$REQUEST_ID",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Berlin","days":7,"units":"metric"}',
                                },
                            }
                        ],
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00858, input_cost=0.004048, output_cost=0.004532, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_SOL_REASONING: Final = CostTrackingTestCase(
    name="gpt-6-sol-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "3646649ee64b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 3646649ee64b",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 3480,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.047168, input_cost=0.002728, output_cost=0.04444, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_6_SOL_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-6-sol-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e026eaee0c4e summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "obfuscation": "5A3jk",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer e026eaee0c4e"}, "finish_reason": None}],
                "obfuscation": "Q2x",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "obfuscation": "v37dpurTBq",
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=2.2e-06, output_cost_per_token=1.1e-05)),
)

GPT_6_LUNA_TOOL_CALL: Final = CostTrackingTestCase(
    name="gpt-6-luna-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "29a8fbc85239 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather and a short forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "days": {"type": "integer", "description": "Forecast horizon in days"},
                            "units": {"type": "string", "enum": ["metric", "imperial"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "reasoning_effort": "none",
        "allowed_openai_params": ["tool_choice", "reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_$REQUEST_ID",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Berlin","days":7,"units":"metric"}',
                                },
                            }
                        ],
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00039, input_cost=0.000184, output_cost=0.000206, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_LUNA_REASONING: Final = CostTrackingTestCase(
    name="gpt-6-luna-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "ae40dff71266 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer ae40dff71266",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 3480,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.002144, input_cost=0.000124, output_cost=0.00202, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_6_LUNA_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-6-luna-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-luna",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e8f84b81110b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "obfuscation": "5A3jk",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer e8f84b81110b"}, "finish_reason": None}],
                "obfuscation": "Q2x",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-luna",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "obfuscation": "v37dpurTBq",
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1e-07, output_cost_per_token=5e-07)),
)

GPT_6_ASTRA_REASONING: Final = CostTrackingTestCase(
    name="gpt-6-astra-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "5ff48be12807 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 5ff48be12807",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 3480,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.25728, input_cost=0.01488, output_cost=0.2424, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_6_ASTRA_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-6-astra-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6-astra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8508ebd1992c summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "obfuscation": "5A3jk",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer 8508ebd1992c"}, "finish_reason": None}],
                "obfuscation": "Q2x",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6-astra",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "obfuscation": "v37dpurTBq",
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1.2e-05, output_cost_per_token=6e-05)),
)

GPT_6_1_SOL_REASONING: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6450817d8662 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "reasoning_effort": "medium",
        "allowed_openai_params": ["reasoning_effort"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6.1-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 6450817d8662",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1240,
                "completion_tokens": 4040,
                "total_tokens": 5280,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 3480,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.04288, input_cost=0.00248, output_cost=0.0404, prompt_tokens=1240, completion_tokens=4040
    ),
)

GPT_6_1_SOL_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gpt-6.1-sol-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gpt-6.1-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8b76805f8920 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": True,
        "allowed_openai_params": [],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "", "refusal": None}, "finish_reason": None}
                ],
                "obfuscation": "5A3jk",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {"content": "scripted answer 8b76805f8920"}, "finish_reason": None}],
                "obfuscation": "Q2x",
            },
            {
                "id": "chatcmpl-$REQUEST_ID",
                "object": "chat.completion.chunk",
                "created": 1791855376,
                "model": "gpt-6.1-sol",
                "service_tier": "default",
                "system_fingerprint": None,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "obfuscation": "v37dpurTBq",
            },
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=2e-06, output_cost_per_token=1e-05)),
)

GPT_6_SOL_UPSTREAM_404_ZERO_SPEND: Final = CostTrackingTestCase(
    name="gpt-6-sol-upstream_404_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "scripted upstream failure 404"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "error": {
                "message": "The model `scripted-missing-model` does not exist or you do not have access to it.",
                "type": "invalid_request_error",
                "param": None,
                "code": "model_not_found",
            }
        },
        status=404,
    ),
    expected=FailureExpected(failure=FailureDetails(status=404)),
)

GPT_6_SOL_INPUT_TEXT_ROLLUPS: Final = CostTrackingTestCase(
    name="gpt-6-sol-input_text_rollups",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6-sol",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0a5d8710e0d8 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$UNIQUE_ID",
            "object": "chat.completion",
            "created": 1791855452,
            "model": "gpt-6-sol",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "scripted answer 0a5d8710e0d8",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1840,
                "completion_tokens": 412,
                "total_tokens": 2252,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00858,
        input_cost=0.004048,
        output_cost=0.004532,
        prompt_tokens=1840,
        completion_tokens=412,
        rollups=True,
    ),
)

GPT_6_LUNA_MESSAGES_BRIDGED_JSON: Final = GPT_6_LUNA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-luna-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)

GPT_6_ASTRA_MESSAGES_BRIDGED_JSON: Final = GPT_6_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-astra-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)

GPT_6_1_SOL_MESSAGES_BRIDGED_JSON: Final = GPT_6_1_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.1-sol-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)

GPT_6_SOL_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-sol-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6-sol"),
    }
)

GPT_6_SOL_CHAT_BRIDGED_JSON: Final = GPT_6_SOL_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6-sol-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)

GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_LUNA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-luna-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6-luna"),
    }
)

GPT_6_LUNA_CHAT_BRIDGED_JSON: Final = GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6-luna-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)

GPT_6_ASTRA_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6-astra-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6-astra"),
    }
)

GPT_6_ASTRA_CHAT_BRIDGED_JSON: Final = GPT_6_ASTRA_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6-astra-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)

GPT_6_1_SOL_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_1_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.1-sol-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6.1-sol"),
    }
)

GPT_6_1_SOL_CHAT_BRIDGED_JSON: Final = GPT_6_1_SOL_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6.1-sol-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)

GPT_6_SOL_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_SOL_INPUT_TEXT,
    "gpt-6-sol-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=1.329064, input_cost=1.32, output_cost=0.009064, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_SOL_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_SOL_INPUT_TEXT,
    "gpt-6-sol-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(spend=0.537064, input_cost=0.528, output_cost=0.009064, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_SOL_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_SOL_INPUT_TEXT,
    "gpt-6-sol-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.602932, input_cost=0.5984, output_cost=0.004532, prompt_tokens=272000, completion_tokens=412),
)

GPT_6_SOL_TIERED_FLEX_ABOVE_272K: Final = with_usage(
    GPT_6_SOL_SERVICE_TIER_FLEX,
    "gpt-6-sol-tiered_flex_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.664532, input_cost=0.66, output_cost=0.004532, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_SOL_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_SOL_SERVICE_TIER_PRIORITY,
    "gpt-6-sol-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=2.658128, input_cost=2.64, output_cost=0.018128, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_LUNA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6-luna-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.060412, input_cost=0.06, output_cost=0.000412, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_LUNA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6-luna-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(spend=0.024412, input_cost=0.024, output_cost=0.000412, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_LUNA_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6-luna-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.027406, input_cost=0.0272, output_cost=0.000206, prompt_tokens=272000, completion_tokens=412),
)

GPT_6_LUNA_TIERED_FLEX_ABOVE_272K: Final = with_usage(
    GPT_6_LUNA_SERVICE_TIER_FLEX,
    "gpt-6-luna-tiered_flex_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.030206, input_cost=0.03, output_cost=0.000206, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_LUNA_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    "gpt-6-luna-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.120824, input_cost=0.12, output_cost=0.000824, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_ASTRA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_ASTRA_INPUT_TEXT,
    "gpt-6-astra-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=7.24944, input_cost=7.2, output_cost=0.04944, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_ASTRA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_ASTRA_INPUT_TEXT,
    "gpt-6-astra-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(spend=2.92944, input_cost=2.88, output_cost=0.04944, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_ASTRA_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_ASTRA_INPUT_TEXT,
    "gpt-6-astra-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=3.28872, input_cost=3.264, output_cost=0.02472, prompt_tokens=272000, completion_tokens=412),
)

GPT_6_ASTRA_TIERED_FLEX_ABOVE_272K: Final = with_usage(
    GPT_6_ASTRA_SERVICE_TIER_FLEX,
    "gpt-6-astra-tiered_flex_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=3.62472, input_cost=3.6, output_cost=0.02472, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_ASTRA_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_ASTRA_SERVICE_TIER_PRIORITY,
    "gpt-6-astra-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=14.49888, input_cost=14.4, output_cost=0.09888, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_1_SOL_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_1_SOL_INPUT_TEXT,
    "gpt-6.1-sol-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=1.20824, input_cost=1.2, output_cost=0.00824, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_1_SOL_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_1_SOL_INPUT_TEXT,
    "gpt-6.1-sol-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(spend=0.44824, input_cost=0.44, output_cost=0.00824, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_1_SOL_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_1_SOL_INPUT_TEXT,
    "gpt-6.1-sol-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.54812, input_cost=0.544, output_cost=0.00412, prompt_tokens=272000, completion_tokens=412),
)

GPT_6_1_SOL_TIERED_FLEX_ABOVE_272K: Final = with_usage(
    GPT_6_1_SOL_SERVICE_TIER_FLEX,
    "gpt-6.1-sol-tiered_flex_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=0.60412, input_cost=0.6, output_cost=0.00412, prompt_tokens=300000, completion_tokens=412),
)

GPT_6_1_SOL_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_1_SOL_SERVICE_TIER_PRIORITY,
    "gpt-6.1-sol-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(spend=2.41648, input_cost=2.4, output_cost=0.01648, prompt_tokens=300000, completion_tokens=412),
)

_GPT_6_CACHE_WRITE_USAGE: Final = {
    "prompt_tokens": 12928,
    "completion_tokens": 380,
    "total_tokens": 13308,
    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 12288, "audio_tokens": 0},
    "completion_tokens_details": {
        "reasoning_tokens": 0,
        "audio_tokens": 0,
        "accepted_prediction_tokens": 0,
        "rejected_prediction_tokens": 0,
    },
}

GPT_6_1_SOL_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_1_SOL_CACHE_READ,
    "gpt-6.1-sol-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(spend=0.0358, input_cost=0.032, output_cost=0.0038, prompt_tokens=12928, completion_tokens=380),
)
GPT_6_LUNA_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-luna-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(spend=0.00179, input_cost=0.0016, output_cost=0.00019, prompt_tokens=12928, completion_tokens=380),
)
GPT_6_ASTRA_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_ASTRA_CACHE_READ,
    "gpt-6-astra-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(spend=0.2148, input_cost=0.192, output_cost=0.0228, prompt_tokens=12928, completion_tokens=380),
)

GPT_5_6_TERRA_INPUT_TEXT: Final = GPT_6_LUNA_INPUT_TEXT.model_copy(
    update={
        "name": "gpt-5.6-terra-input_text",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_INPUT_TEXT.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_STREAM: Final = GPT_6_LUNA_STREAM.model_copy(
    update={
        "name": "gpt-5.6-terra-stream",
        "model": "gpt-5.6-terra",
        "response": _stream_for_model(cast(SseResponse, GPT_6_LUNA_STREAM.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_SERVICE_TIER_FLEX: Final = GPT_6_LUNA_SERVICE_TIER_FLEX.model_copy(
    update={
        "name": "gpt-5.6-terra-service_tier_flex",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_SERVICE_TIER_FLEX.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.0056056,
            input_cost=0.002392,
            output_cost=0.0032136,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_SERVICE_TIER_PRIORITY: Final = GPT_6_LUNA_SERVICE_TIER_PRIORITY.model_copy(
    update={
        "name": "gpt-5.6-terra-service_tier_priority",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(
            cast(JsonResponse, GPT_6_LUNA_SERVICE_TIER_PRIORITY.response), "gpt-5.6-terra"
        ),
        "expected": ExactExpected(
            spend=0.0224224,
            input_cost=0.009568,
            output_cost=0.0128544,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_RESPONSES_NATIVE_JSON: Final = GPT_6_LUNA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-5.6-terra-responses_native_json",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(
            cast(JsonResponse, GPT_6_LUNA_RESPONSES_NATIVE_JSON.response), "gpt-5.6-terra"
        ),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-5.6-terra-responses_deployment_json",
        "model": "gpt-5.6-terra",
        "deployment": Deployment(model="openai/responses/gpt-5.6-terra"),
        "response": _response_for_model(
            cast(JsonResponse, GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON.response), "gpt-5.6-terra"
        ),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_CHAT_BRIDGED_JSON: Final = GPT_6_LUNA_CHAT_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-5.6-terra-chat_bridged_json",
        "model": "gpt-5.6-terra",
        "deployment": Deployment(model="openai/responses/gpt-5.6-terra"),
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_CHAT_BRIDGED_JSON.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)
GPT_5_6_TERRA_CACHE_READ: Final = GPT_6_LUNA_CACHE_READ.model_copy(
    update={
        "name": "gpt-5.6-terra-cache_read",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_CACHE_READ.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.01078688,
            input_cost=0.00485888,
            output_cost=0.005928,
            prompt_tokens=12928,
            completion_tokens=380,
        ),
    }
)
GPT_5_6_TERRA_CACHE_WRITE_5M: Final = GPT_6_LUNA_CACHE_WRITE_5M.model_copy(
    update={
        "name": "gpt-5.6-terra-cache_write_5m",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(
            cast(JsonResponse, GPT_6_LUNA_CACHE_WRITE_5M.response), "gpt-5.6-terra"
        ),
        "expected": ExactExpected(
            spend=0.047528,
            input_cost=0.0416,
            output_cost=0.005928,
            prompt_tokens=12928,
            completion_tokens=380,
        ),
    }
)
GPT_5_6_TERRA_REASONING: Final = GPT_6_LUNA_REASONING.model_copy(
    update={
        "name": "gpt-5.6-terra-reasoning",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_REASONING.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.066248,
            input_cost=0.003224,
            output_cost=0.063024,
            prompt_tokens=1240,
            completion_tokens=4040,
        ),
    }
)
GPT_5_6_TERRA_TOOL_CALL: Final = GPT_6_LUNA_TOOL_CALL.model_copy(
    update={
        "name": "gpt-5.6-terra-tool_call",
        "model": "gpt-5.6-terra",
        "response": _response_for_model(cast(JsonResponse, GPT_6_LUNA_TOOL_CALL.response), "gpt-5.6-terra"),
        "expected": ExactExpected(
            spend=0.0112112,
            input_cost=0.004784,
            output_cost=0.0064272,
            prompt_tokens=1840,
            completion_tokens=412,
        ),
    }
)

GPT_5_6_TERRA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_5_6_TERRA_INPUT_TEXT,
    "gpt-5.6-terra-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=1.5696408, input_cost=1.56, output_cost=0.0096408, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_5_6_TERRA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_5_6_TERRA_INPUT_TEXT,
    "gpt-5.6-terra-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(
        spend=0.6336408, input_cost=0.624, output_cost=0.0096408, prompt_tokens=300000, completion_tokens=412
    ),
)


GPT_5_6_SLASH_ALIAS: Final = GPT_5_6_INPUT_TEXT.model_copy(
    update={"name": "gpt-5.6-slash_alias", "alias": "openai/custom/gpt-5.6-$MARKER"}
)

GPT_5_6_SLASH_ALIAS_STREAM: Final = GPT_5_6_STREAM.model_copy(
    update={"name": "gpt-5.6-slash_alias_stream", "alias": "openai/custom/gpt-5.6-$MARKER"}
)

GPT_5_6_RESPONSES_IMAGE_GENERATION_TOOL_TOKENS: Final = CostTrackingTestCase(
    name="gpt-5.6-responses_image_generation_tool_tokens",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-5.6",
    endpoint="/v1/responses",
    request={
        "model": "$MODEL",
        "input": "draw a duck",
        "tools": [{"type": "image_generation", "model": "gpt-image-next", "quality": "low", "size": "1024x1024"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "resp_$REQUEST_ID",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.6",
            "tools": [
                {
                    "type": "image_generation",
                    "background": "auto",
                    "model": "gpt-image-next",
                    "moderation": "auto",
                    "n": 1,
                    "output_compression": 100,
                    "output_format": "png",
                    "quality": "low",
                    "size": "1024x1024",
                }
            ],
            "output": [
                {
                    "type": "image_generation_call",
                    "id": "ig_$REQUEST_ID",
                    "status": "completed",
                    "action": "generate",
                    "background": "opaque",
                    "output_format": "png",
                    "quality": "low",
                    "revised_prompt": "a duck",
                    "size": "1024x1024",
                    "result": "AAAA",
                },
                {
                    "type": "message",
                    "id": "msg_$REQUEST_ID",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "scripted response", "annotations": []}],
                },
            ],
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "total_tokens": 2252,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            "tool_usage": {
                "image_gen": {
                    "input_tokens": 32,
                    "input_tokens_details": {"image_tokens": 0, "text_tokens": 32},
                    "output_tokens": 196,
                    "output_tokens_details": {"image_tokens": 196, "text_tokens": 0},
                    "total_tokens": 228,
                },
                "web_search": {"num_requests": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.01004232,
        input_cost=0.00322,
        output_cost=0.005768,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.00105432,
    ),
)

GPT_6_1_SOL_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_1_SOL_RESPONSES_NATIVE_JSON,
    "gpt-6.1-sol-responses_native_stream",
    "gpt-6.1-sol",
    1,
    include_reasoning=False,
)
GPT_6_LUNA_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    "gpt-6-luna-responses_native_stream",
    "gpt-6-luna",
    45,
    cache_write_ttl_details=True,
)
GPT_6_ASTRA_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_ASTRA_RESPONSES_NATIVE_JSON,
    "gpt-6-astra-responses_native_stream",
    "gpt-6-astra",
    36,
)
GPT_5_6_TERRA_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_5_6_TERRA_RESPONSES_NATIVE_JSON,
    "gpt-5.6-terra-responses_native_stream",
    "gpt-5.6-terra",
    95,
)
GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON: Final = bridge_pairs(
    (GPT_5_6_TERRA_RESPONSES_NATIVE_JSON,), ("/v1/messages",)
)[0].bridged.model_copy(update={"name": "gpt-5.6-terra-messages_bridged_json"})
GPT_6_1_SOL_MESSAGES_BRIDGED_STREAM: Final = GPT_6_1_SOL_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6.1-sol-messages_bridged_stream",
        "request": {**GPT_6_1_SOL_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_1_SOL_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_6_LUNA_MESSAGES_BRIDGED_STREAM: Final = GPT_6_LUNA_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6-luna-messages_bridged_stream",
        "request": {**GPT_6_LUNA_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_LUNA_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_6_ASTRA_MESSAGES_BRIDGED_STREAM: Final = GPT_6_ASTRA_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6-astra-messages_bridged_stream",
        "request": {**GPT_6_ASTRA_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_ASTRA_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_5_6_TERRA_MESSAGES_BRIDGED_STREAM: Final = GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-5.6-terra-messages_bridged_stream",
        "request": {**GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_5_6_TERRA_RESPONSES_NATIVE_STREAM.response,
    }
)


# An OpenAI-compatible gateway that reports what it charged under usage.cost (#47533). The reported total is the bill,
# split across input and output by the ratio of the cost map rates (100 * 1e-6 : 20 * 3e-6), on plain and streamed
# replies alike. A deployment the operator priced keeps the operator's rates on both.
_GATEWAY_REPORTED_USAGE: Final = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.037}
_GATEWAY_REPORTED_EXPECTED: Final = ExactExpected(
    spend=0.037, input_cost=0.023125, output_cost=0.013875, prompt_tokens=100, completion_tokens=20
)
_GATEWAY_OPERATOR_PRICED: Final = Deployment(input_cost_per_token=2e-06, output_cost_per_token=6e-06)
_GATEWAY_CHUNK: Final = {
    "id": "chatcmpl-$REQUEST_ID",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "gateway-reported-cost-fixture",
}

GATEWAY_REPORTED_COST: Final = CostTrackingTestCase(
    name="gateway-reported-cost",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gateway-reported-cost-fixture",
    endpoint="/v1/chat/completions",
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "reported cost"}], "stream": False},
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1,
            "model": "gateway-reported-cost-fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": _GATEWAY_REPORTED_USAGE,
        },
    ),
    expected=_GATEWAY_REPORTED_EXPECTED,
)

GATEWAY_REPORTED_COST_STREAM: Final = CostTrackingTestCase(
    name="gateway-reported-cost-stream",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gateway-reported-cost-fixture",
    endpoint="/v1/chat/completions",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "reported cost"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {**_GATEWAY_CHUNK, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
            {**_GATEWAY_CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**_GATEWAY_CHUNK, "choices": [], "usage": _GATEWAY_REPORTED_USAGE},
            done=True,
        ),
    ),
    expected=_GATEWAY_REPORTED_EXPECTED,
)

GATEWAY_REPORTED_COST_OPERATOR_PRICED: Final = GATEWAY_REPORTED_COST.model_copy(
    update={
        "name": "gateway-reported-cost-operator_priced",
        "deployment": _GATEWAY_OPERATOR_PRICED,
    }
)

GATEWAY_REPORTED_COST_OPERATOR_PRICED_STREAM: Final = GATEWAY_REPORTED_COST_STREAM.model_copy(
    update={
        "name": "gateway-reported-cost-operator_priced-stream",
        "deployment": _GATEWAY_OPERATOR_PRICED,
    }
)

_GATEWAY_RESPONSES_USAGE: Final[Mapping[str, JsonValue]] = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "cost": 0.037}
_GATEWAY_RESPONSES_ITEM: Final[Mapping[str, JsonValue]] = {
    "id": "msg_gateway",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
}
_GATEWAY_RESPONSES_BODY: Final[Mapping[str, JsonValue]] = {
    "id": "resp_$REQUEST_ID",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gateway-reported-cost-fixture",
    "output": [_GATEWAY_RESPONSES_ITEM],
    "usage": _GATEWAY_RESPONSES_USAGE,
}

GATEWAY_REPORTED_COST_RESPONSES: Final = CostTrackingTestCase(
    name="gateway-reported-cost-responses",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gateway-reported-cost-fixture",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "reported cost", "cache": {"no-cache": True}},
    response=JsonResponse(content_type="application/json", body=_GATEWAY_RESPONSES_BODY),
    expected=_GATEWAY_REPORTED_EXPECTED,
)

GATEWAY_REPORTED_COST_RESPONSES_STREAM: Final = GATEWAY_REPORTED_COST_RESPONSES.model_copy(
    update={
        "name": "gateway-reported-cost-responses-stream",
        "request": {**GATEWAY_REPORTED_COST_RESPONSES.request, "stream": True},
        "response": SseResponse(
            content_type="text/event-stream",
            frames=sse_frames(
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**_GATEWAY_RESPONSES_BODY, "status": "in_progress", "output": [], "usage": None},
                },
                {
                    "type": "response.output_text.delta",
                    "sequence_number": 1,
                    "item_id": "msg_gateway",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "ok",
                },
                {"type": "response.completed", "sequence_number": 2, "response": _GATEWAY_RESPONSES_BODY},
            ),
        ),
    }
)

GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED: Final = GATEWAY_REPORTED_COST_RESPONSES.model_copy(
    update={
        "name": "gateway-reported-cost-responses-operator_priced",
        "deployment": _GATEWAY_OPERATOR_PRICED,
    }
)

GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED_STREAM: Final = GATEWAY_REPORTED_COST_RESPONSES_STREAM.model_copy(
    update={
        "name": "gateway-reported-cost-responses-operator_priced-stream",
        "deployment": _GATEWAY_OPERATOR_PRICED,
    }
)


_GATEWAY_ZERO_USAGE: Final = {**_GATEWAY_REPORTED_USAGE, "cost": 0}
_GATEWAY_ZERO_EXPECTED: Final = ExactExpected(
    spend=0.0, input_cost=0.0, output_cost=0.0, prompt_tokens=100, completion_tokens=20
)

GATEWAY_REPORTED_ZERO_OPERATOR_PRICED: Final = GATEWAY_REPORTED_COST_OPERATOR_PRICED.model_copy(
    update={
        "name": "gateway-reported-zero-operator_priced",
        "expected": _GATEWAY_ZERO_EXPECTED,
        "response": JsonResponse(
            content_type="application/json",
            body={**GATEWAY_REPORTED_COST.response.body, "usage": _GATEWAY_ZERO_USAGE},
        ),
    }
)

GATEWAY_REPORTED_ZERO_OPERATOR_PRICED_STREAM: Final = GATEWAY_REPORTED_COST_OPERATOR_PRICED_STREAM.model_copy(
    update={
        "name": "gateway-reported-zero-operator_priced-stream",
        "expected": _GATEWAY_ZERO_EXPECTED,
        "response": SseResponse(
            content_type="text/event-stream",
            frames=sse_frames(
                {**_GATEWAY_CHUNK, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
                {**_GATEWAY_CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**_GATEWAY_CHUNK, "choices": [], "usage": _GATEWAY_ZERO_USAGE},
                done=True,
            ),
        ),
    }
)

_GATEWAY_OPENROUTER_OPERATOR_PRICED: Final = _GATEWAY_OPERATOR_PRICED.model_copy(
    update={"model": "openrouter/vendor/gateway-reported-cost-fixture"}
)
_GATEWAY_OPENROUTER_REPORTED_EXPECTED: Final = _GATEWAY_REPORTED_EXPECTED.model_copy(
    update={"input_cost": 0.0, "output_cost": 0.037}
)

GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED: Final = GATEWAY_REPORTED_COST_OPERATOR_PRICED.model_copy(
    update={
        "name": "gateway-reported-cost-openrouter-operator_priced",
        "deployment": _GATEWAY_OPENROUTER_OPERATOR_PRICED,
        "expected": _GATEWAY_OPENROUTER_REPORTED_EXPECTED,
    }
)

GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED_STREAM: Final = (
    GATEWAY_REPORTED_COST_OPERATOR_PRICED_STREAM.model_copy(
        update={
            "name": "gateway-reported-cost-openrouter-operator_priced-stream",
            "deployment": _GATEWAY_OPENROUTER_OPERATOR_PRICED,
            "expected": _GATEWAY_OPENROUTER_REPORTED_EXPECTED,
        }
    )
)

def _gpt_6_on_model(base: CostTrackingTestCase, model: str, shape: str, expected: ExactExpected) -> CostTrackingTestCase:
    response: Final = (
        _stream_for_model(base.response, model)
        if isinstance(base.response, SseResponse)
        else _response_for_model(cast(JsonResponse, base.response), model)
    )
    return base.model_copy(
        update={"name": f"{model}-{shape}", "model": model, "response": response, "expected": expected}
    )


def _gpt_6_with_real_usage(
    base: CostTrackingTestCase,
    model: str,
    shape: str,
    request: Mapping[str, JsonValue],
    usage: Mapping[str, JsonValue],
    expected: ExactExpected,
) -> CostTrackingTestCase:
    body: Final = {**cast(JsonResponse, base.response).body, "model": model, "usage": dict(usage)}
    return base.model_copy(
        update={
            "name": f"{model}-{shape}",
            "model": model,
            "request": dict(request),
            "response": cast(JsonResponse, base.response).model_copy(update={"body": body}),
            "expected": expected,
        }
    )


def _gpt_6_tool_call_served_by_responses_api(model: str, expected: ExactExpected) -> CostTrackingTestCase:
    body: Final = cast(JsonResponse, GPT_6_LUNA_RESPONSES_NATIVE_JSON.response).body
    function_call: Final[dict[str, JsonValue]] = {
        "type": "function_call",
        "id": "fc_$REQUEST_ID",
        "call_id": "call_$REQUEST_ID",
        "name": "get_weather",
        "arguments": '{"city": "Lisbon"}',
        "status": "completed",
    }
    return GPT_6_LUNA_TOOL_CALL.model_copy(
        update={
            "name": f"{model}-tool_call",
            "model": model,
            "request": {**GPT_6_LUNA_TOOL_CALL.request, "reasoning_effort": "low"},
            "response": JsonResponse(
                content_type="application/json", body={**body, "model": model, "output": [function_call]}
            ),
            "expected": expected,
        }
    )


_GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": "$MODEL",
    "input": f"{_PROVIDER_CACHEABLE_PROMPT} Reply with OK.",
    "prompt_cache_options": {"mode": "implicit", "ttl": "12h"},
    "reasoning": {"effort": "low"},
}
_GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": "$MODEL",
    "input": f"{_PROVIDER_CACHEABLE_PROMPT} Reply with OK.",
    "reasoning": {"effort": "low"},
}
_GPT_6_RESPONSES_WEB_SEARCH_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": "$MODEL",
    "input": "What is the population of Lisbon? Search the web and answer in one line.",
    "tools": [{"type": "web_search", "search_context_size": "medium"}],
    "reasoning": {"effort": "low"},
}

GPT_6_1_TERRA_INPUT_TEXT: Final = _gpt_6_on_model(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6.1-terra",
    "input_text",
    ExactExpected(spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_TERRA_STREAM: Final = _gpt_6_on_model(
    GPT_6_LUNA_STREAM,
    "gpt-6.1-terra",
    "stream",
    ExactExpected(spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_TERRA_REASONING: Final = _gpt_6_on_model(
    GPT_6_LUNA_REASONING,
    "gpt-6.1-terra",
    "reasoning",
    ExactExpected(spend=0.0220832, input_cost=0.0012772, output_cost=0.020806, prompt_tokens=1240, completion_tokens=4040),
)
GPT_6_1_TERRA_TOOL_CALL: Final = _gpt_6_on_model(
    GPT_6_LUNA_TOOL_CALL,
    "gpt-6.1-terra",
    "tool_call",
    ExactExpected(spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_TERRA_SERVICE_TIER_FLEX: Final = _gpt_6_on_model(
    GPT_6_LUNA_SERVICE_TIER_FLEX,
    "gpt-6.1-terra",
    "service_tier_flex",
    ExactExpected(spend=0.0020085, input_cost=0.0009476, output_cost=0.0010609, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_TERRA_SERVICE_TIER_PRIORITY: Final = _gpt_6_on_model(
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    "gpt-6.1-terra",
    "service_tier_priority",
    ExactExpected(spend=0.008034, input_cost=0.0037904, output_cost=0.0042436, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_TERRA_RESPONSES_NATIVE_JSON: Final = _gpt_6_on_model(
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    "gpt-6.1-terra",
    "responses_native_json",
    ExactExpected(spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_ASTRA_TOOL_CALL: Final = _gpt_6_tool_call_served_by_responses_api(
    "gpt-6-astra",
    ExactExpected(spend=0.0468, input_cost=0.02208, output_cost=0.02472, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_1_SOL_TOOL_CALL: Final = _gpt_6_tool_call_served_by_responses_api(
    "gpt-6.1-sol",
    ExactExpected(spend=0.0078, input_cost=0.00368, output_cost=0.00412, prompt_tokens=1840, completion_tokens=412),
)
GPT_6_LUNA_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-luna",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3334, "completion_tokens": 4, "total_tokens": 3338, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3331, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.000418675, input_cost=0.000416675, output_cost=2e-06, prompt_tokens=3334, completion_tokens=4, cache_creation_cost=0.000416375),
)
GPT_6_LUNA_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-luna",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3334, "completion_tokens": 4, "total_tokens": 3338, "prompt_tokens_details": {"cached_tokens": 3331, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=3.561e-05, input_cost=3.361e-05, output_cost=2e-06, prompt_tokens=3334, completion_tokens=4, cache_read_cost=3.331e-05),
)
GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-luna",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3334, "input_tokens_details": {"cache_write_tokens": 3331, "cache_write_tokens_details": {"ttl_12h_tokens": 3331, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3339},
    ExactExpected(spend=0.00083555, input_cost=0.00083305, output_cost=2.5e-06, prompt_tokens=3334, completion_tokens=5, cache_creation_cost=0.00083275),
)
GPT_6_LUNA_RESPONSES_WEB_SEARCH_MEDIUM: Final = _gpt_6_with_real_usage(
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    "gpt-6-luna",
    "responses_web_search_medium",
    _GPT_6_RESPONSES_WEB_SEARCH_REQUEST,
    {"input_tokens": 8636, "input_tokens_details": {"cache_write_tokens": 20, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 20}, "cached_tokens": 4435}, "output_tokens": 81, "output_tokens_details": {"reasoning_tokens": 43}, "total_tokens": 8717},
    ExactExpected(spend=0.01050545, input_cost=0.00046495, output_cost=4.05e-05, prompt_tokens=8636, completion_tokens=81, tool_usage_cost=0.01, cache_read_cost=4.435e-05, cache_creation_cost=2.5e-06),
)
GPT_6_SOL_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-sol",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3336, "completion_tokens": 4, "total_tokens": 3340, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3333, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.00921635, input_cost=0.00917235, output_cost=4.4e-05, prompt_tokens=3336, completion_tokens=4, cache_creation_cost=0.00916575),
)
GPT_6_SOL_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-sol",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3336, "completion_tokens": 4, "total_tokens": 3340, "prompt_tokens_details": {"cached_tokens": 3333, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.00078386, input_cost=0.00073986, output_cost=4.4e-05, prompt_tokens=3336, completion_tokens=4, cache_read_cost=0.00073326),
)
GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-sol",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3332, "input_tokens_details": {"cache_write_tokens": 3329, "cache_write_tokens_details": {"ttl_12h_tokens": 3329, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 6, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3338},
    ExactExpected(spend=0.0183821, input_cost=0.0183161, output_cost=6.6e-05, prompt_tokens=3332, completion_tokens=6, cache_creation_cost=0.0183095),
)
GPT_6_SOL_RESPONSES_WEB_SEARCH_MEDIUM: Final = _gpt_6_with_real_usage(
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    "gpt-6-sol",
    "responses_web_search_medium",
    _GPT_6_RESPONSES_WEB_SEARCH_REQUEST,
    {"input_tokens": 8763, "input_tokens_details": {"cache_write_tokens": 4455, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 4455}, "cached_tokens": 0}, "output_tokens": 94, "output_tokens_details": {"reasoning_tokens": 52}, "total_tokens": 8857},
    ExactExpected(spend=0.03276285, input_cost=0.02172885, output_cost=0.001034, prompt_tokens=8763, completion_tokens=94, tool_usage_cost=0.01, cache_creation_cost=0.01225125),
)
GPT_6_ASTRA_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-astra",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3330, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.050226, input_cost=0.049986, output_cost=0.00024, prompt_tokens=3333, completion_tokens=4, cache_creation_cost=0.04995),
)
GPT_6_ASTRA_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6-astra",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 3330, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.004272, input_cost=0.004032, output_cost=0.00024, prompt_tokens=3333, completion_tokens=4, cache_read_cost=0.003996),
)
GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-astra",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3329, "input_tokens_details": {"cache_write_tokens": 3326, "cache_write_tokens_details": {"ttl_12h_tokens": 3326, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3334},
    ExactExpected(spend=0.100116, input_cost=0.099816, output_cost=0.0003, prompt_tokens=3329, completion_tokens=5, cache_creation_cost=0.09978),
)
GPT_6_ASTRA_RESPONSES_WEB_SEARCH_MEDIUM: Final = _gpt_6_with_real_usage(
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    "gpt-6-astra",
    "responses_web_search_medium",
    _GPT_6_RESPONSES_WEB_SEARCH_REQUEST,
    {"input_tokens": 8580, "input_tokens_details": {"cache_write_tokens": 4455, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 4455}, "cached_tokens": 0}, "output_tokens": 81, "output_tokens_details": {"reasoning_tokens": 38}, "total_tokens": 8661},
    ExactExpected(spend=0.131185, input_cost=0.116325, output_cost=0.00486, prompt_tokens=8580, completion_tokens=81, tool_usage_cost=0.01, cache_creation_cost=0.066825),
)
GPT_6_1_SOL_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.1-sol",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3330, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.008371, input_cost=0.008331, output_cost=4e-05, prompt_tokens=3333, completion_tokens=4, cache_creation_cost=0.008325),
)
GPT_6_1_SOL_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.1-sol",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 3330, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.000379, input_cost=0.000339, output_cost=4e-05, prompt_tokens=3333, completion_tokens=4, cache_read_cost=0.000333),
)
GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.1-sol",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3328, "input_tokens_details": {"cache_write_tokens": 3325, "cache_write_tokens_details": {"ttl_12h_tokens": 3325, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3333},
    ExactExpected(spend=0.016681, input_cost=0.016631, output_cost=5e-05, prompt_tokens=3328, completion_tokens=5, cache_creation_cost=0.016625),
)
GPT_6_1_SOL_RESPONSES_WEB_SEARCH_MEDIUM: Final = _gpt_6_with_real_usage(
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    "gpt-6.1-sol",
    "responses_web_search_medium",
    _GPT_6_RESPONSES_WEB_SEARCH_REQUEST,
    {"input_tokens": 8617, "input_tokens_details": {"cache_write_tokens": 4455, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 4455}, "cached_tokens": 0}, "output_tokens": 83, "output_tokens_details": {"reasoning_tokens": 38}, "total_tokens": 8700},
    ExactExpected(spend=0.0302915, input_cost=0.0194615, output_cost=0.00083, prompt_tokens=8617, completion_tokens=83, tool_usage_cost=0.01, cache_creation_cost=0.0111375),
)
GPT_6_1_TERRA_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.1-terra",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3330, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.004311065, input_cost=0.004290465, output_cost=2.06e-05, prompt_tokens=3333, completion_tokens=4, cache_creation_cost=0.004287375),
)
GPT_6_1_TERRA_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.1-terra",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3333, "completion_tokens": 4, "total_tokens": 3337, "prompt_tokens_details": {"cached_tokens": 3330, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(spend=0.000195185, input_cost=0.000174585, output_cost=2.06e-05, prompt_tokens=3333, completion_tokens=4, cache_read_cost=0.000171495),
)
GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.1-terra",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3332, "input_tokens_details": {"cache_write_tokens": 3329, "cache_write_tokens_details": {"ttl_12h_tokens": 3329, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3337},
    ExactExpected(spend=0.008601015, input_cost=0.008575265, output_cost=2.575e-05, prompt_tokens=3332, completion_tokens=5, cache_creation_cost=0.008572175),
)
GPT_6_1_TERRA_RESPONSES_WEB_SEARCH_MEDIUM: Final = _gpt_6_with_real_usage(
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    "gpt-6.1-terra",
    "responses_web_search_medium",
    _GPT_6_RESPONSES_WEB_SEARCH_REQUEST,
    {"input_tokens": 8657, "input_tokens_details": {"cache_write_tokens": 4455, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 4455}, "cached_tokens": 0}, "output_tokens": 77, "output_tokens_details": {"reasoning_tokens": 36}, "total_tokens": 8734},
    ExactExpected(spend=0.0204604225, input_cost=0.0100638725, output_cost=0.00039655, prompt_tokens=8657, completion_tokens=77, tool_usage_cost=0.01, cache_creation_cost=0.0057358125),
)
GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-luna",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3329, "input_tokens_details": {"cache_write_tokens": 3326, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3326}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3334},
    ExactExpected(spend=0.00041855, input_cost=0.00041605, output_cost=2.5e-06, prompt_tokens=3329, completion_tokens=5, cache_creation_cost=0.00041575),
)
GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-sol",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3328, "input_tokens_details": {"cache_write_tokens": 3325, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3325}, "cached_tokens": 0}, "output_tokens": 6, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3334},
    ExactExpected(spend=0.00921635, input_cost=0.00915035, output_cost=6.6e-05, prompt_tokens=3328, completion_tokens=6, cache_creation_cost=0.00914375),
)
GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6-astra",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3327, "input_tokens_details": {"cache_write_tokens": 3324, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3324}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3332},
    ExactExpected(spend=0.050196, input_cost=0.049896, output_cost=0.0003, prompt_tokens=3327, completion_tokens=5, cache_creation_cost=0.04986),
)
GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.1-sol",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3329, "input_tokens_details": {"cache_write_tokens": 3326, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3326}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3334},
    ExactExpected(spend=0.008371, input_cost=0.008321, output_cost=5e-05, prompt_tokens=3329, completion_tokens=5, cache_creation_cost=0.008315),
)
GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.1-terra",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3329, "input_tokens_details": {"cache_write_tokens": 3326, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3326}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3334},
    ExactExpected(spend=0.004311065, input_cost=0.004285315, output_cost=2.575e-05, prompt_tokens=3329, completion_tokens=5, cache_creation_cost=0.004282225),
)
TEXT_EMBEDDING_3_LARGE_DIMENSIONS: Final = CostTrackingTestCase(
    name="text-embedding-3-large-dimensions",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-3-large",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": "price this embedding request", "dimensions": 256},
    response=JsonResponse(
        content_type="application/json",
        body={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [-0.060546875, -0.0176849365234375], "index": 0}],
            "model": "text-embedding-3-large",
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
        },
    ),
    expected=ExactExpected(spend=5.2e-07, input_cost=5.2e-07, output_cost=0.0, prompt_tokens=4, completion_tokens=0),
)

def _gpt_image_2_6_sunburst_body(usage: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "created": 1794891118,
        "background": "opaque",
        "data": [{"b64_json": "AA=="}],
        "output_format": "png",
        "quality": "low",
        "size": "1024x1024",
        "usage": dict(usage),
    }


GPT_IMAGE_2_6_SUNBURST_IMAGES_LOW: Final = CostTrackingTestCase(
    name="gpt-image-2.6-sunburst-images-low",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-image-2.6-sunburst",
    endpoint="/v1/images/generations",
    deployment=Deployment(model="openai/gpt-image-2.6-sunburst"),
    request={"prompt": "a plain red square", "size": "1024x1024", "quality": "low", "n": 1},
    response=JsonResponse(
        content_type="application/json",
        body=_gpt_image_2_6_sunburst_body(
            {
                "input_tokens": 10,
                "input_tokens_details": {"image_tokens": 0, "text_tokens": 10},
                "output_tokens": 824,
                "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
                "total_tokens": 834,
            }
        ),
    ),
    expected=ExactExpected(
        spend=0.0247702,
        input_cost=5.02e-05,
        output_cost=0.02472,
        prompt_tokens=10,
        completion_tokens=824,
        breakdown_persisted=False,
    ),
)
GPT_IMAGE_2_6_SUNBURST_IMAGES_EDIT: Final = CostTrackingTestCase(
    name="gpt-image-2.6-sunburst-images-edit",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-image-2.6-sunburst",
    endpoint="/v1/images/edits",
    deployment=Deployment(model="openai/gpt-image-2.6-sunburst"),
    upload=PngUpload(kind="png"),
    request={"prompt": "make the square blue", "size": "1024x1024", "quality": "low", "n": 1},
    response=JsonResponse(
        content_type="application/json",
        body=_gpt_image_2_6_sunburst_body(
            {
                "input_tokens": 1044,
                "input_tokens_details": {"image_tokens": 1024, "text_tokens": 20},
                "output_tokens": 824,
                "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
                "total_tokens": 1868,
            }
        ),
    ),
    expected=ExactExpected(
        spend=0.0330124,
        input_cost=0.0082924,
        output_cost=0.02472,
        prompt_tokens=1044,
        completion_tokens=824,
        breakdown_persisted=False,
    ),
)
GPT_4O_TRANSCRIBE_TRANSCRIPTIONS_TOKENS: Final = CostTrackingTestCase(
    name="gpt-4o-transcribe-transcriptions-tokens",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-4o-transcribe",
    endpoint="/v1/audio/transcriptions",
    upload=WavUpload(kind="wav", seconds=3.0),
    request={"response_format": "json"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "text": "The pricing harness says hello.",
            "usage": {
                "type": "tokens",
                "total_tokens": 38,
                "input_tokens": 30,
                "input_token_details": {"text_tokens": 0, "audio_tokens": 30},
                "output_tokens": 8,
            },
        },
    ),
    expected=ExactExpected(spend=0.00026, input_cost=0.00018, output_cost=8e-05, prompt_tokens=30, completion_tokens=8),
)
GPT_4O_MINI_TTS_SPEECH: Final = CostTrackingTestCase(
    name="gpt-4o-mini-tts-speech",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-4o-mini-tts",
    endpoint="/v1/audio/speech",
    request={"input": "The pricing harness says hello.", "voice": "alloy", "response_format": "mp3"},
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'data: {"type":"speech.audio.delta","audio":"c2NyaXB0ZWQgYXVkaW8="}',
            'data: {"type":"speech.audio.done","usage":{"input_tokens":6,"output_tokens":50,"total_tokens":56}}',
            "data: [DONE]",
        ),
    ),
    expected=ExactExpected(
        spend=0.00060366, input_cost=3.66e-06, output_cost=0.0006, prompt_tokens=6, completion_tokens=50
    ),
)

GPT_6_1_TERRA_RESPONSES_NATIVE_STREAM: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-responses_native_stream",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    endpoint="/v1/responses",
    request={"model": "$MODEL", "input": "responses native fixture", "stream": True},
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            "event: response.created\n"
            "data: "
            '{"type":"response.created","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1793550482,"status":"in_progress","access_programs":{"cyber":"standard"},"background":false,"completed_at":null,"error":null,"frequency_penalty":0.0,"incomplete_details":null,"instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"gpt-6.1-terra","moderation":null,"output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"prompt_cache_retention":"24h","reasoning":{"context":"all_turns","effort":"medium","mode":"standard","summary":null},"safety_identifier":null,"service_tier":"auto","store":true,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tool_usage":{"image_gen":{"input_tokens":0,"input_tokens_details":{"image_tokens":0,"text_tokens":0},"output_tokens":0,"output_tokens_details":{"image_tokens":0,"text_tokens":0},"total_tokens":0},"web_search":{"num_requests":0}},"tools":[],"top_logprobs":0,"top_p":0.98,"truncation":"disabled","usage":null,"user":null,"metadata":{}},"sequence_number":0}',
            "event: response.in_progress\n"
            "data: "
            '{"type":"response.in_progress","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1793550482,"status":"in_progress","access_programs":{"cyber":"standard"},"background":false,"completed_at":null,"error":null,"frequency_penalty":0.0,"incomplete_details":null,"instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"gpt-6.1-terra","moderation":null,"output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"prompt_cache_retention":"24h","reasoning":{"context":"all_turns","effort":"medium","mode":"standard","summary":null},"safety_identifier":null,"service_tier":"auto","store":true,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tool_usage":{"image_gen":{"input_tokens":0,"input_tokens_details":{"image_tokens":0,"text_tokens":0},"output_tokens":0,"output_tokens_details":{"image_tokens":0,"text_tokens":0},"total_tokens":0},"web_search":{"num_requests":0}},"tools":[],"top_logprobs":0,"top_p":0.98,"truncation":"disabled","usage":null,"user":null,"metadata":{}},"sequence_number":1}',
            "event: response.output_item.added\n"
            "data: "
            '{"type":"response.output_item.added","item":{"id":"rs_$REQUEST_ID","type":"reasoning","content":[],"encrypted_content":"gAAAAABq52iT_lK9OyCJUuDXlzdJ3FX1QD01svdydIIJBHfWCL4eWlT26dAxoavxpPSzcTXNUZtcdR7EzrVqR0IyhCd-kPJJ9FdF_pomv_LUSaQf3Xal2znb3ByAz642c8jmew8nkfNiqHsgclkggndAbe13DZt_jmEb07JtnhKFEsu7qbQA4lVksJOe9ovwGqC5fKxYs2OSQz-hDrFkBPKZbtCNgRNixPq7D79_v9_azyHfVxK7MvpqvIBfiObNtZwBhLlL4HXKnA__BHGjAVYveH4RDKKTvHCcfObqw0RE00I9IMe3AE5LjkdwiUAXPVJe9IbinfcLeXWAXMOAbJCSF4k-OWBYtmbpaibyCZQZN6Yh_BubpFnJtsGiQVdZMtlyx4HuxvLAetIo9ppz7UEPLe0teaPWaxHUqMOpERl1ZcQJFmQEghxMPM2rk5sBBFgBr3tlQUmpxJEYT9A3N5WK9izrs9khZc9fazDDZrrSJ2wJdo5Yo0oXbJV3it2a_7UlfNNfLe_GHal4GSor5C_iki1dLhCkHLZAFdv-MgHeUXd9BTaH7Uc-yyCcN_LUpCS30QRVLOPZB86sr6ximq6nHasYknhDv4e52kHyGIgFMlFZxumypFe4JMVNBpHHBdNBpsdeD_Z1EPO8kpn7RNF6qch0KO2LDkNkSbW-NU5-OUXEosDW5wb84DF-1kctFpUfTwtI_vk0KwINbVcRLh0vHgNPwXEIUKPHKi4SU_tKyXc2m9DCirhhCjcdbRgAI2cEezxlLoE3qqrUg1VK1RxhEDcb7djiec4uZ9W8yZhLQURx9QnK5NXH_59MiNZpS54EbmiVYLkh19EQ1Widqm8eMz1xgv7Lyox-faHsUeESUbIb3BowijB_w3inKxzBbIipc0IdbRq2OSqbfLDEXn9ffcdIpjmpKcctgw0zjkIxU7_LuL3o2EM--iSgXPHN8v54EBpTpGrOKqKhJhleKkeAFwX_XR5lzGuwr78xf4H_h-ERbEoypFTI6e9r8Brrbkd3Ai4kjDy5lrZ6wh5LMpCpOuoFBu6DCl2GQtcSmimdKkx1QpjKAVwpx6OdlOAUr_Uf17XXvhQe_BACsL6F5l3dYFHwZ7-IPnhvXGvW3-EaeD35x9TaZQ-d3DRKHlvKBgtZ6c7wgk969UOB1cxLvd975MGZsuZbg2CjSqfD12U3rW35gnDDW7j2lBrUYuOKTF1bf2nO5ocl","summary":[]},"output_index":0,"sequence_number":2}',
            "event: response.output_item.done\n"
            "data: "
            '{"type":"response.output_item.done","item":{"id":"rs_$REQUEST_ID","type":"reasoning","content":[],"encrypted_content":"gAAAAABq52iUqG8tEb_xF36BEfJWBH58SYtrRaBLB3-SJOeRPsdWLdX9L98t_9G6f9D11g6oIqiUS93TVazEp8z4jT1KZYIZb26G_i5LC_Xl72OqnIMDW2JoOopESrZ_ozSnTf9T6GANMZHhaUfQyx8mmUm3phdC1xYtFC_RKsXiNjDUL_7Tm6XE2SCgLICljezY17L94CNpuL0zrhQPoFOjdXeo4mCsKiBn4SAzC4-Y1qbM7KZOlCZSDxg-Dj5GEco1r2qzdq04RhvfVwDgHgvz4SXWLoDEfl4DkARGzkEflQAzjb7Ob_bB7vIjmEtaiI8fpAutCFTrDHSIuhmCuQVZMFaY-Hs6cuZ7TnFJlwEZV0Uz1mdD1-Z0E7UAZ9_H4uVsVTq256GHDl-Y6aaRhw0gqNzGgVkc-0TiGoOHA1kvHnTL4lkauEVK7HuTCcwc5k1GjPldyqoxOgvYJ4Bhf-Rbc-D3rueq9bTc2DB9zarCThtPfBydh0HxYr0ouh4iSdZVkU4Jnt_v7e6AM9uJ3Ycgio-BRXj4G6XL03kr5EqWsJ6uLW1pVWcFbegx4lBxIO0nkp0op0OYS-M3O9KUKry_-JpIrl0i-PVJvMTQunAFbmDzG8iPag7TQ2R5gUw56RLPFLGtTNzTVcrk4L-JxrSf5PWR94qwi2sag43lGiM-S0Karaa1W4hmyXcTuCeKRm0oaEDcMYmub0AG0JEzwj-AMYJ3UlgKywkBOSPhm_q-IKN94bvqiGoqwQJ4otj8AildzeMXCl60R_o0mbC6Wt-mhbw36e4O3TCt26iw2I2vR6Z9iWHck1jOq6Bt7WiwNdsJLZxGhSG3j3fvaKYMUSak29o7DpNytkBI9ZJmRDIVEqaefGetMJndEqvHsfZVfMYcV07YJjyy2YoLdGAc24p0YAl4UAOV5Yd9KNpbk_NB3TPlNQS75rgMUC8lLbNWhGSrZrQu1b3MSAZHSlzLhgo1RUk3bntG1tRBHdgkGhsXi9bkwuX7ffuzh1GSZ-fY71NvwtVbNqUfFwwWMB--_w9_G6qf9GFzVssRsYEJ_fVhz2paLLsmltaWAKXte5FM9ThfTsXJ-9YYQY0Xkcm0xcnXhSUobJcx0RQnJZSzbOEa985wgZ-9kMntbgS6W0dYxDwksArG-aOeoJXP99YNJKKCVmTwMmSrqEChhXefM_mtFRRUJuYoB8wbh-Dv2fs-XjM__E2DQ0r6bcNtrsnNNZiKwDhoPY-6fn2ygn0dTDepfoxjQ3u9RMbiRo5KORN39h0MmaA8oATrG9MLLKxlcc4mK_VIsokt6YOoKdew7I4aO7uGfxf6S8grunxuRsCHAJy0RlQAWzd2xS7Jt1A8uuZx5CVb_mixDaJqhryePU93EM39rIlDzv1DrYDO_y35QBdNSY8ZeaSCFu2dXvl-OgGCrzyj--7aATJP9pVY3joUhL9bg5aaLvPRTFBilSqkfu0uTE3x-RDcckVn8tjCabG6sX25hf1HcYmSNI7z6yLHnQWtYmIrR5pRjti2Mm069ezFHVuMkPZq7OlO6zo-ZWRMR1k5-cNcB0K_542rNST-mu87Qxv1gBMoAsN7RH-pQRD7yX--fdPfudQiIADessceNMtHpgK3oqVN4G3wCbkdE-z5UYBmAWschMjymShjR5Y5p9VmFe92_xW_D68O_Arj3mqTEl024Byf7MIiJVR3Ks49aPtfc2_-fDeKfwvu5nL-JiOPMeve8HAFI-k--5a5sp_Br3K0yzE5TfcVi2mAdMN18AGMvHk6u9fj0GI2DxlCPcI3hhRwBK2pVOZBRShzecHdYLgj8Bu2WT4zLiJMEXbqQQ_0MZS6C0cmnkSjjgvrZu7V5j0n7ivOOSKkMVKcC57pcqrwWCOLWSbeIakPFDCf5JeGnXQgaueI2wElpnalKn8J4g7Xf-q9rmW7Kxcw03hTabY-QlQC3QPLF7F3XsHadqecRZEb2-qVqksGW1nyVaDgwojdj6qCoGTHwls3vmYFnTwPwWnYgkEzQfyRefmCOkeUUat_kkXtcGmwmqbTwc-XTLHTbcPjy8WUAQc2gvctGhavLAotLT-G9vt4_0wbPgd297k5D9rRIF3z0kjOT1rEJRbDiEuCwsXQYT1WQEEFayko3XOy0wWzGDqvk7LFU4jZUaemP6TK2QfY50D4wwfoBCOhfZzfPqW8YcCLRTPiFQAu3ch-c90UdQqGgDf1v6uUP7-7_QkCugHq83eeL3JHAGGd4DcUZv_PlSF5EFpaHvE60iIOBIaC-lBqOs_5BWWhS0o=","summary":[]},"output_index":0,"sequence_number":3}',
            "event: response.output_item.added\n"
            "data: "
            '{"type":"response.output_item.added","item":{"id":"msg_$REQUEST_ID","type":"message","status":"in_progress","content":[],"phase":"final_answer","role":"assistant"},"output_index":1,"sequence_number":4}',
            "event: response.content_part.added\n"
            "data: "
            '{"type":"response.content_part.added","content_index":0,"item_id":"msg_$REQUEST_ID","output_index":1,"part":{"type":"output_text","annotations":[],"logprobs":[],"text":"scripted '
            'response"},"sequence_number":5}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"BNlrxoKanmvoh","output_index":1,"sequence_number":6}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"d6wAn19psL70","output_index":1,"sequence_number":7}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"jMGY8bec","output_index":1,"sequence_number":8}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"HmpVCzj8PFzc","output_index":1,"sequence_number":9}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"9Vjs4mK0JawGR1","output_index":1,"sequence_number":10}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"HqaRQ2JEQ","output_index":1,"sequence_number":11}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"gdho1n5Vt","output_index":1,"sequence_number":12}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"K87IZj","output_index":1,"sequence_number":13}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"x5JBl1t1t7fr","output_index":1,"sequence_number":14}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"gjt97uyl","output_index":1,"sequence_number":15}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"q1LP8GolRM9Pfk7","output_index":1,"sequence_number":16}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"TYZMPgoiJYwGJ","output_index":1,"sequence_number":17}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"I3Gw9kr6Cq7g8","output_index":1,"sequence_number":18}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"Zz0A6WnHpDAVPnP","output_index":1,"sequence_number":19}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"5LEGsKITSF","output_index":1,"sequence_number":20}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"Nr6ahaM","output_index":1,"sequence_number":21}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"hEetz35s15FDz","output_index":1,"sequence_number":22}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"O5kMNPuVTYr","output_index":1,"sequence_number":23}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"HHChpZ","output_index":1,"sequence_number":24}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"aYh85gozY4Zp","output_index":1,"sequence_number":25}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"gQG8S0pMKCom","output_index":1,"sequence_number":26}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"jqOoYUeCiN","output_index":1,"sequence_number":27}',
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","content_index":0,"delta":"scripted '
            'response","item_id":"msg_$REQUEST_ID","logprobs":[],"obfuscation":"FLNhK86Yqg2gYgq","output_index":1,"sequence_number":28}',
            "event: response.output_text.done\n"
            "data: "
            '{"type":"response.output_text.done","content_index":0,"item_id":"msg_$REQUEST_ID","logprobs":[],"output_index":1,"sequence_number":29,"text":"scripted '
            'response"}',
            "event: response.content_part.done\n"
            "data: "
            '{"type":"response.content_part.done","content_index":0,"item_id":"msg_$REQUEST_ID","output_index":1,"part":{"type":"output_text","annotations":[],"logprobs":[],"text":"scripted '
            'response"},"sequence_number":30}',
            "event: response.output_item.done\n"
            "data: "
            '{"type":"response.output_item.done","item":{"id":"msg_$REQUEST_ID","type":"message","status":"completed","content":[{"type":"output_text","annotations":[],"logprobs":[],"text":"scripted '
            'response"}],"phase":"final_answer","role":"assistant"},"output_index":1,"sequence_number":31}',
            "event: response.completed\n"
            "data: "
            '{"type":"response.completed","response":{"id":"resp_$REQUEST_ID","object":"response","created_at":1793550482,"status":"completed","access_programs":{"cyber":"standard"},"background":false,"completed_at":1793550484,"error":null,"frequency_penalty":0.0,"incomplete_details":null,"instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"gpt-6.1-terra","moderation":null,"output":[{"id":"rs_$REQUEST_ID","type":"reasoning","content":[],"encrypted_content":"gAAAAABq52iUDgldbCdlDfQqIlheMaTv1sfoxtG261Dz8GrQlERV2ayPHJ69kxZNRAN1bCj6d-W2ssHd962G1wjgtm-8BLs8RZluhpSxA-JaIERag4nuIzMeMAZWJGNCaXSHKsqO9hZl50GLt0EfC_VUD2KvZov4FN-uG31ydbOVojI5SspKq-iRh4HQ0cJPq67gQ47gep8zg2xUToLoQdm1sy4N_CnR0JJ-qKsHo19Mwi07y3ZYBJOm3bBGVRwjkqkkC85oP7xkWHU_CmHVYnOCLvtXfej8VEpHQ2kUJj6ZWSh7VfMCKynvj1vnZb2aVJ-IngO8qVpKjFx_hatfJH2HVOiu0Tg5pXZZkcihdR_nTBX_qFVvFuyxvFtafg45R8kL9nWfBNmM59yVuTz4rv2PTyAc2rKe59L_yBO_s9GJ8ENywKZICvB1tbbCIzBLgA7ovBhfnQPxY1VedCO2geHKwFlEcU2ePNzg58C-I9C3qG6ywU50-gbEiy4ECLayaOIVyjJbjwjcu8HLmmko_UKqhNOZ_PvQyt3Gg4QLeY2nTatNL71iPj3DobKSQq_gi2n7oJ0wN7asqPMWfec5EPq7lQxDlwpUas28Yu0Lpf_uEgLJn-VHPeVAw3vpeRblKdC_df6Y6v8jY5H9Htg0bV1qvg1Ow_hnHVHvB4QZyf46hU89lAwYiOPzofrUd_rUO3EHRZ_4Bu4gulI0LySulXbBSM98PXLwN8Ml-lVPqpJ2FZ6gRQtgZyTGmFk_DOdGdUz-1vwR61zYolDajZu6y7Y9Xlg8JydYBAOZN2Clf8BKbZ-5O13W5ks9UyNHIe7AUnYjIuu8a38T5zof1W1nRFDfrJFYiu5ul_zcNyIWF6v5fEAKIbnNYSXdTWwVZEBEkz3dHdZoJ_AEJIIUTzd5GN-JlBijdiwarOFqgGtOpNHr89MC1pSEOK9AucKWsOsYZxRTnSVYHGxWn9tgDLG733Skm7-rodmYstnys9SDHjJcUWtBImSmttFDq0xtnuTvCpV9AfoHCEoktmr-zbzn2f2goIyb8SvChNkzAAGHkkOIa-5_JWD2u7nCBgEYhv16brPKIJzHEfR6UNUUyuZ2hgsHro9mGIEaf7ymM9_SgKkzkJuNk17Xt9JA5bZWYH455SDauQIlUgjOaI_dN2A3DdaW-1-EL2BeRQ2gVinJQctt6gH21S2WATqFDIC5gttMPL2pJi1hR5Fu_g9fz0r4aV-mkeLjsBhOddVbfttFeOtWeVdc2YAig8euR4y29JsKfxAk0kQtSQGN_PZ6C0JVurCYjrsZC24lgzECX9ABqmS1b6spVb-5r--JVa-XEKYeh0hSw55q7qFJJhU2ksTiS0IadfUnAmPPrgHIYs21BnmKTgGaUDT82C_sqT9bVsx65UjycbOvFT7r8DxgBjbD9WnsUntJt2jrwU4Bwy5bYDx6GCX7DtDjoIYMj-Wo9z0seGQXgLm0P277RLjZQOOJIKaeukdm9dCCn9NfQoHG73TylMfCxZv__BlvXFNcPn291xBPnn3A9QHIdVrJBA0O8wlqzjUndp3_WNSqyvY9KsJFyh82gcf6OwDL6j46kjELlRhw83p7LneHeGlfLXjtTDuKK1n7LgXmK8HFyLq3axaGqmaoCRIu18bLVsDx6ZrEZy1_s4yS9mOrOkBuq1IBB-L3OeDwvUYKAi3ay5y5_nivHo3rSa3-0PxX0hiPBafXSPtcJOM9dUOm6Pqx8uZfxRWUKkd6D6JNgbLcHiZfj85DHOSOtk-mD9kpL08HfBIwybzP0gX3uoJJT8mLsPRTM2UyWWOmUq2NnMbIp4GHUHADdFSs00IQDxFnF2ARAlp4yUTGWlUnHMQdd4Nigc9M80TOL3RnDDnHeNLLEzfpz19YPZgvyQl_TSN2WIJKgE7Iv7pTcUq5r_Fo0-NX4WTgIbGAdbR973gXvOiAQOrF0cOazZUyZxI7qjNuSvn7fbif7xk0WG5McD5FyC_-W6kaVV2Fc_H_XG6zRTVZMrl-zgj1jrVXtwwXXMM-qCO9T3O0ULf4zwAj5ZOsssw1064Z0ETsQCWv-MLdS3mQpZfCkhr9afabZXxyjvKkeje9G-RkAa3D8B-bqGTMoBsfu5zTDEAFLUP2Af8qsOzoRpEh8VYvnHQVO4LT_h4KLEVuswCzS1v3MWHjbZ4Bmi7UkyRf_a0LTJXjyMYTQyhMf21k92ghq8UL8_z-DC2SxIPylOIwsipgeIUzoHx_bNNAwwyuQhZhQ1eMsrbnpCzH9WmjQWSlnQ5rKcFmnWw=","summary":[]},{"id":"msg_$REQUEST_ID","type":"message","status":"completed","content":[{"type":"output_text","annotations":[],"logprobs":[],"text":"scripted '
            'response"}],"phase":"final_answer","role":"assistant"}],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":null,"prompt_cache_retention":"24h","reasoning":{"context":"all_turns","effort":"medium","mode":"standard","summary":null},"safety_identifier":null,"service_tier":"default","store":true,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tool_usage":{"image_gen":{"input_tokens":0,"input_tokens_details":{"image_tokens":0,"text_tokens":0},"output_tokens":0,"output_tokens_details":{"image_tokens":0,"text_tokens":0},"total_tokens":0},"web_search":{"num_requests":0}},"tools":[],"top_logprobs":0,"top_p":0.98,"truncation":"disabled","usage":{"input_tokens":1840,"input_tokens_details":{"cache_write_tokens":0,"cache_write_tokens_details":{"ttl_12h_tokens":0,"ttl_30m_tokens":0},"cached_tokens":0},"output_tokens":412,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":2252},"user":null,"metadata":{}},"sequence_number":32}',
        ),
    ),
    expected=ExactExpected(
        spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_TERRA_MESSAGES_BRIDGED_JSON: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-messages_bridged_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "responses native fixture"}],
    },
    response=GPT_6_1_TERRA_RESPONSES_NATIVE_JSON.response,
    expected=ExactExpected(
        spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_TERRA_MESSAGES_BRIDGED_STREAM: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-messages_bridged_stream",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "responses native fixture"}],
        "stream": True,
    },
    response=GPT_6_1_TERRA_RESPONSES_NATIVE_STREAM.response,
    expected=ExactExpected(
        spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_TERRA_RESPONSES_DEPLOYMENT_JSON: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-responses_deployment_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    endpoint="/v1/responses",
    deployment=Deployment(model="openai/responses/gpt-6.1-terra"),
    request={"model": "$MODEL", "input": "responses native fixture", "stream": False},
    response=GPT_6_1_TERRA_RESPONSES_NATIVE_JSON.response,
    expected=ExactExpected(
        spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_TERRA_CHAT_BRIDGED_JSON: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-chat_bridged_json",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    deployment=Deployment(model="openai/responses/gpt-6.1-terra"),
    request={"model": "$MODEL", "messages": [{"role": "user", "content": "responses native fixture"}], "stream": False},
    response=GPT_6_1_TERRA_RESPONSES_NATIVE_JSON.response,
    expected=ExactExpected(
        spend=0.004017, input_cost=0.0018952, output_cost=0.0021218, prompt_tokens=1840, completion_tokens=412
    ),
)

GPT_6_1_TERRA_CACHE_READ: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a "
                        "single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b770f5df16a2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1793550524,
            "model": "gpt-6.1-terra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Material: alpha, beta, gamma, and delta; city and weather not specified.",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12928,
                "completion_tokens": 380,
                "total_tokens": 13308,
                "prompt_tokens_details": {"cached_tokens": 12288, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.003249032, input_cost=0.001292032, output_cost=0.001957, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_6_1_TERRA_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="gpt-6.1-terra-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gpt-6.1-terra",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a "
                        "single short line.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b770f5df16a2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "chatcmpl-$REQUEST_ID",
            "object": "chat.completion",
            "created": 1793550522,
            "model": "gpt-6.1-terra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "The material mentions alpha, beta, gamma, and delta; no city or "
                        "weather is specified.",
                        "refusal": None,
                        "annotations": [],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12928,
                "completion_tokens": 380,
                "total_tokens": 13308,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 12288, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
    ),
    expected=ExactExpected(
        spend=0.018437, input_cost=0.01648, output_cost=0.001957, prompt_tokens=12928, completion_tokens=380
    ),
)

GPT_6_1_TERRA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_1_TERRA_INPUT_TEXT,
    "gpt-6.1-terra-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=2.231433, input_cost=2.22, output_cost=0.011433, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_1_TERRA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_1_TERRA_INPUT_TEXT,
    "gpt-6.1-terra-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(
        spend=0.825433, input_cost=0.814, output_cost=0.011433, prompt_tokens=300000, completion_tokens=412
    ),
)

GPT_6_2_SOL_INPUT_TEXT: Final = _gpt_6_on_model(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6.2-sol",
    "input_text",
    ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_SOL_STREAM: Final = _gpt_6_on_model(
    GPT_6_LUNA_STREAM,
    "gpt-6.2-sol",
    "stream",
    ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_SOL_REASONING: Final = _gpt_6_on_model(
    GPT_6_LUNA_REASONING,
    "gpt-6.2-sol",
    "reasoning",
    ExactExpected(
        spend=0.060032, input_cost=0.003472, output_cost=0.05656, prompt_tokens=1240, completion_tokens=4040
    ),
)
GPT_6_2_SOL_SERVICE_TIER_PRIORITY: Final = _gpt_6_on_model(
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    "gpt-6.2-sol",
    "service_tier_priority",
    ExactExpected(
        spend=0.02184, input_cost=0.010304, output_cost=0.011536, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_SOL_RESPONSES_NATIVE_JSON: Final = _gpt_6_on_model(
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    "gpt-6.2-sol",
    "responses_native_json",
    ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_SOL_CACHE_READ: Final = _gpt_6_on_model(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-sol",
    "cache_read",
    ExactExpected(
        spend=0.00883232, input_cost=0.00351232, output_cost=0.00532, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_2_SOL_TOOL_CALL: Final = _gpt_6_tool_call_served_by_responses_api(
    "gpt-6.2-sol",
    ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_SOL_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_2_SOL_CACHE_READ,
    "gpt-6.2-sol-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(
        spend=0.05012, input_cost=0.0448, output_cost=0.00532, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_2_SOL_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_2_SOL_RESPONSES_NATIVE_JSON,
    "gpt-6.2-sol-responses_native_stream",
    "gpt-6.2-sol",
    44,
    cache_write_ttl_details=True,
)
GPT_6_2_SOL_MESSAGES_BRIDGED_JSON: Final = GPT_6_2_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.2-sol-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)
GPT_6_2_SOL_MESSAGES_BRIDGED_STREAM: Final = GPT_6_2_SOL_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6.2-sol-messages_bridged_stream",
        "request": {**GPT_6_2_SOL_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_2_SOL_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_6_2_SOL_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_2_SOL_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.2-sol-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6.2-sol"),
    }
)
GPT_6_2_SOL_CHAT_BRIDGED_JSON: Final = GPT_6_2_SOL_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6.2-sol-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)
GPT_6_2_SOL_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-sol",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3312, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.0116564, input_cost=0.0116004, output_cost=5.6e-05, prompt_tokens=3315, completion_tokens=4, cache_creation_cost=0.011592
    ),
)
GPT_6_2_SOL_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-sol",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 3312, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.00052808, input_cost=0.00047208, output_cost=5.6e-05, prompt_tokens=3315, completion_tokens=4, cache_read_cost=0.00046368
    ),
)
GPT_6_2_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.2-sol",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 3308, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.0232344, input_cost=0.0231644, output_cost=7e-05, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.023156
    ),
)
GPT_6_2_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.2-sol",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3308}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.0116564, input_cost=0.0115864, output_cost=7e-05, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.011578
    ),
)
GPT_6_2_SOL_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_2_SOL_INPUT_TEXT,
    "gpt-6.2-sol-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=1.688652, input_cost=1.68, output_cost=0.008652, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_2_SOL_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_2_SOL_INPUT_TEXT,
    "gpt-6.2-sol-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(
        spend=0.624652, input_cost=0.616, output_cost=0.008652, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_2_SOL_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_2_SOL_INPUT_TEXT,
    "gpt-6.2-sol-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=0.767368, input_cost=0.7616, output_cost=0.005768, prompt_tokens=272000, completion_tokens=412
    ),
)
GPT_6_2_SOL_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_2_SOL_SERVICE_TIER_PRIORITY,
    "gpt-6.2-sol-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=3.377304, input_cost=3.36, output_cost=0.017304, prompt_tokens=300000, completion_tokens=412
    ),
)

GPT_6_2_ASTRA_INPUT_TEXT: Final = _gpt_6_on_model(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6.2-astra",
    "input_text",
    ExactExpected(
        spend=0.04992, input_cost=0.023552, output_cost=0.026368, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_INPUT_TEXT: Final = _gpt_6_on_model(
    GPT_6_LUNA_INPUT_TEXT,
    "gpt-6.3-astra",
    "input_text",
    ExactExpected(
        spend=0.05304, input_cost=0.025024, output_cost=0.028016, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_STREAM: Final = _gpt_6_on_model(
    GPT_6_LUNA_STREAM,
    "gpt-6.2-astra",
    "stream",
    ExactExpected(
        spend=0.04992, input_cost=0.023552, output_cost=0.026368, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_STREAM: Final = _gpt_6_on_model(
    GPT_6_LUNA_STREAM,
    "gpt-6.3-astra",
    "stream",
    ExactExpected(
        spend=0.05304, input_cost=0.025024, output_cost=0.028016, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_REASONING: Final = _gpt_6_on_model(
    GPT_6_LUNA_REASONING,
    "gpt-6.2-astra",
    "reasoning",
    ExactExpected(
        spend=0.274432, input_cost=0.015872, output_cost=0.25856, prompt_tokens=1240, completion_tokens=4040
    ),
)
GPT_6_3_ASTRA_REASONING: Final = _gpt_6_on_model(
    GPT_6_LUNA_REASONING,
    "gpt-6.3-astra",
    "reasoning",
    ExactExpected(
        spend=0.291584, input_cost=0.016864, output_cost=0.27472, prompt_tokens=1240, completion_tokens=4040
    ),
)
GPT_6_2_ASTRA_SERVICE_TIER_PRIORITY: Final = _gpt_6_on_model(
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    "gpt-6.2-astra",
    "service_tier_priority",
    ExactExpected(
        spend=0.09984, input_cost=0.047104, output_cost=0.052736, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_SERVICE_TIER_PRIORITY: Final = _gpt_6_on_model(
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    "gpt-6.3-astra",
    "service_tier_priority",
    ExactExpected(
        spend=0.10608, input_cost=0.050048, output_cost=0.056032, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON: Final = _gpt_6_on_model(
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    "gpt-6.2-astra",
    "responses_native_json",
    ExactExpected(
        spend=0.04992, input_cost=0.023552, output_cost=0.026368, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON: Final = _gpt_6_on_model(
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    "gpt-6.3-astra",
    "responses_native_json",
    ExactExpected(
        spend=0.05304, input_cost=0.025024, output_cost=0.028016, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_CACHE_READ: Final = _gpt_6_on_model(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-astra",
    "cache_read",
    ExactExpected(
        spend=0.04037632, input_cost=0.01605632, output_cost=0.02432, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_3_ASTRA_CACHE_READ: Final = _gpt_6_on_model(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.3-astra",
    "cache_read",
    ExactExpected(
        spend=0.04289984, input_cost=0.01705984, output_cost=0.02584, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_2_ASTRA_TOOL_CALL: Final = _gpt_6_tool_call_served_by_responses_api(
    "gpt-6.2-astra",
    ExactExpected(
        spend=0.04992, input_cost=0.023552, output_cost=0.026368, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_TOOL_CALL: Final = _gpt_6_tool_call_served_by_responses_api(
    "gpt-6.3-astra",
    ExactExpected(
        spend=0.05304, input_cost=0.025024, output_cost=0.028016, prompt_tokens=1840, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_2_ASTRA_CACHE_READ,
    "gpt-6.2-astra-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(
        spend=0.22912, input_cost=0.2048, output_cost=0.02432, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_3_ASTRA_CACHE_WRITE_5M: Final = with_response_usage(
    GPT_6_3_ASTRA_CACHE_READ,
    "gpt-6.3-astra-cache_write_5m",
    _GPT_6_CACHE_WRITE_USAGE,
    ExactExpected(
        spend=0.24344, input_cost=0.2176, output_cost=0.02584, prompt_tokens=12928, completion_tokens=380
    ),
)
GPT_6_2_ASTRA_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON,
    "gpt-6.2-astra-responses_native_stream",
    "gpt-6.2-astra",
    179,
    cache_write_ttl_details=True,
)
GPT_6_3_ASTRA_RESPONSES_NATIVE_STREAM: Final = _responses_stream_case(
    GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON,
    "gpt-6.3-astra-responses_native_stream",
    "gpt-6.3-astra",
    179,
    cache_write_ttl_details=True,
)
GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON: Final = GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.2-astra-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)
GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON: Final = GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.3-astra-messages_bridged_json",
        "endpoint": "/v1/messages",
        "request": {
            "model": "$MODEL",
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "responses native fixture"}],
        },
    }
)
GPT_6_2_ASTRA_MESSAGES_BRIDGED_STREAM: Final = GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6.2-astra-messages_bridged_stream",
        "request": {**GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_2_ASTRA_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_6_3_ASTRA_MESSAGES_BRIDGED_STREAM: Final = GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON.model_copy(
    update={
        "name": "gpt-6.3-astra-messages_bridged_stream",
        "request": {**GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON.request, "stream": True},
        "response": GPT_6_3_ASTRA_RESPONSES_NATIVE_STREAM.response,
    }
)
GPT_6_2_ASTRA_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.2-astra-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6.2-astra"),
    }
)
GPT_6_2_ASTRA_CHAT_BRIDGED_JSON: Final = GPT_6_2_ASTRA_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6.2-astra-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)
GPT_6_3_ASTRA_RESPONSES_DEPLOYMENT_JSON: Final = GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON.model_copy(
    update={
        "name": "gpt-6.3-astra-responses_deployment_json",
        "deployment": Deployment(model="openai/responses/gpt-6.3-astra"),
    }
)
GPT_6_3_ASTRA_CHAT_BRIDGED_JSON: Final = GPT_6_3_ASTRA_RESPONSES_DEPLOYMENT_JSON.model_copy(
    update={
        "name": "gpt-6.3-astra-chat_bridged_json",
        "endpoint": "/v1/chat/completions",
        "request": {
            "model": "$MODEL",
            "messages": [{"role": "user", "content": "responses native fixture"}],
            "stream": False,
        },
    }
)
GPT_6_2_ASTRA_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-astra",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3312, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.0532864, input_cost=0.0530304, output_cost=0.000256, prompt_tokens=3315, completion_tokens=4, cache_creation_cost=0.052992
    ),
)
GPT_6_3_ASTRA_PROMPT_CACHE_WRITE: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.3-astra",
    "prompt_cache_write",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 3312, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.0566168, input_cost=0.0563448, output_cost=0.000272, prompt_tokens=3315, completion_tokens=4, cache_creation_cost=0.056304
    ),
)
GPT_6_2_ASTRA_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.2-astra",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 3312, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.00241408, input_cost=0.00215808, output_cost=0.000256, prompt_tokens=3315, completion_tokens=4, cache_read_cost=0.00211968
    ),
)
GPT_6_3_ASTRA_PROMPT_CACHE_READ: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_CACHE_READ,
    "gpt-6.3-astra",
    "prompt_cache_read",
    _GPT_6_PROMPT_CACHE_REQUEST,
    {"prompt_tokens": 3315, "completion_tokens": 4, "total_tokens": 3319, "prompt_tokens_details": {"cached_tokens": 3312, "cache_write_tokens": 0, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}},
    ExactExpected(
        spend=0.00256496, input_cost=0.00229296, output_cost=0.000272, prompt_tokens=3315, completion_tokens=4, cache_read_cost=0.00225216
    ),
)
GPT_6_2_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.2-astra",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 3308, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.1062144, input_cost=0.1058944, output_cost=0.00032, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.105856
    ),
)
GPT_6_3_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.3-astra",
    "responses_prompt_cache_write_12h",
    _GPT_6_RESPONSES_CACHE_WRITE_12H_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 3308, "ttl_30m_tokens": 0}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.1128528, input_cost=0.1125128, output_cost=0.00034, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.112472
    ),
)
GPT_6_2_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.2-astra",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3308}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.0532864, input_cost=0.0529664, output_cost=0.00032, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.052928
    ),
)
GPT_6_3_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M: Final = _gpt_6_with_real_usage(
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    "gpt-6.3-astra",
    "responses_prompt_cache_write_30m",
    _GPT_6_RESPONSES_CACHE_WRITE_30M_REQUEST,
    {"input_tokens": 3311, "input_tokens_details": {"cache_write_tokens": 3308, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3308}, "cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 3316},
    ExactExpected(
        spend=0.0566168, input_cost=0.0562768, output_cost=0.00034, prompt_tokens=3311, completion_tokens=5, cache_creation_cost=0.056236
    ),
)
GPT_6_2_ASTRA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_2_ASTRA_INPUT_TEXT,
    "gpt-6.2-astra-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=7.719552, input_cost=7.68, output_cost=0.039552, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_TIERED_INPUT_ABOVE_272K: Final = with_usage(
    GPT_6_3_ASTRA_INPUT_TEXT,
    "gpt-6.3-astra-tiered_input_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=8.202024, input_cost=8.16, output_cost=0.042024, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_2_ASTRA_INPUT_TEXT,
    "gpt-6.2-astra-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(
        spend=2.855552, input_cost=2.816, output_cost=0.039552, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_TIERED_CACHE_READ_ABOVE_272K: Final = with_usage(
    GPT_6_3_ASTRA_INPUT_TEXT,
    "gpt-6.3-astra-tiered_cache_read_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 200000},
    },
    ExactExpected(
        spend=3.034024, input_cost=2.992, output_cost=0.042024, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_2_ASTRA_INPUT_TEXT,
    "gpt-6.2-astra-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=3.507968, input_cost=3.4816, output_cost=0.026368, prompt_tokens=272000, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_TIERED_AT_272K_BOUNDARY: Final = with_usage(
    GPT_6_3_ASTRA_INPUT_TEXT,
    "gpt-6.3-astra-tiered_at_272k_boundary",
    {
        "prompt_tokens": 272000,
        "total_tokens": 272412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=3.727216, input_cost=3.6992, output_cost=0.028016, prompt_tokens=272000, completion_tokens=412
    ),
)
GPT_6_2_ASTRA_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_2_ASTRA_SERVICE_TIER_PRIORITY,
    "gpt-6.2-astra-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=15.439104, input_cost=15.36, output_cost=0.079104, prompt_tokens=300000, completion_tokens=412
    ),
)
GPT_6_3_ASTRA_TIERED_PRIORITY_ABOVE_272K: Final = with_usage(
    GPT_6_3_ASTRA_SERVICE_TIER_PRIORITY,
    "gpt-6.3-astra-tiered_priority_above_272k",
    {
        "prompt_tokens": 300000,
        "total_tokens": 300412,
        "prompt_tokens_details": {"audio_tokens": 0, "cache_write_tokens": 0, "cached_tokens": 0},
    },
    ExactExpected(
        spend=16.404048, input_cost=16.32, output_cost=0.084048, prompt_tokens=300000, completion_tokens=412
    ),
)

CASES: Final[tuple[CostTrackingTestCase, ...]] = (
    GPT_6_1_TERRA_RESPONSES_NATIVE_STREAM,
    GPT_6_1_TERRA_MESSAGES_BRIDGED_JSON,
    GPT_6_1_TERRA_MESSAGES_BRIDGED_STREAM,
    GPT_6_1_TERRA_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_1_TERRA_CHAT_BRIDGED_JSON,
    GPT_6_1_TERRA_CACHE_READ,
    GPT_6_1_TERRA_CACHE_WRITE_5M,
    GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_IMAGE_2_6_SUNBURST_IMAGES_LOW,
    GPT_IMAGE_2_6_SUNBURST_IMAGES_EDIT,
    GPT_4O_TRANSCRIBE_TRANSCRIPTIONS_TOKENS,
    GPT_4O_MINI_TTS_SPEECH,
    GPT_6_1_TERRA_INPUT_TEXT,
    GPT_6_1_TERRA_STREAM,
    GPT_6_1_TERRA_REASONING,
    GPT_6_1_TERRA_TOOL_CALL,
    GPT_6_1_TERRA_SERVICE_TIER_FLEX,
    GPT_6_1_TERRA_SERVICE_TIER_PRIORITY,
    GPT_6_1_TERRA_RESPONSES_NATIVE_JSON,
    GPT_6_ASTRA_TOOL_CALL,
    GPT_6_1_SOL_TOOL_CALL,
    GPT_6_LUNA_PROMPT_CACHE_WRITE,
    GPT_6_LUNA_PROMPT_CACHE_READ,
    GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_LUNA_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_SOL_PROMPT_CACHE_WRITE,
    GPT_6_SOL_PROMPT_CACHE_READ,
    GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_SOL_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_ASTRA_PROMPT_CACHE_WRITE,
    GPT_6_ASTRA_PROMPT_CACHE_READ,
    GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_ASTRA_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_1_SOL_PROMPT_CACHE_WRITE,
    GPT_6_1_SOL_PROMPT_CACHE_READ,
    GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_1_SOL_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_1_TERRA_PROMPT_CACHE_WRITE,
    GPT_6_1_TERRA_PROMPT_CACHE_READ,
    GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_1_TERRA_RESPONSES_WEB_SEARCH_MEDIUM,
    TEXT_EMBEDDING_3_LARGE_DIMENSIONS,
    GATEWAY_REPORTED_COST,
    GATEWAY_REPORTED_COST_STREAM,
    GATEWAY_REPORTED_COST_OPERATOR_PRICED,
    GATEWAY_REPORTED_COST_OPERATOR_PRICED_STREAM,
    GATEWAY_REPORTED_COST_RESPONSES,
    GATEWAY_REPORTED_COST_RESPONSES_STREAM,
    GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED,
    GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED_STREAM,
    GATEWAY_REPORTED_ZERO_OPERATOR_PRICED,
    GATEWAY_REPORTED_ZERO_OPERATOR_PRICED_STREAM,
    GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED,
    GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED_STREAM,
    GPT_5_6_SLASH_ALIAS,
    GPT_5_6_SLASH_ALIAS_STREAM,
    GPT_6_SOL_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_SOL_CHAT_BRIDGED_JSON,
    GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_LUNA_CHAT_BRIDGED_JSON,
    GPT_6_ASTRA_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_ASTRA_CHAT_BRIDGED_JSON,
    GPT_6_1_SOL_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_1_SOL_CHAT_BRIDGED_JSON,
    GPT_6_SOL_TIERED_INPUT_ABOVE_272K,
    GPT_6_SOL_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_SOL_TIERED_AT_272K_BOUNDARY,
    GPT_6_SOL_TIERED_FLEX_ABOVE_272K,
    GPT_6_SOL_TIERED_PRIORITY_ABOVE_272K,
    GPT_6_LUNA_TIERED_INPUT_ABOVE_272K,
    GPT_6_LUNA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_LUNA_TIERED_AT_272K_BOUNDARY,
    GPT_6_LUNA_TIERED_FLEX_ABOVE_272K,
    GPT_6_LUNA_TIERED_PRIORITY_ABOVE_272K,
    GPT_6_ASTRA_TIERED_INPUT_ABOVE_272K,
    GPT_6_ASTRA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_ASTRA_TIERED_AT_272K_BOUNDARY,
    GPT_6_ASTRA_TIERED_FLEX_ABOVE_272K,
    GPT_6_ASTRA_TIERED_PRIORITY_ABOVE_272K,
    GPT_6_1_SOL_TIERED_INPUT_ABOVE_272K,
    GPT_6_1_SOL_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_1_SOL_TIERED_AT_272K_BOUNDARY,
    GPT_6_1_SOL_TIERED_FLEX_ABOVE_272K,
    GPT_6_1_SOL_TIERED_PRIORITY_ABOVE_272K,
    GPT_5_3_CODEX_INPUT_TEXT,
    GPT_5_3_CODEX_CACHE_READ,
    GPT_5_3_CODEX_REASONING,
    GPT_5_3_CODEX_SERVICE_TIER_FLEX,
    GPT_5_3_CODEX_SERVICE_TIER_PRIORITY,
    GPT_5_3_CODEX_WEB_SEARCH_MEDIUM,
    GPT_5_3_CODEX_WEB_SEARCH_LOW,
    GPT_5_3_CODEX_WEB_SEARCH_HIGH,
    GPT_5_3_CODEX_FILE_SEARCH,
    GPT_5_3_CODEX_STREAM,
    GPT_5_3_CODEX_STREAM_NO_USAGE,
    GPT_5_3_CODEX_STREAM_NO_USAGE_TOOL_CALL,
    GPT_5_3_CODEX_STREAM_NO_USAGE_IMAGE_INPUT,
    GPT_5_3_CODEX_STREAM_INCOMPLETE,
    GPT_5_3_CODEX_STREAM_NO_USAGE_INCOMPLETE,
    GPT_5_3_CODEX_STREAM_UNVALIDATED,
    GPT_5_3_CODEX_STREAM_NO_USAGE_UNVALIDATED,
    GPT_5_3_CODEX_RESPONSE_MODEL_OVERRIDE,
    GPT_5_3_CODEX_STREAM_RESPONSE_MODEL_OVERRIDE,
    GPT_5_3_CODEX_TOOL_CALL,
    GPT_5_3_CODEX_STREAM_TOOL_CALL,
    GPT_5_3_CODEX_STREAM_FULL_USAGE,
    GPT_5_4_MINI_INPUT_TEXT,
    GPT_5_4_MINI_CACHE_READ,
    GPT_5_4_MINI_STREAM_CACHE_READ_CHOICE_BEARING_USAGE,
    GPT_5_4_MINI_AUDIO_INPUT,
    GPT_5_4_MINI_AUDIO_OUTPUT,
    GPT_5_4_MINI_REASONING,
    GPT_5_4_MINI_SERVICE_TIER_FLEX,
    GPT_5_4_MINI_SERVICE_TIER_PRIORITY,
    GPT_5_4_MINI_WEB_SEARCH_MEDIUM,
    GPT_5_4_MINI_WEB_SEARCH_LOW,
    GPT_5_4_MINI_WEB_SEARCH_HIGH,
    GPT_5_4_MINI_STREAM,
    GPT_5_4_MINI_STREAM_NO_USAGE,
    GPT_5_4_MINI_STREAM_NO_USAGE_TOOL_CALL,
    GPT_5_4_MINI_STREAM_NO_USAGE_IMAGE_INPUT,
    GPT_5_4_MINI_RESPONSE_MODEL_OVERRIDE,
    GPT_5_4_MINI_STREAM_RESPONSE_MODEL_OVERRIDE,
    GPT_5_4_MINI_TOOL_CALL,
    GPT_5_4_MINI_STREAM_TOOL_CALL,
    GPT_5_4_MINI_STREAM_FULL_USAGE,
    GPT_5_5_PRO_INPUT_TEXT,
    GPT_5_5_PRO_CACHE_READ,
    GPT_5_5_PRO_REASONING,
    GPT_5_5_PRO_SERVICE_TIER_FLEX,
    GPT_5_5_PRO_SERVICE_TIER_PRIORITY,
    GPT_5_5_PRO_WEB_SEARCH_MEDIUM,
    GPT_5_5_PRO_WEB_SEARCH_LOW,
    GPT_5_5_PRO_WEB_SEARCH_HIGH,
    GPT_5_5_PRO_FILE_SEARCH,
    GPT_5_5_PRO_STREAM,
    GPT_5_5_PRO_STREAM_NO_USAGE,
    GPT_5_5_PRO_STREAM_NO_USAGE_TOOL_CALL,
    GPT_5_5_PRO_STREAM_NO_USAGE_IMAGE_INPUT,
    GPT_5_5_PRO_STREAM_INCOMPLETE,
    GPT_5_5_PRO_STREAM_NO_USAGE_INCOMPLETE,
    GPT_5_5_PRO_STREAM_UNVALIDATED,
    GPT_5_5_PRO_STREAM_NO_USAGE_UNVALIDATED,
    GPT_5_5_PRO_RESPONSE_MODEL_OVERRIDE,
    GPT_5_5_PRO_STREAM_RESPONSE_MODEL_OVERRIDE,
    GPT_5_5_PRO_TOOL_CALL,
    GPT_5_5_PRO_STREAM_TOOL_CALL,
    GPT_5_5_PRO_STREAM_FULL_USAGE,
    GPT_5_6_INPUT_TEXT,
    GPT_5_6_CACHE_READ,
    GPT_5_6_AUDIO_INPUT,
    GPT_5_6_AUDIO_OUTPUT,
    GPT_5_6_REASONING,
    GPT_5_6_SERVICE_TIER_FLEX,
    GPT_5_6_SERVICE_TIER_PRIORITY,
    GPT_5_6_WEB_SEARCH_MEDIUM,
    GPT_5_6_WEB_SEARCH_LOW,
    GPT_5_6_WEB_SEARCH_HIGH,
    GPT_5_6_STREAM,
    GPT_5_6_STREAM_NO_USAGE,
    GPT_5_6_STREAM_NO_USAGE_TOOL_CALL,
    GPT_5_6_STREAM_NO_USAGE_IMAGE_INPUT,
    GPT_5_6_RESPONSE_MODEL_OVERRIDE,
    GPT_5_6_STREAM_RESPONSE_MODEL_OVERRIDE,
    GPT_5_6_TOOL_CALL,
    GPT_5_6_STREAM_TOOL_CALL,
    GPT_5_6_STREAM_FULL_USAGE,
    GPT_5_6_RESPONSES_NATIVE_JSON,
    GPT_5_6_UPSTREAM_500_ZERO_SPEND,
    GPT_5_6_UPSTREAM_429_ZERO_SPEND,
    WHISPER_NEXT_TRANSCRIPTIONS_PER_SECOND,
    WHISPER_NEXT_TRANSCRIPTIONS_UNSIZED_FLAC_NO_USAGE,
    WHISPER_VERBOSE_NEXT_TRANSCRIPTIONS_DURATION,
    GPT_4O_TRANSCRIBE_NEXT_TRANSCRIPTIONS_TOKENS,
    TTS_NEXT_SPEECH_PER_CHARACTER,
    TTS_NEXT_HD_SPEECH_PER_CHARACTER,
    DALL_E_3_NEXT_IMAGES_STANDARD,
    DALL_E_3_NEXT_IMAGES_HD,
    DALL_E_3_NEXT_IMAGES_WIDE,
    DALL_E_3_NEXT_IMAGES_TWO,
    GPT_IMAGE_NEXT_IMAGES_LOW,
    GPT_IMAGE_NEXT_IMAGES_EDIT,
    TEXT_EMBEDDINGS_4_SMALL_SINGLE,
    TEXT_EMBEDDINGS_4_SMALL_BATCH,
    TEXT_EMBEDDINGS_4_SMALL_TOKEN_ARRAY,
    TEXT_EMBEDDINGS_3_LARGE_DIMENSIONS,
    OMNI_MODERATIONS_NEXT_SINGLE,
    OMNI_MODERATIONS_NEXT_LIST,
    GPT_5_6_RESPONSES_CACHE_READ,
    GPT_5_6_RESPONSES_CACHE_WRITE_12H,
    GPT_6_LUNA_RESPONSES_CACHE_WRITE_12H,
    GPT_5_6_RESPONSES_REASONING,
    GPT_5_6_RESPONSES_STREAM,
    GPT_5_6_RESPONSES_STREAM_CACHE_READ,
    GPT_5_6_RESPONSES_INCOMPLETE,
    GPT_5_6_RESPONSES_PREVIOUS_RESPONSE_ID,
    GPT_5_6_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_MIXED_ACTIONS,
    GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_OPEN_PAGE_ONLY,
    GPT_5_6_RESPONSES_WEB_SEARCH_REPORTED_COUNT_MIXED_ACTIONS_STREAM,
    GPT_5_6_RESPONSES_IMAGE_GENERATION_TOOL_TOKENS,
    GPT_5_3_CODEX_RESPONSES_FILE_SEARCH,
    GPT_5_6_RESPONSES_SERVICE_TIER_FLEX,
    GPT_5_6_RESPONSES_SERVICE_TIER_PRIORITY,
    OPENAI_DEPLOYMENT_PRICING_OVERRIDE,
    OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER,
    OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_STREAM,
    OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_MESSAGES,
    OPENAI_DEPLOYMENT_ZERO_PRICING_BILLS_UPSTREAM_COST_HEADER_RESPONSES,
    OPENAI_DEPLOYMENT_PRICING_BILLS_UPSTREAM_COST_HEADER,
    GPT_5_6_UPSTREAM_COST_HEADER_BILLS_HEADER_VALUE,
    GPT_5_6_UPSTREAM_400_ZERO_SPEND,
    GPT_5_6_UPSTREAM_401_ZERO_SPEND,
    GPT_5_6_UPSTREAM_500_STREAM_REQUEST_ZERO_SPEND,
    GPT_5_6_RESPONSES_UPSTREAM_500_ZERO_SPEND,
    CLAUDE_SONNET_5_MESSAGES_UPSTREAM_500_ZERO_SPEND,
    GPT_5_6_FALLBACK_BILLED_TO_ANSWERING_DEPLOYMENT,
    GPT_5_6_N_2_CHOICES,
    GPT_5_6_FINISH_REASON_LENGTH,
    GPT_5_6_STREAM_USAGE_IN_EMPTY_CHOICES_CHUNK,
    GPT_5_6_STREAM_USAGE_IN_LAST_DELTA_CHUNK,
    GPT_5_6_UNKNOWN_MODEL_RESPONSE_MODEL_UNKNOWN,
    GPT_5_6_UNKNOWN_MODEL_RESPONSE_MODEL_KNOWN,
    GPT_5_6_CHAT_REQUEST_TO_EMBEDDING_ENTRY,
    GPT_5_6_CLIENT_DISCONNECT_MID_STREAM,
    GPT_6_1_SOL_INPUT_TEXT,
    OPENAI_GPT_6_LUNA_DECISIONS,
    OPENAI_GPT_6_LUNA_SYSTEMONE,
    OPENAI_GPT_6_LUNA_DECISIONS_LONG_CONTEXT,
    OPENAI_GPT_6_LUNA_SYSTEMONE_LONG_CONTEXT,
    GPT_6_SOL_INPUT_TEXT,
    GPT_6_SOL_STREAM,
    GPT_6_SOL_SERVICE_TIER_FLEX,
    GPT_6_SOL_SERVICE_TIER_PRIORITY,
    GPT_6_SOL_RESPONSES_NATIVE_JSON,
    GPT_6_LUNA_INPUT_TEXT,
    GPT_6_LUNA_STREAM,
    GPT_6_LUNA_SERVICE_TIER_FLEX,
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    GPT_6_ASTRA_INPUT_TEXT,
    GPT_6_ASTRA_STREAM,
    GPT_6_ASTRA_SERVICE_TIER_FLEX,
    GPT_6_ASTRA_SERVICE_TIER_PRIORITY,
    GPT_6_ASTRA_RESPONSES_NATIVE_JSON,
    GPT_6_1_SOL_STREAM,
    GPT_6_1_SOL_SERVICE_TIER_FLEX,
    GPT_6_1_SOL_SERVICE_TIER_PRIORITY,
    GPT_6_1_SOL_RESPONSES_NATIVE_JSON,
    GPT_6_SOL_MESSAGES_BRIDGED_JSON,
    GPT_6_SOL_TOOL_CALL,
    GPT_6_SOL_REASONING,
    GPT_6_SOL_STREAM_NO_USAGE,
    GPT_6_LUNA_TOOL_CALL,
    GPT_6_LUNA_REASONING,
    GPT_6_LUNA_STREAM_NO_USAGE,
    GPT_6_ASTRA_REASONING,
    GPT_6_ASTRA_STREAM_NO_USAGE,
    GPT_6_1_SOL_REASONING,
    GPT_6_1_SOL_STREAM_NO_USAGE,
    GPT_6_SOL_UPSTREAM_404_ZERO_SPEND,
    GPT_6_SOL_INPUT_TEXT_ROLLUPS,
    GPT_6_1_SOL_CACHE_READ,
    GPT_6_LUNA_CACHE_READ,
    GPT_6_ASTRA_CACHE_READ,
    GPT_6_1_SOL_CACHE_WRITE_5M,
    GPT_6_LUNA_CACHE_WRITE_5M,
    GPT_6_ASTRA_CACHE_WRITE_5M,
    GPT_5_6_TERRA_INPUT_TEXT,
    GPT_5_6_TERRA_TIERED_INPUT_ABOVE_272K,
    GPT_5_6_TERRA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_5_6_TERRA_STREAM,
    GPT_5_6_TERRA_RESPONSES_NATIVE_JSON,
    GPT_5_6_TERRA_RESPONSES_DEPLOYMENT_JSON,
    GPT_5_6_TERRA_CHAT_BRIDGED_JSON,
    GPT_5_6_TERRA_CACHE_READ,
    GPT_5_6_TERRA_CACHE_WRITE_5M,
    GPT_5_6_TERRA_REASONING,
    GPT_5_6_TERRA_SERVICE_TIER_FLEX,
    GPT_5_6_TERRA_SERVICE_TIER_PRIORITY,
    GPT_5_6_TERRA_TOOL_CALL,
    GPT_6_1_SOL_RESPONSES_NATIVE_STREAM,
    GPT_6_LUNA_RESPONSES_NATIVE_STREAM,
    GPT_6_ASTRA_RESPONSES_NATIVE_STREAM,
    GPT_5_6_TERRA_RESPONSES_NATIVE_STREAM,
    GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON,
    GPT_6_1_SOL_MESSAGES_BRIDGED_JSON,
    GPT_6_LUNA_MESSAGES_BRIDGED_JSON,
    GPT_6_ASTRA_MESSAGES_BRIDGED_JSON,
    GPT_6_1_SOL_MESSAGES_BRIDGED_STREAM,
    GPT_6_LUNA_MESSAGES_BRIDGED_STREAM,
    GPT_6_ASTRA_MESSAGES_BRIDGED_STREAM,
    GPT_5_6_TERRA_MESSAGES_BRIDGED_STREAM,
    GPT_6_1_TERRA_TIERED_INPUT_ABOVE_272K,
    GPT_6_1_TERRA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_2_SOL_INPUT_TEXT,
    GPT_6_2_SOL_STREAM,
    GPT_6_2_SOL_REASONING,
    GPT_6_2_SOL_TOOL_CALL,
    GPT_6_2_SOL_SERVICE_TIER_PRIORITY,
    GPT_6_2_SOL_RESPONSES_NATIVE_JSON,
    GPT_6_2_SOL_RESPONSES_NATIVE_STREAM,
    GPT_6_2_SOL_MESSAGES_BRIDGED_JSON,
    GPT_6_2_SOL_MESSAGES_BRIDGED_STREAM,
    GPT_6_2_SOL_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_2_SOL_CHAT_BRIDGED_JSON,
    GPT_6_2_SOL_CACHE_READ,
    GPT_6_2_SOL_CACHE_WRITE_5M,
    GPT_6_2_SOL_PROMPT_CACHE_WRITE,
    GPT_6_2_SOL_PROMPT_CACHE_READ,
    GPT_6_2_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_2_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_2_SOL_TIERED_INPUT_ABOVE_272K,
    GPT_6_2_SOL_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_2_SOL_TIERED_AT_272K_BOUNDARY,
    GPT_6_2_SOL_TIERED_PRIORITY_ABOVE_272K,
    GPT_6_2_ASTRA_INPUT_TEXT,
    GPT_6_3_ASTRA_INPUT_TEXT,
    GPT_6_2_ASTRA_STREAM,
    GPT_6_3_ASTRA_STREAM,
    GPT_6_2_ASTRA_REASONING,
    GPT_6_3_ASTRA_REASONING,
    GPT_6_2_ASTRA_TOOL_CALL,
    GPT_6_3_ASTRA_TOOL_CALL,
    GPT_6_2_ASTRA_SERVICE_TIER_PRIORITY,
    GPT_6_3_ASTRA_SERVICE_TIER_PRIORITY,
    GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON,
    GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON,
    GPT_6_2_ASTRA_RESPONSES_NATIVE_STREAM,
    GPT_6_3_ASTRA_RESPONSES_NATIVE_STREAM,
    GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON,
    GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON,
    GPT_6_2_ASTRA_MESSAGES_BRIDGED_STREAM,
    GPT_6_3_ASTRA_MESSAGES_BRIDGED_STREAM,
    GPT_6_2_ASTRA_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_2_ASTRA_CHAT_BRIDGED_JSON,
    GPT_6_3_ASTRA_RESPONSES_DEPLOYMENT_JSON,
    GPT_6_3_ASTRA_CHAT_BRIDGED_JSON,
    GPT_6_2_ASTRA_CACHE_READ,
    GPT_6_3_ASTRA_CACHE_READ,
    GPT_6_2_ASTRA_CACHE_WRITE_5M,
    GPT_6_3_ASTRA_CACHE_WRITE_5M,
    GPT_6_2_ASTRA_PROMPT_CACHE_WRITE,
    GPT_6_3_ASTRA_PROMPT_CACHE_WRITE,
    GPT_6_2_ASTRA_PROMPT_CACHE_READ,
    GPT_6_3_ASTRA_PROMPT_CACHE_READ,
    GPT_6_2_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_3_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_2_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_3_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_2_ASTRA_TIERED_INPUT_ABOVE_272K,
    GPT_6_3_ASTRA_TIERED_INPUT_ABOVE_272K,
    GPT_6_2_ASTRA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_3_ASTRA_TIERED_CACHE_READ_ABOVE_272K,
    GPT_6_2_ASTRA_TIERED_AT_272K_BOUNDARY,
    GPT_6_3_ASTRA_TIERED_AT_272K_BOUNDARY,
    GPT_6_2_ASTRA_TIERED_PRIORITY_ABOVE_272K,
    GPT_6_3_ASTRA_TIERED_PRIORITY_ABOVE_272K,
)

BILLED_AGAINST_REAL_PROVIDER_BY_COST_TRACKING_RECONCILIATION_AUTOMATION: Final[tuple[CostTrackingTestCase, ...]] = (
    GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_30M,
    GPT_IMAGE_2_6_SUNBURST_IMAGES_LOW,
    GPT_IMAGE_2_6_SUNBURST_IMAGES_EDIT,
    GPT_4O_TRANSCRIBE_TRANSCRIPTIONS_TOKENS,
    GPT_4O_MINI_TTS_SPEECH,
    GPT_6_1_TERRA_INPUT_TEXT,
    GPT_6_1_TERRA_STREAM,
    GPT_6_1_TERRA_REASONING,
    GPT_6_1_TERRA_TOOL_CALL,
    GPT_6_1_TERRA_SERVICE_TIER_FLEX,
    GPT_6_1_TERRA_SERVICE_TIER_PRIORITY,
    GPT_6_1_TERRA_RESPONSES_NATIVE_JSON,
    GPT_6_ASTRA_TOOL_CALL,
    GPT_6_1_SOL_TOOL_CALL,
    GPT_6_LUNA_PROMPT_CACHE_WRITE,
    GPT_6_LUNA_PROMPT_CACHE_READ,
    GPT_6_LUNA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_LUNA_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_SOL_PROMPT_CACHE_WRITE,
    GPT_6_SOL_PROMPT_CACHE_READ,
    GPT_6_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_SOL_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_ASTRA_PROMPT_CACHE_WRITE,
    GPT_6_ASTRA_PROMPT_CACHE_READ,
    GPT_6_ASTRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_ASTRA_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_1_SOL_PROMPT_CACHE_WRITE,
    GPT_6_1_SOL_PROMPT_CACHE_READ,
    GPT_6_1_SOL_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_1_SOL_RESPONSES_WEB_SEARCH_MEDIUM,
    GPT_6_1_TERRA_PROMPT_CACHE_WRITE,
    GPT_6_1_TERRA_PROMPT_CACHE_READ,
    GPT_6_1_TERRA_RESPONSES_PROMPT_CACHE_WRITE_12H,
    GPT_6_1_TERRA_RESPONSES_WEB_SEARCH_MEDIUM,
    TEXT_EMBEDDING_3_LARGE_DIMENSIONS,
    GPT_6_LUNA_INPUT_TEXT,
    GPT_6_LUNA_STREAM,
    GPT_6_LUNA_REASONING,
    GPT_6_LUNA_TOOL_CALL,
    GPT_6_LUNA_SERVICE_TIER_FLEX,
    GPT_6_LUNA_SERVICE_TIER_PRIORITY,
    GPT_6_LUNA_RESPONSES_NATIVE_JSON,
    GPT_6_SOL_INPUT_TEXT,
    GPT_6_SOL_STREAM,
    GPT_6_SOL_REASONING,
    GPT_6_SOL_TOOL_CALL,
    GPT_6_SOL_SERVICE_TIER_FLEX,
    GPT_6_SOL_SERVICE_TIER_PRIORITY,
    GPT_6_SOL_RESPONSES_NATIVE_JSON,
    GPT_6_ASTRA_INPUT_TEXT,
    GPT_6_ASTRA_STREAM,
    GPT_6_ASTRA_REASONING,
    GPT_6_ASTRA_SERVICE_TIER_FLEX,
    GPT_6_ASTRA_SERVICE_TIER_PRIORITY,
    GPT_6_ASTRA_RESPONSES_NATIVE_JSON,
    GPT_6_1_SOL_INPUT_TEXT,
    GPT_6_1_SOL_STREAM,
    GPT_6_1_SOL_REASONING,
    GPT_6_1_SOL_SERVICE_TIER_FLEX,
    GPT_6_1_SOL_SERVICE_TIER_PRIORITY,
    GPT_6_1_SOL_RESPONSES_NATIVE_JSON,
)

PARITY: Final[tuple[StreamParityTestCase, ...]] = (
    StreamParityTestCase(plain=GPT_6_1_TERRA_RESPONSES_NATIVE_JSON, streamed=GPT_6_1_TERRA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_1_TERRA_MESSAGES_BRIDGED_JSON, streamed=GPT_6_1_TERRA_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(plain=GATEWAY_REPORTED_COST, streamed=GATEWAY_REPORTED_COST_STREAM),
    StreamParityTestCase(
        plain=GATEWAY_REPORTED_COST_OPERATOR_PRICED, streamed=GATEWAY_REPORTED_COST_OPERATOR_PRICED_STREAM
    ),
    StreamParityTestCase(
        plain=GATEWAY_REPORTED_ZERO_OPERATOR_PRICED, streamed=GATEWAY_REPORTED_ZERO_OPERATOR_PRICED_STREAM
    ),
    StreamParityTestCase(
        plain=GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED,
        streamed=GATEWAY_REPORTED_COST_OPENROUTER_OPERATOR_PRICED_STREAM,
    ),
    StreamParityTestCase(plain=GATEWAY_REPORTED_COST_RESPONSES, streamed=GATEWAY_REPORTED_COST_RESPONSES_STREAM),
    StreamParityTestCase(
        plain=GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED,
        streamed=GATEWAY_REPORTED_COST_RESPONSES_OPERATOR_PRICED_STREAM,
    ),
    StreamParityTestCase(plain=GPT_5_3_CODEX_INPUT_TEXT, streamed=GPT_5_3_CODEX_STREAM),
    StreamParityTestCase(plain=GPT_5_3_CODEX_INPUT_TEXT, streamed=GPT_5_3_CODEX_STREAM_INCOMPLETE),
    StreamParityTestCase(plain=GPT_5_3_CODEX_INPUT_TEXT, streamed=GPT_5_3_CODEX_STREAM_UNVALIDATED),
    StreamParityTestCase(
        plain=GPT_5_3_CODEX_RESPONSE_MODEL_OVERRIDE, streamed=GPT_5_3_CODEX_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=GPT_5_3_CODEX_TOOL_CALL, streamed=GPT_5_3_CODEX_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=GPT_5_4_MINI_INPUT_TEXT, streamed=GPT_5_4_MINI_STREAM),
    StreamParityTestCase(
        plain=GPT_5_4_MINI_RESPONSE_MODEL_OVERRIDE, streamed=GPT_5_4_MINI_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=GPT_5_4_MINI_TOOL_CALL, streamed=GPT_5_4_MINI_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=GPT_5_5_PRO_INPUT_TEXT, streamed=GPT_5_5_PRO_STREAM),
    StreamParityTestCase(plain=GPT_5_5_PRO_INPUT_TEXT, streamed=GPT_5_5_PRO_STREAM_INCOMPLETE),
    StreamParityTestCase(plain=GPT_5_5_PRO_INPUT_TEXT, streamed=GPT_5_5_PRO_STREAM_UNVALIDATED),
    StreamParityTestCase(
        plain=GPT_5_5_PRO_RESPONSE_MODEL_OVERRIDE, streamed=GPT_5_5_PRO_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=GPT_5_5_PRO_TOOL_CALL, streamed=GPT_5_5_PRO_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=GPT_5_6_RESPONSE_MODEL_OVERRIDE, streamed=GPT_5_6_STREAM_RESPONSE_MODEL_OVERRIDE),
    StreamParityTestCase(plain=GPT_5_6_TOOL_CALL, streamed=GPT_5_6_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=GPT_6_SOL_INPUT_TEXT, streamed=GPT_6_SOL_STREAM),
    StreamParityTestCase(plain=GPT_6_LUNA_INPUT_TEXT, streamed=GPT_6_LUNA_STREAM),
    StreamParityTestCase(plain=GPT_6_ASTRA_INPUT_TEXT, streamed=GPT_6_ASTRA_STREAM),
    StreamParityTestCase(plain=GPT_6_1_SOL_INPUT_TEXT, streamed=GPT_6_1_SOL_STREAM),
    StreamParityTestCase(plain=GPT_5_6_TERRA_INPUT_TEXT, streamed=GPT_5_6_TERRA_STREAM),
    StreamParityTestCase(plain=GPT_6_1_TERRA_INPUT_TEXT, streamed=GPT_6_1_TERRA_STREAM),
    StreamParityTestCase(plain=GPT_6_1_SOL_RESPONSES_NATIVE_JSON, streamed=GPT_6_1_SOL_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_LUNA_RESPONSES_NATIVE_JSON, streamed=GPT_6_LUNA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_ASTRA_RESPONSES_NATIVE_JSON, streamed=GPT_6_ASTRA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_5_6_TERRA_RESPONSES_NATIVE_JSON, streamed=GPT_5_6_TERRA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_1_SOL_MESSAGES_BRIDGED_JSON, streamed=GPT_6_1_SOL_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(plain=GPT_6_LUNA_MESSAGES_BRIDGED_JSON, streamed=GPT_6_LUNA_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(plain=GPT_6_ASTRA_MESSAGES_BRIDGED_JSON, streamed=GPT_6_ASTRA_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(
        plain=GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON, streamed=GPT_5_6_TERRA_MESSAGES_BRIDGED_STREAM
    ),
    StreamParityTestCase(plain=GPT_6_2_SOL_INPUT_TEXT, streamed=GPT_6_2_SOL_STREAM),
    StreamParityTestCase(plain=GPT_6_2_SOL_RESPONSES_NATIVE_JSON, streamed=GPT_6_2_SOL_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_2_SOL_MESSAGES_BRIDGED_JSON, streamed=GPT_6_2_SOL_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(plain=GPT_6_2_ASTRA_INPUT_TEXT, streamed=GPT_6_2_ASTRA_STREAM),
    StreamParityTestCase(plain=GPT_6_3_ASTRA_INPUT_TEXT, streamed=GPT_6_3_ASTRA_STREAM),
    StreamParityTestCase(plain=GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON, streamed=GPT_6_2_ASTRA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON, streamed=GPT_6_3_ASTRA_RESPONSES_NATIVE_STREAM),
    StreamParityTestCase(plain=GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON, streamed=GPT_6_2_ASTRA_MESSAGES_BRIDGED_STREAM),
    StreamParityTestCase(plain=GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON, streamed=GPT_6_3_ASTRA_MESSAGES_BRIDGED_STREAM),
)

BRIDGE_COST_PARITY: Final[tuple[BridgeCostParityTestCase, ...]] = (
    BridgeCostParityTestCase(native=GPT_6_1_TERRA_RESPONSES_NATIVE_JSON, bridged=GPT_6_1_TERRA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(
        native=GPT_6_1_TERRA_RESPONSES_NATIVE_STREAM, bridged=GPT_6_1_TERRA_MESSAGES_BRIDGED_STREAM
    ),
    BridgeCostParityTestCase(native=GPT_6_1_TERRA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_1_TERRA_CHAT_BRIDGED_JSON),
    *bridge_pairs(
        (
            GPT_5_6_RESPONSES_NATIVE_JSON,
            GPT_5_6_RESPONSES_CACHE_READ,
            GPT_5_6_RESPONSES_REASONING,
            GPT_5_6_RESPONSES_STREAM,
            GPT_5_6_RESPONSES_STREAM_CACHE_READ,
        ),
        ("/v1/messages",),
    ),
    *bridge_pairs(
        (
            GPT_5_6_RESPONSES_NATIVE_JSON,
            GPT_5_6_RESPONSES_CACHE_READ,
            GPT_5_6_RESPONSES_REASONING,
            GPT_5_6_RESPONSES_STREAM,
            GPT_5_6_RESPONSES_STREAM_CACHE_READ,
        ),
        ("/v1/chat/completions",),
        deployment=Deployment(model="openai/responses/gpt-5.6"),
    ),
    BridgeCostParityTestCase(native=GPT_6_SOL_RESPONSES_NATIVE_JSON, bridged=GPT_6_SOL_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_LUNA_RESPONSES_NATIVE_JSON, bridged=GPT_6_LUNA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_ASTRA_RESPONSES_NATIVE_JSON, bridged=GPT_6_ASTRA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_1_SOL_RESPONSES_NATIVE_JSON, bridged=GPT_6_1_SOL_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_5_6_TERRA_RESPONSES_NATIVE_JSON, bridged=GPT_5_6_TERRA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_1_SOL_RESPONSES_NATIVE_STREAM, bridged=GPT_6_1_SOL_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(native=GPT_6_LUNA_RESPONSES_NATIVE_STREAM, bridged=GPT_6_LUNA_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(native=GPT_6_ASTRA_RESPONSES_NATIVE_STREAM, bridged=GPT_6_ASTRA_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(
        native=GPT_5_6_TERRA_RESPONSES_NATIVE_STREAM, bridged=GPT_5_6_TERRA_MESSAGES_BRIDGED_STREAM
    ),
    BridgeCostParityTestCase(native=GPT_6_SOL_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_SOL_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_LUNA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_LUNA_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_ASTRA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_ASTRA_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_1_SOL_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_1_SOL_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(
        native=GPT_5_6_TERRA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_5_6_TERRA_CHAT_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(native=GPT_6_2_SOL_RESPONSES_NATIVE_JSON, bridged=GPT_6_2_SOL_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_2_SOL_RESPONSES_NATIVE_STREAM, bridged=GPT_6_2_SOL_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(native=GPT_6_2_SOL_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_2_SOL_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_2_ASTRA_RESPONSES_NATIVE_JSON, bridged=GPT_6_2_ASTRA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_3_ASTRA_RESPONSES_NATIVE_JSON, bridged=GPT_6_3_ASTRA_MESSAGES_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_2_ASTRA_RESPONSES_NATIVE_STREAM, bridged=GPT_6_2_ASTRA_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(native=GPT_6_3_ASTRA_RESPONSES_NATIVE_STREAM, bridged=GPT_6_3_ASTRA_MESSAGES_BRIDGED_STREAM),
    BridgeCostParityTestCase(native=GPT_6_2_ASTRA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_2_ASTRA_CHAT_BRIDGED_JSON),
    BridgeCostParityTestCase(native=GPT_6_3_ASTRA_RESPONSES_DEPLOYMENT_JSON, bridged=GPT_6_3_ASTRA_CHAT_BRIDGED_JSON),
)
