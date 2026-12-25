"""vertex_ai cost tracking cases, one CostTrackingTestCase literal per request shape (moved from cost_tracking_cases.json).

PARITY pairs the streamed case with its plain twin where both bill the same row."""

import json
from typing import Final, Literal, cast

from integration.cost_calculation.bridge_cost_parity.case import BridgeCostParityTestCase, bridge_pairs
from integration.cost_calculation.cases.anthropic import (
    CLAUDE_FABLE_5_1_CACHE_READ,
    CLAUDE_FABLE_5_1_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_1_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_1_INPUT_TEXT,
    CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    CLAUDE_FABLE_5_1_STREAM,
    CLAUDE_FABLE_5_1_THINKING,
    CLAUDE_FABLE_5_1_TOOL_CALL,
    CLAUDE_FABLE_5_2_CACHE_READ,
    CLAUDE_FABLE_5_2_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_2_INPUT_TEXT,
    CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    CLAUDE_FABLE_5_2_STREAM,
    CLAUDE_FABLE_5_2_THINKING,
    CLAUDE_FABLE_5_2_TOOL_CALL,
    CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    CLAUDE_OPUS_5_5_CACHE_READ,
    CLAUDE_OPUS_5_6_CACHE_READ,
    CLAUDE_OPUS_5_5_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_6_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_6_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_5_INPUT_TEXT,
    CLAUDE_OPUS_5_6_INPUT_TEXT,
    CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    CLAUDE_OPUS_5_5_STREAM,
    CLAUDE_OPUS_5_6_STREAM,
    CLAUDE_OPUS_5_5_THINKING,
    CLAUDE_OPUS_5_6_THINKING,
    CLAUDE_OPUS_5_5_TOOL_CALL,
    CLAUDE_OPUS_5_6_TOOL_CALL,
    CLAUDE_SONNET_5_5_CACHE_READ,
    CLAUDE_SONNET_5_6_CACHE_READ,
    CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_6_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_6_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_5_INPUT_TEXT,
    CLAUDE_SONNET_5_6_INPUT_TEXT,
    CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    CLAUDE_SONNET_5_5_STREAM,
    CLAUDE_SONNET_5_6_STREAM,
    CLAUDE_SONNET_5_5_THINKING,
    CLAUDE_SONNET_5_6_THINKING,
    CLAUDE_SONNET_5_5_TOOL_CALL,
    CLAUDE_SONNET_5_6_TOOL_CALL,
)
from integration.cost_calculation.cost_tracking_case import (
    CostTrackingTestCase,
    Deployment,
    ExactExpected,
    JsonResponse,
    RecountExpected,
    RecountRates,
    SseResponse,
)
from integration.cost_calculation.stream_parity.case import StreamParityTestCase, sse_frames
from pydantic import JsonValue


def _gemini_case_response(
    response: JsonResponse | SseResponse,
    model_version: str,
    usage_fields: dict[str, JsonValue] | None = None,
) -> JsonResponse | SseResponse:
    match response:
        case JsonResponse():
            usage: Final = response.body.get("usageMetadata")
            body: Final = {**response.body, "modelVersion": model_version}
            return response.model_copy(
                update={
                    "body": {
                        **body,
                        **(
                            {
                                "usageMetadata": {
                                    **cast(dict[str, JsonValue], usage),
                                    **usage_fields,
                                }
                            }
                            if usage_fields is not None and isinstance(usage, dict)
                            else {}
                        ),
                    }
                }
            )
        case SseResponse():
            return response.model_copy(
                update={
                    "frames": tuple(
                        _gemini_case_frame(frame, model_version, usage_fields) for frame in response.frames
                    )
                }
            )


def _gemini_case_frame(frame: str, model_version: str, usage_fields: dict[str, JsonValue] | None) -> str:
    replaced: Final = frame.replace("gemini-3.8-flash", model_version)
    if usage_fields is None:
        return replaced
    prefix, separator, payload = replaced.partition("data: ")
    if not separator or payload == "[DONE]":
        return replaced
    event: Final = cast(dict[str, JsonValue], json.loads(payload))
    usage: Final = event.get("usageMetadata")
    if not isinstance(usage, dict):
        return replaced
    return f"{prefix}data: {json.dumps({**event, 'usageMetadata': {**usage, **usage_fields}})}"


def _gemini_case(
    sibling: CostTrackingTestCase,
    name: str,
    model: str,
    expected: ExactExpected,
    *,
    usage_fields: dict[str, JsonValue] | None = None,
    model_version: str = "gemini-3.1-pro-preview",
) -> CostTrackingTestCase:
    return sibling.model_copy(
        update={
            "name": name,
            "model": model,
            "response": _gemini_case_response(
                cast(JsonResponse | SseResponse, sibling.response), model_version, usage_fields
            ),
            "expected": expected,
        }
    )


def _vertex_claude_usage(
    input_tokens: int,
    output_tokens: int,
    *,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    ephemeral_5m_input_tokens: int = 0,
    ephemeral_1h_input_tokens: int = 0,
    thinking_tokens: int = 0,
    speed: str | None = None,
) -> dict[str, JsonValue]:
    return {
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_creation": {
            "ephemeral_5m_input_tokens": ephemeral_5m_input_tokens,
            "ephemeral_1h_input_tokens": ephemeral_1h_input_tokens,
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {"thinking_tokens": thinking_tokens},
        **({"speed": speed} if speed is not None else {}),
    }


def _vertex_claude_shape_case(
    sibling: CostTrackingTestCase,
    name: str,
    model: str,
    usage: dict[str, JsonValue],
    expected: ExactExpected,
    response_content: list[dict[str, JsonValue]] | None = None,
    adaptive_thinking: bool = False,
    thinking_effort: str = "medium",
) -> CostTrackingTestCase:
    response: Final = cast(JsonResponse, sibling.response)
    request: Final = (
        {
            **{
                key: value
                for key, value in sibling.request.items()
                if key not in {"reasoning_effort", "allowed_openai_params"}
            },
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": thinking_effort},
            "allowed_openai_params": ["thinking", "output_config"],
        }
        if adaptive_thinking
        else sibling.request
    )
    body: Final = {
        key: value
        for key, value in {
            **response.body,
            "model": model.rsplit("/", 1)[-1],
            "usage": usage,
            **({"content": response_content} if response_content is not None else {}),
        }.items()
        if key != "diagnostics"
    }
    return sibling.model_copy(
        update={
            "name": name,
            "model": model,
            "request": request,
            "response": response.model_copy(update={"body": body}),
            "expected": expected,
        }
    )


def _vertex_claude_stream_response(
    model: str, stop_reason: str, text_deltas: tuple[str, ...], speed: str | None = None
) -> SseResponse:
    text_frames: Final = (
        (
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            *(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": text},
                }
                for text in text_deltas
            ),
            {"type": "content_block_stop", "index": 1},
        )
        if text_deltas
        else ()
    )
    return SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            *(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_$REQUEST_ID",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "container": None,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "stop_details": None,
                        "usage": {
                            "input_tokens": 1840,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                            "output_tokens": 0,
                            **({"speed": speed} if speed is not None else {}),
                        },
                    },
                },
                {"type": "ping"},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "scripted signature"}},
                {"type": "content_block_stop", "index": 0},
                *text_frames,
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                        "stop_details": None,
                        "container": None,
                    },
                    "usage": {
                        "input_tokens": 1840,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 412,
                        "output_tokens_details": {"thinking_tokens": 0},
                    },
                },
                {"type": "message_stop"},
            )
        ),
    )


# gemini-3.1-pro
GEMINI_3_1_PRO_INPUT_TEXT: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "5fdf6b7dd9b9 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 5fdf6b7dd9b9"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "trafficType": "ON_DEMAND",
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_CACHE_READ: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "bb9b95a5e878 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer bb9b95a5e878"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12928,
                "candidatesTokenCount": 380,
                "totalTokenCount": 13308,
                "cachedContentTokenCount": 12288,
                "trafficType": "ON_DEMAND",
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12928}],
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 380}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.00871248, input_cost=0.00392448, output_cost=0.004788, prompt_tokens=12928, completion_tokens=380
    ),
)

GEMINI_3_1_PRO_AUDIO_INPUT: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-audio_input",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "eccb8318be2d summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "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",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer eccb8318be2d"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1546,
                "candidatesTokenCount": 210,
                "totalTokenCount": 1756,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 96},
                    {"modality": "AUDIO", "tokenCount": 1450},
                ],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0067626, input_cost=0.0041166, output_cost=0.002646, prompt_tokens=1546, completion_tokens=210
    ),
)

GEMINI_3_1_PRO_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-image_input",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "f50f723a74f1 summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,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",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer f50f723a74f1"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 2116,
                "candidatesTokenCount": 240,
                "totalTokenCount": 2356,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 310},
                    {"modality": "IMAGE", "tokenCount": 1806},
                ],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0078288, input_cost=0.0048048, output_cost=0.003024, prompt_tokens=2116, completion_tokens=240
    ),
)

GEMINI_3_1_PRO_REASONING: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-reasoning",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "a09586282605 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer a09586282605"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1240,
                "candidatesTokenCount": 560,
                "thoughtsTokenCount": 3480,
                "totalTokenCount": 5280,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1240}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.05664, input_cost=0.002604, output_cost=0.054036, prompt_tokens=1240, completion_tokens=4040
    ),
)

GEMINI_3_1_PRO_TIERED_INPUT_ABOVE_200K: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-tiered_input_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "7972fad2f18c summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 7972fad2f18c"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 204800,
                "candidatesTokenCount": 620,
                "totalTokenCount": 205420,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 204800}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.871878, input_cost=0.86016, output_cost=0.011718, prompt_tokens=204800, completion_tokens=620
    ),
)

GEMINI_3_1_PRO_TIERED_CACHE_READ_ABOVE_200K: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-tiered_cache_read_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "c6ae4eac7c46 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer c6ae4eac7c46"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 205824,
                "candidatesTokenCount": 480,
                "totalTokenCount": 206304,
                "cachedContentTokenCount": 201728,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 205824}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.11100096, input_cost=0.10192896, output_cost=0.009072, prompt_tokens=205824, completion_tokens=480
    ),
)

GEMINI_3_1_PRO_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "afc20048852d summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer afc20048852d"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "trafficType": "ON_DEMAND_FLEX",
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0045276, input_cost=0.001932, output_cost=0.0025956, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "c45311f260f5 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer c45311f260f5"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "trafficType": "ON_DEMAND_PRIORITY",
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.011319, input_cost=0.00483, output_cost=0.006489, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "73631ea17d2b summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"googleSearch": {}}],
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 73631ea17d2b"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                    "groundingMetadata": {"webSearchQueries": ["query 0", "query 1", "query 2"]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.1140552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_GOOGLE_MAPS_GROUNDING: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-google_maps_grounding",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "5c6ab7918d5a summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"googleMaps": {}}],
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 5c6ab7918d5a"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                    "groundingMetadata": {
                        "webSearchQueries": ["maps query 0"],
                        "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=0"}}],
                        "googleMapsWidgetContextToken": "token_$REQUEST_ID",
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0340552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_FALLBACK_VIDEO_TOKENS_AT_INPUT_RATE: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-fallback_video_tokens_at_input_rate",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "5fc254e9189f summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:video/mp4;base64,AAAAGGZ0eXBpc29tAAACAGlzb21pc282AAACCG1kYXQNFBsiKTA3PkVMU1phaG92fYSLkpmgp661vMPK0djf5u30+wIJEBceJSwzOkFIT1ZdZGtyeYCHjpWco6qxuL/GzdTb4unw9/4FDBMaISgvNj1ES1JZYGdudXyDipGYn6attLvCydDX3uXs8/oBCA8WHSQrMjlAR05VXGNqcXh/ho2Um6KpsLe+xczT2uHo7/b9BAsSGSAnLjU8Q0pRWF9mbXR7gomQl56lrLO6wcjP1t3k6/L5AAcOFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzeoGIj5adpKuyucDHztXc4+rx+P8GDRQbIikwNz5FTFNaYWhvdn2Ei5KZoKeutbzDytHY3+bt9PsCCRAXHiUsMzpBSE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8g4qRmJ+mrbS7wsnQ197l7PP6AQgPFh0kKzI5QEdOVVxjanF4f4aNlJuiqbC3vsXM09rh6O/2/QQLEhkgJy41PENKUVhfZm10e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcIyoxOD9GTVRbYmlwd36FjJOaoaivtr3Ey9LZ4Ofu9fwDChEYHyYtNDtCSVBXXmVsc3qBiI+WnaSrsrnAx87V3OPq8fj/Bg==",
                            "format": "mp4",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 5fc254e9189f"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 8060,
                "candidatesTokenCount": 300,
                "totalTokenCount": 8360,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 140},
                    {"modality": "VIDEO", "tokenCount": 7920},
                ],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.020706, input_cost=0.016926, output_cost=0.00378, prompt_tokens=8060, completion_tokens=300
    ),
)

GEMINI_3_1_PRO_FALLBACK_VIDEO_TOKENS_ABOVE_200K: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-fallback_video_tokens_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "a7c1e02d9b44 summarize the attached hour-long recording in one line",
                    },
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:video/mp4;base64,AAAAGGZ0eXBpc29tAAACAGlzb21pc282AAACCG1kYXQNFBsiKTA3PkVMU1phaG92fYSLkpmgp661vMPK0djf5u30+wIJEBceJSwzOkFIT1ZdZGtyeYCHjpWco6qxuL/GzdTb4unw9/4FDBMaISgvNj1ES1JZYGdudXyDipGYn6attLvCydDX3uXs8/oBCA8WHSQrMjlAR05VXGNqcXh/ho2Um6KpsLe+xczT2uHo7/b9BAsSGSAnLjU8Q0pRWF9mbXR7gomQl56lrLO6wcjP1t3k6/L5AAcOFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzeoGIj5adpKuyucDHztXc4+rx+P8GDRQbIikwNz5FTFNaYWhvdn2Ei5KZoKeutbzDytHY3+bt9PsCCRAXHiUsMzpBSE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8g4qRmJ+mrbS7wsnQ197l7PP6AQgPFh0kKzI5QEdOVVxjanF4f4aNlJuiqbC3vsXM09rh6O/2/QQLEhkgJy41PENKUVhfZm10e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcIyoxOD9GTVRbYmlwd36FjJOaoaivtr3Ey9LZ4Ofu9fwDChEYHyYtNDtCSVBXXmVsc3qBiI+WnaSrsrnAx87V3OPq8fj/Bg==",
                            "format": "mp4",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer a7c1e02d9b44"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 250000,
                "candidatesTokenCount": 300,
                "totalTokenCount": 250300,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 10000},
                    {"modality": "VIDEO", "tokenCount": 240000},
                ],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=1.05567, input_cost=1.05, output_cost=0.00567, prompt_tokens=250000, completion_tokens=300
    ),
)

GEMINI_3_1_PRO_STREAM: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "52b6a80ff038 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 52b6a80ff038"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "trafficType": "ON_DEMAND",
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
                },
                "modelVersion": "gemini-3.1-pro",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "4985d6423ec4 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 4985d6423ec4"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            }
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=2.1e-06, output_cost_per_token=1.26e-05)),
)

GEMINI_3_1_PRO_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "11bca0892f81 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {
                                            "city": "Berlin",
                                            "days": 7,
                                            "units": "metric",
                                            "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                        },
                                    }
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            }
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=2.1e-06, output_cost_per_token=1.26e-05)),
)

GEMINI_3_1_PRO_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "4c92224d4b84 summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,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",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 4c92224d4b84"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            }
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=2.1e-06, output_cost_per_token=1.26e-05)),
)

GEMINI_3_1_PRO_PROMPT_BLOCKED: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-prompt_blocked",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "6c159519a099 summarize the attached material in one line and name the city weather",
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
            "promptFeedback": {
                "blockReason": "SAFETY",
                "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": True}],
            },
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 0,
                "totalTokenCount": 1840,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.003864, input_cost=0.003864, output_cost=0.0, prompt_tokens=1840, completion_tokens=0
    ),
)

GEMINI_3_1_PRO_STREAM_PROMPT_BLOCKED: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_prompt_blocked",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "7df769816861 summarize the attached material in one line and name the city weather",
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
                "promptFeedback": {
                    "blockReason": "SAFETY",
                    "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": True}],
                },
                "modelVersion": "gemini-3.1-pro",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 1840,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.1-pro",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.003864, input_cost=0.003864, output_cost=0.0, prompt_tokens=1840, completion_tokens=0
    ),
)

GEMINI_3_1_PRO_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "956e05125691 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 956e05125691"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "2048ef936293 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 2048ef936293"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.8-flash",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_TOOL_CALL: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "2a68816dc8ea summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {
                                        "city": "Berlin",
                                        "days": 7,
                                        "units": "metric",
                                        "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                    },
                                }
                            }
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "7ba6668f10df summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {
                                            "city": "Berlin",
                                            "days": 7,
                                            "units": "metric",
                                            "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                        },
                                    }
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.1-pro",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_1_PRO_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="gemini-3.1-pro-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="gemini-3.1-pro",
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
                        "text": "54e6d8c321ef summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 54e6d8c321ef"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 8314,
                    "candidatesTokenCount": 412,
                    "thoughtsTokenCount": 900,
                    "totalTokenCount": 9626,
                    "cachedContentTokenCount": 6144,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 7984},
                        {"modality": "AUDIO", "tokenCount": 330},
                    ],
                },
                "modelVersion": "gemini-3.1-pro",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.02338644, input_cost=0.00604524, output_cost=0.0173412, prompt_tokens=8314, completion_tokens=1312
    ),
)


# gemini-3.8-flash
GEMINI_3_8_FLASH_INPUT_TEXT: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "e7c21c357fb0 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer e7c21c357fb0"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
                "trafficType": "ON_DEMAND",
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_CACHE_READ: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "c58ea8fe6a99 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer c58ea8fe6a99"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12928,
                "candidatesTokenCount": 380,
                "totalTokenCount": 13308,
                "cachedContentTokenCount": 12288,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12928}],
                "cacheTokensDetails": [{"modality": "TEXT", "tokenCount": 12288}],
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 380}],
                "trafficType": "ON_DEMAND",
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.002157376, input_cost=0.000971776, output_cost=0.0011856, prompt_tokens=12928, completion_tokens=380
    ),
)




GEMINI_3_8_FLASH_SERVICE_TIER_FLEX: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-service_tier_flex",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "0009f5ac891e summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 0009f5ac891e"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "trafficType": "ON_DEMAND_FLEX",
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.00112112, input_cost=0.0004784, output_cost=0.00064272, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "057d8b15b597 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 057d8b15b597"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                "trafficType": "ON_DEMAND_PRIORITY",
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.0028028, input_cost=0.001196, output_cost=0.0016068, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_WEB_SEARCH_PER_PROMPT: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-web_search_per_prompt",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "c409248006ff summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"googleSearch": {}}],
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer c409248006ff"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                    "groundingMetadata": {"webSearchQueries": ["query 0", "query 1", "query 2"]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.10724224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_GOOGLE_MAPS_GROUNDING: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-google_maps_grounding",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "cdcfe11184ca summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"googleMaps": {}}],
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer cdcfe11184ca"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                    "groundingMetadata": {
                        "webSearchQueries": ["maps query 0"],
                        "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=0"}}],
                        "googleMapsWidgetContextToken": "token_$REQUEST_ID",
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.02724224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_FALLBACK_IMAGE_TOKENS_AT_INPUT_RATE: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-fallback_image_tokens_at_input_rate",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "59106006ecc4 summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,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",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 59106006ecc4"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 2116,
                "candidatesTokenCount": 240,
                "totalTokenCount": 2356,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 310},
                    {"modality": "IMAGE", "tokenCount": 1806},
                ],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.00184912, input_cost=0.00110032, output_cost=0.0007488, prompt_tokens=2116, completion_tokens=240
    ),
)

GEMINI_3_8_FLASH_STREAM: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "02cc764f4300 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 02cc764f4300"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
                    "trafficType": "ON_DEMAND",
                },
                "modelVersion": "gemini-3.8-flash",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "60f7b65abfa3 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 60f7b65abfa3"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            }
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=5.2e-07, output_cost_per_token=3.12e-06),
        prompt_tokens=48,
        completion_tokens=12,
    ),
)

GEMINI_3_8_FLASH_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "18632b64dd03 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {
                                            "city": "Berlin",
                                            "days": 7,
                                            "units": "metric",
                                            "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                        },
                                    }
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            }
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=5.2e-07, output_cost_per_token=3.12e-06), min_completion_tokens=60
    ),
)

GEMINI_3_8_FLASH_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "a3126f19100d summarize the attached material in one line and name the city weather",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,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",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer a3126f19100d"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            }
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=5.2e-07, output_cost_per_token=3.12e-06),
        prompt_tokens=302,
        completion_tokens=10,
    ),
)

GEMINI_3_8_FLASH_PROMPT_BLOCKED: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-prompt_blocked",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "899380691bc7 summarize the attached material in one line and name the city weather",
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
            "promptFeedback": {
                "blockReason": "SAFETY",
                "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": True}],
            },
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 0,
                "totalTokenCount": 1840,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.0009568, input_cost=0.0009568, output_cost=0.0, prompt_tokens=1840, completion_tokens=0
    ),
)

GEMINI_3_8_FLASH_STREAM_PROMPT_BLOCKED: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_prompt_blocked",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "4c9331e5da39 summarize the attached material in one line and name the city weather",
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
                "promptFeedback": {
                    "blockReason": "SAFETY",
                    "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": True}],
                },
                "modelVersion": "gemini-3.8-flash",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 1840,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.8-flash",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0009568, input_cost=0.0009568, output_cost=0.0, prompt_tokens=1840, completion_tokens=0
    ),
)

GEMINI_3_8_FLASH_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "4972a11cd52d summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {"parts": [{"text": "scripted answer 4972a11cd52d"}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.1-pro",
        },
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "0908445fc9e7 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer 0908445fc9e7"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.1-pro",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0090552, input_cost=0.003864, output_cost=0.0051912, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_TOOL_CALL: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "151d9709f7f7 summarize the attached material in one line and name the city weather",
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
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {
                                        "city": "Berlin",
                                        "days": 7,
                                        "units": "metric",
                                        "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                    },
                                }
                            }
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1840,
                "candidatesTokenCount": 412,
                "totalTokenCount": 2252,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
            },
            "modelVersion": "gemini-3.8-flash",
        },
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "9253170bf979 summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {
                                            "city": "Berlin",
                                            "days": 7,
                                            "units": "metric",
                                            "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                                        },
                                    }
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.8-flash",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.00224224, input_cost=0.0009568, output_cost=0.00128544, prompt_tokens=1840, completion_tokens=412
    ),
)

GEMINI_3_8_FLASH_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.8-flash-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.8-flash",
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
                        "text": "e31c97cab9cc summarize the attached material in one line and name the city weather",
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
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer e31c97cab9cc"}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.8-flash",
            },
            {
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 8314,
                    "candidatesTokenCount": 692,
                    "thoughtsTokenCount": 900,
                    "totalTokenCount": 9906,
                    "cachedContentTokenCount": 6144,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 7984},
                        {"modality": "AUDIO", "tokenCount": 330},
                    ],
                    "candidatesTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 412},
                        {"modality": "AUDIO", "tokenCount": 280},
                    ],
                },
                "modelVersion": "gemini-3.8-flash",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.005946928, input_cost=0.001447888, output_cost=0.00449904, prompt_tokens=8314, completion_tokens=1592
    ),
)


# text-embedding-006
VERTEX_EMBEDDINGS_TEXT_006: Final = CostTrackingTestCase(
    name="vertex-embeddings-text-006",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="text-embedding-006",
    endpoint="/v1/embeddings",
    request={"model": "$MODEL", "input": "vertex embedding"},
    response=JsonResponse(
        content_type="application/json",
        body={
            "predictions": [
                {"embeddings": {"values": [0.1, 0.2, 0.3], "statistics": {"token_count": 7, "truncated": False}}}
            ]
        },
    ),
    expected=ExactExpected(
        spend=7.4899999999999994e-06,
        input_cost=7.4899999999999994e-06,
        output_cost=0.0,
        prompt_tokens=7,
        completion_tokens=0,
    ),
)


VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT: Final = CLAUDE_SONNET_5_5_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-5-input_text",
        "model": "vertex_ai/claude-sonnet-5-5",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-sonnet-5-5",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"}],
                "container": None,
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "speed": "standard",
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.01326, input_cost=0.006256, output_cost=0.007004, prompt_tokens=1840, completion_tokens=412
        ),
    }
)
VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT: Final = CLAUDE_SONNET_5_6_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-6-input_text",
        "model": "vertex_ai/claude-sonnet-5-6",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-sonnet-5-6",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"}],
                "container": None,
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "speed": "standard",
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.01248, input_cost=0.005888, output_cost=0.006592, prompt_tokens=1840, completion_tokens=412
        ),
    }
)
VERTEX_AI_CLAUDE_SONNET_5_5_STREAM: Final = CLAUDE_SONNET_5_5_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-5-stream",
        "model": "vertex_ai/claude-sonnet-5-5",
        "response": _vertex_claude_stream_response("claude-sonnet-5-5", "max_tokens", (), speed="standard"),
        "expected": VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_SONNET_5_6_STREAM: Final = CLAUDE_SONNET_5_6_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-6-stream",
        "model": "vertex_ai/claude-sonnet-5-6",
        "response": _vertex_claude_stream_response("claude-sonnet-5-6", "max_tokens", (), speed="standard"),
        "expected": VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT: Final = CLAUDE_OPUS_5_5_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-5-input_text",
        "model": "vertex_ai/claude-opus-5-5",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-opus-5-5",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
                    {"type": "text", "text": "scripted answer for cost fixtures"},
                ],
                "container": None,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "speed": "standard",
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.02808, input_cost=0.013248, output_cost=0.014832, prompt_tokens=1840, completion_tokens=412
        ),
    }
)
VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT: Final = CLAUDE_OPUS_5_6_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-6-input_text",
        "model": "vertex_ai/claude-opus-5-6",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-opus-5-6",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
                    {"type": "text", "text": "scripted answer for cost fixtures"},
                ],
                "container": None,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "speed": "standard",
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.0234, input_cost=0.01104, output_cost=0.01236, prompt_tokens=1840, completion_tokens=412
        ),
    }
)
VERTEX_AI_CLAUDE_OPUS_5_5_STREAM: Final = CLAUDE_OPUS_5_5_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-5-stream",
        "model": "vertex_ai/claude-opus-5-5",
        "response": _vertex_claude_stream_response(
            "claude-opus-5-5",
            "end_turn",
            ("scripted ", "answer ", "for ", "cost ", "fixtures", "", "", "", ""),
            speed="standard",
        ),
        "expected": VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_6_STREAM: Final = CLAUDE_OPUS_5_6_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-6-stream",
        "model": "vertex_ai/claude-opus-5-6",
        "response": _vertex_claude_stream_response(
            "claude-opus-5-6",
            "end_turn",
            ("scripted ", "answer ", "for ", "cost ", "fixtures", "", "", "", ""),
            speed="standard",
        ),
        "expected": VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT: Final = CLAUDE_FABLE_5_1_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-1-input_text",
        "model": "vertex_ai/claude-fable-5-1",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-fable-5-1",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"}],
                "container": None,
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
        ),
        "expected": ExactExpected(
            spend=0.0741, input_cost=0.03496, output_cost=0.03914, prompt_tokens=1840, completion_tokens=412
        ),
    }
)
VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT: Final = CLAUDE_FABLE_5_2_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-2-input_text",
        "model": "vertex_ai/claude-fable-5-2",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "model": "claude-fable-5-2",
                "id": "msg_$REQUEST_ID",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"}],
                "container": None,
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "stop_details": None,
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "speed": "standard",
                },
            },
        ),
        "expected": ExactExpected(
        spend=0.05928, input_cost=0.027968, output_cost=0.031312, prompt_tokens=1840, completion_tokens=412
    ),
    }
)
VERTEX_AI_CLAUDE_FABLE_5_1_STREAM: Final = CLAUDE_FABLE_5_1_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-1-stream",
        "model": "vertex_ai/claude-fable-5-1",
        "response": _vertex_claude_stream_response("claude-fable-5-1", "max_tokens", ()),
        "expected": VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_2_STREAM: Final = CLAUDE_FABLE_5_2_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-2-stream",
        "model": "vertex_ai/claude-fable-5-2",
        "response": _vertex_claude_stream_response("claude-fable-5-2", "max_tokens", (), speed="standard"),
        "expected": VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT.expected,
    }
)

VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_5_CACHE_READ,
    "vertex_ai/claude-sonnet-5-5-cache_read",
    "vertex_ai/claude-sonnet-5-5",
    _vertex_claude_usage(input_tokens=14, output_tokens=6, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.00474011, input_cost=0.00463811, output_cost=0.000102, prompt_tokens=27017, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_6_CACHE_READ,
    "vertex_ai/claude-sonnet-5-6-cache_read",
    "vertex_ai/claude-sonnet-5-6",
    _vertex_claude_usage(input_tokens=14, output_tokens=6, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.00446128, input_cost=0.00436528, output_cost=9.6e-05, prompt_tokens=27017, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    "vertex_ai/claude-sonnet-5-5-cache_write_5m",
    "vertex_ai/claude-sonnet-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011
    ),
    ExactExpected(
        spend=0.11494635, input_cost=0.11484435, output_cost=0.000102, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_6_CACHE_WRITE_5M,
    "vertex_ai/claude-sonnet-5-6-cache_write_5m",
    "vertex_ai/claude-sonnet-5-6",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011, speed="standard"
    ),
    ExactExpected(
        spend=0.1081848, input_cost=0.1080888, output_cost=9.6e-05, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    "vertex_ai/claude-sonnet-5-5-cache_write_1h",
    "vertex_ai/claude-sonnet-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011
    ),
    ExactExpected(
        spend=0.1838244, input_cost=0.1837224, output_cost=0.000102, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_6_CACHE_WRITE_1H,
    "vertex_ai/claude-sonnet-5-6-cache_write_1h",
    "vertex_ai/claude-sonnet-5-6",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011, speed="standard"
    ),
    ExactExpected(
        spend=0.1730112, input_cost=0.1729152, output_cost=9.6e-05, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_5_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_5_THINKING,
    "vertex_ai/claude-sonnet-5-5-thinking",
    "vertex_ai/claude-sonnet-5-5",
    _vertex_claude_usage(input_tokens=18, output_tokens=144, thinking_tokens=37, speed="standard"),
    ExactExpected(
        spend=0.0025092, input_cost=0.0000612, output_cost=0.002448, prompt_tokens=18, completion_tokens=144
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_SONNET_5_6_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_6_THINKING,
    "vertex_ai/claude-sonnet-5-6-thinking",
    "vertex_ai/claude-sonnet-5-6",
    _vertex_claude_usage(input_tokens=18, output_tokens=144, thinking_tokens=37, speed="standard"),
    ExactExpected(
        spend=0.0023616, input_cost=5.76e-05, output_cost=0.002304, prompt_tokens=18, completion_tokens=144
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_SONNET_5_5_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_5_TOOL_CALL,
    "vertex_ai/claude-sonnet-5-5-tool_call",
    "vertex_ai/claude-sonnet-5-5",
    _vertex_claude_usage(input_tokens=385, output_tokens=50),
    ExactExpected(
        spend=0.002159, input_cost=0.001309, output_cost=0.00085, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_SONNET_5_6_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_SONNET_5_6_TOOL_CALL,
    "vertex_ai/claude-sonnet-5-6-tool_call",
    "vertex_ai/claude-sonnet-5-6",
    _vertex_claude_usage(input_tokens=385, output_tokens=50, speed="standard"),
    ExactExpected(
        spend=0.002032, input_cost=0.001232, output_cost=0.0008, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_5_CACHE_READ,
    "vertex_ai/claude-opus-5-5-cache_read",
    "vertex_ai/claude-opus-5-5",
    _vertex_claude_usage(input_tokens=14, output_tokens=6, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.01003788, input_cost=0.00982188, output_cost=0.000216, prompt_tokens=27017, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_6_CACHE_READ,
    "vertex_ai/claude-opus-5-6-cache_read",
    "vertex_ai/claude-opus-5-6",
    _vertex_claude_usage(input_tokens=14, output_tokens=6, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.0083649, input_cost=0.0081849, output_cost=0.00018, prompt_tokens=27017, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_5_CACHE_WRITE_5M,
    "vertex_ai/claude-opus-5-5-cache_write_5m",
    "vertex_ai/claude-opus-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011
    ),
    ExactExpected(
        spend=0.2434158, input_cost=0.2431998, output_cost=0.000216, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_6_CACHE_WRITE_5M,
    "vertex_ai/claude-opus-5-6-cache_write_5m",
    "vertex_ai/claude-opus-5-6",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011, speed="standard"
    ),
    ExactExpected(
        spend=0.2028465, input_cost=0.2026665, output_cost=0.00018, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_5_CACHE_WRITE_1H,
    "vertex_ai/claude-opus-5-5-cache_write_1h",
    "vertex_ai/claude-opus-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011
    ),
    ExactExpected(
        spend=0.3892752, input_cost=0.3890592, output_cost=0.000216, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_6_CACHE_WRITE_1H,
    "vertex_ai/claude-opus-5-6-cache_write_1h",
    "vertex_ai/claude-opus-5-6",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011, speed="standard"
    ),
    ExactExpected(
        spend=0.324396, input_cost=0.324216, output_cost=0.00018, prompt_tokens=27025, completion_tokens=6
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_5_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_5_THINKING,
    "vertex_ai/claude-opus-5-5-thinking",
    "vertex_ai/claude-opus-5-5",
    _vertex_claude_usage(input_tokens=18, output_tokens=162, thinking_tokens=66, speed="standard"),
    ExactExpected(
        spend=0.0059616, input_cost=0.0001296, output_cost=0.005832, prompt_tokens=18, completion_tokens=162
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_OPUS_5_6_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_6_THINKING,
    "vertex_ai/claude-opus-5-6-thinking",
    "vertex_ai/claude-opus-5-6",
    _vertex_claude_usage(input_tokens=18, output_tokens=162, thinking_tokens=66, speed="standard"),
    ExactExpected(
        spend=0.004968, input_cost=0.000108, output_cost=0.00486, prompt_tokens=18, completion_tokens=162
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_OPUS_5_5_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_5_TOOL_CALL,
    "vertex_ai/claude-opus-5-5-tool_call",
    "vertex_ai/claude-opus-5-5",
    _vertex_claude_usage(input_tokens=385, output_tokens=50),
    ExactExpected(
        spend=0.004572, input_cost=0.002772, output_cost=0.0018, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_OPUS_5_6_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_OPUS_5_6_TOOL_CALL,
    "vertex_ai/claude-opus-5-6-tool_call",
    "vertex_ai/claude-opus-5-6",
    _vertex_claude_usage(input_tokens=385, output_tokens=50, speed="standard"),
    ExactExpected(
        spend=0.00381, input_cost=0.00231, output_cost=0.0015, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_1_CACHE_READ,
    "vertex_ai/claude-fable-5-1-cache_read",
    "vertex_ai/claude-fable-5-1",
    _vertex_claude_usage(input_tokens=14, output_tokens=5, cache_read_input_tokens=27003),
    ExactExpected(
        spend=0.013567425, input_cost=0.013092425, output_cost=0.000475, prompt_tokens=27017, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_READ: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_2_CACHE_READ,
    "vertex_ai/claude-fable-5-2-cache_read",
    "vertex_ai/claude-fable-5-2",
    _vertex_claude_usage(input_tokens=14, output_tokens=5, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.01085394, input_cost=0.01047394, output_cost=0.00038, prompt_tokens=27017, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_1_CACHE_WRITE_5M,
    "vertex_ai/claude-fable-5-1-cache_write_5m",
    "vertex_ai/claude-fable-5-1",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=5, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011
    ),
    ExactExpected(
        spend=0.64225225, input_cost=0.64177725, output_cost=0.000475, prompt_tokens=27025, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_2_CACHE_WRITE_5M,
    "vertex_ai/claude-fable-5-2-cache_write_5m",
    "vertex_ai/claude-fable-5-2",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=5, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011
    ),
    ExactExpected(
        spend=0.5138018, input_cost=0.5134218, output_cost=0.00038, prompt_tokens=27025, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_1_CACHE_WRITE_1H,
    "vertex_ai/claude-fable-5-1-cache_write_1h",
    "vertex_ai/claude-fable-5-1",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=5, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011
    ),
    ExactExpected(
        spend=1.027159, input_cost=1.026684, output_cost=0.000475, prompt_tokens=27025, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_2_CACHE_WRITE_1H,
    "vertex_ai/claude-fable-5-2-cache_write_1h",
    "vertex_ai/claude-fable-5-2",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=5, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011
    ),
    ExactExpected(
        spend=0.8217272, input_cost=0.8213472, output_cost=0.00038, prompt_tokens=27025, completion_tokens=5
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_1_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_1_THINKING,
    "vertex_ai/claude-fable-5-1-thinking",
    "vertex_ai/claude-fable-5-1",
    _vertex_claude_usage(input_tokens=18, output_tokens=98, thinking_tokens=33),
    ExactExpected(
        spend=0.009652, input_cost=0.000342, output_cost=0.00931, prompt_tokens=18, completion_tokens=98
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_FABLE_5_2_THINKING: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_2_THINKING,
    "vertex_ai/claude-fable-5-2-thinking",
    "vertex_ai/claude-fable-5-2",
    _vertex_claude_usage(input_tokens=18, output_tokens=98, thinking_tokens=33, speed="standard"),
    ExactExpected(
        spend=0.0077216, input_cost=0.0002736, output_cost=0.007448, prompt_tokens=18, completion_tokens=98
    ),
        [
            {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
            {"type": "text", "text": "scripted answer for cost fixtures"},
        ],
    adaptive_thinking=True,
)
VERTEX_AI_CLAUDE_FABLE_5_1_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_1_TOOL_CALL,
    "vertex_ai/claude-fable-5-1-tool_call",
    "vertex_ai/claude-fable-5-1",
    _vertex_claude_usage(input_tokens=385, output_tokens=50),
    ExactExpected(
        spend=0.012065, input_cost=0.007315, output_cost=0.00475, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_FABLE_5_2_TOOL_CALL: Final = _vertex_claude_shape_case(
    CLAUDE_FABLE_5_2_TOOL_CALL,
    "vertex_ai/claude-fable-5-2-tool_call",
    "vertex_ai/claude-fable-5-2",
    _vertex_claude_usage(input_tokens=385, output_tokens=50),
    ExactExpected(
        spend=0.009652, input_cost=0.005852, output_cost=0.0038, prompt_tokens=385, completion_tokens=50
    ),
)

VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT,
    "vertex_ai/claude-haiku-5-5-input_text",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=1840, output_tokens=412, speed="standard"),
    ExactExpected(spend=0.00507, input_cost=0.002392, output_cost=0.002678, prompt_tokens=1840, completion_tokens=412),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_STREAM: Final = VERTEX_AI_CLAUDE_SONNET_5_5_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-haiku-5-5-stream",
        "model": "vertex_ai/claude-haiku-5-5",
        "response": _vertex_claude_stream_response(
            "claude-haiku-5-5", "end_turn", ("scripted answer",), speed="standard"
        ),
        "expected": VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_READ: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_READ,
    "vertex_ai/claude-haiku-5-5-cache_read",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=14, output_tokens=6, cache_read_input_tokens=27003, speed="standard"),
    ExactExpected(
        spend=0.00356759,
        input_cost=0.00352859,
        output_cost=0.000039,
        prompt_tokens=27017,
        completion_tokens=6,
        cache_read_cost=0.00351039,
    ),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_TIERED_INPUT_ABOVE_100K: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT,
    "vertex_ai/claude-haiku-5-5-tiered_input_above_100k",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=150000, output_tokens=480),
    ExactExpected(
        spend=0.9906,
        input_cost=0.975,
        output_cost=0.0156,
        prompt_tokens=150000,
        completion_tokens=480,
    ),
    response_content=[
        {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
        {"type": "text", "text": "scripted answer for cost fixtures"},
    ],
)
VERTEX_AI_CLAUDE_HAIKU_5_5_TIERED_CACHE_READ_ABOVE_100K: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_READ,
    "vertex_ai/claude-haiku-5-5-tiered_cache_read_above_100k",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=4096, output_tokens=480, cache_read_input_tokens=110592),
    ExactExpected(
        spend=0.1141088,
        input_cost=0.0985088,
        output_cost=0.0156,
        prompt_tokens=114688,
        completion_tokens=480,
        cache_read_cost=0.0718848,
    ),
    response_content=[
        {"type": "thinking", "thinking": "scripted thought", "signature": "scripted signature"},
        {"type": "text", "text": "scripted answer for cost fixtures"},
    ],
)
VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_WRITE_5M: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    "vertex_ai/claude-haiku-5-5-cache_write_5m",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_5m_input_tokens=27011
    ),
    ExactExpected(
        spend=0.043950075,
        input_cost=0.043911075,
        output_cost=0.000039,
        prompt_tokens=27025,
        completion_tokens=6,
        cache_creation_cost=0.043892875,
    ),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_WRITE_1H: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    "vertex_ai/claude-haiku-5-5-cache_write_1h",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(
        input_tokens=14, output_tokens=6, cache_creation_input_tokens=27011, ephemeral_1h_input_tokens=27011
    ),
    ExactExpected(
        spend=0.0702858,
        input_cost=0.0702468,
        output_cost=0.000039,
        prompt_tokens=27025,
        completion_tokens=6,
        cache_creation_cost=0.0702286,
    ),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_THINKING: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_THINKING,
    "vertex_ai/claude-haiku-5-5-thinking",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=18, output_tokens=144, thinking_tokens=37, speed="standard"),
    ExactExpected(
        spend=0.0009594, input_cost=0.0000234, output_cost=0.000936, prompt_tokens=18, completion_tokens=144
    ),
    adaptive_thinking=True,
    thinking_effort="low",
)
VERTEX_AI_CLAUDE_HAIKU_5_5_TOOL_CALL: Final = _vertex_claude_shape_case(
    VERTEX_AI_CLAUDE_SONNET_5_5_TOOL_CALL,
    "vertex_ai/claude-haiku-5-5-tool_call",
    "vertex_ai/claude-haiku-5-5",
    _vertex_claude_usage(input_tokens=385, output_tokens=50),
    ExactExpected(
        spend=0.0008255, input_cost=0.0005005, output_cost=0.000325, prompt_tokens=385, completion_tokens=50
    ),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT: Final = CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-haiku-5-5-messages_input_text",
        "model": "vertex_ai/claude-haiku-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_STREAM: Final = CLAUDE_HAIKU_5_5_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-haiku-5-5-messages_stream",
        "model": "vertex_ai/claude-haiku-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_HAIKU_5_5_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT.expected,
    }
)

VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT: Final = CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-1-messages_input_text",
        "model": "vertex_ai/claude-fable-5-1",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT: Final = CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-2-messages_input_text",
        "model": "vertex_ai/claude-fable-5-2",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_STREAM: Final = CLAUDE_FABLE_5_1_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-1-messages_stream",
        "model": "vertex_ai/claude-fable-5-1",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_FABLE_5_1_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_STREAM: Final = CLAUDE_FABLE_5_2_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-fable-5-2-messages_stream",
        "model": "vertex_ai/claude-fable-5-2",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_FABLE_5_2_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_FABLE_5_1_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_FABLE_5_2_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT: Final = CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-5-messages_input_text",
        "model": "vertex_ai/claude-opus-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT: Final = CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-6-messages_input_text",
        "model": "vertex_ai/claude-opus-5-6",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_STREAM: Final = CLAUDE_OPUS_5_5_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-5-messages_stream",
        "model": "vertex_ai/claude-opus-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_OPUS_5_5_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_STREAM: Final = CLAUDE_OPUS_5_6_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-opus-5-6-messages_stream",
        "model": "vertex_ai/claude-opus-5-6",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_OPUS_5_6_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_OPUS_5_5_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_OPUS_5_6_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT: Final = CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-5-messages_input_text",
        "model": "vertex_ai/claude-sonnet-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT: Final = CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-6-messages_input_text",
        "model": "vertex_ai/claude-sonnet-5-6",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT.response,
        "expected": VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_STREAM: Final = CLAUDE_SONNET_5_5_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-5-messages_stream",
        "model": "vertex_ai/claude-sonnet-5-5",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_SONNET_5_5_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_STREAM: Final = CLAUDE_SONNET_5_6_MESSAGES_STREAM.model_copy(
    update={
        "name": "vertex_ai/claude-sonnet-5-6-messages_stream",
        "model": "vertex_ai/claude-sonnet-5-6",
        "endpoint": "/v1/messages",
        "response": VERTEX_AI_CLAUDE_SONNET_5_6_STREAM.response,
        "expected": VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT.expected,
    }
)
VERTEX_AI_CLAUDE_SONNET_5_5_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_SONNET_5_6_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_STREAM),
    ("/v1/responses",),
)
VERTEX_AI_CLAUDE_HAIKU_5_5_BRIDGE_PAIRS: Final = bridge_pairs(
    (VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT, VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_STREAM),
    ("/v1/responses",),
)


VERTEX_AI_CLAUDE_DEPLOYMENT_RATES: Final = Deployment(
    input_cost_per_token=1e-06, output_cost_per_token=5e-06, search_cost_per_query=0.01
)


def _vertex_claude_web_search_message(web_search_requests: int) -> JsonResponse:
    return JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "scripted answer for cost fixtures"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "server_tool_use": {"web_search_requests": web_search_requests},
            },
        },
    )


def _vertex_claude_web_search_stream(web_search_requests: int) -> SseResponse:
    return SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer for cost fixtures"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 412, "server_tool_use": {"web_search_requests": web_search_requests}},
            },
            {"type": "message_stop"},
        ),
    )


def _vertex_claude_deployment_web_search_case(
    name: str,
    endpoint: Literal["/v1/chat/completions", "/v1/responses", "/v1/messages"],
    request: dict[str, JsonValue],
    response: JsonResponse | SseResponse,
    tool_usage_cost: float,
    deployment: Deployment = VERTEX_AI_CLAUDE_DEPLOYMENT_RATES,
) -> CostTrackingTestCase:
    return CostTrackingTestCase(
        name=name,
        covers="quota_management.spend_tracking.cost_matrix.logs_cost",
        model="vertex_ai/claude-sonnet-5-5",
        endpoint=endpoint,
        deployment=deployment,
        request={"model": "$MODEL", **request},
        response=response,
        expected=ExactExpected(
            spend=round(0.0039 + tool_usage_cost, 10),
            input_cost=0.00184,
            output_cost=0.00206,
            prompt_tokens=1840,
            completion_tokens=412,
            tool_usage_cost=tool_usage_cost,
        ),
    )


VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL: Final[dict[str, JsonValue]] = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 3,
}

VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH: Final = _vertex_claude_deployment_web_search_case(
    "vertex_ai/claude-sonnet-5-5-deployment_rates_messages_web_search_two_requests",
    "/v1/messages",
    {
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "vertex claude deployment rates messages web search"}],
        "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
    },
    _vertex_claude_web_search_message(2),
    0.02,
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_STREAM: Final = _vertex_claude_deployment_web_search_case(
    "vertex_ai/claude-sonnet-5-5-deployment_rates_messages_web_search_two_requests_stream",
    "/v1/messages",
    {
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "vertex claude deployment rates messages web search stream"}],
        "stream": True,
        "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
    },
    _vertex_claude_web_search_stream(2),
    0.02,
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_ZERO_RATE: Final = (
    _vertex_claude_deployment_web_search_case(
        "vertex_ai/claude-sonnet-5-5-deployment_zero_search_rate_messages_two_requests",
        "/v1/messages",
        {
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "vertex claude deployment zero search rate messages"}],
            "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
        },
        _vertex_claude_web_search_message(2),
        0.0,
        Deployment(input_cost_per_token=1e-06, output_cost_per_token=5e-06, search_cost_per_query=0.0),
    )
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_TOKEN_RATES_ONLY: Final = (
    _vertex_claude_deployment_web_search_case(
        "vertex_ai/claude-sonnet-5-5-deployment_token_rates_only_messages_web_search_two_requests",
        "/v1/messages",
        {
            "max_tokens": 412,
            "messages": [{"role": "user", "content": "vertex claude deployment token rates only messages web search"}],
            "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
        },
        _vertex_claude_web_search_message(2),
        0.034,
        Deployment(input_cost_per_token=1e-06, output_cost_per_token=5e-06),
    )
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_CHAT_WEB_SEARCH: Final = _vertex_claude_deployment_web_search_case(
    "vertex_ai/claude-sonnet-5-5-deployment_rates_chat_web_search_three_requests",
    "/v1/chat/completions",
    {
        "messages": [{"role": "user", "content": "vertex claude deployment rates chat web search"}],
        "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
        "allowed_openai_params": ["web_search_options"],
    },
    _vertex_claude_web_search_message(3),
    0.03,
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_CHAT_WEB_SEARCH_STREAM: Final = _vertex_claude_deployment_web_search_case(
    "vertex_ai/claude-sonnet-5-5-deployment_rates_chat_web_search_two_requests_stream",
    "/v1/chat/completions",
    {
        "messages": [{"role": "user", "content": "vertex claude deployment rates chat web search stream"}],
        "stream": True,
        "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
        "allowed_openai_params": ["web_search_options"],
    },
    _vertex_claude_web_search_stream(2),
    0.02,
)
VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_RESPONSES_WEB_SEARCH: Final = _vertex_claude_deployment_web_search_case(
    "vertex_ai/claude-sonnet-5-5-deployment_rates_responses_web_search_two_requests",
    "/v1/responses",
    {"input": "vertex claude deployment rates responses web search", "tools": [{"type": "web_search"}]},
    _vertex_claude_web_search_message(2),
    0.02,
)

GEMINI_3_1_PRO_PREVIEW_DEPLOYMENT_MESSAGES_WEB_SEARCH_STREAM: Final = CostTrackingTestCase(
    name="vertex_ai/gemini-3.1-pro-preview-deployment_rates_messages_web_search_two_queries_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="vertex_ai/gemini-3.1-pro-preview",
    endpoint="/v1/messages",
    deployment=Deployment(input_cost_per_token=1e-06, output_cost_per_token=5e-06, search_cost_per_query=0.03),
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "vertex gemini deployment rates messages web search stream"}],
        "stream": True,
        "tools": [VERTEX_AI_CLAUDE_WEB_SEARCH_TOOL],
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=sse_frames(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "scripted answer for cost fixtures"}], "role": "model"},
                        "index": 0,
                    }
                ],
                "modelVersion": "gemini-3.1-pro-preview",
            },
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": ""}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                        "groundingMetadata": {"webSearchQueries": ["query 0", "query 1"]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1840,
                    "candidatesTokenCount": 412,
                    "totalTokenCount": 2252,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1840}],
                },
                "modelVersion": "gemini-3.1-pro-preview",
            },
        ),
    ),
    expected=ExactExpected(
        spend=0.0339,
        input_cost=0.00184,
        output_cost=0.00206,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.03,
    ),
)

GEMINI_3_1_PRO_PREVIEW_INPUT_TEXT: Final = _gemini_case(
    GEMINI_3_8_FLASH_INPUT_TEXT, "vertex_ai/gemini-3.1-pro-preview-input_text", "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.0094864, input_cost=0.004048, output_cost=0.0054384, prompt_tokens=1840, completion_tokens=412),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
        "trafficType": "ON_DEMAND",
    },
)
GEMINI_3_1_PRO_PREVIEW_STREAM: Final = _gemini_case(
    GEMINI_3_8_FLASH_STREAM, "vertex_ai/gemini-3.1-pro-preview-stream", "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.0094864, input_cost=0.004048, output_cost=0.0054384, prompt_tokens=1840, completion_tokens=412),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
        "trafficType": "ON_DEMAND",
    },
)
GEMINI_3_1_PRO_PREVIEW_CACHE_READ: Final = _gemini_case(
    GEMINI_3_8_FLASH_CACHE_READ, "vertex_ai/gemini-3.1-pro-preview-cache_read", "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.00912736, input_cost=0.00411136, output_cost=0.005016, prompt_tokens=12928, completion_tokens=380),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 380}],
        "trafficType": "ON_DEMAND",
    },
)
GEMINI_3_1_PRO_PREVIEW_REASONING: Final = _gemini_case(
    GEMINI_3_1_PRO_REASONING, "vertex_ai/gemini-3.1-pro-preview-reasoning", "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.056056, input_cost=0.002728, output_cost=0.053328, prompt_tokens=1240, completion_tokens=4040),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 560}],
        "trafficType": "ON_DEMAND",
    },
)
GEMINI_3_8_FLASH_REASONING: Final = _gemini_case(
    GEMINI_3_1_PRO_REASONING,
    "vertex_ai/gemini-3.8-flash-reasoning",
    "vertex_ai/gemini-3.8-flash",
    ExactExpected(
        spend=0.01144,
        input_cost=0.0006448,
        output_cost=0.0107952,
        prompt_tokens=1240,
        completion_tokens=4040,
    ),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 560}],
        "trafficType": "ON_DEMAND",
    },
    model_version="gemini-3.8-flash",
)
GEMINI_3_1_PRO_PREVIEW_TOOL_CALL: Final = _gemini_case(
    GEMINI_3_8_FLASH_TOOL_CALL, "vertex_ai/gemini-3.1-pro-preview-tool_call", "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.0094864, input_cost=0.004048, output_cost=0.0054384, prompt_tokens=1840, completion_tokens=412)
)

GEMINI_3_1_PRO_PREVIEW_TIERED_INPUT_ABOVE_200K: Final = _gemini_case(
    GEMINI_3_1_PRO_TIERED_INPUT_ABOVE_200K,
    "vertex_ai/gemini-3.1-pro-preview-tiered_input_above_200k",
    "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(
        spend=0.913396, input_cost=0.90112, output_cost=0.012276, prompt_tokens=204800, completion_tokens=620
    ),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 620}],
        "trafficType": "ON_DEMAND",
    },
)
GEMINI_3_1_PRO_PREVIEW_TIERED_CACHE_READ_ABOVE_200K: Final = _gemini_case(
    GEMINI_3_1_PRO_TIERED_CACHE_READ_ABOVE_200K,
    "vertex_ai/gemini-3.1-pro-preview-tiered_cache_read_above_200k",
    "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(
        spend=0.11628672, input_cost=0.10678272, output_cost=0.009504, prompt_tokens=205824, completion_tokens=480
    ),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 480}],
        "trafficType": "ON_DEMAND",
        "cacheTokensDetails": [{"modality": "TEXT", "tokenCount": 201728}],
    },
)

GEMINI_3_1_PRO_PREVIEW_TIERED_FLEX_ABOVE_200K: Final = _gemini_case(
    GEMINI_3_1_PRO_TIERED_INPUT_ABOVE_200K,
    "vertex_ai/gemini-3.1-pro-preview-tiered_flex_above_200k",
    "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(
        spend=0.456698, input_cost=0.45056, output_cost=0.006138, prompt_tokens=204800, completion_tokens=620
    ),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 620}],
        "trafficType": "ON_DEMAND_FLEX",
    },
)
GEMINI_3_1_PRO_PREVIEW_SERVICE_TIER_FLEX: Final = _gemini_case(
    GEMINI_3_8_FLASH_SERVICE_TIER_FLEX,
    "vertex_ai/gemini-3.1-pro-preview-service_tier_flex",
    "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(spend=0.0047432, input_cost=0.002024, output_cost=0.0027192, prompt_tokens=1840, completion_tokens=412),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
        "trafficType": "ON_DEMAND_FLEX",
    },
)
GEMINI_3_1_PRO_PREVIEW_SERVICE_TIER_PRIORITY: Final = _gemini_case(
    GEMINI_3_8_FLASH_SERVICE_TIER_PRIORITY,
    "vertex_ai/gemini-3.1-pro-preview-service_tier_priority",
    "vertex_ai/gemini-3.1-pro-preview",
    ExactExpected(
        spend=0.01707552, input_cost=0.0072864, output_cost=0.00978912, prompt_tokens=1840, completion_tokens=412
    ),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
        "trafficType": "ON_DEMAND_PRIORITY",
    },
)
GEMINI_4_ARGON_INPUT_TEXT: Final = GEMINI_3_8_FLASH_INPUT_TEXT.model_copy(
    update={
        "name": "vertex_ai/gemini-4-argon-input_text",
        "model": "vertex_ai/gemini-4-argon",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello."}], "role": "model"},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 37,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 43,
                    "trafficType": "ON_DEMAND",
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 37}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 6}],
                },
                "modelVersion": "gemini-4-argon",
            },
        ),
        "expected": ExactExpected(
            spend=0.0001608, input_cost=0.0000888, output_cost=0.000072, prompt_tokens=37, completion_tokens=6
        ),
    }
)
GEMINI_4_ARGON_STREAM: Final = GEMINI_3_8_FLASH_STREAM.model_copy(
    update={
        "name": "vertex_ai/gemini-4-argon-stream",
        "model": "vertex_ai/gemini-4-argon",
        "response": SseResponse(
            content_type="text/event-stream",
            frames=sse_frames(
                {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello."}]}}],
                    "usageMetadata": {"trafficType": "ON_DEMAND"},
                    "modelVersion": "gemini-4-argon",
                },
                {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP"}],
                    "usageMetadata": {
                        "promptTokenCount": 37,
                        "candidatesTokenCount": 6,
                        "totalTokenCount": 43,
                        "trafficType": "ON_DEMAND",
                        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 37}],
                        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 6}],
                    },
                    "modelVersion": "gemini-4-argon",
                },
            ),
        ),
        "expected": ExactExpected(
            spend=0.0001608, input_cost=0.0000888, output_cost=0.000072, prompt_tokens=37, completion_tokens=6
        ),
    }
)
GEMINI_4_ARGON_CACHE_READ: Final = GEMINI_3_8_FLASH_CACHE_READ.model_copy(
    update={
        "name": "vertex_ai/gemini-4-argon-cache_read",
        "model": "vertex_ai/gemini-4-argon",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "candidates": [
                    {"content": {"parts": [{"text": "Understood."}], "role": "model"}, "finishReason": "STOP"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 13532,
                    "candidatesTokenCount": 21,
                    "totalTokenCount": 13553,
                    "cachedContentTokenCount": 11478,
                    "trafficType": "ON_DEMAND",
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 13532}],
                    "cacheTokensDetails": [{"modality": "TEXT", "tokenCount": 11478}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 21}],
                },
                "modelVersion": "gemini-4-argon",
            },
        ),
        "expected": ExactExpected(
            spend=0.00655896, input_cost=0.00630696, output_cost=0.000252, prompt_tokens=13532, completion_tokens=21
        ),
    }
)
GEMINI_4_ARGON_REASONING: Final = GEMINI_3_1_PRO_REASONING.model_copy(
    update={
        "name": "vertex_ai/gemini-4-argon-reasoning",
        "model": "vertex_ai/gemini-4-argon",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Hello.", "thought": True}, {"text": "Hello."}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 37,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 162,
                    "trafficType": "ON_DEMAND",
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 37}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 6}],
                    "thoughtsTokenCount": 119,
                },
                "modelVersion": "gemini-4-argon",
            },
        ),
        "expected": ExactExpected(
            spend=0.0015888, input_cost=0.0000888, output_cost=0.0015, prompt_tokens=37, completion_tokens=125
        ),
    }
)
GEMINI_4_ARGON_TOOL_CALL: Final = GEMINI_3_8_FLASH_TOOL_CALL.model_copy(
    update={
        "name": "vertex_ai/gemini-4-argon-tool_call",
        "model": "vertex_ai/gemini-4-argon",
        "response": JsonResponse(
            content_type="application/json",
            body={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"functionCall": {"name": "report_weather", "args": {"city": "Paris"}}}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 90,
                    "candidatesTokenCount": 22,
                    "totalTokenCount": 112,
                    "trafficType": "ON_DEMAND",
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 90}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 22}],
                },
                "modelVersion": "gemini-4-argon",
            },
        ),
        "expected": ExactExpected(
            spend=0.00048, input_cost=0.000216, output_cost=0.000264, prompt_tokens=90, completion_tokens=22
        ),
    }
)

GEMINI_4_ARGON_SERVICE_TIER_PRIORITY: Final = _gemini_case(
    GEMINI_3_8_FLASH_SERVICE_TIER_PRIORITY,
    "vertex_ai/gemini-4-argon-service_tier_priority",
    "vertex_ai/gemini-4-argon",
    ExactExpected(spend=0.016848, input_cost=0.0079488, output_cost=0.0088992, prompt_tokens=1840, completion_tokens=412),
    usage_fields={
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 412}],
        "trafficType": "ON_DEMAND_PRIORITY",
    },
    model_version="gemini-4-argon",
)
GEMINI_4_ARGON_ROUTE_BRIDGES: Final = bridge_pairs(
    (GEMINI_4_ARGON_INPUT_TEXT, GEMINI_4_ARGON_STREAM),
    ("/v1/responses", "/v1/messages"),
)
GEMINI_3_8_FLASH_ROUTE_BRIDGES: Final = bridge_pairs(
    (GEMINI_3_8_FLASH_INPUT_TEXT, GEMINI_3_8_FLASH_STREAM),
    ("/v1/responses", "/v1/messages"),
)
GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES: Final = bridge_pairs(
    (GEMINI_3_1_PRO_PREVIEW_INPUT_TEXT, GEMINI_3_1_PRO_PREVIEW_STREAM),
    ("/v1/responses", "/v1/messages"),
)

CASES: Final[tuple[CostTrackingTestCase, ...]] = (
    GEMINI_3_1_PRO_INPUT_TEXT,
    GEMINI_3_1_PRO_CACHE_READ,
    GEMINI_3_1_PRO_AUDIO_INPUT,
    GEMINI_3_1_PRO_IMAGE_INPUT,
    GEMINI_3_1_PRO_REASONING,
    GEMINI_3_1_PRO_TIERED_INPUT_ABOVE_200K,
    GEMINI_3_1_PRO_TIERED_CACHE_READ_ABOVE_200K,
    GEMINI_3_1_PRO_SERVICE_TIER_FLEX,
    GEMINI_3_1_PRO_SERVICE_TIER_PRIORITY,
    GEMINI_3_1_PRO_WEB_SEARCH_MEDIUM,
    GEMINI_3_1_PRO_GOOGLE_MAPS_GROUNDING,
    GEMINI_3_1_PRO_FALLBACK_VIDEO_TOKENS_AT_INPUT_RATE,
    GEMINI_3_1_PRO_FALLBACK_VIDEO_TOKENS_ABOVE_200K,
    GEMINI_3_1_PRO_STREAM,
    GEMINI_3_1_PRO_STREAM_NO_USAGE,
    GEMINI_3_1_PRO_STREAM_NO_USAGE_TOOL_CALL,
    GEMINI_3_1_PRO_STREAM_NO_USAGE_IMAGE_INPUT,
    GEMINI_3_1_PRO_PROMPT_BLOCKED,
    GEMINI_3_1_PRO_STREAM_PROMPT_BLOCKED,
    GEMINI_3_1_PRO_RESPONSE_MODEL_OVERRIDE,
    GEMINI_3_1_PRO_STREAM_RESPONSE_MODEL_OVERRIDE,
    GEMINI_3_1_PRO_TOOL_CALL,
    GEMINI_3_1_PRO_STREAM_TOOL_CALL,
    GEMINI_3_1_PRO_STREAM_FULL_USAGE,
    GEMINI_3_8_FLASH_INPUT_TEXT,
    GEMINI_3_8_FLASH_REASONING,
    GEMINI_3_8_FLASH_CACHE_READ,
    GEMINI_3_8_FLASH_SERVICE_TIER_FLEX,
    GEMINI_3_8_FLASH_SERVICE_TIER_PRIORITY,
    GEMINI_3_8_FLASH_WEB_SEARCH_PER_PROMPT,
    GEMINI_3_8_FLASH_GOOGLE_MAPS_GROUNDING,
    GEMINI_3_8_FLASH_FALLBACK_IMAGE_TOKENS_AT_INPUT_RATE,
    GEMINI_3_8_FLASH_STREAM,
    GEMINI_3_8_FLASH_STREAM_NO_USAGE,
    GEMINI_3_8_FLASH_STREAM_NO_USAGE_TOOL_CALL,
    GEMINI_3_8_FLASH_STREAM_NO_USAGE_IMAGE_INPUT,
    GEMINI_3_8_FLASH_PROMPT_BLOCKED,
    GEMINI_3_8_FLASH_STREAM_PROMPT_BLOCKED,
    GEMINI_3_8_FLASH_RESPONSE_MODEL_OVERRIDE,
    GEMINI_3_8_FLASH_STREAM_RESPONSE_MODEL_OVERRIDE,
    GEMINI_3_8_FLASH_TOOL_CALL,
    GEMINI_3_8_FLASH_STREAM_TOOL_CALL,
    GEMINI_3_8_FLASH_STREAM_FULL_USAGE,
    VERTEX_EMBEDDINGS_TEXT_006,
    VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT,
    VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT,
    VERTEX_AI_CLAUDE_SONNET_5_5_STREAM,
    VERTEX_AI_CLAUDE_SONNET_5_6_STREAM,
    VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT,
    VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT,
    VERTEX_AI_CLAUDE_OPUS_5_5_STREAM,
    VERTEX_AI_CLAUDE_OPUS_5_6_STREAM,
    VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT,
    VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT,
    VERTEX_AI_CLAUDE_FABLE_5_1_STREAM,
    VERTEX_AI_CLAUDE_FABLE_5_2_STREAM,
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_READ,
    VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_READ,
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_SONNET_5_6_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_SONNET_5_5_THINKING,
    VERTEX_AI_CLAUDE_SONNET_5_6_THINKING,
    VERTEX_AI_CLAUDE_SONNET_5_5_TOOL_CALL,
    VERTEX_AI_CLAUDE_SONNET_5_6_TOOL_CALL,
    VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_READ,
    VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_READ,
    VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_OPUS_5_5_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_OPUS_5_6_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_OPUS_5_5_THINKING,
    VERTEX_AI_CLAUDE_OPUS_5_6_THINKING,
    VERTEX_AI_CLAUDE_OPUS_5_5_TOOL_CALL,
    VERTEX_AI_CLAUDE_OPUS_5_6_TOOL_CALL,
    VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_READ,
    VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_READ,
    VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_FABLE_5_1_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_FABLE_5_2_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_FABLE_5_1_THINKING,
    VERTEX_AI_CLAUDE_FABLE_5_2_THINKING,
    VERTEX_AI_CLAUDE_FABLE_5_1_TOOL_CALL,
    VERTEX_AI_CLAUDE_FABLE_5_2_TOOL_CALL,
    VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT,
    VERTEX_AI_CLAUDE_HAIKU_5_5_STREAM,
    VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_READ,
    VERTEX_AI_CLAUDE_HAIKU_5_5_TIERED_INPUT_ABOVE_100K,
    VERTEX_AI_CLAUDE_HAIKU_5_5_TIERED_CACHE_READ_ABOVE_100K,
    VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_WRITE_5M,
    VERTEX_AI_CLAUDE_HAIKU_5_5_CACHE_WRITE_1H,
    VERTEX_AI_CLAUDE_HAIKU_5_5_THINKING,
    VERTEX_AI_CLAUDE_HAIKU_5_5_TOOL_CALL,
    VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_HAIKU_5_5_BRIDGE_PAIRS),
    VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_FABLE_5_1_BRIDGE_PAIRS),
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_FABLE_5_2_BRIDGE_PAIRS),
    VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_OPUS_5_5_BRIDGE_PAIRS),
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_OPUS_5_6_BRIDGE_PAIRS),
    VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT,
    VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_SONNET_5_5_BRIDGE_PAIRS),
    *(pair.bridged for pair in VERTEX_AI_CLAUDE_SONNET_5_6_BRIDGE_PAIRS),
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_STREAM,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_ZERO_RATE,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_MESSAGES_WEB_SEARCH_TOKEN_RATES_ONLY,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_CHAT_WEB_SEARCH,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_CHAT_WEB_SEARCH_STREAM,
    VERTEX_AI_CLAUDE_SONNET_5_5_DEPLOYMENT_RESPONSES_WEB_SEARCH,
    GEMINI_3_1_PRO_PREVIEW_DEPLOYMENT_MESSAGES_WEB_SEARCH_STREAM,
    GEMINI_3_1_PRO_PREVIEW_INPUT_TEXT,
    GEMINI_3_1_PRO_PREVIEW_STREAM,
    GEMINI_3_1_PRO_PREVIEW_CACHE_READ,
    GEMINI_3_1_PRO_PREVIEW_TIERED_INPUT_ABOVE_200K,
    GEMINI_3_1_PRO_PREVIEW_TIERED_CACHE_READ_ABOVE_200K,
    GEMINI_3_1_PRO_PREVIEW_TIERED_FLEX_ABOVE_200K,
    GEMINI_3_1_PRO_PREVIEW_REASONING,
    GEMINI_3_1_PRO_PREVIEW_TOOL_CALL,
    GEMINI_3_1_PRO_PREVIEW_SERVICE_TIER_FLEX,
    GEMINI_3_1_PRO_PREVIEW_SERVICE_TIER_PRIORITY,
    GEMINI_4_ARGON_INPUT_TEXT,
    GEMINI_4_ARGON_STREAM,
    GEMINI_4_ARGON_CACHE_READ,
    GEMINI_4_ARGON_REASONING,
    GEMINI_4_ARGON_TOOL_CALL,
    GEMINI_4_ARGON_SERVICE_TIER_PRIORITY,
    *(pair.bridged for pair in GEMINI_4_ARGON_ROUTE_BRIDGES),
    *(pair.bridged for pair in GEMINI_3_8_FLASH_ROUTE_BRIDGES),
    *(pair.bridged for pair in GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES),
)

PARITY: Final[tuple[StreamParityTestCase, ...]] = (
    StreamParityTestCase(plain=GEMINI_3_1_PRO_INPUT_TEXT, streamed=GEMINI_3_1_PRO_STREAM),
    StreamParityTestCase(plain=GEMINI_3_1_PRO_PROMPT_BLOCKED, streamed=GEMINI_3_1_PRO_STREAM_PROMPT_BLOCKED),
    StreamParityTestCase(
        plain=GEMINI_3_1_PRO_RESPONSE_MODEL_OVERRIDE, streamed=GEMINI_3_1_PRO_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=GEMINI_3_1_PRO_TOOL_CALL, streamed=GEMINI_3_1_PRO_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=GEMINI_3_8_FLASH_INPUT_TEXT, streamed=GEMINI_3_8_FLASH_STREAM),
    StreamParityTestCase(plain=GEMINI_3_8_FLASH_PROMPT_BLOCKED, streamed=GEMINI_3_8_FLASH_STREAM_PROMPT_BLOCKED),
    StreamParityTestCase(
        plain=GEMINI_3_8_FLASH_RESPONSE_MODEL_OVERRIDE, streamed=GEMINI_3_8_FLASH_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=GEMINI_3_8_FLASH_TOOL_CALL, streamed=GEMINI_3_8_FLASH_STREAM_TOOL_CALL),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_5_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_SONNET_5_5_STREAM
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_6_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_SONNET_5_6_STREAM
    ),
    StreamParityTestCase(plain=VERTEX_AI_CLAUDE_OPUS_5_5_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_OPUS_5_5_STREAM),
    StreamParityTestCase(plain=VERTEX_AI_CLAUDE_OPUS_5_6_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_OPUS_5_6_STREAM),
    StreamParityTestCase(plain=VERTEX_AI_CLAUDE_FABLE_5_1_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_FABLE_5_1_STREAM),
    StreamParityTestCase(plain=VERTEX_AI_CLAUDE_FABLE_5_2_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_FABLE_5_2_STREAM),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_HAIKU_5_5_INPUT_TEXT, streamed=VERTEX_AI_CLAUDE_HAIKU_5_5_STREAM
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_HAIKU_5_5_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_HAIKU_5_5_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_FABLE_5_1_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_FABLE_5_1_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_FABLE_5_2_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_FABLE_5_2_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_OPUS_5_5_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_OPUS_5_5_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_OPUS_5_6_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_OPUS_5_6_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT,
        streamed=VERTEX_AI_CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_5_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_SONNET_5_5_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(
        plain=VERTEX_AI_CLAUDE_SONNET_5_6_BRIDGE_PAIRS[0].bridged,
        streamed=VERTEX_AI_CLAUDE_SONNET_5_6_BRIDGE_PAIRS[1].bridged,
    ),
    StreamParityTestCase(plain=GEMINI_3_1_PRO_PREVIEW_INPUT_TEXT, streamed=GEMINI_3_1_PRO_PREVIEW_STREAM),
    StreamParityTestCase(plain=GEMINI_4_ARGON_INPUT_TEXT, streamed=GEMINI_4_ARGON_STREAM),
    StreamParityTestCase(
        plain=GEMINI_4_ARGON_ROUTE_BRIDGES[0].bridged,
        streamed=GEMINI_4_ARGON_ROUTE_BRIDGES[2].bridged,
    ),
    StreamParityTestCase(
        plain=GEMINI_4_ARGON_ROUTE_BRIDGES[1].bridged,
        streamed=GEMINI_4_ARGON_ROUTE_BRIDGES[3].bridged,
    ),
    StreamParityTestCase(
        plain=GEMINI_3_8_FLASH_ROUTE_BRIDGES[0].bridged,
        streamed=GEMINI_3_8_FLASH_ROUTE_BRIDGES[2].bridged,
    ),
    StreamParityTestCase(
        plain=GEMINI_3_8_FLASH_ROUTE_BRIDGES[1].bridged,
        streamed=GEMINI_3_8_FLASH_ROUTE_BRIDGES[3].bridged,
    ),
    StreamParityTestCase(
        plain=GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES[0].bridged,
        streamed=GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES[2].bridged,
    ),
    StreamParityTestCase(
        plain=GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES[1].bridged,
        streamed=GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES[3].bridged,
    ),
)

BRIDGE_COST_PARITY: Final[tuple[BridgeCostParityTestCase, ...]] = (
    *bridge_pairs(
        (GEMINI_3_8_FLASH_CACHE_READ, GEMINI_3_8_FLASH_REASONING),
        ("/v1/responses", "/v1/messages"),
    ),
    *GEMINI_3_8_FLASH_ROUTE_BRIDGES,
    *GEMINI_3_1_PRO_PREVIEW_ROUTE_BRIDGES,
    *GEMINI_4_ARGON_ROUTE_BRIDGES,
    *VERTEX_AI_CLAUDE_HAIKU_5_5_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_FABLE_5_1_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_FABLE_5_2_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_OPUS_5_5_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_OPUS_5_6_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_SONNET_5_5_BRIDGE_PAIRS,
    *VERTEX_AI_CLAUDE_SONNET_5_6_BRIDGE_PAIRS,
)
