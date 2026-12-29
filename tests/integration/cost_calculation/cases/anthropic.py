"""anthropic cost tracking cases, one CostTrackingTestCase literal per request shape (moved from cost_tracking_cases.json).

PARITY pairs the streamed case with its plain twin where both bill the same row."""

from collections.abc import Mapping
from typing import Final, cast

from pydantic import JsonValue

from integration.cost_calculation.bridge_cost_parity.case import BridgeCostParityTestCase, bridge_pairs
from integration.cost_calculation.cost_tracking_case import (
    CostTrackingTestCase,
    ExactExpected,
    FailureDetails,
    FailureExpected,
    JsonResponse,
    RecountExpected,
    RecountRates,
    SseResponse,
    with_usage,
)
from integration.cost_calculation.stream_parity.case import StreamParityTestCase, sse_frames

# claude-haiku-4-5
CLAUDE_HAIKU_4_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "83d8e1f3f711 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer 83d8e1f3f711"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e56cd6ddbc3b summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer e56cd6ddbc3b"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 640, "output_tokens": 380, "cache_read_input_tokens": 12288},
        },
    ),
    expected=ExactExpected(
        spend=0.0037688,
        input_cost=0.0018688,
        output_cost=0.0019,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0012288,
    ),
)

CLAUDE_HAIKU_4_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "aead4d429a63 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer aead4d429a63"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.013782, input_cost=0.012032, output_cost=0.00175, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_HAIKU_4_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "8defd838f26f summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer 8defd838f26f"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 7168},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.019158, input_cost=0.017408, output_cost=0.00175, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_HAIKU_4_5_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "f7dcd0281161 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer f7dcd0281161"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "service_tier": "priority"},
        },
    ),
    expected=ExactExpected(
        spend=0.004875, input_cost=0.0023, output_cost=0.002575, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_ANTHROPIC_US_INFERENCE: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-anthropic_us_inference",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "1c0a1a2e155f summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer 1c0a1a2e155f"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "inference_geo": "us"},
        },
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "540998778abd summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer 540998778abd"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 3}},
        },
    ),
    expected=ExactExpected(
        spend=0.0339, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_STREAM: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "8feb52d222c0 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 8feb52d222c0"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "ac21e9843010 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer ac21e9843010"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1e-06, output_cost_per_token=5e-06)),
)

CLAUDE_HAIKU_4_5_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "596ca026b176 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_$REQUEST_ID", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1e-06, output_cost_per_token=5e-06)),
)

CLAUDE_HAIKU_4_5_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "89c83ea0f121 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 89c83ea0f121"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=1e-06, output_cost_per_token=5e-06)),
)

CLAUDE_HAIKU_4_5_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "d5df85778fb1 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer d5df85778fb1"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "2f3ca8c25a81 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 2f3ca8c25a81"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "74403961022c summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {
                        "city": "Berlin",
                        "days": 7,
                        "units": "metric",
                        "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                    },
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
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
                        "text": "5a30a53bb4d6 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_$REQUEST_ID", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-4-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f89827fda6c5 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {
                        "input_tokens": 1840,
                        "cache_read_input_tokens": 6144,
                        "cache_creation_input_tokens": 3072,
                        "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 1024},
                    },
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer f89827fda6c5"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0091224, input_cost=0.0070624, output_cost=0.00206, prompt_tokens=11056, completion_tokens=412
    ),
)

CLAUDE_HAIKU_4_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-haiku-4-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-4-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)


# claude-opus-5
CLAUDE_OPUS_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-opus-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "d4916e93889c summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer d4916e93889c"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-opus-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b83799f51ed7 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer b83799f51ed7"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 640, "output_tokens": 380, "cache_read_input_tokens": 12288},
        },
    ),
    expected=ExactExpected(
        spend=0.018844, input_cost=0.009344, output_cost=0.0095, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_OPUS_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-opus-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "5cfdc176130a summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 5cfdc176130a"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.06891, input_cost=0.06016, output_cost=0.00875, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_OPUS_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-opus-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6f9107c3b3ff summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 6f9107c3b3ff"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 7168},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.09579, input_cost=0.08704, output_cost=0.00875, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_OPUS_5_TIERED_INPUT_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-opus-5-tiered_input_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "f7bec63ac6ff summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer f7bec63ac6ff"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 204800, "output_tokens": 620},
        },
    ),
    expected=ExactExpected(
        spend=2.07125, input_cost=2.048, output_cost=0.02325, prompt_tokens=204800, completion_tokens=620
    ),
)

CLAUDE_OPUS_5_TIERED_CACHE_READ_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-opus-5-tiered_cache_read_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "58ab3f8e01f6 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 58ab3f8e01f6"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4096, "output_tokens": 480, "cache_read_input_tokens": 201728},
        },
    ),
    expected=ExactExpected(
        spend=0.260688, input_cost=0.242688, output_cost=0.018, prompt_tokens=205824, completion_tokens=480
    ),
)

CLAUDE_OPUS_5_TIERED_CACHE_WRITE_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-opus-5-tiered_cache_write_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1a923968b132 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 1a923968b132"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 4096,
                "output_tokens": 480,
                "cache_creation_input_tokens": 200704,
                "cache_creation": {"ephemeral_5m_input_tokens": 200704, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=2.56776, input_cost=2.54976, output_cost=0.018, prompt_tokens=204800, completion_tokens=480
    ),
)

CLAUDE_OPUS_5_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="claude-opus-5-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "928b583c6a13 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 928b583c6a13"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "service_tier": "priority"},
        },
    ),
    expected=ExactExpected(
        spend=0.024375, input_cost=0.0115, output_cost=0.012875, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_fast_mode",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "dd7504ab4a95 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer dd7504ab4a95"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "speed": "fast"},
        },
    ),
    expected=ExactExpected(
        spend=0.117, input_cost=0.0552, output_cost=0.0618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_fast_mode_cache",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "121e2a9a4452 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 121e2a9a4452"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "cache_read_input_tokens": 400,
                "cache_creation_input_tokens": 300,
                "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                "speed": "fast",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.13395,
        input_cost=0.07215,
        output_cost=0.0618,
        prompt_tokens=2540,
        completion_tokens=412,
        cache_read_cost=0.0012,
        cache_creation_cost=0.01575,
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_fast_mode_cache-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6e8ee84cf8b8 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {
                        "input_tokens": 1840,
                        "cache_read_input_tokens": 400,
                        "cache_creation_input_tokens": 300,
                        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                        "speed": "fast",
                    },
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 6e8ee84cf8b8"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.13395,
        input_cost=0.07215,
        output_cost=0.0618,
        prompt_tokens=2540,
        completion_tokens=412,
        cache_read_cost=0.0012,
        cache_creation_cost=0.01575,
    ),
)

CLAUDE_OPUS_5_MESSAGES_FAST_MODE_CACHE: Final = CostTrackingTestCase(
    name="claude-opus-5-messages_fast_mode_cache",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6d2006a65289 summarize the attached material in one line",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "cache_read_input_tokens": 400,
                "cache_creation_input_tokens": 300,
                "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                "speed": "fast",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.13395,
        input_cost=0.07215,
        output_cost=0.0618,
        prompt_tokens=2540,
        completion_tokens=412,
        cache_read_cost=0.0012,
        cache_creation_cost=0.01575,
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_STANDARD_SPEED_CACHE: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_standard_speed_cache",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "2b9904617ede summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 2b9904617ede"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "cache_read_input_tokens": 400,
                "cache_creation_input_tokens": 300,
                "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                "speed": "standard",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.022325,
        input_cost=0.012025,
        output_cost=0.0103,
        prompt_tokens=2540,
        completion_tokens=412,
        cache_read_cost=0.0002,
        cache_creation_cost=0.002625,
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_US_INFERENCE_CACHE: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_fast_mode_us_inference_cache",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "04b13c88ad07 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 04b13c88ad07"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1840,
                "output_tokens": 412,
                "cache_read_input_tokens": 400,
                "cache_creation_input_tokens": 300,
                "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                "speed": "fast",
                "inference_geo": "us",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.147345,
        input_cost=0.079365,
        output_cost=0.06798,
        prompt_tokens=2540,
        completion_tokens=412,
        cache_read_cost=0.00132,
        cache_creation_cost=0.017325,
    ),
)

CLAUDE_OPUS_5_ANTHROPIC_US_INFERENCE: Final = CostTrackingTestCase(
    name="claude-opus-5-anthropic_us_inference",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "7dcf31884733 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer 7dcf31884733"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "inference_geo": "us"},
        },
    ),
    expected=ExactExpected(
        spend=0.02145, input_cost=0.01012, output_cost=0.01133, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="claude-opus-5-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5",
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
                        "text": "e63cb0e28801 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "scripted answer e63cb0e28801"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 3}},
        },
    ),
    expected=ExactExpected(
        spend=0.0495, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "1fcb7b21debc summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 1fcb7b21debc"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "e5bff69088af summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer e5bff69088af"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=5e-06, output_cost_per_token=2.5e-05)),
)

CLAUDE_OPUS_5_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "b6ef7189d74f summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_$REQUEST_ID", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=5e-06, output_cost_per_token=2.5e-05)),
)

CLAUDE_OPUS_5_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "9901e704cc69 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 9901e704cc69"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(recount=RecountRates(input_cost_per_token=5e-06, output_cost_per_token=2.5e-05)),
)

CLAUDE_OPUS_5_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-opus-5-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "14075d9902ec summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 14075d9902ec"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "aa3357727723 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer aa3357727723"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-opus-5-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "8e5f37db0dfc summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {
                        "city": "Berlin",
                        "days": 7,
                        "units": "metric",
                        "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                    },
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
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
                        "text": "7cfe98295218 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_$REQUEST_ID", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0195, input_cost=0.0092, output_cost=0.0103, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="claude-opus-5-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0bacb827a61a summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {
                        "input_tokens": 1840,
                        "cache_read_input_tokens": 6144,
                        "cache_creation_input_tokens": 3072,
                        "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 1024},
                    },
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 0bacb827a61a"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.045612, input_cost=0.035312, output_cost=0.0103, prompt_tokens=11056, completion_tokens=412
    ),
)


# claude-sonnet-5
CLAUDE_SONNET_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "e672859760ae summarize the attached material in one line and name the city weather",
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
            "id": "msg_$UNIQUE_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer e672859760ae"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412, rollups=True
    ),
)

CLAUDE_SONNET_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "68925ddd50c0 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 68925ddd50c0"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 640, "output_tokens": 380, "cache_read_input_tokens": 12288},
        },
    ),
    expected=ExactExpected(
        spend=0.0113064, input_cost=0.0056064, output_cost=0.0057, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_SONNET_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-sonnet-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "212f38c1ea0d summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 212f38c1ea0d"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.041346, input_cost=0.036096, output_cost=0.00525, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_SONNET_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-sonnet-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "638e0a865af7 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 638e0a865af7"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 7168},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.057474, input_cost=0.052224, output_cost=0.00525, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_SONNET_5_TIERED_INPUT_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-sonnet-5-tiered_input_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "5ccef99d1220 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 5ccef99d1220"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 204800, "output_tokens": 620},
        },
    ),
    expected=ExactExpected(
        spend=1.24275, input_cost=1.2288, output_cost=0.01395, prompt_tokens=204800, completion_tokens=620
    ),
)

CLAUDE_SONNET_5_TIERED_CACHE_READ_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-sonnet-5-tiered_cache_read_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "aaa479b1e950 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer aaa479b1e950"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4096, "output_tokens": 480, "cache_read_input_tokens": 201728},
        },
    ),
    expected=ExactExpected(
        spend=0.1564128, input_cost=0.1456128, output_cost=0.0108, prompt_tokens=205824, completion_tokens=480
    ),
)

CLAUDE_SONNET_5_TIERED_CACHE_WRITE_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-sonnet-5-tiered_cache_write_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f3c0e1d4dedd summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer f3c0e1d4dedd"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 4096,
                "output_tokens": 480,
                "cache_creation_input_tokens": 200704,
                "cache_creation": {"ephemeral_5m_input_tokens": 200704, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=1.540656, input_cost=1.529856, output_cost=0.0108, prompt_tokens=204800, completion_tokens=480
    ),
)

CLAUDE_SONNET_5_SERVICE_TIER_PRIORITY: Final = CostTrackingTestCase(
    name="claude-sonnet-5-service_tier_priority",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "9863908ec91f summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer 9863908ec91f"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "service_tier": "priority"},
        },
    ),
    expected=ExactExpected(
        spend=0.014625, input_cost=0.0069, output_cost=0.007725, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_ANTHROPIC_US_INFERENCE: Final = CostTrackingTestCase(
    name="claude-sonnet-5-anthropic_us_inference",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "bb37086ce8e6 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer bb37086ce8e6"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "inference_geo": "us"},
        },
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_WEB_SEARCH_MEDIUM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-web_search_medium",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "ddcbec1b7eb2 summarize the attached material in one line and name the city weather",
                    }
                ],
            },
        ],
        "stream": False,
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "allowed_openai_params": ["web_search_options"],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted answer ddcbec1b7eb2"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 3}},
        },
    ),
    expected=ExactExpected(
        spend=0.0417, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "ca259a6916f2 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer ca259a6916f2"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_STREAM_NO_USAGE: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_no_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "b14b060d38cc summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer b14b060d38cc"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=3e-06, output_cost_per_token=1.5e-05),
        prompt_tokens=48,
        completion_tokens=10,
    ),
)

CLAUDE_SONNET_5_STREAM_NO_USAGE_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_no_usage_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "23d6e2f6eb94 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "call_fixture_0001", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=3e-06, output_cost_per_token=1.5e-05), min_completion_tokens=60
    ),
)

CLAUDE_SONNET_5_STREAM_NO_USAGE_IMAGE_INPUT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_no_usage_image_input",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "f803710311e5 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer f803710311e5"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ),
    expected=RecountExpected(
        recount=RecountRates(input_cost_per_token=3e-06, output_cost_per_token=1.5e-05),
        prompt_tokens=303,
        completion_tokens=10,
    ),
)

CLAUDE_SONNET_5_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-sonnet-5-response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "04c8cd550f99 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "scripted answer 04c8cd550f99"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_STREAM_RESPONSE_MODEL_OVERRIDE: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_response_model_override",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "3ca6439c3e0d summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 3ca6439c3e0d"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0039, input_cost=0.00184, output_cost=0.00206, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-sonnet-5-tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "e32fe8463152 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {
                        "city": "Berlin",
                        "days": 7,
                        "units": "metric",
                        "notes": "filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler ",
                    },
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_STREAM_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_tool_call",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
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
                        "text": "11512728994f summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 1840},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_$REQUEST_ID", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Berlin", "days": 7, "units": "metric", "notes": "filler filler filler filler fil',
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "ler filler filler filler filler filler filler filler filler filler filler filler filler fi",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": 'ller filler filler filler filler filler filler filler filler filler filler filler filler "}',
                },
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_STREAM_FULL_USAGE: Final = CostTrackingTestCase(
    name="claude-sonnet-5-stream_full_usage",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "543a97cebc29 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": {
                        "input_tokens": 1840,
                        "cache_read_input_tokens": 6144,
                        "cache_creation_input_tokens": 3072,
                        "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 1024},
                    },
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 543a97cebc29"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 412}},
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0273672, input_cost=0.0211872, output_cost=0.00618, prompt_tokens=11056, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_MESSAGES_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "cached text", "cache_control": {"type": "ephemeral"}}],
            }
        ],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 640, "output_tokens": 380, "cache_read_input_tokens": 12288},
        },
    ),
    expected=ExactExpected(
        spend=0.0113064,
        input_cost=0.0056064,
        output_cost=0.0057,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0036864,
    ),
)

CLAUDE_SONNET_5_MESSAGES_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 350,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "cache this text", "cache_control": {"type": "ephemeral"}}],
            }
        ],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.041346,
        input_cost=0.036096,
        output_cost=0.00525,
        prompt_tokens=9728,
        completion_tokens=350,
        cache_creation_cost=0.03456,
    ),
)

CLAUDE_SONNET_5_MESSAGES_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 350,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "cache this text for an hour",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            }
        ],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 512,
                "output_tokens": 350,
                "cache_creation_input_tokens": 9216,
                "cache_creation": {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 7168},
            },
        },
    ),
    expected=ExactExpected(
        spend=0.057474,
        input_cost=0.052224,
        output_cost=0.00525,
        prompt_tokens=9728,
        completion_tokens=350,
        cache_creation_cost=0.050688,
    ),
)

CLAUDE_SONNET_5_MESSAGES_WEB_SEARCH: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_web_search",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srv_$REQUEST_ID",
                    "name": "web_search",
                    "input": {"query": "scripted query"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srv_$REQUEST_ID",
                    "content": [
                        {"type": "web_search_result", "title": "scripted result", "url": "https://scripted.example"}
                    ],
                },
                {"type": "text", "text": "scripted response"},
            ],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1840, "output_tokens": 412, "server_tool_use": {"web_search_requests": 2}},
        },
    ),
    expected=ExactExpected(
        spend=0.0317,
        input_cost=0.00552,
        output_cost=0.00618,
        prompt_tokens=1840,
        completion_tokens=412,
        tool_usage_cost=0.02,
    ),
)

CLAUDE_SONNET_5_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_$REQUEST_ID","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1840}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":412}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.0117, input_cost=0.00552, output_cost=0.00618, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_MESSAGES_STREAM_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_stream_cache_read",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 380,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_$REQUEST_ID","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":640,"cache_read_input_tokens":12288}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":380}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.0113064,
        input_cost=0.0056064,
        output_cost=0.0057,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0036864,
    ),
)

CLAUDE_SONNET_5_MESSAGES_TIERED_INPUT_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-sonnet-5-messages_tiered_input_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 620,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 210000, "output_tokens": 620},
        },
    ),
    expected=ExactExpected(
        spend=1.27395, input_cost=1.26, output_cost=0.01395, prompt_tokens=210000, completion_tokens=620
    ),
)

CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES: Final = CostTrackingTestCase(
    name="claude-sonnet-5-passthrough-messages",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/anthropic/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1840, "output_tokens": 412},
        },
    ),
    expected=ExactExpected(
        spend=0.0117,
        input_cost=0.00552,
        output_cost=0.00618,
        prompt_tokens=1840,
        completion_tokens=412,
        breakdown_persisted=False,
        cost_header=False,
    ),
)

CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-passthrough-messages_cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    endpoint="/anthropic/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "cached text", "cache_control": {"type": "ephemeral"}}],
            }
        ],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "scripted response"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 640, "output_tokens": 380, "cache_read_input_tokens": 12288},
        },
    ),
    expected=ExactExpected(
        spend=0.0113064,
        input_cost=0.0056064,
        output_cost=0.0057,
        prompt_tokens=12928,
        completion_tokens=380,
        cache_read_cost=0.0036864,
        breakdown_persisted=False,
        cost_header=False,
    ),
)

CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES_STREAM_CACHE_WRITE_ON_MESSAGE_DELTA: Final = CostTrackingTestCase(
    name="claude-sonnet-5-passthrough-messages_stream_cache_write_on_message_delta",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5",
    endpoint="/anthropic/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 12,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "cached text", "cache_control": {"type": "ephemeral"}}],
            }
        ],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_$REQUEST_ID","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":1}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":3,"cache_read_input_tokens":25490,"cache_creation_input_tokens":10553,"output_tokens":12}}',
            'data: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.04741075,
        input_cost=0.04723075,
        output_cost=0.00018,
        prompt_tokens=36046,
        completion_tokens=12,
        cache_read_cost=0.007647,
        cache_creation_cost=0.03957375,
        breakdown_persisted=False,
        cost_header=False,
    ),
)

CLAUDE_SONNET_5_CACHE_CREATION_1H_ABOVE_200K: Final = CostTrackingTestCase(
    name="claude-sonnet-5-cache_creation_1h_above_200k",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "one hour cache"}],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 150000,
                "cache_creation_input_tokens": 60000,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 60000},
                "cache_read_input_tokens": 0,
                "output_tokens": 412,
            },
        },
    ),
    expected=ExactExpected(
        spend=1.62927,
        input_cost=1.62,
        output_cost=0.00927,
        cache_creation_cost=0.72,
        prompt_tokens=210000,
        completion_tokens=412,
    ),
)


# claude-opus-5-5
CLAUDE_OPUS_5_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-opus-5-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "Say hello."}],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Hello."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_6_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-opus-5-6-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "Say hello."}],
        "stream": False,
        "allowed_openai_params": [],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": "Hello."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
        },
    ),
    expected=ExactExpected(
        spend=0.01872, input_cost=0.008832, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)


CLAUDE_SONNET_5_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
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
                        "text": "d5078ef4d4ba summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer d5078ef4d4ba"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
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
                        "text": "d5078ef4d4ba summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer d5078ef4d4ba"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_5_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5-5",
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
                        "text": "a648e59362e1 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-sonnet-5-5",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer a648e59362e1"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5-6",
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
                        "text": "a648e59362e1 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-sonnet-5-6",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer a648e59362e1"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d07bcc773205 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer d07bcc773205"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01243704, input_cost=0.00616704, output_cost=0.00627, prompt_tokens=12928, completion_tokens=380
    ),
)
CLAUDE_SONNET_5_6_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "d07bcc773205 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer d07bcc773205"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00883232, input_cost=0.00351232, output_cost=0.00532, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_SONNET_5_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f163bea2f9c0 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer f163bea2f9c0"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0454806, input_cost=0.0397056, output_cost=0.005775, prompt_tokens=9728, completion_tokens=350
    ),
)
CLAUDE_SONNET_5_6_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "f163bea2f9c0 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer f163bea2f9c0"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0385896, input_cost=0.0336896, output_cost=0.0049, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_SONNET_5_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c42d91d3c8cb summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer c42d91d3c8cb"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0682902, input_cost=0.0625152, output_cost=0.005775, prompt_tokens=9728, completion_tokens=350
    ),
)
CLAUDE_SONNET_5_6_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c42d91d3c8cb summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer c42d91d3c8cb"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0579432, input_cost=0.0530432, output_cost=0.0049, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)


CLAUDE_SONNET_5_5_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-sonnet-5-5","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_$REQUEST_ID"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-sonnet-5-6",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-sonnet-5-6","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_$REQUEST_ID"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_HAIKU_5_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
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
                        "text": "10673f3a1db3 summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 10673f3a1db3"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_5_5_STREAM: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-5-5",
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
                        "text": "2bf9bcba4444 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-haiku-5-5",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 2bf9bcba4444"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_5_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "65dcddea7db0 summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 65dcddea7db0"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00414568, input_cost=0.00205568, output_cost=0.00209, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_HAIKU_5_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "92ac58b8c6ad summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 92ac58b8c6ad"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0151602, input_cost=0.0132352, output_cost=0.001925, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_HAIKU_5_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "3ae40172e262 summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 3ae40172e262"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0227634, input_cost=0.0208384, output_cost=0.001925, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)


CLAUDE_HAIKU_5_5_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-haiku-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-haiku-5-5","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_$REQUEST_ID"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_FABLE_5_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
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
                        "text": "5a2c19b20bee summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 5a2c19b20bee"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0585, input_cost=0.0276, output_cost=0.0309, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_STREAM: Final = CostTrackingTestCase(
    name="claude-fable-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-fable-5",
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
                        "text": "6c3adfe9ff6d summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-fable-5",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 6c3adfe9ff6d"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0585, input_cost=0.0276, output_cost=0.0309, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-fable-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "b928021ea8bb summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer b928021ea8bb"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.056532, input_cost=0.028032, output_cost=0.0285, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_FABLE_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-fable-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "fd1ed16af5ca summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer fd1ed16af5ca"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.20673, input_cost=0.18048, output_cost=0.02625, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-fable-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c373b13470db summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer c373b13470db"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.31041, input_cost=0.28416, output_cost=0.02625, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0585, input_cost=0.0276, output_cost=0.0309, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_1_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-1-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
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
                        "text": "75b71184a26d summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 75b71184a26d"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0624, input_cost=0.02944, output_cost=0.03296, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-2-input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "7d8c0a2d1ecc summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 7d8c0a2d1ecc"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.03432, input_cost=0.016192, output_cost=0.018128, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_1_STREAM: Final = CostTrackingTestCase(
    name="claude-fable-5-1-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-fable-5-1",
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
                        "text": "3d584fa07ae1 summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-fable-5-1",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 3d584fa07ae1"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0624, input_cost=0.02944, output_cost=0.03296, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_STREAM: Final = CostTrackingTestCase(
    name="claude-fable-5-2-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "459736de6b4a summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-fable-5-2",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 459736de6b4a"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.03432, input_cost=0.016192, output_cost=0.018128, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_1_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-fable-5-1-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e2c093f0a554 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer e2c093f0a554"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0603008, input_cost=0.0299008, output_cost=0.0304, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_FABLE_5_2_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-fable-5-2-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c5a9841fc31b summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer c5a9841fc31b"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.02505536, input_cost=0.00833536, output_cost=0.01672, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_FABLE_5_1_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-fable-5-1-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "c074c3c72a7d summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer c074c3c72a7d"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.220512, input_cost=0.192512, output_cost=0.028, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_2_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-fable-5-2-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "95e59856831e summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 95e59856831e"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.1212816, input_cost=0.1058816, output_cost=0.0154, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_1_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-fable-5-1-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "feab5bd43ecd summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer feab5bd43ecd"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.331104, input_cost=0.303104, output_cost=0.028, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_2_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-fable-5-2-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "0057eda38d9c summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 0057eda38d9c"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.1821072, input_cost=0.1667072, output_cost=0.0154, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-1-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0624, input_cost=0.02944, output_cost=0.03296, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-fable-5-2-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.03432, input_cost=0.016192, output_cost=0.018128, prompt_tokens=1840, completion_tokens=412
    ),
)


CLAUDE_FABLE_5_1_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-fable-5-1-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-fable-5-1",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-fable-5-1","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.0624, input_cost=0.02944, output_cost=0.03296, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-fable-5-2-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-fable-5-2",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-fable-5-2","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.03432, input_cost=0.016192, output_cost=0.018128, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_5_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-5-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5-5",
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
                        "text": "9d9d47a4b07a summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-opus-5-5",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 9d9d47a4b07a"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_6_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-6-stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5-6",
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
                        "text": "9d9d47a4b07a summarize the attached material in one line and name the city weather",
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
                "type": "message_start",
                "message": {
                    "model": "claude-opus-5-6",
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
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
                        "output_tokens": 1,
                        "service_tier": "standard",
                        "inference_geo": "global",
                        "speed": "standard",
                    },
                    "diagnostics": None,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "scripted answer 9d9d47a4b07a"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                "usage": {
                    "input_tokens": 1840,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 412,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            },
            {"type": "message_stop"},
        ),
    ),
    expected=ExactExpected(
        spend=0.01872, input_cost=0.008832, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_5_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-opus-5-5-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6c9f4bd8c5cb summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 6c9f4bd8c5cb"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0126176, input_cost=0.0050176, output_cost=0.0076, prompt_tokens=12928, completion_tokens=380
    ),
)
CLAUDE_OPUS_5_6_CACHE_READ: Final = CostTrackingTestCase(
    name="claude-opus-5-6-cache_read",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "6c9f4bd8c5cb summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 6c9f4bd8c5cb"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 640,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12288,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 380,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01514112, input_cost=0.00602112, output_cost=0.00912, prompt_tokens=12928, completion_tokens=380
    ),
)

CLAUDE_OPUS_5_5_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-opus-5-5-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e0df66e44e28 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer e0df66e44e28"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.055128, input_cost=0.048128, output_cost=0.007, prompt_tokens=9728, completion_tokens=350
    ),
)
CLAUDE_OPUS_5_6_CACHE_WRITE_5M: Final = CostTrackingTestCase(
    name="claude-opus-5-6-cache_write_5m",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "e0df66e44e28 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer e0df66e44e28"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 9216, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0661536, input_cost=0.0577536, output_cost=0.0084, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_OPUS_5_5_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-opus-5-5-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "458ab0cbfb35 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 458ab0cbfb35"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.082776, input_cost=0.075776, output_cost=0.007, prompt_tokens=9728, completion_tokens=350
    ),
)
CLAUDE_OPUS_5_6_CACHE_WRITE_1H: Final = CostTrackingTestCase(
    name="claude-opus-5-6-cache_write_1h",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
    request={
        "model": "$MODEL",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a deterministic pricing-harness assistant. Keep answers to a single short line.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "458ab0cbfb35 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 458ab0cbfb35"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 512,
                "cache_creation_input_tokens": 9216,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 9216},
                "output_tokens": 350,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0993312, input_cost=0.0909312, output_cost=0.0084, prompt_tokens=9728, completion_tokens=350
    ),
)

CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-opus-5-5-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT: Final = CostTrackingTestCase(
    name="claude-opus-5-6-messages_input_text",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted response"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01872, input_cost=0.008832, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)


CLAUDE_OPUS_5_5_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-5-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5-5",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-opus-5-5","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_$REQUEST_ID"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_6_MESSAGES_STREAM: Final = CostTrackingTestCase(
    name="claude-opus-5-6-messages_stream",
    covers="quota_management.spend_tracking.scripted_wire.logs_cost",
    model="claude-opus-5-6",
    endpoint="/v1/messages",
    request={
        "model": "$MODEL",
        "max_tokens": 412,
        "messages": [{"role": "user", "content": "summarize the attached material in one line"}],
        "stream": True,
    },
    response=SseResponse(
        content_type="text/event-stream",
        frames=(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-opus-5-6","id":"msg_$REQUEST_ID","type":"message","role":"assistant","content":[],"container":null,"stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"output_tokens":1,"service_tier":"standard","inference_geo":"global","speed":"standard"},"diagnostics":null}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}',
            'event: ping\ndata: {"type":"ping"}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_$REQUEST_ID"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"scripted "}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"response"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"input_tokens":1840,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":412,"output_tokens_details":{"thinking_tokens":0}}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ),
    ),
    expected=ExactExpected(
        spend=0.01872, input_cost=0.008832, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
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
                        "text": "545ca20285d9 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01287, input_cost=0.006072, output_cost=0.006798, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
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
                        "text": "545ca20285d9 summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01092, input_cost=0.005152, output_cost=0.005768, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_SONNET_5_5_THINKING: Final = CostTrackingTestCase(
    name="claude-sonnet-5-5-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-5",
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
                        "text": "87d4acad824b summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 87d4acad824b"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01089, input_cost=0.004092, output_cost=0.006798, prompt_tokens=1240, completion_tokens=412
    ),
)
CLAUDE_SONNET_5_6_THINKING: Final = CostTrackingTestCase(
    name="claude-sonnet-5-6-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-sonnet-5-6",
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
                        "text": "87d4acad824b summarize the attached material in one line and name the city weather",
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
            "model": "claude-sonnet-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 87d4acad824b"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00924, input_cost=0.003472, output_cost=0.005768, prompt_tokens=1240, completion_tokens=412
    ),
)

CLAUDE_HAIKU_5_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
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
                        "text": "69e58cd95315 summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.00429, input_cost=0.002024, output_cost=0.002266, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_HAIKU_5_5_THINKING: Final = CostTrackingTestCase(
    name="claude-haiku-5-5-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-haiku-5-5",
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
                        "text": "eadef5247ccc summarize the attached material in one line and name the city weather",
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
            "model": "claude-haiku-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "CAQS1gQKEAgSGAI4AUIIdGhpbmtpbmcSDOsCmv80YWY0IrUDvBoMog2",
                },
                {"type": "text", "text": "scripted answer eadef5247ccc"},
            ],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 4040,
                "output_tokens_details": {"thinking_tokens": 3480},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.023584, input_cost=0.001364, output_cost=0.02222, prompt_tokens=1240, completion_tokens=4040
    ),
)

CLAUDE_FABLE_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-fable-5-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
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
                        "text": "80901cc6dd89 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0585, input_cost=0.0276, output_cost=0.0309, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_THINKING: Final = CostTrackingTestCase(
    name="claude-fable-5-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5",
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
                        "text": "d4bb9ddb7e64 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "CAQS1gQKEAgSGAI4AUIIdGhpbmtpbmcSDOsCmv80YWY0IrUDvBoMog2",
                },
                {"type": "text", "text": "scripted answer d4bb9ddb7e64"},
            ],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 4040,
                "output_tokens_details": {"thinking_tokens": 3480},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.3216, input_cost=0.0186, output_cost=0.303, prompt_tokens=1240, completion_tokens=4040
    ),
)

CLAUDE_FABLE_5_1_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-fable-5-1-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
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
                        "text": "e0fdc87d1c48 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0624, input_cost=0.02944, output_cost=0.03296, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-fable-5-2-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "6c08522a6809 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.03432, input_cost=0.016192, output_cost=0.018128, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_1_THINKING: Final = CostTrackingTestCase(
    name="claude-fable-5-1-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-1",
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
                        "text": "bf3807156155 summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-1",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer bf3807156155"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0528, input_cost=0.01984, output_cost=0.03296, prompt_tokens=1240, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_THINKING: Final = CostTrackingTestCase(
    name="claude-fable-5-2-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "697b4f57a5df summarize the attached material in one line and name the city weather",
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
            "model": "claude-fable-5-2",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer 697b4f57a5df"}],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.02904, input_cost=0.010912, output_cost=0.018128, prompt_tokens=1240, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_5_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-opus-5-5-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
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
                        "text": "31f57d0ee701 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412
    ),
)
CLAUDE_OPUS_5_6_TOOL_CALL: Final = CostTrackingTestCase(
    name="claude-opus-5-6-tool_call",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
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
                        "text": "31f57d0ee701 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_$REQUEST_ID",
                    "name": "get_weather",
                    "input": {"city": "Berlin", "days": 7, "units": "metric"},
                    "caller": {"type": "direct"},
                }
            ],
            "container": None,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1840,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 412,
                "output_tokens_details": {"thinking_tokens": 0},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.01872, input_cost=0.008832, output_cost=0.009888, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_OPUS_5_5_THINKING: Final = CostTrackingTestCase(
    name="claude-opus-5-5-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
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
                        "text": "d4af5bf007f7 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "CAQS1gQKEAgSGAI4AUIIdGhpbmtpbmcSDOsCmv80YWY0IrUDvBoMog2",
                },
                {"type": "text", "text": "scripted answer d4af5bf007f7"},
            ],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 4040,
                "output_tokens_details": {"thinking_tokens": 3480},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.08576, input_cost=0.00496, output_cost=0.0808, prompt_tokens=1240, completion_tokens=4040
    ),
)
CLAUDE_OPUS_5_6_THINKING: Final = CostTrackingTestCase(
    name="claude-opus-5-6-thinking",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-6",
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
                        "text": "d4af5bf007f7 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-6",
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "CAQS1gQKEAgSGAI4AUIIdGhpbmtpbmcSDOsCmv80YWY0IrUDvBoMog2",
                },
                {"type": "text", "text": "scripted answer d4af5bf007f7"},
            ],
            "container": None,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                "input_tokens": 1240,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "output_tokens": 4040,
                "output_tokens_details": {"thinking_tokens": 3480},
                "service_tier": "standard",
                "inference_geo": "global",
                "speed": "standard",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.102912, input_cost=0.005952, output_cost=0.09696, prompt_tokens=1240, completion_tokens=4040
    ),
)

CLAUDE_OPUS_5_5_UPSTREAM_404_ZERO_SPEND: Final = CostTrackingTestCase(
    name="claude-opus-5-5-upstream_404_zero_spend",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
    request={
        "model": "$MODEL",
        "messages": [{"role": "user", "content": "scripted upstream failure 404"}],
        "stream": False,
    },
    response=JsonResponse(
        content_type="application/json",
        body={
            "type": "error",
            "error": {"type": "not_found_error", "message": "model: scripted-missing-model"},
            "request_id": "req_$REQUEST_ID",
        },
        status=404,
    ),
    expected=FailureExpected(failure=FailureDetails(status=404)),
)

CLAUDE_OPUS_5_5_INPUT_TEXT_ROLLUPS: Final = CostTrackingTestCase(
    name="claude-opus-5-5-input_text_rollups",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-opus-5-5",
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
                        "text": "fed41894bd20 summarize the attached material in one line and name the city weather",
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
            "model": "claude-opus-5-5",
            "id": "msg_$UNIQUE_ID",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "scripted answer fed41894bd20"}],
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
                "service_tier": "standard",
                "inference_geo": "global",
            },
            "diagnostics": None,
        },
    ),
    expected=ExactExpected(
        spend=0.0156, input_cost=0.00736, output_cost=0.00824, prompt_tokens=1840, completion_tokens=412, rollups=True
    ),
)

CLAUDE_SONNET_5_RESPONSES_BRIDGED_JSON: Final = CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-sonnet-5-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON: Final = CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-sonnet-5-5-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)
CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON: Final = CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-sonnet-5-6-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON: Final = CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-haiku-5-5-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_FABLE_5_RESPONSES_BRIDGED_JSON: Final = CLAUDE_FABLE_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-fable-5-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON: Final = CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-fable-5-1-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON: Final = CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-fable-5-2-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)

CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON: Final = CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-opus-5-5-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)
CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON: Final = CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT.model_copy(
    update={
        "name": "claude-opus-5-6-responses_bridged_json",
        "endpoint": "/v1/responses",
        "request": {"model": "$MODEL", "input": "summarize the attached material in one line"},
    }
)


def _responses_bridged_stream_case(
    sibling: CostTrackingTestCase, stream_sibling: CostTrackingTestCase, name: str
) -> CostTrackingTestCase:
    return sibling.model_copy(
        update={
            "name": name,
            "request": {**sibling.request, "stream": True},
            "response": stream_sibling.response,
        }
    )


CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    "claude-fable-5-1-responses_bridged_stream",
)

CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    "claude-fable-5-2-responses_bridged_stream",
)
CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    "claude-haiku-5-5-responses_bridged_stream",
)
CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    "claude-opus-5-5-responses_bridged_stream",
)
CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    "claude-opus-5-6-responses_bridged_stream",
)
CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    "claude-sonnet-5-5-responses_bridged_stream",
)
CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_STREAM: Final = _responses_bridged_stream_case(
    CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    "claude-sonnet-5-6-responses_bridged_stream",
)

CLAUDE_HAIKU_5_5_TIERED_INPUT_ABOVE_100K: Final = with_usage(
    CLAUDE_HAIKU_5_5_INPUT_TEXT,
    "claude-haiku-5-5-tiered_input_above_100k",
    {
        "input_tokens": 150000,
        "output_tokens": 480,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
    },
    ExactExpected(spend=0.33528, input_cost=0.33, output_cost=0.00528, prompt_tokens=150000, completion_tokens=480),
)

CLAUDE_HAIKU_5_5_TIERED_AT_100K_BOUNDARY: Final = with_usage(
    CLAUDE_HAIKU_5_5_INPUT_TEXT,
    "claude-haiku-5-5-tiered_at_100k_boundary",
    {
        "input_tokens": 100000,
        "output_tokens": 480,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
    },
    ExactExpected(spend=0.11264, input_cost=0.11, output_cost=0.00264, prompt_tokens=100000, completion_tokens=480),
)

CLAUDE_HAIKU_5_5_TIERED_CACHE_READ_ABOVE_100K: Final = with_usage(
    CLAUDE_HAIKU_5_5_CACHE_READ,
    "claude-haiku-5-5-tiered_cache_read_above_100k",
    {
        "input_tokens": 4096,
        "output_tokens": 480,
        "cache_read_input_tokens": 110592,
        "cache_creation_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
    },
    ExactExpected(
        spend=0.03862144, input_cost=0.03334144, output_cost=0.00528, prompt_tokens=114688, completion_tokens=480
    ),
)

CLAUDE_HAIKU_5_5_TIERED_CACHE_WRITE_5M_ABOVE_100K: Final = with_usage(
    CLAUDE_HAIKU_5_5_CACHE_WRITE_5M,
    "claude-haiku-5-5-tiered_cache_write_5m_above_100k",
    {
        "input_tokens": 4096,
        "output_tokens": 480,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 110592,
        "cache_creation": {"ephemeral_5m_input_tokens": 110592, "ephemeral_1h_input_tokens": 0},
    },
    ExactExpected(
        spend=0.3184192, input_cost=0.3131392, output_cost=0.00528, prompt_tokens=114688, completion_tokens=480
    ),
)

CLAUDE_HAIKU_5_5_TIERED_CACHE_WRITE_1H_ABOVE_100K: Final = with_usage(
    CLAUDE_HAIKU_5_5_CACHE_WRITE_1H,
    "claude-haiku-5-5-tiered_cache_write_1h_above_100k",
    {
        "input_tokens": 4096,
        "output_tokens": 480,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 110592,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 110592},
    },
    ExactExpected(
        spend=0.500896, input_cost=0.495616, output_cost=0.00528, prompt_tokens=114688, completion_tokens=480
    ),
)

CLAUDE_SONNET_5_GENERALIZED_ALIAS: Final = CLAUDE_SONNET_5_INPUT_TEXT.model_copy(
    update={"name": "claude-sonnet-5-generalized_alias", "alias": "claude-sonnet-5-$MARKER"}
)

CLAUDE_SONNET_5_GENERALIZED_ALIAS_STREAM: Final = CLAUDE_SONNET_5_STREAM.model_copy(
    update={"name": "claude-sonnet-5-generalized_alias_stream", "alias": "claude-sonnet-5-$MARKER"}
)

CLAUDE_SONNET_5_SLASH_ALIAS_STREAM: Final = CLAUDE_SONNET_5_STREAM.model_copy(
    update={"name": "claude-sonnet-5-slash_alias_stream", "alias": "anthropic/claude-sonnet-5-$MARKER"}
)

_PROVIDER_CACHEABLE_PROMPT_5M: Final = (
    "The pricing harness keeps one stable instruction block so the provider can cache it. " * 220
)
_PROVIDER_CACHEABLE_PROMPT_1H: Final = (
    "The pricing harness keeps one stable one hour instruction block so the provider can cache it. " * 220
)


def _prompt_cache_request(prompt: str, cache_control: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "model": "$MODEL",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": prompt, "cache_control": dict(cache_control)}]},
            {"role": "user", "content": "Reply with OK."},
        ],
        "stream": False,
    }


_PROMPT_CACHE_5M_REQUEST: Final = _prompt_cache_request(_PROVIDER_CACHEABLE_PROMPT_5M, {"type": "ephemeral"})
_PROMPT_CACHE_1H_REQUEST: Final = _prompt_cache_request(
    _PROVIDER_CACHEABLE_PROMPT_1H, {"type": "ephemeral", "ttl": "1h"}
)
_THINKING_ADAPTIVE_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": "$MODEL",
    "messages": [
        {
            "role": "user",
            "content": (
                "A farmer has chickens, cows and spiders with 30 heads and 122 legs in total, and twice as many "
                "chickens as spiders. How many cows are there? Answer with the number only."
            ),
        }
    ],
    "stream": False,
    "thinking": {"type": "adaptive"},
}


def _with_real_usage(
    base: CostTrackingTestCase,
    shape: str,
    request: Mapping[str, JsonValue],
    usage: Mapping[str, JsonValue],
    expected: ExactExpected,
) -> CostTrackingTestCase:
    response: Final = cast(JsonResponse, base.response)
    scripted_usage: Final = cast(dict[str, JsonValue], response.body["usage"])
    return base.model_copy(
        update={
            "name": f"{base.model}-{shape}",
            "request": dict(request),
            "response": response.model_copy(update={"body": {**response.body, "usage": {**scripted_usage, **usage}}}),
            "expected": expected,
        }
    )


CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_HAIKU_5_5_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.007602925,
        input_cost=0.007580925,
        output_cost=2.2e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_creation_cost=0.007566625,
    ),
)
CLAUDE_HAIKU_5_5_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_HAIKU_5_5_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.00064163,
        input_cost=0.00061963,
        output_cost=2.2e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_read_cost=0.00060533,
    ),
)
CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_HAIKU_5_5_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 40,
        "output_tokens_details": {"thinking_tokens": 36},
    },
    ExactExpected(
        spend=0.0137929,
        input_cost=0.0135729,
        output_cost=0.00022,
        prompt_tokens=6176,
        completion_tokens=40,
        cache_creation_cost=0.0135586,
    ),
)
CLAUDE_HAIKU_5_5_THINKING_ADAPTIVE: Final = _with_real_usage(
    CLAUDE_HAIKU_5_5_THINKING,
    "thinking_adaptive",
    _THINKING_ADAPTIVE_REQUEST,
    {
        "input_tokens": 66,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 887,
        "output_tokens_details": {"thinking_tokens": 857},
    },
    ExactExpected(spend=0.0049511, input_cost=7.26e-05, output_cost=0.0048785, prompt_tokens=66, completion_tokens=887),
)
CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.022825275,
        input_cost=0.022742775,
        output_cost=8.25e-05,
        prompt_tokens=5516,
        completion_tokens=5,
        cache_creation_cost=0.022699875,
    ),
)
CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_SONNET_5_6_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0193669,
        input_cost=0.0192969,
        output_cost=7e-05,
        prompt_tokens=5516,
        completion_tokens=5,
        cache_creation_cost=0.0192605,
    ),
)
CLAUDE_SONNET_5_5_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_SONNET_5_5_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.00194139,
        input_cost=0.00185889,
        output_cost=8.25e-05,
        prompt_tokens=5516,
        completion_tokens=5,
        cache_read_cost=0.00181599,
    ),
)
CLAUDE_SONNET_5_6_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_SONNET_5_6_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.00087682,
        input_cost=0.00080682,
        output_cost=7e-05,
        prompt_tokens=5516,
        completion_tokens=5,
        cache_read_cost=0.00077042,
    ),
)
CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0408012,
        input_cost=0.0407187,
        output_cost=8.25e-05,
        prompt_tokens=6176,
        completion_tokens=5,
        cache_creation_cost=0.0406758,
    ),
)
CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_SONNET_5_6_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0346192,
        input_cost=0.0345492,
        output_cost=7e-05,
        prompt_tokens=6176,
        completion_tokens=5,
        cache_creation_cost=0.0345128,
    ),
)
CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_OPUS_5_5_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.027647,
        input_cost=0.027567,
        output_cost=8e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_creation_cost=0.027515,
    ),
)
CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_OPUS_5_6_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0331764,
        input_cost=0.0330804,
        output_cost=9.6e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_creation_cost=0.033018,
    ),
)
CLAUDE_OPUS_5_5_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_OPUS_5_5_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0012326,
        input_cost=0.0011526,
        output_cost=8e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_read_cost=0.0011006,
    ),
)
CLAUDE_OPUS_5_6_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_OPUS_5_6_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.00147912,
        input_cost=0.00138312,
        output_cost=9.6e-05,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_read_cost=0.00132072,
    ),
)
CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_OPUS_5_5_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.049436,
        input_cost=0.049356,
        output_cost=8e-05,
        prompt_tokens=6176,
        completion_tokens=4,
        cache_creation_cost=0.049304,
    ),
)
CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_OPUS_5_6_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0593232,
        input_cost=0.0592272,
        output_cost=9.6e-05,
        prompt_tokens=6176,
        completion_tokens=4,
        cache_creation_cost=0.0591648,
    ),
)
CLAUDE_OPUS_5_5_THINKING_ADAPTIVE: Final = _with_real_usage(
    CLAUDE_OPUS_5_5_THINKING,
    "thinking_adaptive",
    _THINKING_ADAPTIVE_REQUEST,
    {
        "input_tokens": 66,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 503,
        "output_tokens_details": {"thinking_tokens": 356},
    },
    ExactExpected(spend=0.010324, input_cost=0.000264, output_cost=0.01006, prompt_tokens=66, completion_tokens=503),
)
CLAUDE_OPUS_5_6_THINKING_ADAPTIVE: Final = _with_real_usage(
    CLAUDE_OPUS_5_6_THINKING,
    "thinking_adaptive",
    _THINKING_ADAPTIVE_REQUEST,
    {
        "input_tokens": 66,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 503,
        "output_tokens_details": {"thinking_tokens": 356},
    },
    ExactExpected(spend=0.0123888, input_cost=0.0003168, output_cost=0.012072, prompt_tokens=66, completion_tokens=503),
)
CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_FABLE_5_1_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.110588,
        input_cost=0.110268,
        output_cost=0.00032,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_creation_cost=0.11006,
    ),
)
CLAUDE_FABLE_5_1_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_FABLE_5_1_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0094128,
        input_cost=0.0090128,
        output_cost=0.0004,
        prompt_tokens=5516,
        completion_tokens=5,
        cache_read_cost=0.0088048,
    ),
)
CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_FABLE_5_1_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.197744,
        input_cost=0.197424,
        output_cost=0.00032,
        prompt_tokens=6176,
        completion_tokens=4,
        cache_creation_cost=0.197216,
    ),
)
CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_5M: Final = _with_real_usage(
    CLAUDE_FABLE_5_2_CACHE_WRITE_5M,
    "prompt_cache_write_5m",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 5503,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 5503, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.0608234,
        input_cost=0.0606474,
        output_cost=0.000176,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_creation_cost=0.060533,
    ),
)
CLAUDE_FABLE_5_2_PROMPT_CACHE_READ: Final = _with_real_usage(
    CLAUDE_FABLE_5_2_CACHE_READ,
    "prompt_cache_read",
    _PROMPT_CACHE_5M_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 5503,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.00150106,
        input_cost=0.00132506,
        output_cost=0.000176,
        prompt_tokens=5516,
        completion_tokens=4,
        cache_read_cost=0.00121066,
    ),
)
CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_1H: Final = _with_real_usage(
    CLAUDE_FABLE_5_2_CACHE_WRITE_1H,
    "prompt_cache_write_1h",
    _PROMPT_CACHE_1H_REQUEST,
    {
        "input_tokens": 13,
        "cache_creation_input_tokens": 6163,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 6163},
        "output_tokens": 4,
        "output_tokens_details": {"thinking_tokens": 0},
    },
    ExactExpected(
        spend=0.1087592,
        input_cost=0.1085832,
        output_cost=0.000176,
        prompt_tokens=6176,
        completion_tokens=4,
        cache_creation_cost=0.1084688,
    ),
)
CLAUDE_FABLE_5_2_THINKING_ADAPTIVE: Final = _with_real_usage(
    CLAUDE_FABLE_5_2_THINKING,
    "thinking_adaptive",
    _THINKING_ADAPTIVE_REQUEST,
    {
        "input_tokens": 66,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "output_tokens": 721,
        "output_tokens_details": {"thinking_tokens": 541},
    },
    ExactExpected(spend=0.0323048, input_cost=0.0005808, output_cost=0.031724, prompt_tokens=66, completion_tokens=721),
)

CLAUDE_FABLE_5_2_ANTHROPIC_FAST_MODE: Final = CostTrackingTestCase(
    name="claude-fable-5-2-anthropic_fast_mode",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "dd7504ab4a95 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-fable-5-2",
            "content": [{"type": "text", "text": "scripted answer dd7504ab4a95"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "speed": "fast"},
        },
    ),
    expected=ExactExpected(
        spend=0.06864, input_cost=0.032384, output_cost=0.036256, prompt_tokens=1840, completion_tokens=412
    ),
)

CLAUDE_FABLE_5_2_ANTHROPIC_US_INFERENCE: Final = CostTrackingTestCase(
    name="claude-fable-5-2-anthropic_us_inference",
    covers="quota_management.spend_tracking.cost_matrix.logs_cost",
    model="claude-fable-5-2",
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
                        "text": "7dcf31884733 summarize the attached material in one line and name the city weather",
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
            "id": "msg_$REQUEST_ID",
            "type": "message",
            "role": "assistant",
            "model": "claude-fable-5-2",
            "content": [{"type": "text", "text": "scripted answer 7dcf31884733"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1840, "output_tokens": 412, "inference_geo": "us"},
        },
    ),
    expected=ExactExpected(
        spend=0.037752, input_cost=0.0178112, output_cost=0.0199408, prompt_tokens=1840, completion_tokens=412
    ),
)

CASES: Final[tuple[CostTrackingTestCase, ...]] = (
    CLAUDE_FABLE_5_2_ANTHROPIC_FAST_MODE,
    CLAUDE_FABLE_5_2_ANTHROPIC_US_INFERENCE,
    CLAUDE_SONNET_5_GENERALIZED_ALIAS,
    CLAUDE_SONNET_5_GENERALIZED_ALIAS_STREAM,
    CLAUDE_SONNET_5_SLASH_ALIAS_STREAM,
    CLAUDE_HAIKU_5_5_TIERED_INPUT_ABOVE_100K,
    CLAUDE_HAIKU_5_5_TIERED_AT_100K_BOUNDARY,
    CLAUDE_HAIKU_5_5_TIERED_CACHE_READ_ABOVE_100K,
    CLAUDE_HAIKU_5_5_TIERED_CACHE_WRITE_5M_ABOVE_100K,
    CLAUDE_HAIKU_5_5_TIERED_CACHE_WRITE_1H_ABOVE_100K,
    CLAUDE_SONNET_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_STREAM,
    CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_STREAM,
    CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_STREAM,
    CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_STREAM,
    CLAUDE_FABLE_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_HAIKU_4_5_INPUT_TEXT,
    CLAUDE_HAIKU_4_5_CACHE_READ,
    CLAUDE_HAIKU_4_5_CACHE_WRITE_5M,
    CLAUDE_HAIKU_4_5_CACHE_WRITE_1H,
    CLAUDE_HAIKU_4_5_SERVICE_TIER_PRIORITY,
    CLAUDE_HAIKU_4_5_ANTHROPIC_US_INFERENCE,
    CLAUDE_HAIKU_4_5_WEB_SEARCH_MEDIUM,
    CLAUDE_HAIKU_4_5_STREAM,
    CLAUDE_HAIKU_4_5_STREAM_NO_USAGE,
    CLAUDE_HAIKU_4_5_STREAM_NO_USAGE_TOOL_CALL,
    CLAUDE_HAIKU_4_5_STREAM_NO_USAGE_IMAGE_INPUT,
    CLAUDE_HAIKU_4_5_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_HAIKU_4_5_STREAM_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_HAIKU_4_5_TOOL_CALL,
    CLAUDE_HAIKU_4_5_STREAM_TOOL_CALL,
    CLAUDE_HAIKU_4_5_STREAM_FULL_USAGE,
    CLAUDE_OPUS_5_INPUT_TEXT,
    CLAUDE_OPUS_5_CACHE_READ,
    CLAUDE_OPUS_5_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_TIERED_INPUT_ABOVE_200K,
    CLAUDE_OPUS_5_TIERED_CACHE_READ_ABOVE_200K,
    CLAUDE_OPUS_5_TIERED_CACHE_WRITE_ABOVE_200K,
    CLAUDE_OPUS_5_SERVICE_TIER_PRIORITY,
    CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE,
    CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE,
    CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE_STREAM,
    CLAUDE_OPUS_5_MESSAGES_FAST_MODE_CACHE,
    CLAUDE_OPUS_5_ANTHROPIC_STANDARD_SPEED_CACHE,
    CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_US_INFERENCE_CACHE,
    CLAUDE_OPUS_5_ANTHROPIC_US_INFERENCE,
    CLAUDE_OPUS_5_WEB_SEARCH_MEDIUM,
    CLAUDE_OPUS_5_STREAM,
    CLAUDE_OPUS_5_STREAM_NO_USAGE,
    CLAUDE_OPUS_5_STREAM_NO_USAGE_TOOL_CALL,
    CLAUDE_OPUS_5_STREAM_NO_USAGE_IMAGE_INPUT,
    CLAUDE_OPUS_5_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_OPUS_5_STREAM_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_OPUS_5_TOOL_CALL,
    CLAUDE_OPUS_5_STREAM_TOOL_CALL,
    CLAUDE_OPUS_5_STREAM_FULL_USAGE,
    CLAUDE_SONNET_5_INPUT_TEXT,
    CLAUDE_SONNET_5_CACHE_READ,
    CLAUDE_SONNET_5_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_TIERED_INPUT_ABOVE_200K,
    CLAUDE_SONNET_5_TIERED_CACHE_READ_ABOVE_200K,
    CLAUDE_SONNET_5_TIERED_CACHE_WRITE_ABOVE_200K,
    CLAUDE_SONNET_5_SERVICE_TIER_PRIORITY,
    CLAUDE_SONNET_5_ANTHROPIC_US_INFERENCE,
    CLAUDE_SONNET_5_WEB_SEARCH_MEDIUM,
    CLAUDE_SONNET_5_STREAM,
    CLAUDE_SONNET_5_STREAM_NO_USAGE,
    CLAUDE_SONNET_5_STREAM_NO_USAGE_TOOL_CALL,
    CLAUDE_SONNET_5_STREAM_NO_USAGE_IMAGE_INPUT,
    CLAUDE_SONNET_5_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_SONNET_5_STREAM_RESPONSE_MODEL_OVERRIDE,
    CLAUDE_SONNET_5_TOOL_CALL,
    CLAUDE_SONNET_5_STREAM_TOOL_CALL,
    CLAUDE_SONNET_5_STREAM_FULL_USAGE,
    CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_MESSAGES_CACHE_READ,
    CLAUDE_SONNET_5_MESSAGES_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_MESSAGES_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_MESSAGES_WEB_SEARCH,
    CLAUDE_SONNET_5_MESSAGES_STREAM,
    CLAUDE_SONNET_5_MESSAGES_STREAM_CACHE_READ,
    CLAUDE_SONNET_5_MESSAGES_TIERED_INPUT_ABOVE_200K,
    CLAUDE_HAIKU_4_5_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES,
    CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES_CACHE_READ,
    CLAUDE_SONNET_5_PASSTHROUGH_MESSAGES_STREAM_CACHE_WRITE_ON_MESSAGE_DELTA,
    CLAUDE_SONNET_5_CACHE_CREATION_1H_ABOVE_200K,
    CLAUDE_OPUS_5_5_INPUT_TEXT,
    CLAUDE_OPUS_5_6_INPUT_TEXT,
    CLAUDE_SONNET_5_5_INPUT_TEXT,
    CLAUDE_SONNET_5_6_INPUT_TEXT,
    CLAUDE_SONNET_5_5_STREAM,
    CLAUDE_SONNET_5_6_STREAM,
    CLAUDE_SONNET_5_5_CACHE_READ,
    CLAUDE_SONNET_5_6_CACHE_READ,
    CLAUDE_SONNET_5_5_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_6_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_5_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_6_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    CLAUDE_HAIKU_5_5_INPUT_TEXT,
    CLAUDE_HAIKU_5_5_STREAM,
    CLAUDE_HAIKU_5_5_CACHE_READ,
    CLAUDE_HAIKU_5_5_CACHE_WRITE_5M,
    CLAUDE_HAIKU_5_5_CACHE_WRITE_1H,
    CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    CLAUDE_FABLE_5_INPUT_TEXT,
    CLAUDE_FABLE_5_STREAM,
    CLAUDE_FABLE_5_CACHE_READ,
    CLAUDE_FABLE_5_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_1_INPUT_TEXT,
    CLAUDE_FABLE_5_2_INPUT_TEXT,
    CLAUDE_FABLE_5_1_STREAM,
    CLAUDE_FABLE_5_2_STREAM,
    CLAUDE_FABLE_5_1_CACHE_READ,
    CLAUDE_FABLE_5_2_CACHE_READ,
    CLAUDE_FABLE_5_1_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_2_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_1_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    CLAUDE_OPUS_5_5_STREAM,
    CLAUDE_OPUS_5_6_STREAM,
    CLAUDE_OPUS_5_5_CACHE_READ,
    CLAUDE_OPUS_5_6_CACHE_READ,
    CLAUDE_OPUS_5_5_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_6_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_5_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_6_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    CLAUDE_SONNET_5_5_TOOL_CALL,
    CLAUDE_SONNET_5_6_TOOL_CALL,
    CLAUDE_SONNET_5_5_THINKING,
    CLAUDE_SONNET_5_6_THINKING,
    CLAUDE_HAIKU_5_5_TOOL_CALL,
    CLAUDE_HAIKU_5_5_THINKING,
    CLAUDE_FABLE_5_TOOL_CALL,
    CLAUDE_FABLE_5_THINKING,
    CLAUDE_FABLE_5_1_TOOL_CALL,
    CLAUDE_FABLE_5_2_TOOL_CALL,
    CLAUDE_FABLE_5_1_THINKING,
    CLAUDE_FABLE_5_2_THINKING,
    CLAUDE_OPUS_5_5_TOOL_CALL,
    CLAUDE_OPUS_5_6_TOOL_CALL,
    CLAUDE_OPUS_5_5_THINKING,
    CLAUDE_OPUS_5_6_THINKING,
    CLAUDE_OPUS_5_5_UPSTREAM_404_ZERO_SPEND,
    CLAUDE_OPUS_5_5_INPUT_TEXT_ROLLUPS,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_READ,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_HAIKU_5_5_THINKING_ADAPTIVE,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_READ,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_READ,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_READ,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_READ,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_THINKING_ADAPTIVE,
    CLAUDE_OPUS_5_6_THINKING_ADAPTIVE,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_READ,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_READ,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_THINKING_ADAPTIVE,
)
BILLED_AGAINST_REAL_PROVIDER_BY_COST_TRACKING_RECONCILIATION_AUTOMATION: Final[tuple[CostTrackingTestCase, ...]] = (
    CLAUDE_HAIKU_5_5_INPUT_TEXT,
    CLAUDE_HAIKU_5_5_STREAM,
    CLAUDE_HAIKU_5_5_TOOL_CALL,
    CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_HAIKU_5_5_MESSAGES_STREAM,
    CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_SONNET_5_5_INPUT_TEXT,
    CLAUDE_SONNET_5_6_INPUT_TEXT,
    CLAUDE_SONNET_5_5_STREAM,
    CLAUDE_SONNET_5_6_STREAM,
    CLAUDE_SONNET_5_5_TOOL_CALL,
    CLAUDE_SONNET_5_6_TOOL_CALL,
    CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_SONNET_5_5_MESSAGES_STREAM,
    CLAUDE_SONNET_5_6_MESSAGES_STREAM,
    CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_STREAM,
    CLAUDE_OPUS_5_5_INPUT_TEXT,
    CLAUDE_OPUS_5_6_INPUT_TEXT,
    CLAUDE_OPUS_5_5_STREAM,
    CLAUDE_OPUS_5_6_STREAM,
    CLAUDE_OPUS_5_5_TOOL_CALL,
    CLAUDE_OPUS_5_6_TOOL_CALL,
    CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT,
    CLAUDE_OPUS_5_5_MESSAGES_STREAM,
    CLAUDE_OPUS_5_6_MESSAGES_STREAM,
    CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON,
    CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_STREAM,
    CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_STREAM,
    CLAUDE_FABLE_5_1_INPUT_TEXT,
    CLAUDE_FABLE_5_1_STREAM,
    CLAUDE_FABLE_5_1_TOOL_CALL,
    CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_1_MESSAGES_STREAM,
    CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_STREAM,
    CLAUDE_FABLE_5_2_INPUT_TEXT,
    CLAUDE_FABLE_5_2_STREAM,
    CLAUDE_FABLE_5_2_TOOL_CALL,
    CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT,
    CLAUDE_FABLE_5_2_MESSAGES_STREAM,
    CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON,
    CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_STREAM,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_READ,
    CLAUDE_HAIKU_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_HAIKU_5_5_THINKING_ADAPTIVE,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_5M,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_READ,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_READ,
    CLAUDE_SONNET_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_SONNET_5_6_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_5M,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_READ,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_READ,
    CLAUDE_OPUS_5_5_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_6_PROMPT_CACHE_WRITE_1H,
    CLAUDE_OPUS_5_5_THINKING_ADAPTIVE,
    CLAUDE_OPUS_5_6_THINKING_ADAPTIVE,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_READ,
    CLAUDE_FABLE_5_1_PROMPT_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_5M,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_READ,
    CLAUDE_FABLE_5_2_PROMPT_CACHE_WRITE_1H,
    CLAUDE_FABLE_5_2_THINKING_ADAPTIVE,
)

PARITY: Final[tuple[StreamParityTestCase, ...]] = (
    StreamParityTestCase(
        plain=CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON, streamed=CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_STREAM
    ),
    StreamParityTestCase(plain=CLAUDE_HAIKU_4_5_INPUT_TEXT, streamed=CLAUDE_HAIKU_4_5_STREAM),
    StreamParityTestCase(
        plain=CLAUDE_HAIKU_4_5_RESPONSE_MODEL_OVERRIDE, streamed=CLAUDE_HAIKU_4_5_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=CLAUDE_HAIKU_4_5_TOOL_CALL, streamed=CLAUDE_HAIKU_4_5_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_INPUT_TEXT, streamed=CLAUDE_OPUS_5_STREAM),
    StreamParityTestCase(
        plain=CLAUDE_OPUS_5_RESPONSE_MODEL_OVERRIDE, streamed=CLAUDE_OPUS_5_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_TOOL_CALL, streamed=CLAUDE_OPUS_5_STREAM_TOOL_CALL),
    StreamParityTestCase(
        plain=CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE, streamed=CLAUDE_OPUS_5_ANTHROPIC_FAST_MODE_CACHE_STREAM
    ),
    StreamParityTestCase(
        plain=CLAUDE_SONNET_5_RESPONSE_MODEL_OVERRIDE, streamed=CLAUDE_SONNET_5_STREAM_RESPONSE_MODEL_OVERRIDE
    ),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_TOOL_CALL, streamed=CLAUDE_SONNET_5_STREAM_TOOL_CALL),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT, streamed=CLAUDE_SONNET_5_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_5_INPUT_TEXT, streamed=CLAUDE_SONNET_5_5_STREAM),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_6_INPUT_TEXT, streamed=CLAUDE_SONNET_5_6_STREAM),
    StreamParityTestCase(plain=CLAUDE_HAIKU_5_5_INPUT_TEXT, streamed=CLAUDE_HAIKU_5_5_STREAM),
    StreamParityTestCase(plain=CLAUDE_FABLE_5_INPUT_TEXT, streamed=CLAUDE_FABLE_5_STREAM),
    StreamParityTestCase(plain=CLAUDE_FABLE_5_1_INPUT_TEXT, streamed=CLAUDE_FABLE_5_1_STREAM),
    StreamParityTestCase(plain=CLAUDE_FABLE_5_2_INPUT_TEXT, streamed=CLAUDE_FABLE_5_2_STREAM),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_5_INPUT_TEXT, streamed=CLAUDE_OPUS_5_5_STREAM),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_6_INPUT_TEXT, streamed=CLAUDE_OPUS_5_6_STREAM),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT, streamed=CLAUDE_OPUS_5_5_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT, streamed=CLAUDE_OPUS_5_6_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT, streamed=CLAUDE_SONNET_5_5_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT, streamed=CLAUDE_SONNET_5_6_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT, streamed=CLAUDE_HAIKU_5_5_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT, streamed=CLAUDE_FABLE_5_1_MESSAGES_STREAM),
    StreamParityTestCase(plain=CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT, streamed=CLAUDE_FABLE_5_2_MESSAGES_STREAM),
)

BRIDGE_COST_PARITY: Final[tuple[BridgeCostParityTestCase, ...]] = (
    *bridge_pairs(
        (
            CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT,
            CLAUDE_SONNET_5_MESSAGES_CACHE_READ,
            CLAUDE_SONNET_5_MESSAGES_STREAM,
            CLAUDE_SONNET_5_MESSAGES_STREAM_CACHE_READ,
        ),
        ("/v1/responses", "/v1/chat/completions"),
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_SONNET_5_MESSAGES_INPUT_TEXT, bridged=CLAUDE_SONNET_5_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_SONNET_5_5_MESSAGES_INPUT_TEXT, bridged=CLAUDE_SONNET_5_5_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_SONNET_5_6_MESSAGES_INPUT_TEXT, bridged=CLAUDE_SONNET_5_6_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_HAIKU_5_5_MESSAGES_INPUT_TEXT, bridged=CLAUDE_HAIKU_5_5_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(native=CLAUDE_FABLE_5_MESSAGES_INPUT_TEXT, bridged=CLAUDE_FABLE_5_RESPONSES_BRIDGED_JSON),
    BridgeCostParityTestCase(
        native=CLAUDE_FABLE_5_1_MESSAGES_INPUT_TEXT, bridged=CLAUDE_FABLE_5_1_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_FABLE_5_2_MESSAGES_INPUT_TEXT, bridged=CLAUDE_FABLE_5_2_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_OPUS_5_5_MESSAGES_INPUT_TEXT, bridged=CLAUDE_OPUS_5_5_RESPONSES_BRIDGED_JSON
    ),
    BridgeCostParityTestCase(
        native=CLAUDE_OPUS_5_6_MESSAGES_INPUT_TEXT, bridged=CLAUDE_OPUS_5_6_RESPONSES_BRIDGED_JSON
    ),
)
