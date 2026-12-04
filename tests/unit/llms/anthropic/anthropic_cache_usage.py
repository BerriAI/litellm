import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import CostPerToken, ModelResponse, Usage

# Both pages read 2026-12-03. Prompt caching, "Tracking cache performance": total_input_tokens =
# cache_read_input_tokens + cache_creation_input_tokens + input_tokens. Streaming: message_delta usage is cumulative.
ANTHROPIC_PROMPT_CACHING_URL: Final = "https://platform.claude.com/docs/en/build-with-claude/prompt-caching"
ANTHROPIC_STREAMING_URL: Final = "https://platform.claude.com/docs/en/build-with-claude/streaming"

CUSTOM_CACHE_RATES: Final = CostPerToken(
    input_cost_per_token=1e-6,
    output_cost_per_token=5e-6,
    cache_read_input_token_cost=1e-7,
    cache_creation_input_token_cost=1.25e-6,
)
OUTPUT_TOKENS: Final = 7

Delivery = Literal["nonstream", "stream", "stream-cumulative-delta"]

ADAPTER_CACHE_CASES: Final = (
    pytest.param("nonstream", 4, 4_386, 0, id="nonstream-cache-read"),
    pytest.param("nonstream", 4, 0, 4_386, id="nonstream-cache-creation"),
    pytest.param("nonstream", 4, 4_386, 22, id="nonstream-mixed"),
    pytest.param("nonstream", 12, 0, 0, id="nonstream-no-cache-fields"),
    pytest.param("stream", 4, 4_386, 0, id="stream-cache-read"),
    pytest.param("stream", 4, 0, 4_386, id="stream-cache-creation"),
    pytest.param("stream", 4, 4_386, 22, id="stream-mixed"),
    pytest.param("stream", 12, 0, 0, id="stream-no-cache-fields"),
    pytest.param("stream-cumulative-delta", 4, 4_386, 22, id="stream-cumulative-delta-mixed"),
)


_NO_EXTRA_USAGE: Final[Mapping[str, object]] = MappingProxyType({})


def anthropic_usage_block(
    fresh: int, cache_read: int, cache_creation: int, extra_usage: Mapping[str, object] = _NO_EXTRA_USAGE
) -> Mapping[str, object]:
    """Messages API usage per ANTHROPIC_PROMPT_CACHING_URL. The no-cache shape omits both cache fields."""
    cache_fields: Final = (
        {"cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_creation}
        if cache_read or cache_creation
        else {}
    )
    return {"input_tokens": fresh, "output_tokens": OUTPUT_TOKENS, **cache_fields, **extra_usage}


def anthropic_message(
    model: str,
    fresh: int,
    cache_read: int,
    cache_creation: int,
    extra_usage: Mapping[str, object] = _NO_EXTRA_USAGE,
) -> Mapping[str, object]:
    return {
        "id": "msg_cache",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "cached"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": anthropic_usage_block(fresh, cache_read, cache_creation, extra_usage),
    }


def anthropic_message_sse(
    model: str,
    fresh: int,
    cache_read: int,
    cache_creation: int,
    usage_on_delta: bool = False,
    extra_usage: Mapping[str, object] = _NO_EXTRA_USAGE,
) -> bytes:
    """Streamed form of anthropic_message. Usage arrives on message_start, and message_delta carries the cumulative
    counts (ANTHROPIC_STREAMING_URL), which with usage_on_delta repeat the input and cache fields."""
    usage: Final = anthropic_usage_block(fresh, cache_read, cache_creation, extra_usage)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                **anthropic_message(model, fresh, cache_read, cache_creation),
                "content": [],
                "stop_reason": None,
                "usage": {**usage, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "cached"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": usage if usage_on_delta else {"output_tokens": OUTPUT_TOKENS, **extra_usage},
        },
        {"type": "message_stop"},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def anthropic_http_response(
    delivery: Delivery,
    model: str,
    fresh: int,
    cache_read: int,
    cache_creation: int,
    request: httpx.Request,
    extra_usage: Mapping[str, object] = _NO_EXTRA_USAGE,
) -> httpx.Response:
    if delivery == "nonstream":
        return httpx.Response(
            200, json=anthropic_message(model, fresh, cache_read, cache_creation, extra_usage), request=request
        )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=anthropic_message_sse(
            model,
            fresh,
            cache_read,
            cache_creation,
            usage_on_delta=delivery == "stream-cumulative-delta",
            extra_usage=extra_usage,
        ),
        request=request,
    )


def streams(delivery: Delivery) -> bool:
    return delivery != "nonstream"


def stream_options(delivery: Delivery) -> Mapping[str, object] | None:
    return {"include_usage": True} if streams(delivery) else None


def completed_response(delivery: Delivery, result: object) -> ModelResponse:
    if delivery == "nonstream":
        assert isinstance(result, ModelResponse), f"expected a ModelResponse: {result}"
        return result
    assert isinstance(result, CustomStreamWrapper), f"expected a stream: {result}"
    assembled: Final = litellm.stream_chunk_builder(chunks=list(result))
    assert isinstance(assembled, ModelResponse), f"stream did not assemble: {assembled}"
    return assembled


def cost_billed_once(fresh: int, cache_read: int, cache_creation: int) -> float:
    return (
        fresh * CUSTOM_CACHE_RATES["input_cost_per_token"]
        + cache_read * CUSTOM_CACHE_RATES["cache_read_input_token_cost"]
        + cache_creation * CUSTOM_CACHE_RATES["cache_creation_input_token_cost"]
        + OUTPUT_TOKENS * CUSTOM_CACHE_RATES["output_cost_per_token"]
    )


def custom_priced_usage(response: ModelResponse, provider: str) -> tuple[int, float, float]:
    """Prompt tokens the caller sees, then the custom-rate cost from completion_cost and from cost_per_token."""
    usage: Final[object] = getattr(response, "usage", None)
    assert isinstance(usage, Usage), f"adapter returned no usage: {response}"
    prompt_cost, completion_cost = litellm.cost_per_token(
        model=response.model or "",
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        custom_llm_provider=provider,
        usage_object=usage,
        custom_cost_per_token=CUSTOM_CACHE_RATES,
    )
    return (
        usage.prompt_tokens,
        litellm.completion_cost(
            completion_response=response, custom_llm_provider=provider, custom_cost_per_token=CUSTOM_CACHE_RATES
        ),
        prompt_cost + completion_cost,
    )


def expected_custom_priced_usage(fresh: int, cache_read: int, cache_creation: int) -> tuple[int, float, float]:
    billed: Final = cost_billed_once(fresh, cache_read, cache_creation)
    return fresh + cache_read + cache_creation, billed, billed
