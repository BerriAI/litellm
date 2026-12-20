"""Writes usage.cost into streamed usage events, for the proxy and for SDK streams alike."""

import json
from collections.abc import Mapping
from typing import Final, overload

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import (
    bills_provider_reported_cost,
    claude_subscription_usage,
    stream_cost_injection_requested,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.types.utils import ModelResponse, Usage

_DECODED_JSON: Final = TypeAdapter(object)


@overload
def process_chunk_with_cost_injection(
    chunk: bytes,
    model_name: str,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    *,
    request_headers: Mapping[str, object] | None = None,
) -> bytes: ...


@overload
def process_chunk_with_cost_injection(
    chunk: object,
    model_name: str,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    *,
    request_headers: Mapping[str, object] | None = None,
) -> object: ...


def process_chunk_with_cost_injection(
    chunk: object,
    model_name: str,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    *,
    request_headers: Mapping[str, object] | None = None,
) -> object:
    """
    Process a streaming chunk and inject cost information if enabled.

    Args:
        chunk: The streaming chunk (dict, str, bytes, or bytearray)
        model_name: Model name for cost calculation
        litellm_logging_obj: The call's logging object, used for pricing
        request_headers: The proxy request headers, read for the per-request opt-in header

    Returns:
        The processed chunk with cost information injected if applicable
    """
    if not stream_cost_injection_requested(request_headers):
        return chunk

    try:
        if isinstance(chunk, dict):
            maybe_modified: Final = inject_cost_into_usage_dict(chunk, model_name, litellm_logging_obj)
            if maybe_modified is not None:
                return maybe_modified
        elif isinstance(chunk, (bytes, bytearray)):
            try:
                s: Final = chunk.decode("utf-8")
                if s.endswith(("\n\n", "\r\n\r\n")):
                    maybe_mod = inject_cost_into_sse_frame_str(s, model_name, litellm_logging_obj)
                    if maybe_mod is not None:
                        return maybe_mod.encode("utf-8")
            except Exception:
                pass
        elif isinstance(chunk, str):
            maybe_mod = inject_cost_into_sse_frame_str(chunk, model_name, litellm_logging_obj)
            if maybe_mod is not None:
                return maybe_mod if maybe_mod.endswith("\n\n") else (maybe_mod + "\n\n")
    except Exception:
        pass

    return chunk


def inject_cost_into_sse_frame_str(
    frame_str: str, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
) -> str | None:
    """
    Inject cost information into an SSE frame string by modifying the JSON in the 'data:' line.

    Args:
        frame_str: SSE frame string that may contain multiple lines
        model_name: Model name for cost calculation
        litellm_logging_obj: The call's logging object, forwarded for pricing

    Returns:
        Modified SSE frame string with cost injected, or None if no modification needed
    """
    try:
        lines: Final = frame_str.split("\n")
        for idx, ln in enumerate(lines):
            stripped_ln = ln.strip()
            if stripped_ln.startswith("data:"):
                json_part = stripped_ln.split("data:", 1)[1].strip()
                if json_part and json_part != "[DONE]":
                    obj: object = _DECODED_JSON.validate_python(json.loads(json_part))
                    if not isinstance(obj, dict):
                        return None
                    maybe_modified = inject_cost_into_usage_dict(obj, model_name, litellm_logging_obj)
                    if maybe_modified is not None:
                        lines[idx] = (
                            "data: "
                            + safe_dumps(maybe_modified, non_finite_as_null=True)
                            + ("\r" if ln.endswith("\r") else "")
                        )
                        return "\n".join(lines)
        return None
    except Exception:
        return None


def _token_count(value: object) -> int:
    return int(value) if isinstance(value, (int, float, str)) and value else 0


def openai_stream_usage(usage: Mapping[str, object]) -> Usage:
    prompt_tokens: Final = _token_count(usage.get("prompt_tokens"))
    completion_tokens: Final = _token_count(usage.get("completion_tokens"))
    completion_details: Final = usage.get("completion_tokens_details")
    prompt_details: Final = usage.get("prompt_tokens_details")
    server_tool_use: Final = usage.get("server_tool_use")
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=_token_count(usage.get("total_tokens")) or (prompt_tokens + completion_tokens),
        completion_tokens_details=completion_details if is_str_keyed_dict(completion_details) else None,
        prompt_tokens_details=prompt_details if is_str_keyed_dict(prompt_details) else None,
        server_tool_use=server_tool_use if is_str_keyed_dict(server_tool_use) else None,
    )


def stream_usage_for_event(obj: Mapping[str, object], usage: Mapping[str, object]) -> Usage | None:
    # Anthropic reports input_tokens excluding cache tokens, so reuse the non-streaming
    # transformation to total the prompt and keep the 5m/1h cache creation split
    if obj.get("type") == "message_delta":
        return AnthropicConfig().calculate_usage(usage_object=usage, reasoning_content=None)
    if obj.get("object") == "chat.completion.chunk":
        return openai_stream_usage(usage)
    return None


def completion_cost_or_none(model_response: ModelResponse, model_name: str, service_tier: str | None) -> float | None:
    try:
        return litellm.completion_cost(completion_response=model_response, model=model_name, service_tier=service_tier)
    except Exception:
        return None


def logging_obj_cost_or_none(model_response: ModelResponse, litellm_logging_obj: LiteLLMLoggingObj) -> float | None:
    # Pricing a frame stamps cost_breakdown and, on failure, the cost-failure debug key onto
    # the live logging object. The pass-through handlers never recompute either one, so a
    # frame-derived breakdown would outlive the stream and land in the spend log. Snapshot
    # both and put them back, so pricing here stays a read as far as the request is concerned
    breakdown_before: Final = getattr(litellm_logging_obj, "cost_breakdown", None)
    call_details: Final = getattr(litellm_logging_obj, "model_call_details", None)
    debug_key: Final = "response_cost_failure_debug_information"
    debug_missing: Final = object()
    debug_before: Final = call_details.get(debug_key, debug_missing) if isinstance(call_details, dict) else None
    try:
        cost: Final = litellm_logging_obj.response_cost_calculator(result=model_response)
    except Exception:  # noqa: BLE001  # a pricing failure falls back to model-name pricing instead of breaking the stream
        return None
    finally:
        if hasattr(litellm_logging_obj, "cost_breakdown"):
            litellm_logging_obj.cost_breakdown = breakdown_before
        if isinstance(call_details, dict):
            if debug_before is debug_missing:
                call_details.pop(debug_key, None)
            else:
                call_details[debug_key] = debug_before
    return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None


def streamed_usage_cost(
    model_response: ModelResponse,
    model_name: str,
    service_tier: str | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> float | None:
    # Pricing via the logging object inherits the deployment's custom pricing, so the
    # streamed cost matches what the logging callback records instead of sticker price
    cost_from_logging_obj: Final = (
        logging_obj_cost_or_none(model_response, litellm_logging_obj) if litellm_logging_obj is not None else None
    )
    if cost_from_logging_obj is not None:
        return cost_from_logging_obj
    return completion_cost_or_none(model_response, model_name, service_tier)


def inject_cost_into_usage_dict(
    obj: Mapping[str, object], model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
) -> dict[str, object] | None:
    """
    Inject cost information into the usage object of a streamed usage event
    (Anthropic ``message_delta`` or OpenAI ``chat.completion.chunk``).

    Args:
        obj: Dictionary containing the SSE event data
        model_name: Model name for cost calculation
        litellm_logging_obj: The call's logging object, used for pricing

    A deployment that bills its provider's reported cost keeps the provider's frames as sent: the Rust Messages route
    bills the frames it relays, and a reported cost can arrive in ``message_start`` or a header this frame cannot see.

    Returns:
        Modified dictionary with cost injected, or None if no modification needed
    """
    usage: Final = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    if "cost" in usage and getattr(litellm_logging_obj, "route_prices_call", False) is True:
        return None
    if bills_provider_reported_cost(getattr(litellm_logging_obj, "litellm_params", None)):
        return None
    stream_usage: Final = stream_usage_for_event(obj, usage)
    if stream_usage is None:
        return None
    service_tier: Final = obj.get("service_tier")
    served_model: Final = litellm_logging_obj.model if litellm_logging_obj is not None else None
    response: Final = ModelResponse(model=served_model, usage=stream_usage)
    delta: Final = obj.get("delta") if obj.get("type") == "message_delta" else None
    refusal: Final = delta if is_str_keyed_dict(delta) and delta.get("stop_reason") == "refusal" else None
    if (
        refusal is not None
        and litellm_logging_obj is not None
        and claude_subscription_usage(litellm_logging_obj.model_call_details) is not None
    ):
        # The final cost calculator needs the refusal category to distinguish billable attempts.
        response.choices[0].message.provider_specific_fields = refusal
    cost_val: Final = streamed_usage_cost(
        response,
        model_name,
        service_tier if isinstance(service_tier, str) else None,
        litellm_logging_obj,
    )
    if cost_val is None:
        return None
    return {**obj, "usage": {**usage, "cost": cost_val}}
