from collections.abc import Mapping
from typing import Final, Literal

from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route


def stream_drops_rewrites(
    request_data: Mapping[str, object] | None,
    streaming_transform_mode: Literal["block_only", "incremental_diff"],
) -> bool:
    """Whether a guardrail's rewrite of this response would be dropped because the response streams.

    ``incremental_diff``, the mode that writes a rewrite into the stream, exists only for OpenAI chat
    completions: ``UnifiedLLMGuardrails._resolve_transform_call_type`` sends every other streamed route
    to ``block_only``, which drops the rewrite and replays the buffered original. The route check mirrors
    that resolver so the two cannot disagree, and a route it cannot resolve drops the rewrite the same way
    the resolver does.
    """
    if request_data is None or not _is_streamed(request_data):
        return False
    if streaming_transform_mode != "incremental_diff":
        return True
    route: Final = _request_route(request_data)
    call_types: Final = get_call_types_for_route(route) if route else None
    if not call_types:
        return True
    from litellm.llms import load_guardrail_translation_mappings  # noqa: PLC0415  # circular import
    from litellm.llms.openai.chat.guardrail_translation.handler import (  # noqa: PLC0415  # circular import
        OpenAIChatCompletionsHandler,
    )

    handler: Final[object] = load_guardrail_translation_mappings().get(call_types[0])
    return not (isinstance(handler, type) and issubclass(handler, OpenAIChatCompletionsHandler))


def _is_streamed(request_data: Mapping[str, object]) -> bool:
    if request_data.get("stream") is True:
        return True
    proxy_request: Final = _as_object(request_data.get("proxy_server_request"))
    body: Final = _as_object(proxy_request.get("body")) if proxy_request is not None else None
    return body is not None and body.get("stream") is True


def _request_route(request_data: Mapping[str, object]) -> str | None:
    """The route the proxy stamps as ``user_api_key_request_route``, in whichever metadata bucket the
    route uses: ``metadata`` for chat completions, ``litellm_metadata`` for Responses and Anthropic."""
    for bucket_name in ("metadata", "litellm_metadata"):
        bucket = _as_object(request_data.get(bucket_name))
        route = bucket.get("user_api_key_request_route") if bucket is not None else None
        if isinstance(route, str) and route:
            return route
    return None


def _as_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None  # pyright: ignore[reportUnknownVariableType]  # isinstance narrows to dict[Unknown, Unknown]; JSON keys are str
