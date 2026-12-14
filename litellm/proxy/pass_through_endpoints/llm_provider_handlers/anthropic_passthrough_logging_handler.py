import asyncio
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlparse

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import ANTHROPIC_BATCHES_ROUTE
from litellm.cost.chat.providers.anthropic import ANTHROPIC_API_HOST
from litellm.litellm_core_utils.core_helpers import (
    claude_subscription_covers_cost,
    claude_subscription_usage,
    json_contains,
    loads_json_object,
    mark_upstream_bills_refusals,
    native_messages_reported_cost,
    override_stamped_response_cost,
    response_cost_in_hidden_params,
    set_provider_response_headers_in_hidden_params,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_content_from_model_response,
)
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.llms.anthropic import get_anthropic_config
from litellm.llms.anthropic.common_utils import process_anthropic_headers
from litellm.llms.anthropic.messages.stream_assembly import (
    anthropic_sse_events_before_upstream_error,
    build_complete_streaming_response,
    build_complete_streaming_response_legacy,
    build_usage_only_response_from_chunks,
    collapse_pure_text_chunks,
    split_sse_chunk_into_events,
)
from litellm.llms.bedrock.common_utils import BEDROCK_INVOKE_TRACE_FIELD
from litellm.llms.bedrock_mantle.common_utils import MANTLE_HOST_RE
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
    is_collection_route,
    log_batch_registration_result,
    optional_str,
    request_tags_from_metadata,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import (
    CompletionTokensDetailsWrapper,
    LiteLLMBatch,
    ModelResponse,
    TextCompletionResponse,
    Usage,
)

if TYPE_CHECKING:
    from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

    from ..success_handler import PassThroughEndpointLogging
else:
    PassThroughEndpointLogging = Any
    EndpointType = Any

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
_PROVIDER_RESPONSE_HEADERS: Final = TypeAdapter(Mapping[str, str], config=ConfigDict(hide_input_in_errors=True))
_RATE_LIMIT_HEADER_PREFIXES: Final = ("anthropic-ratelimit-", "x-ratelimit-")


def _without_binary_payloads(value: object) -> object:
    if isinstance(value, Mapping):
        mapping: Final = cast("Mapping[str, object]", value)  # cast-ok: runtime-checked Mapping
        source: Final = mapping.get("source")
        if mapping.get("type") in ("image", "document") and isinstance(source, Mapping):
            source_fields: Final = cast("Mapping[str, object]", source)  # cast-ok: runtime-checked Mapping
            if source_fields.get("type") == "base64":
                return {
                    key: _without_binary_payloads(
                        {k: v for k, v in source_fields.items() if k != "data"} if key == "source" else payload
                    )
                    for key, payload in mapping.items()
                }
        return {
            key: payload
            if key == "input" and mapping.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use")
            else _without_binary_payloads(payload)
            for key, payload in mapping.items()
        }
    if isinstance(value, (list, tuple)):
        items: Final = cast("Sequence[object]", value)  # cast-ok: runtime-checked list or tuple
        return [_without_binary_payloads(item) for item in items]
    return value


def _event_payload(event: str) -> Mapping[str, object] | None:
    data_lines: Final = tuple(
        line.strip()[len("data:") :].strip() for line in split_sse_lines(event) if line.strip().startswith("data:")
    )
    if not data_lines or data_lines[0] in ("", "[DONE]"):
        return None
    try:
        return _JSON_OBJECT.validate_json(data_lines[0])
    except ValidationError:
        return None


def _bedrock_trace_payload(all_chunks: Sequence[str | bytes]) -> Mapping[str, object] | None:
    payloads: Final = (
        _event_payload(event)
        for chunk in reversed(all_chunks)
        for event in reversed(split_sse_chunk_into_events(chunk))
    )  # comprehension-ok: chunk then event, read newest first
    return next(
        (payload for payload in payloads if payload is not None and BEDROCK_INVOKE_TRACE_FIELD in payload), None
    )


def _message_delta_usages(all_chunks: Sequence[str | bytes]) -> Iterator[object]:
    for chunk in reversed(all_chunks):
        yield from (
            payload.get("usage")
            for payload in map(_event_payload, reversed(split_sse_chunk_into_events(chunk)))
            if payload is not None and payload.get("type") == "message_delta"
        )


def _stamp_provider_response_headers(response: ModelResponse, logging_obj: LiteLLMLoggingObj) -> None:
    try:
        headers: Final = _PROVIDER_RESPONSE_HEADERS.validate_python(
            logging_obj.model_call_details.get("response_headers")
        )
    except ValidationError:
        return
    rate_limit_headers: Final = {
        name.lower(): value for name, value in headers.items() if name.lower().startswith(_RATE_LIMIT_HEADER_PREFIXES)
    }
    set_provider_response_headers_in_hidden_params(
        response, rate_limit_headers, process_headers=process_anthropic_headers
    )


def _stamp_reported_stream_cost(
    response: ModelResponse, all_chunks: Sequence[str | bytes], logging_obj: LiteLLMLoggingObj
) -> None:
    """The final ``message_delta`` is where a provider that prices its own responses reports the cost."""
    provider: Final = logging_obj.model_call_details.get("custom_llm_provider")
    costs: Final = (native_messages_reported_cost(usage, provider) for usage in _message_delta_usages(all_chunks))
    reported: Final = next((cost for cost in costs if cost is not None), None)
    if reported is not None:
        override_stamped_response_cost(response, reported)


def _is_priced_mantle_call(url_route: str | None, request_body: Mapping[str, object] | None) -> bool:
    if not url_route or not MANTLE_HOST_RE.match(url_route):
        return False
    priced_models: Final[Mapping[str, object]] = litellm.model_cost  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # litellm.model_cost is an untyped module global
    return f"{litellm.LlmProviders.BEDROCK_MANTLE.value}/{(request_body or {}).get('model')}" in priced_models


def _stamp_upstream_provider(
    logging_obj: LiteLLMLoggingObj, url_route: str | None, request_body: Mapping[str, object] | None
) -> None:
    if not logging_obj.model_call_details.get("custom_llm_provider") and _is_priced_mantle_call(
        url_route, request_body
    ):
        logging_obj.model_call_details["custom_llm_provider"] = litellm.LlmProviders.BEDROCK_MANTLE.value


def _stamp_refusal_billing(
    response: ModelResponse | TextCompletionResponse, logging_obj: LiteLLMLoggingObj, url_route: str | None
) -> None:
    """Only Anthropic's own API is known to leave a refusal unbilled, so one from any other upstream host keeps its
    charge."""
    if not url_route or urlparse(url_route).hostname == ANTHROPIC_API_HOST:
        return
    provider: Final = logging_obj.model_call_details.get("custom_llm_provider")
    if isinstance(response, ModelResponse) and provider in (None, "", litellm.LlmProviders.ANTHROPIC.value):
        mark_upstream_bills_refusals(response)


class AnthropicPassthroughLoggingHandler:
    @staticmethod
    def anthropic_passthrough_handler(
        httpx_response: httpx.Response,
        response_body: dict,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict[str, object] | None = None,
        **kwargs,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Transforms Anthropic response to OpenAI response, generates a standard logging object so downstream logging can be handled
        """
        # Check if this is a batch creation request
        if "/v1/messages/batches" in url_route and httpx_response.status_code == 200:
            # Get request body from parameter or kwargs
            request_body = request_body or kwargs.get("request_body", {})
            return AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )

        model: Final = response_body.get("model", "")
        resolved_request_body: Final[Mapping[str, object] | None] = request_body or kwargs.get("request_body")  # pyright: ignore[reportUnknownVariableType]  # request_body is an untyped dict param
        _stamp_upstream_provider(logging_obj, url_route, resolved_request_body)  # pyright: ignore[reportUnknownArgumentType]  # request_body is an untyped dict param
        speed: Final = AnthropicPassthroughLoggingHandler._cost_relevant_speed(resolved_request_body)
        anthropic_config: Final = get_anthropic_config(url_route)
        litellm_model_response: Final[ModelResponse] = anthropic_config().transform_response(
            raw_response=httpx_response,
            model_response=litellm.ModelResponse(),
            model=model,
            messages=[],
            logging_obj=logging_obj,
            optional_params={"speed": speed} if speed else {},
            api_key="",
            request_data={},
            encoding=litellm.encoding,
            json_mode=False,
            litellm_params={},
        )
        _stamp_refusal_billing(litellm_model_response, logging_obj, url_route)
        logging_obj.record_native_bedrock_guardrail(response_body)  # pyright: ignore[reportUnknownArgumentType]  # response_body is an untyped dict param

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=litellm_model_response,
            model=model,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
            response_id=optional_str(response_body.get("id")),
            fallback_model=AnthropicPassthroughLoggingHandler._requested_model(
                resolved_request_body  # pyright: ignore[reportUnknownArgumentType]  # request_body is an untyped dict param
            ),
        )

        return {
            "result": litellm_model_response,
            "kwargs": kwargs,
        }

    @staticmethod
    def _cost_relevant_speed(request_body: Mapping[str, object] | None) -> str | None:
        """
        Anthropic's ``speed=fast`` multiplies token cost. The response usage carries the
        served ``speed`` when the request asked for one, and ``calculate_usage`` prefers
        that served value; this request-side value is the fallback when the response
        omits it, so it still has to reach the usage-building paths.
        """
        speed: Final = (request_body or {}).get("speed")
        return speed if isinstance(speed, str) else None

    @staticmethod
    def _requested_model(request_body: Mapping[str, object] | None) -> str | None:
        return optional_str((request_body or {}).get("model"))

    @staticmethod
    def _get_user_from_metadata(
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
    ) -> str | None:
        request_body: Final = passthrough_logging_payload.get("request_body")
        if request_body:
            from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body

            return get_end_user_id_from_request_body(request_body)
        return None

    @staticmethod
    def _resolve_costing_model(model: str, logging_obj: LiteLLMLoggingObj) -> str:
        if model and model != "unknown":
            return model
        litellm_params: Final = (getattr(logging_obj, "model_call_details", {}) or {}).get("litellm_params", {}) or {}
        deployment_model: Final = litellm_params.get("model")
        if deployment_model and deployment_model != "unknown":
            return deployment_model
        model_group: Final = (litellm_params.get("metadata", {}) or {}).get("model_group")
        if model_group:
            return model_group.removeprefix("passthrough/")
        return model

    @staticmethod
    def _resolve_logged_model(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
    ) -> str:
        request_model: Final = request_body.get("model")
        logged_model: Final = (
            request_model
            if isinstance(request_model, str) and request_model
            else str(litellm_logging_obj.model_call_details.get("model") or "")
        )
        if logged_model and logged_model != "unknown":
            return logged_model
        return AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks) or logged_model

    @staticmethod
    def _usage_only_response_or_none(
        all_chunks: Sequence[str | bytes], model: str, speed: str | None
    ) -> ModelResponse | None:
        try:
            return AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=all_chunks, model=model, speed=speed
            )
        except Exception as e:  # noqa: BLE001  # the usage-only fallback must never raise out of failure logging
            verbose_proxy_logger.warning("Anthropic passthrough: usage-only fallback failed (model=%s): %s", model, e)
            return None

    @staticmethod
    def count_request_prompt_tokens(model: str, request_body: Mapping[str, object]) -> int:
        """
        LiteLLM's own count of a Messages request's system prompt and messages. A message whose blocks the counter
        cannot read, such as a server tool's result, counts as its JSON text instead of zeroing the whole prompt.
        """
        system: Final = request_body.get("system")
        messages: Final = request_body.get("messages")
        prompt: Final = cast(  # cast-ok: Messages turns have the role/content shape the chat token counter reads
            "list[AllMessageValues]",
            [
                *(({"role": "system", "content": system},) if system else ()),
                *(cast("list[object]", messages) if isinstance(messages, list) else ()),  # cast-ok: a JSON array
            ],
        )
        try:
            return token_counter(model=model, messages=prompt)
        except ValueError:
            return sum(AnthropicPassthroughLoggingHandler._count_message_tokens(model, message) for message in prompt)

    @staticmethod
    def _count_message_tokens(model: str, message: AllMessageValues) -> int:
        try:
            return token_counter(model=model, messages=[message])
        except ValueError:
            return token_counter(model=model, text=json.dumps(_without_binary_payloads(message), default=str))

    @staticmethod
    def _assemble_streaming_response(
        all_chunks: Sequence[str | bytes],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        speed: str | None,
        count_prompt_tokens: Callable[[], int] | None = None,
    ) -> ModelResponse | TextCompletionResponse | None:
        try:
            assembled: Final = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=anthropic_sse_events_before_upstream_error(all_chunks),
                litellm_logging_obj=litellm_logging_obj,
                model=model,
                speed=speed,
                count_prompt_tokens=count_prompt_tokens,
            )
        except Exception as e:  # noqa: BLE001  # any assembly error falls back to usage-only cost
            verbose_proxy_logger.warning(
                "Anthropic passthrough: stream assembly raised (model=%s): %s; falling "
                "back to usage-only cost from raw SSE events.",
                model,
                e,
            )
            return AnthropicPassthroughLoggingHandler._usage_only_response_or_none(all_chunks, model, speed)
        if assembled is not None:
            return assembled
        return AnthropicPassthroughLoggingHandler._usage_only_response_or_none(all_chunks, model, speed)

    @staticmethod
    def _build_streaming_response_for_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        model: str,
    ) -> ModelResponse | TextCompletionResponse | None:
        response: Final = AnthropicPassthroughLoggingHandler._assemble_streaming_response(
            all_chunks=all_chunks,
            litellm_logging_obj=litellm_logging_obj,
            model=model,
            speed=AnthropicPassthroughLoggingHandler._cost_relevant_speed(request_body),
            count_prompt_tokens=lambda: AnthropicPassthroughLoggingHandler.count_request_prompt_tokens(
                model, request_body
            ),
        )
        if not isinstance(response, ModelResponse):
            return response
        _stamp_provider_response_headers(response, litellm_logging_obj)
        _stamp_reported_stream_cost(response, all_chunks, litellm_logging_obj)
        recovered_usage: Final = AnthropicPassthroughLoggingHandler._recover_interrupted_stream_output_tokens(
            response=response, all_chunks=all_chunks, model=model
        )
        if recovered_usage is None:
            return response
        set_hidden_param(response, "usage_source", "estimated")
        AnthropicPassthroughLoggingHandler._clear_placeholder_cost(response=response, usage=recovered_usage)
        return response

    @staticmethod
    def record_partial_usage_for_failure(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        url_route: str | None = None,
    ) -> None:
        if not all_chunks:
            return
        _stamp_upstream_provider(litellm_logging_obj, url_route, request_body)
        model: Final = AnthropicPassthroughLoggingHandler._resolve_logged_model(
            litellm_logging_obj, request_body, all_chunks
        )
        partial_response: Final = AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
            litellm_logging_obj=litellm_logging_obj, request_body=request_body, all_chunks=all_chunks, model=model
        )
        usage: Final = cast(Usage | None, getattr(partial_response, "usage", None))
        if partial_response is None or usage is None:
            return
        _stamp_refusal_billing(partial_response, litellm_logging_obj, url_route)
        litellm_logging_obj.record_partial_usage_for_failure(
            usage=usage,
            response_cost=AnthropicPassthroughLoggingHandler._cost_partial_stream_or_zero(
                partial_response=partial_response,
                model=model,
                logging_obj=litellm_logging_obj,
                fallback_model=AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks),
            ),
            recovered_response=partial_response,
        )

    @staticmethod
    def _cost_partial_stream_or_zero(
        partial_response: ModelResponse | TextCompletionResponse,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        fallback_model: str | None = None,
    ) -> float:
        try:
            return AnthropicPassthroughLoggingHandler._priced_model_and_cost(
                litellm_model_response=partial_response,
                model=AnthropicPassthroughLoggingHandler._resolve_costing_model(model, logging_obj),
                fallback_model=fallback_model,
                logging_obj=logging_obj,
            )[1]
        except Exception as e:  # noqa: BLE001  # an uncostable partial stream still bills its tokens, at zero cost
            verbose_proxy_logger.warning(
                "Anthropic passthrough: could not cost the partial usage of an interrupted stream (model=%s): %s",
                model,
                e,
            )
            return 0.0

    @staticmethod
    def _priced_model_and_cost(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        fallback_model: str | None,
        logging_obj: LiteLLMLoggingObj,
    ) -> tuple[str, float]:
        """
        The request and the response can name one model differently (a Bedrock id against a native Anthropic id),
        and which of the two has a price row depends on the upstream. A name that prices to zero or is unmapped
        gives way to the other one.
        """
        if logging_obj._route_estimated_stream_unpriced is True:  # pyright: ignore[reportPrivateUsage]  # the Logging object carries the stream-pricing route with no public accessor
            return model, 0.0

        def cost_of(candidate: str) -> float:
            return AnthropicPassthroughLoggingHandler._compute_response_cost(
                litellm_model_response=litellm_model_response, model=candidate, logging_obj=logging_obj
            )

        if not fallback_model or fallback_model == model:
            return model, cost_of(model)
        try:
            cost: Final = cost_of(model)
        except Exception:  # noqa: BLE001  # an unmapped first name must not stop the second name from pricing
            return fallback_model, cost_of(fallback_model)
        if cost > 0:
            return model, cost
        try:
            fallback_cost: Final = cost_of(fallback_model)
        except Exception:  # noqa: BLE001  # an unmapped second name keeps the first name's zero cost
            return model, cost
        return (fallback_model, fallback_cost) if fallback_cost > 0 else (model, cost)

    @staticmethod
    def _compute_response_cost(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        logging_obj: LiteLLMLoggingObj,
    ) -> float:
        if logging_obj.model_call_details.get("cache_hit") is True:
            return 0.0
        subscription_usage: Final = claude_subscription_usage(
            {
                **logging_obj.model_call_details,
                "custom_llm_provider": logging_obj.model_call_details.get("custom_llm_provider") or "anthropic",
            },
            litellm_model_response,
        )
        if claude_subscription_covers_cost(subscription_usage):
            return 0.0
        route_cost: Final = logging_obj.route_priced_cost
        if isinstance(route_cost, float):
            return route_cost
        custom_llm_provider: Final = logging_obj.model_call_details.get("custom_llm_provider")
        model_for_cost: Final = (
            f"{custom_llm_provider}/{model}"
            if custom_llm_provider and not model.startswith(f"{custom_llm_provider}/")
            else model
        )
        custom_pricing: Final = use_custom_pricing_for_model(
            litellm_params=getattr(logging_obj, "litellm_params", None)
        )
        reported_cost: Final = (
            response_cost_in_hidden_params(litellm_model_response)
            if isinstance(litellm_model_response, ModelResponse)
            else None
        )
        if reported_cost is not None and not custom_pricing:
            return reported_cost
        return litellm.completion_cost(
            completion_response=litellm_model_response,
            model=model_for_cost,
            custom_llm_provider=custom_llm_provider,
            custom_pricing=custom_pricing,
            router_model_id=logging_obj.get_router_model_id(),
        )

    @staticmethod
    def _extract_message_start_field(
        all_chunks: Sequence[str | bytes],
        field: str,
    ) -> str | None:
        for raw in all_chunks:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            for line in split_sse_lines(text):
                if not line.startswith("data:"):
                    continue
                data = loads_json_object(line[len("data:") :])
                if data is None:
                    continue
                if data.get("type") == "message_start":
                    value = _JSON_OBJECT.validate_python(data.get("message") or {}).get(field)
                    if isinstance(value, str) and value:
                        return value
        return None

    @staticmethod
    def _extract_model_from_anthropic_chunks(
        all_chunks: Sequence[str | bytes],
    ) -> str | None:
        return AnthropicPassthroughLoggingHandler._extract_message_start_field(all_chunks, "model")

    @staticmethod
    def _extract_response_id_from_anthropic_chunks(
        all_chunks: Sequence[str | bytes],
    ) -> str | None:
        return AnthropicPassthroughLoggingHandler._extract_message_start_field(all_chunks, "id")

    @staticmethod
    def _stream_was_interrupted(
        all_chunks: Sequence[str | bytes],
    ) -> bool:
        """
        Anthropic ends a stream with ``content_block_stop`` -> ``message_delta``
        -> ``message_stop``; a client disconnect leaves the last event mid
        ``content_block_delta``. Scan from the tail and decide on the first
        terminal-region event, so the common completed case is O(1) rather than
        re-deserializing every line of the stream.
        """
        for raw in reversed(all_chunks):
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            for line in reversed(split_sse_lines(text)):
                if not line.startswith("data:"):
                    continue
                data = loads_json_object(line[len("data:") :])
                if data is None:
                    continue
                etype = data.get("type")
                if etype == "message_delta":
                    return False
                if etype in (
                    "content_block_delta",
                    "content_block_stop",
                    "message_start",
                ):
                    return True
        return True

    @staticmethod
    def _recover_interrupted_stream_output_tokens(
        response: ModelResponse | TextCompletionResponse,
        all_chunks: Sequence[str | bytes],
        model: str,
    ) -> Usage | None:
        """
        An Anthropic stream interrupted before its terminal ``message_delta``
        (client disconnect) carries only the ``message_start`` ``output_tokens``
        placeholder (typically 1-3), so completion tokens and spend are
        undercounted ~20x. Re-tokenize the buffered output text to recover a
        realistic ``output_tokens`` for usage/cost. Completed streams are
        untouched because their terminal ``message_delta`` short-circuits here.
        """
        if not isinstance(response, ModelResponse):
            return None
        if not AnthropicPassthroughLoggingHandler._stream_was_interrupted(all_chunks):
            return None
        usage: Final = getattr(response, "usage", None)
        if not isinstance(usage, Usage):
            return None
        output_text: Final = get_content_from_model_response(response)
        if not output_text:
            return None
        try:
            recovered_output_tokens = litellm.token_counter(model=model, text=output_text, count_response_tokens=True)
        except Exception:
            verbose_proxy_logger.warning(
                "Could not re-tokenize interrupted stream output; keeping placeholder completion token count."
            )
            return None
        if recovered_output_tokens <= (usage.completion_tokens or 0):
            return None
        usage.completion_tokens = recovered_output_tokens
        usage.total_tokens = (usage.prompt_tokens or 0) + recovered_output_tokens
        # Anthropic costing reads completion_tokens_details.text_tokens, so the
        # stale message_start placeholder there must be corrected too or spend
        # stays undercounted even after completion_tokens is fixed.
        details: Final[CompletionTokensDetailsWrapper | None] = getattr(usage, "completion_tokens_details", None)
        if details is not None and getattr(details, "text_tokens", None) is not None:
            details.text_tokens = recovered_output_tokens
        return usage

    @staticmethod
    def _clear_placeholder_cost(response: ModelResponse, usage: Usage) -> None:
        usage.cost = None
        response._hidden_params.pop("response_cost", None)  # pyright: ignore[reportPrivateUsage]  # no public accessor

    @staticmethod
    def _create_anthropic_response_logging_payload(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        kwargs: dict,
        start_time: datetime,
        end_time: datetime,
        logging_obj: LiteLLMLoggingObj,
        response_id: str | None = None,
        fallback_model: str | None = None,
    ):
        """
        Create the standard logging object for Anthropic passthrough

        handles streaming and non-streaming responses
        """
        # Only record complete_streaming_response for actual streaming responses.
        # perform_redaction scrubs this field only when stream is True, so setting
        # it on a non-streaming response would bypass message redaction.
        if logging_obj.model_call_details.get("stream") is True:
            logging_obj.model_call_details["complete_streaming_response"] = litellm_model_response
        try:
            priced_model, response_cost = AnthropicPassthroughLoggingHandler._priced_model_and_cost(
                litellm_model_response=litellm_model_response,
                model=AnthropicPassthroughLoggingHandler._resolve_costing_model(model, logging_obj),
                fallback_model=fallback_model,
                logging_obj=logging_obj,
            )

            kwargs["response_cost"] = response_cost
            kwargs["model"] = priced_model
            # the pass-through success path reads spend from
            # model_call_details["response_cost"], not from kwargs
            logging_obj.model_call_details["response_cost"] = response_cost
            passthrough_logging_payload: Final[PassthroughStandardLoggingPayload | None] = kwargs.get(
                "passthrough_logging_payload"
            )
            if passthrough_logging_payload:
                user: Final = AnthropicPassthroughLoggingHandler._get_user_from_metadata(
                    passthrough_logging_payload=passthrough_logging_payload,
                )
                if user:
                    kwargs.setdefault("litellm_params", {})
                    kwargs["litellm_params"].update({"proxy_server_request": {"body": {"user": user}}})

            # pretty print standard logging object
            verbose_proxy_logger.debug(
                "kwargs= %s",
                json.dumps(kwargs, indent=4, default=str),
            )

            litellm_model_response.id = response_id or logging_obj.litellm_call_id
            litellm_model_response.model = priced_model
            logging_obj.model_call_details["model"] = priced_model
            if not logging_obj.model_call_details.get("custom_llm_provider"):
                logging_obj.model_call_details["custom_llm_provider"] = litellm.LlmProviders.ANTHROPIC.value
            return kwargs
        except Exception as e:
            verbose_proxy_logger.exception("Error creating Anthropic response logging payload: %s", e)
            return kwargs

    @staticmethod
    def handle_logging_anthropic_collected_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        all_chunks: list[str],
        end_time: datetime,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Takes raw chunks from Anthropic passthrough endpoint and logs them in litellm callbacks

        - Builds complete response from chunks
        - Creates standard logging object
        - Logs in litellm callbacks
        """

        _stamp_upstream_provider(litellm_logging_obj, url_route, request_body)
        model: Final = AnthropicPassthroughLoggingHandler._resolve_logged_model(
            litellm_logging_obj, request_body, all_chunks
        )
        complete_streaming_response: Final = AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
            litellm_logging_obj=litellm_logging_obj, request_body=request_body, all_chunks=all_chunks, model=model
        )
        if complete_streaming_response is None:
            verbose_proxy_logger.error(
                "Unable to build complete streaming response for Anthropic passthrough endpoint, not logging..."
            )
            return {
                "result": None,
                "kwargs": {},
            }
        _stamp_refusal_billing(complete_streaming_response, litellm_logging_obj, url_route)
        price_stream: Final = litellm_logging_obj._route_estimated_stream_price  # pyright: ignore[reportPrivateUsage]  # the Logging object carries the stream-pricing route with no public accessor
        if price_stream is not None:
            price_stream(complete_streaming_response)
        litellm_logging_obj.record_native_bedrock_guardrail(_bedrock_trace_payload(all_chunks))
        kwargs: Final = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=complete_streaming_response,
            model=model,
            kwargs={},
            start_time=start_time,
            end_time=end_time,
            logging_obj=litellm_logging_obj,
            response_id=AnthropicPassthroughLoggingHandler._extract_response_id_from_anthropic_chunks(all_chunks),
            fallback_model=AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks),
        )

        return {
            "result": complete_streaming_response,
            "kwargs": kwargs,
        }

    _handle_logging_anthropic_collected_chunks = handle_logging_anthropic_collected_chunks

    _split_sse_chunk_into_events = staticmethod(split_sse_chunk_into_events)
    build_complete_streaming_response = staticmethod(build_complete_streaming_response)
    _build_complete_streaming_response = build_complete_streaming_response
    _collapse_pure_text_chunks = staticmethod(collapse_pure_text_chunks)
    _build_complete_streaming_response_legacy = staticmethod(build_complete_streaming_response_legacy)
    build_usage_only_response_from_chunks = staticmethod(build_usage_only_response_from_chunks)
    _build_usage_only_response_from_chunks = build_usage_only_response_from_chunks

    @staticmethod
    def batch_creation_handler(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict | None = None,
        **kwargs: object,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle Anthropic batch creation passthrough logging.
        Creates a managed object for cost tracking when batch job is successfully created.
        """
        import base64

        from litellm._uuid import uuid
        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import Choices, SpecialEnums

        try:
            _json_response: Final = _DECODED_JSON.validate_python(httpx_response.json())

            # Only handle successful batch job creation (POST requests with 201 status)
            if httpx_response.status_code == 200 and json_contains(_json_response, "id"):
                # Transform Anthropic response to LiteLLM batch format
                anthropic_batches_config: Final = AnthropicBatchesConfig()
                litellm_batch_response: Final = anthropic_batches_config.transform_retrieve_batch_response(
                    model=None,
                    raw_response=httpx_response,
                    logging_obj=logging_obj,
                    litellm_params={},
                )
                # Set status to "validating" for newly created batches so polling mechanism picks them up
                # The polling mechanism only looks for status="validating" jobs
                litellm_batch_response.status = "validating"

                # Extract batch ID from the response
                batch_id: Final = litellm_batch_response.id

                # Get model from request body (batch response doesn't include model)
                request_body = request_body or {}
                # Try to extract model from the batch request body, supporting Anthropic's nested structure
                model_name: str = "unknown"
                if isinstance(request_body, dict):
                    # Standard: {"model": ...}
                    model_name = request_body.get("model") or "unknown"
                    if model_name == "unknown":
                        # Anthropic batches: look under requests[0].params.model
                        requests_list: Final = request_body.get("requests", [])
                        if isinstance(requests_list, list) and requests_list:
                            first_req: Final = requests_list[0]
                            if isinstance(first_req, dict):
                                params: Final = first_req.get("params", {})
                                if isinstance(params, dict):
                                    extracted_model: Final = params.get("model")
                                    if extracted_model:
                                        model_name = extracted_model

                # Create unified object ID for tracking
                # Format: base64(litellm_proxy;model_id:{};llm_batch_id:{})
                # For Anthropic passthrough, prefix model with "anthropic/" so router can determine provider
                actual_model_id = AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router(model_name)

                # If model not in router, use "anthropic/{model_name}" format so router can determine provider
                if actual_model_id == model_name and not actual_model_id.startswith("anthropic/"):
                    actual_model_id = f"anthropic/{model_name}"

                unified_id_string: Final = SpecialEnums.LITELLM_MANAGED_BATCH_COMPLETE_STR.value.format(
                    actual_model_id, batch_id
                )
                unified_object_id: Final = base64.urlsafe_b64encode(unified_id_string.encode()).decode().rstrip("=")

                # Store the managed object for cost tracking
                # This will be picked up by check_batch_cost polling mechanism
                if is_collection_route(url_route, ANTHROPIC_BATCHES_ROUTE):
                    AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                        unified_object_id=unified_object_id,
                        batch_object=litellm_batch_response,
                        model_object_id=batch_id,
                        logging_obj=logging_obj,
                        **kwargs,
                    )

                # Create a batch job response for logging
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = model_name
                litellm_model_response.object = "batch"
                litellm_model_response.created = int(start_time.timestamp())

                # Add batch-specific metadata to indicate this is a pending batch job
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch job {batch_id} created and is pending. Status will be updated when the batch completes.",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_id": batch_id,
                                "batch_job_state": "in_progress",
                                "unified_object_id": unified_object_id,
                            },
                        },
                    )
                ]

                # Set response cost to 0 initially (will be updated when batch completes)
                response_cost: Final = 0.0
                kwargs["response_cost"] = response_cost
                kwargs["model"] = model_name
                kwargs["batch_id"] = batch_id
                kwargs["unified_object_id"] = unified_object_id
                kwargs["batch_job_state"] = "in_progress"

                logging_obj.model = model_name
                logging_obj.model_call_details["model"] = logging_obj.model
                logging_obj.model_call_details["response_cost"] = response_cost
                logging_obj.model_call_details["batch_id"] = batch_id

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }
            else:
                # Handle non-successful responses
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = "anthropic_batch"
                litellm_model_response.object = "batch"
                litellm_model_response.created = int(start_time.timestamp())

                # Add error-specific metadata
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch job creation failed. Status: {httpx_response.status_code}",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_state": "failed",
                                "status_code": httpx_response.status_code,
                            },
                        },
                    )
                ]

                kwargs["response_cost"] = 0.0
                kwargs["model"] = "anthropic_batch"
                kwargs["batch_job_state"] = "failed"

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }

        except Exception as e:
            verbose_proxy_logger.error("Error in batch_creation_handler: %s", e)
            # Return basic response on error
            litellm_model_response = ModelResponse()
            litellm_model_response.id = str(uuid.uuid4())
            litellm_model_response.model = "anthropic_batch"
            litellm_model_response.object = "batch"
            litellm_model_response.created = int(start_time.timestamp())

            # Add error-specific metadata
            litellm_model_response.choices = [
                Choices(
                    finish_reason="stop",
                    index=0,
                    message={
                        "role": "assistant",
                        "content": f"Error creating batch job: {e}",
                        "tool_calls": None,
                        "function_call": None,
                        "provider_specific_fields": {
                            "batch_job_state": "failed",
                            "error": str(e),
                        },
                    },
                )
            ]

            kwargs["response_cost"] = 0.0
            kwargs["model"] = "anthropic_batch"
            kwargs["batch_job_state"] = "failed"

            return {
                "result": litellm_model_response,
                "kwargs": kwargs,
            }

    @staticmethod
    def _store_batch_managed_object(
        unified_object_id: str,
        batch_object: LiteLLMBatch,
        model_object_id: str,
        logging_obj: LiteLLMLoggingObj,
        **kwargs,
    ) -> None:
        """
        Register a newly created batch for cost tracking.
        This will be picked up by the check_batch_cost polling mechanism.

        Only the create reaches here, so the row records the creating key and its tags.
        An id-scoped route cannot rebuild the unified object id anyway: the model comes
        from the create's request body, which a retrieve does not have.
        """
        try:
            # Get the managed files hook from the logging object
            # This is a bit of a hack, but we need access to the proxy logging system
            from litellm.proxy.proxy_server import proxy_logging_obj

            managed_files_hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_hook is not None and hasattr(managed_files_hook, "store_unified_object_id"):
                # Create a mock user API key dict for the managed object storage
                from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

                _request_metadata: Final = (kwargs.get("litellm_params", {}) or {}).get("metadata", {}) or {}

                user_api_key_dict: Final = UserAPIKeyAuth(
                    user_id=_request_metadata.get("user_api_key_user_id", "default-user"),
                    api_key=optional_str(_request_metadata.get("user_api_key")),
                    team_id=_request_metadata.get("user_api_key_team_id"),
                    team_alias=None,
                    user_role=LitellmUserRoles.CUSTOMER,  # Use proper enum value
                    user_email=None,
                    max_budget=None,
                    spend=0.0,  # Set to 0.0 instead of None
                    models=[],  # Set to empty list instead of None
                    tpm_limit=None,
                    rpm_limit=None,
                    budget_duration=None,
                    budget_reset_at=None,
                    max_parallel_requests=None,
                    allowed_model_region=None,
                    metadata={},  # Set to empty dict instead of None
                    key_alias=None,
                    permissions={},  # Set to empty dict instead of None
                    model_max_budget={},  # Set to empty dict instead of None
                    model_spend={},  # Set to empty dict instead of None
                )

                # Store the unified object for batch cost tracking
                task: Final = asyncio.create_task(
                    managed_files_hook.store_unified_object_id(
                        unified_object_id=unified_object_id,
                        file_object=batch_object,
                        litellm_parent_otel_span=None,
                        model_object_id=model_object_id,
                        file_purpose="batch",
                        user_api_key_dict=user_api_key_dict,
                        request_tags=request_tags_from_metadata(_request_metadata),
                        persist_attribution=True,
                    )
                )
                task.add_done_callback(
                    lambda finished: log_batch_registration_result(
                        finished, "Anthropic", unified_object_id, model_object_id, is_batch_create=True
                    )
                )
            else:
                verbose_proxy_logger.warning(
                    "Managed files hook not available, cannot store batch object for cost tracking"
                )

        except Exception as e:
            verbose_proxy_logger.error("Error storing Anthropic batch managed object: %s", e)

    @staticmethod
    def get_actual_model_id_from_router(model_name: str) -> str:
        from litellm.proxy.proxy_server import llm_router

        if llm_router is not None:
            # Try to find the model in the router by the model name
            model_ids: Final = llm_router.registry().names(model_name, kind="ids")
            if model_ids and len(model_ids) > 0:
                # Use the first model ID found
                actual_model_id = model_ids[0]
                verbose_proxy_logger.info("Found model ID in router: %s", actual_model_id)
                return actual_model_id
            else:
                # Fallback to model name
                actual_model_id = model_name
                verbose_proxy_logger.warning("Model not found in router, using model name: %s", actual_model_id)
                return actual_model_id
        else:
            # Fallback if router is not available
            verbose_proxy_logger.warning("Router not available, using model name: %s", model_name)
            return model_name
