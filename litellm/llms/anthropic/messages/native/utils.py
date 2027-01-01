import json
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Final, cast, get_type_hints

from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config

from litellm._logging import verbose_logger
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.llms.anthropic.common_utils import (
    AnthropicModelInfo,
    fill_empty_tool_use_id,
    flatten_unencrypted_web_search_results_in_anthropic_messages,
    normalize_anthropic_tool_use_id,
    sanitize_tool_use_ids_in_anthropic_messages,
    strip_empty_content_blocks_from_anthropic_messages,
)
from litellm.llms.anthropic.messages.api_versions import serves_anthropic_api_versions
from litellm.llms.anthropic.messages.convertible_blocks import (
    drop_non_string_system_texts,
    drop_non_string_texts,
    reject_emptied_messages,
    reject_non_string_system_text,
    reject_non_string_user_text,
)
from litellm.llms.anthropic.messages.native.mcp_gateway_calls import with_gateway_calls_replayed
from litellm.llms.anthropic.messages.utils import is_reasoning_auto_summary_enabled
from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
from litellm.types.llms.anthropic import (
    MESSAGE_THREAD_NOT_FOUND_ERROR_CODE,
    MESSAGE_THREAD_UNSUPPORTED_ERROR_CODE,
    AnthropicMessagesRequestOptionalParams,
    AnthropicMessageThread,
    AnthropicStopDetails,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.llms.openai import ChatCompletionSystemMessage, ResponseCompletedEvent
from litellm.types.utils import LlmProviders, LlmProvidersSet, ModelResponse
from litellm.utils import ProviderConfigManager

if TYPE_CHECKING:
    from litellm.exceptions import ContentPolicyViolationError


INCOMPLETE_STREAM_ERROR_MESSAGE: Final = (
    "Provider stream ended before emitting a message_stop event; "
    "the response is incomplete and any partial content (e.g. tool_use input JSON) may be truncated."
)


def get_safeguard_refusal_stop_details(response: object) -> Mapping[str, object] | None:
    """
    Return the ``stop_details`` of an Anthropic Messages response refused by a
    safeguard (``stop_reason: "refusal"`` carrying ``stop_details``:
    https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback),
    or None for any other response, a plain refusal without ``stop_details`` included.
    """
    if not isinstance(response, dict) or response.get("stop_reason") != "refusal":
        return None
    stop_details: Final = response.get("stop_details")
    return stop_details if isinstance(stop_details, dict) else None


def refusal_stop_details(explanation: str | None) -> AnthropicStopDetails:
    """The ``stop_details`` object accompanying a translated ``stop_reason: "refusal"``."""
    return AnthropicStopDetails(type="refusal", category=None, explanation=explanation)


MESSAGE_DELTA_OPTIONAL_KEYS: Final = ("stop_details", "safeguard_results", "container")


def anthropic_message_delta(
    response: Mapping[str, object], optional_fields: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    """
    The ``delta`` of the ``message_delta`` event synthesized from a complete
    Anthropic Messages response. A real stream carries ``stop_details``,
    ``safeguard_results`` and ``container`` there, so a client that asked to
    stream reads them from this event and nowhere else. ``optional_fields``
    replaces the response's own when it was rebuilt from a stream that carried
    them.
    """
    optional_source: Final = response if optional_fields is None else optional_fields
    present_optional: Final = {
        key: value for key in MESSAGE_DELTA_OPTIONAL_KEYS if (value := optional_source.get(key)) is not None
    }
    return {
        "stop_reason": response.get("stop_reason"),
        "stop_sequence": response.get("stop_sequence"),
        **present_optional,
    }


_SAFEGUARD_RESULT_ITEMS: Final = TypeAdapter(tuple[object, ...])


def redacted_stop_details(raw: object, keep_explanations: bool) -> object:
    """``stop_details`` as a rewritten stream may deliver it: its free-text ``explanation`` can quote
    the text a guardrail rewrote, so it is nulled unless the rewrite changed no text."""
    stop_details: Final = as_str_mapping(raw)
    if keep_explanations or stop_details is None or "explanation" not in stop_details:
        return raw
    return {**stop_details, "explanation": None}


def _without_explanation(raw: object) -> object:
    mapping: Final = as_str_mapping(raw)
    if mapping is None:
        return raw
    return {key: value for key, value in mapping.items() if key != "explanation"}


def _status_without_explanations(raw: object) -> object:
    status: Final = as_str_mapping(_without_explanation(raw))
    if status is None:
        return raw
    tool_uses: Final = as_str_mapping(status.get("tool_uses"))
    if tool_uses is None:
        return status
    return {
        **status,
        "tool_uses": {tool_use_id: _without_explanation(verdict) for tool_use_id, verdict in tool_uses.items()},
    }


def _result_without_explanations(raw: object) -> object:
    result: Final = as_str_mapping(_without_explanation(raw))
    if result is None:
        return raw
    if "status" not in result:
        return result
    return {**result, "status": _status_without_explanations(result["status"])}


def _kept_tool_use_verdicts(raw: object, kept_tool_use_ids: frozenset[str]) -> object:
    result: Final = as_str_mapping(raw)
    status: Final = as_str_mapping(result.get("status")) if result is not None else None
    tool_uses: Final = as_str_mapping(status.get("tool_uses")) if status is not None else None
    if result is None or status is None or tool_uses is None:
        return raw
    kept_tool_uses: Final = {
        tool_use_id: verdict for tool_use_id, verdict in tool_uses.items() if tool_use_id in kept_tool_use_ids
    }
    return {**result, "status": {**status, "tool_uses": kept_tool_uses}}


def filtered_safeguard_results(raw: object, kept_tool_use_ids: frozenset[str], keep_explanations: bool) -> object:
    """``safeguard_results`` as a rewritten stream may deliver them: a ``tool_uses`` verdict survives only
    for a tool call the client gets with the input the classifier judged, and the free-text ``explanation`` of a
    result, its status and each verdict is dropped unless the rewrite changed no text."""
    try:
        results: Final = _SAFEGUARD_RESULT_ITEMS.validate_python(raw)
    except ValidationError:
        return raw if keep_explanations else None
    kept: Final = tuple(_kept_tool_use_verdicts(result, kept_tool_use_ids) for result in results)
    return kept if keep_explanations else tuple(_result_without_explanations(result) for result in kept)


def _mapping_field(container: object, key: str) -> object | None:
    """One key of a raw provider payload, or None when the payload is not a mapping."""
    if not isinstance(container, Mapping):
        return None
    return container.get(key)


def _mapping_str_field(container: object, key: str) -> str | None:
    value: Final = _mapping_field(container, key)
    return value if isinstance(value, str) and value else None


def openai_chat_refusal_text(message_or_delta: object) -> str | None:
    """
    Refusal text carried by an OpenAI Chat Completions message or streaming delta,
    read from ``refusal`` or from the ``provider_specific_fields`` LiteLLM parks it
    in, or None when the turn is not a refusal.
    """
    refusal: Final = getattr(message_or_delta, "refusal", None)
    if isinstance(refusal, str) and refusal:
        return refusal
    return _mapping_str_field(getattr(message_or_delta, "provider_specific_fields", None), "refusal")


def anthropic_stop_reason(message_or_delta: object) -> str | None:
    return _mapping_str_field(getattr(message_or_delta, "provider_specific_fields", None), "stop_reason")


def refusal_reply_text(message_or_delta: object) -> str | None:
    if anthropic_stop_reason(message_or_delta) == "refusal":
        return None
    return openai_chat_refusal_text(message_or_delta)


@with_config(ConfigDict(extra="allow"))
class _AnthropicRefusalStopDetails(AnthropicStopDetails, total=False):
    pass


_ANTHROPIC_REFUSAL_STOP_DETAILS: Final = TypeAdapter(_AnthropicRefusalStopDetails)


def anthropic_refusal_stop_details(message_or_delta: object) -> AnthropicStopDetails | None:
    provider_specific_fields: Final = getattr(message_or_delta, "provider_specific_fields", None)
    if _mapping_str_field(provider_specific_fields, "stop_reason") != "refusal":
        return None
    try:
        return _ANTHROPIC_REFUSAL_STOP_DETAILS.validate_python(_mapping_field(provider_specific_fields, "stop_details"))
    except ValidationError:
        return refusal_stop_details(openai_chat_refusal_text(message_or_delta))


def _responses_message_refusal_text(item: object) -> str | None:
    from openai.types.responses import ResponseOutputMessage, ResponseOutputRefusal

    if isinstance(item, ResponseOutputMessage):
        return next(
            (part.refusal for part in item.content or () if isinstance(part, ResponseOutputRefusal) and part.refusal),
            None,
        )
    raw_parts: Final = _mapping_field(item, "content")
    if _mapping_str_field(item, "type") != "message" or not isinstance(raw_parts, Sequence):
        return None
    return next(
        (
            refusal
            for part in cast(Sequence[object], raw_parts)  # cast-ok: members re-validated below
            if _mapping_str_field(part, "type") == "refusal"
            and isinstance(refusal := _mapping_str_field(part, "refusal"), str)
        ),
        None,
    )


def responses_output_refusal_text(output: Iterable[object]) -> str | None:
    """
    Refusal text carried by an OpenAI Responses ``output`` list, in typed
    (``ResponseOutputRefusal``) or raw-dictionary shape, or None when none of the
    output messages refused.
    """
    return next(
        (text for item in output if (text := _responses_message_refusal_text(item)) is not None),
        None,
    )


def is_refused_stream(result: object) -> bool:
    """Whether what a completed ``/v1/messages`` stream hands to logging, an assembled chat response or the Responses
    event it was bridged from, ended in a refusal."""
    if isinstance(result, ModelResponse):
        choices: Final[object] = getattr(result, "choices", None)
        return any(
            getattr(choice, "finish_reason", None) == "content_filter" for choice in as_object_list(choices) or ()
        )
    if not isinstance(result, ResponseCompletedEvent):
        return False
    output: Final[object] = getattr(result.response, "output", None)
    return responses_output_refusal_text(as_object_list(output) or ()) is not None


def safeguard_refusal_error(model: str, stop_details: Mapping[str, object]) -> "ContentPolicyViolationError":
    """The exception a safeguard-refused Anthropic response converts into so the
    content-policy fallback chain can re-dispatch it."""
    from litellm.exceptions import ContentPolicyViolationError

    return ContentPolicyViolationError(
        message=f"Anthropic safeguard refusal (category: {stop_details.get('category')}).",
        model=model,
        llm_provider="anthropic",
    )


def anthropic_system_to_openai_message(system: object) -> ChatCompletionSystemMessage | None:
    """
    Return the Anthropic Messages top-level ``system`` (a string or a list of text
    blocks) as an OpenAI-style system message, or None when the request has none.
    """
    if not isinstance(system, (str, list)) or not system:
        return None
    return ChatCompletionSystemMessage(role="system", content=system)


def normalize_native_messages(
    messages: Sequence[object], *, rewrites_tool_use_ids: bool = True
) -> list[dict[str, object]]:
    """Apply the block rewrites every /v1/messages request gets before it reaches a provider."""
    stripped: Final = strip_empty_content_blocks_from_anthropic_messages(with_gateway_calls_replayed(messages))
    rename: Final = normalize_anthropic_tool_use_id if rewrites_tool_use_ids else fill_empty_tool_use_id
    return flatten_unencrypted_web_search_results_in_anthropic_messages(
        sanitize_tool_use_ids_in_anthropic_messages(stripped, rename)
    )


def provider_messages_config(
    model: str, custom_llm_provider: str | None, api_base: str | None
) -> BaseAnthropicMessagesConfig | None:
    provider_config: Final = (
        ProviderConfigManager.get_provider_anthropic_messages_config(
            model=model,
            provider=LlmProviders(custom_llm_provider),
        )
        if custom_llm_provider is not None and custom_llm_provider in LlmProvidersSet
        else None
    )
    return provider_config if provider_config is not None and provider_config.serves_api_base(model, api_base) else None


_HOSTS_SERVING_CLAUDE_UNDER_ANY_DEPLOYMENT_NAME: Final = frozenset(
    {LlmProviders.BEDROCK.value, LlmProviders.AZURE_AI.value}
)


def renames_tool_use_ids_up_front(model: str, custom_llm_provider: str | None, api_base: str | None) -> bool:
    try:
        resolved_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider, api_base)
    except BadRequestError:
        return True
    if provider == LlmProviders.ANTHROPIC.value:
        return serves_anthropic_api_versions(AnthropicModelInfo.resolve_anthropic_api_base(api_base))
    return provider in _HOSTS_SERVING_CLAUDE_UNDER_ANY_DEPLOYMENT_NAME or (
        provider_messages_config(resolved_model, provider, api_base) is not None
    )


def native_messages_to_send(
    messages: Sequence[object], drop_params: object, *, rewrites_tool_use_ids: bool = True
) -> list[dict[str, object]]:  # mutable-ok: cache-control injection and token counters take list[dict]
    normalized: Final = normalize_native_messages(messages, rewrites_tool_use_ids=rewrites_tool_use_ids)
    return list(drop_non_string_texts(normalized, drop_params))


def cleaned_native_messages(
    messages: Sequence[object],
    drop_params: object,
    *,
    model: str,
    custom_llm_provider: str | None,
    rewrites_tool_use_ids: bool = True,
) -> list[dict[str, object]]:  # mutable-ok: maybe_inject_cache_control takes these messages as list[dict]
    reject_non_string_user_text(messages, drop_params, model, custom_llm_provider)
    cleaned: Final = native_messages_to_send(messages, drop_params, rewrites_tool_use_ids=rewrites_tool_use_ids)
    reject_emptied_messages(messages, cleaned, model, custom_llm_provider)
    return cleaned


def cleaned_native_system(
    system: str | list[dict[str, JsonValue]] | None,  # mutable-ok: AnthropicMessagesRequest.system is typed list[dict]
    drop_params: object,
    *,
    model: str,
    custom_llm_provider: str | None,
) -> str | list[dict[str, JsonValue]] | None:  # mutable-ok: AnthropicMessagesRequest.system is typed list[dict]
    reject_non_string_system_text(system, drop_params, model, custom_llm_provider)
    return drop_non_string_system_texts(system, drop_params)


def prepare_native_messages(
    messages: list[dict[str, JsonValue]],
    system: str | list[dict[str, JsonValue]] | None,
    kwargs: dict[str, object],
    *,
    model: str,
    custom_llm_provider: str | None = None,
    tools: list[dict[str, JsonValue]] | None = None,
    api_base: str | None = None,
    presanitized: bool = False,
) -> tuple[list[dict[str, JsonValue]], str | list[dict[str, JsonValue]] | None]:
    from litellm.responses.bridge_check import needs_empty_user_turn_back

    normalized: Final = (
        messages
        if presanitized
        else cleaned_native_messages(
            messages,
            kwargs.get("drop_params"),
            model=model,
            custom_llm_provider=custom_llm_provider,
            rewrites_tool_use_ids=renames_tool_use_ids_up_front(model, custom_llm_provider, api_base),
        )
    )
    cleaned_system: Final = (
        system
        if presanitized
        else cleaned_native_system(
            system, kwargs.get("drop_params"), model=model, custom_llm_provider=custom_llm_provider
        )
    )
    restored: Final = (
        [*normalized, {"role": "user", "content": ""}]
        if needs_empty_user_turn_back(
            messages[-1] if messages else None,
            normalized,
            model,
            custom_llm_provider,
            {**kwargs, "api_base": api_base},
        )
        else normalized
    )
    return cast(  # cast-ok: legacy normalizers and injection preserve the JSON message and system shapes
        tuple[list[dict[str, JsonValue]], str | list[dict[str, JsonValue]] | None],
        AnthropicCacheControlHook.maybe_inject_cache_control(
            restored,
            cleaned_system,
            kwargs,
            model=model,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            api_base=api_base,
        ),
    )


_THREAD_ADAPTER: Final = TypeAdapter(AnthropicMessageThread)


def continues_message_thread(thread: object) -> bool:
    """True when ``thread`` is a well-formed ``{"type": "continue", ...}`` body field."""
    try:
        return _THREAD_ADAPTER.validate_python(thread)["type"] == "continue"
    except ValidationError:
        return False


def continued_message_id(thread: object) -> str | None:
    try:
        validated: Final = _THREAD_ADAPTER.validate_python(thread)
    except ValidationError:
        return None
    return validated.get("previous_message_id") if validated["type"] == "continue" else None


def _message_thread_error_body(error_type: str, error_code: str, message: str) -> str:
    return json.dumps(
        {"type": "error", "error": {"type": error_type, "message": message, "details": {"error_code": error_code}}}
    )


def message_thread_not_found_body(message: str) -> str:
    return _message_thread_error_body("not_found_error", MESSAGE_THREAD_NOT_FOUND_ERROR_CODE, message)


def message_thread_unsupported_body(message: str) -> str:
    return _message_thread_error_body("invalid_request_error", MESSAGE_THREAD_UNSUPPORTED_ERROR_CODE, message)


def diagnostics_refusal(provider: str, model: str, drop_params: object) -> UnsupportedParamsError | None:
    """Refuses ``diagnostics`` for a provider that rejects the field, or logs its drop under drop_params."""
    if not drops_unsupported_params(drop_params):
        return UnsupportedParamsError(
            message=(
                f"diagnostics is not supported for provider {provider}. "
                "Send the request without diagnostics, or set drop_params to drop it"
            ),
            llm_provider=provider,
            model=model,
        )
    verbose_logger.warning("Dropping diagnostics for provider %s: it rejects the field", provider)
    return None


@lru_cache(maxsize=1)
def anthropic_messages_optional_param_keys() -> frozenset[str]:
    """
    Valid AnthropicMessagesRequestOptionalParams keys.

    ``typing.get_type_hints`` is ~80us/call and this TypedDict is static, so
    resolving it once per process instead of once per request removes a fixed
    full-pass cost from the /v1/messages request-parse path.
    """
    return frozenset(get_type_hints(AnthropicMessagesRequestOptionalParams).keys())


class AnthropicMessagesRequestUtils:
    @staticmethod
    def get_requested_anthropic_messages_optional_param(
        params: Mapping[str, object],
        *,
        model: str | None = None,
        drop_params: bool = False,
        custom_llm_provider: str | None = None,
        additional_drop_params: Iterable[str] = (),
    ) -> AnthropicMessagesRequestOptionalParams:
        """
        Filter parameters to only include those defined in AnthropicMessagesRequestOptionalParams.

        Args:
            params: Dictionary of parameters to filter
            model: Resolved model id; when set, unsupported params may be dropped
            drop_params: Per-request drop_params flag (also respects litellm.drop_params)
            custom_llm_provider: Routed provider; fast mode is gated to direct Anthropic
            additional_drop_params: Paths the deployment drops. A listed top-level key is left out
                before the unsupported-param checks run, so it never raises

        Returns:
            AnthropicMessagesRequestOptionalParams instance with only the valid parameters
        """
        valid_keys: Final = anthropic_messages_optional_param_keys().difference(additional_drop_params)
        filtered_params: Final = {k: v for k, v in params.items() if k in valid_keys and v is not None}
        if model is not None:
            from litellm.llms.anthropic.chat.transformation import AnthropicConfig
            from litellm.llms.anthropic.common_utils import (
                AnthropicModelInfo,
                drop_clear_thinking_edits_for_dropped_thinking,
            )

            AnthropicConfig.maybe_drop_speed_param(
                model=model,
                optional_params=filtered_params,
                drop_params=drop_params,
                custom_llm_provider=custom_llm_provider,
            )
            AnthropicConfig.maybe_drop_service_tier_param(
                model=model,
                optional_params=filtered_params,
                custom_llm_provider=custom_llm_provider,
            )
            for param in ("temperature", "top_p", "top_k"):
                if param in filtered_params:
                    AnthropicModelInfo._apply_sampling_param(  # pyright: ignore[reportPrivateUsage]  # same gating the /chat/completions path applies; forking it would drift
                        optional_params=filtered_params,
                        model=model,
                        param=param,
                        value=filtered_params.pop(param),
                        drop_params=drop_params,
                        output_key=param,
                    )
            if params.get("thinking") is not None and "thinking" not in valid_keys:
                drop_clear_thinking_edits_for_dropped_thinking(
                    filtered_params, model, custom_llm_provider or "anthropic"
                )
        if is_reasoning_auto_summary_enabled():
            thinking_param: Final = filtered_params.get("thinking")
            thinking_mapping: Final = as_str_mapping(thinking_param)
            if (
                isinstance(thinking_param, dict)
                and thinking_mapping is not None
                and thinking_mapping.get("type") != "disabled"
            ):
                return cast(
                    AnthropicMessagesRequestOptionalParams,
                    {**filtered_params, "thinking": {**thinking_mapping, "display": "summarized"}},
                )
        return cast(AnthropicMessagesRequestOptionalParams, filtered_params)


def mock_response(
    model: str,
    messages: Sequence[Mapping[str, object]],
    max_tokens: int,
    mock_response: str = "Hi! My name is Claude.",
    **kwargs: object,
) -> AnthropicMessagesResponse:
    """
    Mock response for Anthropic messages
    """
    from litellm.exceptions import (
        ContextWindowExceededError,
        InternalServerError,
        RateLimitError,
    )

    if mock_response == "litellm.InternalServerError":
        raise InternalServerError(
            message="this is a mock internal server error",
            llm_provider="anthropic",
            model=model,
        )
    elif mock_response == "litellm.ContextWindowExceededError":
        raise ContextWindowExceededError(
            message="this is a mock context window exceeded error",
            llm_provider="anthropic",
            model=model,
        )
    elif mock_response == "litellm.RateLimitError":
        raise RateLimitError(
            message="this is a mock rate limit error",
            llm_provider="anthropic",
            model=model,
        )
    return AnthropicMessagesResponse(
        content=[{"text": mock_response, "type": "text"}],
        id="msg_013Zva2CMHLNnXjNJJKqJ2EF",
        model="claude-sonnet-4-20250514",
        role="assistant",
        stop_reason="end_turn",
        stop_sequence=None,
        type="message",
        usage={"input_tokens": 2095, "output_tokens": 503},
    )
