import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict, override

from litellm._logging import verbose_logger
from litellm.integrations.opentelemetry_utils.base_otel_llm_obs_attributes import (
    BaseLLMObsOTELAttributes,
    safe_set_attribute,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    has_attributes,
    iter_items,
    length_of,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.logging_utils import logged_request_messages
from litellm.litellm_core_utils.redact_messages import (
    should_redact_message_logging,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.anthropic.common_utils import tool_calls_with_server_tool_calls
from litellm.types.utils import CallTypes, StandardLoggingMCPToolCall, StandardLoggingPayload

if TYPE_CHECKING:
    from opentelemetry.trace import Span
from litellm.integrations._types.open_inference import (
    AudioAttributes,
    EmbeddingAttributes,
    ImageAttributes,
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)

_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))


class _SupportsGetWithDefault(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


class _SupportsPop(Protocol):
    def pop(self, key: str, default: object, /) -> object: ...


class _HasType(Protocol):
    @property
    def type(self) -> object: ...


class _HasSummary(Protocol):
    @property
    def summary(self) -> object: ...


class _HasText(Protocol):
    @property
    def text(self) -> object: ...


class _HasContent(Protocol):
    @property
    def content(self) -> object: ...


def _getter_of(value: object) -> _SupportsGetWithDefault:
    return require_attributes(value, _SupportsGetWithDefault, "get")


def _as_dict(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


class ArizeOTELAttributes(BaseLLMObsOTELAttributes):
    @staticmethod
    @override
    def set_messages(span: "Span", kwargs: Mapping[str, object]):
        messages: Final = logged_request_messages(kwargs.get("messages"))

        # for /chat/completions
        # https://docs.arize.com/arize/large-language-models/tracing/semantic-conventions
        if messages:
            last_message: Final = subscript(messages, -1)
            safe_set_attribute(
                span,
                SpanAttributes.INPUT_VALUE,
                require_attributes(last_message, _SupportsGetWithDefault, "get").get("content", ""),
            )

            # LLM_INPUT_MESSAGES shows up under `input_messages` tab on the span page.
            for idx, msg in enumerate(iter_items(messages)):
                prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{idx}"
                # Set the role per message.
                safe_set_attribute(
                    span,
                    f"{prefix}.{MessageAttributes.MESSAGE_ROLE}",
                    require_attributes(msg, _SupportsGetWithDefault, "get").get("role"),
                )
                # Set the content per message.
                safe_set_attribute(
                    span,
                    f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}",
                    require_attributes(msg, _SupportsGetWithDefault, "get").get("content", ""),
                )

                # Additive: emit structured tool_calls / multimodal content
                # so Arize/Phoenix can render tool-using and image-bearing
                # turns. These set NEW attribute keys (MESSAGE_TOOL_CALLS /
                # MESSAGE_NAME / MESSAGE_TOOL_CALL_ID / MESSAGE_CONTENTS.*) —
                # never replace the MESSAGE_CONTENT write above.
                _safe_emit(
                    f"input message extras (idx={idx})",
                    _emit_input_message_extras,
                    span,
                    prefix,
                    msg,
                )

    # Note: `BaseLLMObsOTELAttributes.set_response_output_messages` is not
    # overridden here. The live code path uses `_set_choice_outputs` (called
    # via `_set_response_attributes` from `set_attributes`) which handles
    # tool_calls, multimodal output, embeddings, audio, images, and structured
    # outputs in a single place.


def _set_response_attributes(span: "Span", response_obj: object):
    """Helper to set response output and token usage attributes on span."""

    if not has_attributes(response_obj, _SupportsGetWithDefault, "get"):
        return

    _set_choice_outputs(span, response_obj, MessageAttributes, SpanAttributes)
    _set_image_outputs(span, response_obj, ImageAttributes, SpanAttributes)
    _set_audio_outputs(span, response_obj, AudioAttributes, SpanAttributes)
    _set_embedding_outputs(span, response_obj, EmbeddingAttributes, SpanAttributes)
    _set_structured_outputs(span, response_obj, MessageAttributes, SpanAttributes)
    _set_usage_outputs(span, response_obj, SpanAttributes)


def _set_choice_outputs(
    span: "Span",
    response_obj: _SupportsGetWithDefault,
    msg_attrs: type[MessageAttributes],
    span_attrs: type[SpanAttributes],
):
    for idx, choice in enumerate(iter_items(response_obj.get("choices", []))):
        response_message = _getter_of(choice).get("message", {})
        content = _getter_of(response_message).get("content", "")

        # Tool-only assistant responses have empty content; serialize the
        # tool_calls into OUTPUT_VALUE so Arize's "Output" pane isn't blank.
        output_value = content
        if not output_value:
            tool_calls = _get_tool_calls(response_message)
            if tool_calls:
                output_value = _summarize_tool_calls_for_output(tool_calls)

        safe_set_attribute(span, span_attrs.OUTPUT_VALUE, output_value)
        prefix = f"{span_attrs.LLM_OUTPUT_MESSAGES}.{idx}"
        safe_set_attribute(
            span,
            f"{prefix}.{msg_attrs.MESSAGE_ROLE}",
            _getter_of(response_message).get("role"),
        )
        safe_set_attribute(
            span,
            f"{prefix}.{msg_attrs.MESSAGE_CONTENT}",
            content,
        )

        # Additive: emit assistant tool_calls so tool-using turns render in
        # Arize/Phoenix. Sets new MESSAGE_TOOL_CALLS keys only — does not
        # change MESSAGE_CONTENT/MESSAGE_ROLE writes above.
        _safe_emit(
            f"output tool_calls (idx={idx})",
            _emit_message_tool_calls,
            span,
            prefix,
            response_message,
        )


def _set_image_outputs(
    span: "Span",
    response_obj: _SupportsGetWithDefault,
    image_attrs: type[ImageAttributes],
    span_attrs: type[SpanAttributes],
):
    images: Final = response_obj.get("data", [])
    for i, raw_image in enumerate(iter_items(images)):
        image = _getter_of(raw_image)
        img_url = image.get("url")
        if img_url is None and image.get("b64_json"):
            img_url = f"data:image/png;base64,{image.get('b64_json')}"

        if not img_url:
            continue

        if i == 0:
            safe_set_attribute(span, span_attrs.OUTPUT_VALUE, img_url)

        safe_set_attribute(span, f"{image_attrs.IMAGE_URL}.{i}", img_url)


def _set_audio_outputs(
    span: "Span",
    response_obj: _SupportsGetWithDefault,
    audio_attrs: type[AudioAttributes],
    span_attrs: type[SpanAttributes],
):
    audio: Final = response_obj.get("audio", [])
    for i, raw_audio_item in enumerate(iter_items(audio)):
        audio_item = _getter_of(raw_audio_item)
        audio_url = audio_item.get("url")
        if audio_url is None and audio_item.get("b64_json"):
            audio_url = f"data:audio/wav;base64,{audio_item.get('b64_json')}"

        if audio_url:
            if i == 0:
                safe_set_attribute(span, span_attrs.OUTPUT_VALUE, audio_url)
            safe_set_attribute(span, f"{audio_attrs.AUDIO_URL}.{i}", audio_url)

        audio_mime = audio_item.get("mime_type")
        if audio_mime:
            safe_set_attribute(span, f"{audio_attrs.AUDIO_MIME_TYPE}.{i}", audio_mime)

        audio_transcript = audio_item.get("transcript")
        if audio_transcript:
            safe_set_attribute(span, f"{audio_attrs.AUDIO_TRANSCRIPT}.{i}", audio_transcript)


def _set_embedding_outputs(
    span: "Span",
    response_obj: _SupportsGetWithDefault,
    embedding_attrs: type[EmbeddingAttributes],
    span_attrs: type[SpanAttributes],
):
    embeddings: Final = response_obj.get("data", [])
    for i, raw_embedding_item in enumerate(iter_items(embeddings)):
        embedding_item = _getter_of(raw_embedding_item)
        embedding_vector = embedding_item.get("embedding")
        if embedding_vector:
            if i == 0:
                safe_set_attribute(
                    span,
                    span_attrs.OUTPUT_VALUE,
                    str(embedding_vector),
                )

            safe_set_attribute(
                span,
                f"{embedding_attrs.EMBEDDING_VECTOR}.{i}",
                str(embedding_vector),
            )

        embedding_text = embedding_item.get("text")
        if embedding_text:
            safe_set_attribute(
                span,
                f"{embedding_attrs.EMBEDDING_TEXT}.{i}",
                str(embedding_text),
            )


def _set_structured_outputs(
    span: "Span",
    response_obj: _SupportsGetWithDefault,
    msg_attrs: type[MessageAttributes],
    span_attrs: type[SpanAttributes],
):
    output_items: Final = response_obj.get("output", [])
    for i, item in enumerate(iter_items(output_items)):
        prefix = f"{span_attrs.LLM_OUTPUT_MESSAGES}.{i}"
        if not has_attributes(item, _HasType, "type"):
            continue

        item_type = item.type
        if item_type == "reasoning" and has_attributes(item, _HasSummary, "summary"):
            for summary in iter_items(item.summary):
                if has_attributes(summary, _HasText, "text"):
                    safe_set_attribute(
                        span,
                        f"{prefix}.{msg_attrs.MESSAGE_REASONING_SUMMARY}",
                        summary.text,
                    )
        elif item_type == "message" and has_attributes(item, _HasContent, "content"):
            message_content: object = ""
            content_list = item.content
            if content_list and length_of(content_list) > 0:
                first_content = subscript(content_list, 0)
                message_content = getattr(first_content, "text", "")
            message_role: object = getattr(item, "role", "assistant")
            safe_set_attribute(span, span_attrs.OUTPUT_VALUE, message_content)
            safe_set_attribute(span, f"{prefix}.{msg_attrs.MESSAGE_CONTENT}", message_content)
            safe_set_attribute(span, f"{prefix}.{msg_attrs.MESSAGE_ROLE}", message_role)


def _safe_get(obj: object, key: str, default: object = None) -> object:
    """Read ``key`` from a dict-like or Pydantic-model-like object.

    The arize/langfuse_otel logger receives ``usage`` objects from many sources:
    plain dicts, litellm ``Usage`` (which exposes ``.get``), and raw OpenAI
    Pydantic models (e.g. ``openai.types.completion_usage.CompletionUsage`` and
    nested ``CompletionTokensDetails`` / ``OutputTokensDetails``) which do NOT
    expose ``.get``. Calling ``.get`` on the latter raised ``AttributeError`` —
    see https://github.com/BerriAI/litellm/issues/13672.
    """
    if obj is None:
        return default
    getter: Final[object] = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            # Some objects expose `.get` with a different signature
            pass
    return getattr(obj, key, default)


def _first_reported(usage: object, *keys: str) -> object:
    reported: Final = [value for value in (_safe_get(usage, key) for key in keys) if value is not None]
    return next((value for value in reported if value), reported[0] if reported else None)


def _anthropic_cache_tokens(usage: object) -> int:
    if _safe_get(usage, "prompt_tokens") is not None:
        return 0
    counts: Final = (_safe_get(usage, key) for key in ("cache_read_input_tokens", "cache_creation_input_tokens"))
    return sum(count for count in counts if isinstance(count, int))


def _set_usage_outputs(span: "Span", response_obj: _SupportsGetWithDefault | None, span_attrs: type[SpanAttributes]):
    usage: Final = response_obj and response_obj.get("usage")
    if not usage:
        return

    completion_tokens: Final = _first_reported(usage, "completion_tokens", "output_tokens")
    prompt_tokens: Final = _first_reported(usage, "prompt_tokens", "input_tokens")
    reported_total: Final = _safe_get(usage, "total_tokens")
    safe_set_attribute(
        span,
        span_attrs.LLM_TOKEN_COUNT_TOTAL,
        prompt_tokens + completion_tokens + _anthropic_cache_tokens(usage)
        if reported_total is None and isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
        else reported_total,
    )
    if completion_tokens is not None:
        safe_set_attribute(span, span_attrs.LLM_TOKEN_COUNT_COMPLETION, completion_tokens)
    if prompt_tokens is not None:
        safe_set_attribute(span, span_attrs.LLM_TOKEN_COUNT_PROMPT, prompt_tokens)

    # Reasoning tokens live in `completion_tokens_details` for Chat Completions
    # API (Usage) and in `output_tokens_details` for Responses API
    # (ResponseAPIUsage). Both nested objects may be plain Pydantic models
    # without `.get`.
    token_details: Final = _safe_get(usage, "completion_tokens_details") or _safe_get(usage, "output_tokens_details")
    reasoning_tokens: Final = _safe_get(token_details, "reasoning_tokens")
    if reasoning_tokens:
        safe_set_attribute(
            span,
            span_attrs.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING,
            reasoning_tokens,
        )

    # Additive: cache token breakdown so prompt-caching savings render in
    # Arize. Sources covered:
    #   - OpenAI Chat Completions: `prompt_tokens_details.cached_tokens`
    #   - Anthropic / Bedrock-Anthropic: `cache_read_input_tokens`,
    #     `cache_creation_input_tokens`
    # All emits are conditional, so when none of these fields exist (the
    # situation in the existing test fixtures) no extra attributes are set.
    prompt_token_details: Final = _safe_get(usage, "prompt_tokens_details") or _safe_get(usage, "input_tokens_details")
    cache_read: Final = _safe_get(prompt_token_details, "cached_tokens") or _safe_get(usage, "cache_read_input_tokens")
    if cache_read:
        safe_set_attribute(
            span,
            span_attrs.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
            cache_read,
        )
    # Anthropic / Bedrock-Anthropic only — OpenAI's `prompt_tokens_details`
    # does not expose a cache-write count, so we read straight off `usage`.
    cache_write: Final = _safe_get(usage, "cache_creation_input_tokens")
    if cache_write:
        safe_set_attribute(
            span,
            span_attrs.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
            cache_write,
        )

    audio_prompt_tokens: Final = _safe_get(prompt_token_details, "audio_tokens")
    if audio_prompt_tokens:
        safe_set_attribute(
            span,
            span_attrs.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO,
            audio_prompt_tokens,
        )


def _infer_open_inference_span_kind(call_type: object) -> str:
    """
    Map LiteLLM call types to OpenInference span kinds.
    """

    if not call_type:
        return OpenInferenceSpanKindValues.UNKNOWN.value

    lowered: Final = str(call_type).lower()

    if "embed" in lowered:
        return OpenInferenceSpanKindValues.EMBEDDING.value

    if "rerank" in lowered:
        return OpenInferenceSpanKindValues.RERANKER.value

    if "search" in lowered:
        return OpenInferenceSpanKindValues.RETRIEVER.value

    if "moderation" in lowered or "guardrail" in lowered:
        return OpenInferenceSpanKindValues.GUARDRAIL.value

    if lowered == "call_mcp_tool" or lowered == "mcp" or lowered.endswith("tool"):
        return OpenInferenceSpanKindValues.TOOL.value

    if "asend_message" in lowered or "a2a" in lowered or "assistant" in lowered:
        return OpenInferenceSpanKindValues.AGENT.value

    if any(
        keyword in lowered
        for keyword in (
            "completion",
            "chat",
            "image",
            "audio",
            "speech",
            "transcription",
            "generate_content",
            "response",
            "videos",
            "realtime",
            "pass_through",
            # `passthrough` (no underscore) is what real call_types use:
            # `allm_passthrough_route`, `llm_passthrough_route`. Without
            # this they fell through to UNKNOWN, blanking span.kind.
            "passthrough",
            "anthropic_messages",
            "ocr",
        )
    ):
        return OpenInferenceSpanKindValues.LLM.value

    if any(keyword in lowered for keyword in ("file", "batch", "container", "fine_tuning_job")):
        return OpenInferenceSpanKindValues.CHAIN.value

    return OpenInferenceSpanKindValues.UNKNOWN.value


def _set_tool_attributes(span: "Span", optional_tools: object, metadata_tools: object):
    """set tool attributes on span from optional_params or tool call metadata"""
    if optional_tools:
        for idx, raw_tool in enumerate(iter_items(optional_tools)):
            tool = _as_dict(raw_tool)
            if tool is None:
                continue
            function = _as_dict(tool.get("function"))
            if not function:
                continue
            tool_name = function.get("name")
            if tool_name:
                safe_set_attribute(span, f"{SpanAttributes.LLM_TOOLS}.{idx}.name", tool_name)
            tool_description = function.get("description")
            if tool_description:
                safe_set_attribute(
                    span,
                    f"{SpanAttributes.LLM_TOOLS}.{idx}.description",
                    tool_description,
                )
            params = function.get("parameters")
            if params is not None:
                safe_set_attribute(
                    span,
                    f"{SpanAttributes.LLM_TOOLS}.{idx}.parameters",
                    json.dumps(params),
                )

    metadata_tool_list: Final = as_object_list(metadata_tools)
    if metadata_tool_list:
        for idx, raw_tool in enumerate(metadata_tool_list):
            tool = _as_dict(raw_tool)
            if tool is None:
                continue
            tool_name = tool.get("name")
            if tool_name:
                safe_set_attribute(
                    span,
                    f"{SpanAttributes.LLM_INVOCATION_PARAMETERS}.tools.{idx}.name",
                    tool_name,
                )

            tool_description = tool.get("description")
            if tool_description:
                safe_set_attribute(
                    span,
                    f"{SpanAttributes.LLM_INVOCATION_PARAMETERS}.tools.{idx}.description",
                    tool_description,
                )


def set_attributes(
    span: "Span", kwargs: Mapping[str, object], response_obj: object, attributes: type[BaseLLMObsOTELAttributes]
):
    """
    Populates span with OpenInference-compliant LLM attributes for Arize and Phoenix tracing.
    """
    # Coerce non-dict response objects (e.g. httpx.Response from passthrough
    # routes) into a dict so downstream `.get()` calls don't crash. Existing
    # dict / `.get()`-bearing objects (incl. Pydantic OpenAI Responses API
    # models) are returned unchanged, preserving the existing test behavior.
    response_obj_for_attrs: Final = _coerce_response_obj_for_attrs(response_obj)

    # Set span.kind defensively before anything else. If a downstream step
    # throws, the span still has a kind so Arize can render it correctly
    # (an LLM call instead of UNKNOWN). This is the single source of truth
    # for span.kind — no late re-write happens below.
    _safe_emit("early span kind", _set_early_span_kind, span, kwargs)

    try:
        optional_params: Final = _sanitize_optional_params(kwargs.get("optional_params"))
        litellm_params: Final[object] = kwargs.get("litellm_params", {}) or {}
        standard_logging_payload: Final = kwargs.get("standard_logging_object")
        if standard_logging_payload is None:
            raise ValueError("standard_logging_object not found in kwargs")

        metadata: Final = _getter_of(standard_logging_payload).get("metadata") if standard_logging_payload else None
        _set_metadata_attributes(span, metadata, SpanAttributes)

        metadata_tools: Final = _extract_metadata_tools(metadata)
        optional_tools: Final = _extract_optional_tools(optional_params)

        _set_request_attributes(
            span=span,
            kwargs=kwargs,
            standard_logging_payload=standard_logging_payload,
            optional_params=optional_params,
            litellm_params=litellm_params,
            response_obj=response_obj_for_attrs,
            span_attrs=SpanAttributes,
        )

        # span.kind was already set above by `_set_early_span_kind`. We do
        # NOT re-write it here based on tool presence: a chat completion
        # that passes `tools=[...]` (or returns `tool_calls`) is still an
        # LLM call per the OpenInference spec — TOOL is reserved for actual
        # tool execution spans, not LLM calls that request tools.
        _set_tool_attributes(span, optional_tools, metadata_tools)
        attributes.set_messages(span, kwargs)

        model_params: Final = (
            _getter_of(standard_logging_payload).get("model_parameters") if standard_logging_payload else None
        )
        _set_model_params(span, model_params, SpanAttributes)

        _set_response_attributes(span=span, response_obj=response_obj_for_attrs)

    except Exception as e:
        verbose_logger.error("[Arize/Phoenix] Failed to set OpenInference span attributes: %s", e)
        if hasattr(span, "record_exception"):
            span.record_exception(e)

    # Additive emitters. Each is independently guarded so a failure can never
    # blank the attributes set by the main try-block above. New attributes are
    # written under new keys; existing attributes are not overwritten.
    slp: Final = kwargs.get("standard_logging_object")
    _safe_emit("session/user attrs", _set_session_and_user_attrs, span, kwargs, slp)
    _safe_emit("response cost", _set_response_cost_attr, span, slp)
    _safe_emit(
        "passthrough normalization",
        _maybe_normalize_passthrough,
        span,
        kwargs,
        response_obj,
        response_obj_for_attrs,
        slp,
    )
    _safe_emit("mcp tool attrs", _maybe_set_mcp_tool_attrs, span, kwargs, slp, response_obj_for_attrs)


def _sanitize_optional_params(optional_params: object) -> Mapping[object, object]:
    params: Final = _as_dict(optional_params)
    if params is None:
        return {}
    require_attributes(optional_params, _SupportsPop, "pop").pop("secret_fields", None)
    return params


def _set_metadata_attributes(span: "Span", metadata: object | None, span_attrs: type[SpanAttributes]) -> None:
    if metadata is not None:
        safe_set_attribute(span, span_attrs.METADATA, safe_dumps(metadata))


def _extract_metadata_tools(metadata: object | None) -> object:
    metadata_map: Final = _as_dict(metadata)
    if metadata_map is None:
        return None
    llm_obj: Final = _as_dict(metadata_map.get("llm"))
    if llm_obj is not None:
        return llm_obj.get("tools")
    return None


def _extract_optional_tools(optional_params: Mapping[object, object]) -> object:
    return optional_params.get("tools") if isinstance(optional_params, dict) else None


def _set_request_attributes(
    span: "Span",
    kwargs: Mapping[str, object],
    standard_logging_payload: object,
    optional_params: Mapping[object, object],
    litellm_params: object,
    response_obj: object,
    span_attrs: type[SpanAttributes],
):
    if kwargs.get("model"):
        safe_set_attribute(span, span_attrs.LLM_MODEL_NAME, kwargs.get("model"))

    safe_set_attribute(span, "llm.request.type", _getter_of(standard_logging_payload).get("call_type"))
    safe_set_attribute(
        span,
        span_attrs.LLM_PROVIDER,
        _getter_of(litellm_params).get("custom_llm_provider") or "Unknown",
    )

    if optional_params.get("max_tokens"):
        safe_set_attribute(span, "llm.request.max_tokens", optional_params.get("max_tokens"))
    if optional_params.get("temperature"):
        safe_set_attribute(span, "llm.request.temperature", optional_params.get("temperature"))
    if optional_params.get("top_p"):
        safe_set_attribute(span, "llm.request.top_p", optional_params.get("top_p"))

    safe_set_attribute(span, "llm.is_streaming", str(optional_params.get("stream", False)))

    if optional_params.get("user"):
        safe_set_attribute(span, "llm.user", optional_params.get("user"))

    if not has_attributes(response_obj, _SupportsGetWithDefault, "get"):
        return

    if response_obj.get("id"):
        safe_set_attribute(span, "llm.response.id", response_obj.get("id"))
    if response_obj.get("model"):
        safe_set_attribute(span, "llm.response.model", response_obj.get("model"))


def _set_model_params(span: "Span", model_params: object, span_attrs: type[SpanAttributes]) -> None:
    if not model_params:
        return

    safe_set_attribute(span, span_attrs.LLM_INVOCATION_PARAMETERS, safe_dumps(model_params))
    if _getter_of(model_params).get("user"):
        user_id: Final = _getter_of(model_params).get("user")
        if user_id is not None:
            safe_set_attribute(span, span_attrs.USER_ID, user_id)


# ---------------------------------------------------------------------------
# Additive rendering helpers (introduced to enhance Arize/Phoenix rendering
# without changing any previously-emitted attribute keys or values).
# ---------------------------------------------------------------------------


def _safe_emit(label: str, fn: Callable[..., object], *args: object, **kwargs: object) -> None:
    """Run an additive attribute emitter, swallowing any error so it cannot
    blank attributes set elsewhere on the span. Failures are logged at debug.
    """
    try:
        fn(*args, **kwargs)
    except Exception as e:
        verbose_logger.debug("[Arize] %s skipped: %s", label, e)


def _set_early_span_kind(span: "Span", kwargs: Mapping[str, object]) -> None:
    """Defensively set OPENINFERENCE_SPAN_KIND before any other logic runs."""
    slp: Final = _as_dict(kwargs.get("standard_logging_object"))
    call_type: Final = slp.get("call_type") if slp is not None else None
    safe_set_attribute(
        span,
        SpanAttributes.OPENINFERENCE_SPAN_KIND,
        _infer_open_inference_span_kind(call_type=call_type),
    )


def _coerce_response_obj_for_attrs(response_obj: object) -> object:
    """Return a `.get`-compatible view of `response_obj` when possible.

    - dicts and Pydantic models that already expose `.get` are returned
      unchanged (preserves all current behavior, including the Responses API
      flow which relies on Pydantic attribute access).
    - Pydantic models without `.get` (e.g. the MCP SDK's `CallToolResult`,
      logged for `call_mcp_tool` spans) are dumped to a dict.
    - `httpx.Response` and other text-only responses (passthrough routes)
      are JSON-decoded so the standard extraction paths can read fields like
      `id`, `model`, and `usage`. On failure the original object is returned
      so behavior is no worse than today.
    """
    if response_obj is None or hasattr(response_obj, "get"):
        return response_obj
    dumped: Final = _to_plain_dict(response_obj)
    if _as_dict(dumped) is not None:
        return dumped
    text: Final[object] = getattr(response_obj, "text", None)
    if isinstance(text, str) and text:
        try:
            return _JSON_OBJECT.validate_python(json.loads(text))
        except Exception:
            pass
    return response_obj


def _coerce_text(value: object) -> str | None:
    """Best-effort text extraction from a message-content value.

    Returns None when no textual portion can be derived. Handles:
      - plain strings
      - lists of OpenAI-style content parts (`{"type": "text", "text": ...}`)
      - lists of Anthropic-style content parts (`{"type": "text", "text": ...}`
        or `{"type": "input_text", "text": ...}`)
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    listed: Final = as_object_list(value)
    if listed is not None:
        parts: Final[list[str]] = []
        for part in listed:
            part_map = _as_dict(part)
            if isinstance(part, str):
                parts.append(part)
            elif part_map is not None:
                text = part_map.get("text") or part_map.get("input_text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "\n".join(parts)
    return None


def _to_plain_dict(value: object) -> object:
    """Best-effort: coerce a value (Pydantic model / dict / None) to a dict.

    Returns the original value when no safe conversion exists. Used to bridge
    OpenAI Pydantic message/tool_call objects into the dict-based helpers.
    """
    if value is None or _as_dict(value) is not None:
        return value
    model_dump: Final[object] = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump()
        except Exception:
            pass
    return value


def _get_tool_calls(message: object) -> Sequence[object] | None:
    """Return the message's tool calls, Claude's server tool calls first, or
    ``None`` when there are none. Works for dicts and Pydantic message objects.
    """
    tool_calls: Final = tool_calls_with_server_tool_calls(message)
    return list(tool_calls) if tool_calls else None


class _NormalizedToolCallFunction(TypedDict):
    """The ``function`` sub-object of a normalized tool call."""

    name: ReadOnly[object]
    arguments: ReadOnly[object]


class _NormalizedToolCall(TypedDict):
    """A tool call reduced to the stable shape the OpenInference emitters read."""

    id: ReadOnly[object]
    type: ReadOnly[object]
    function: ReadOnly[_NormalizedToolCallFunction]


def _normalize_tool_call(raw_tc: object) -> _NormalizedToolCall | None:
    """Normalize a single tool_call (dict or Pydantic) into a stable shape:

        {"id": str|None, "type": str, "function": {"name": str|None, "arguments": str|None}}

    Arguments are coerced to a JSON string per OpenInference convention.
    Returns ``None`` when ``raw_tc`` cannot be coerced to a dict.
    """
    tc: Final = _as_dict(_to_plain_dict(raw_tc))
    if tc is None:
        return None
    function: Final = _as_dict(_to_plain_dict(tc.get("function")))
    name: Final = function.get("name") if function is not None else None
    args = function.get("arguments") if function is not None else None
    if args is not None and not isinstance(args, str):
        try:
            args = json.dumps(args)
        except Exception:
            args = str(args)
    return {
        "id": tc.get("id"),
        "type": tc.get("type", "function"),
        "function": {"name": name, "arguments": args},
    }


def _summarize_tool_calls_for_output(tool_calls: Iterable[object]) -> str:
    """Render a tool_calls list as a compact JSON string for OUTPUT_VALUE.

    Best-effort: returns ``str(tool_calls)`` if anything unexpected happens
    so OUTPUT_VALUE is never blanked on a malformed payload.
    """
    try:
        normalized: Final = [n for n in (_normalize_tool_call(tc) for tc in tool_calls) if n]
        return json.dumps({"tool_calls": normalized})
    except Exception:
        return str(tool_calls)


def _emit_message_tool_calls(span: "Span", prefix: str, message: object) -> None:
    """Emit ``MESSAGE_TOOL_CALLS.*`` for an assistant message that requested
    tool calls. Pure addition: only writes when ``tool_calls`` is non-empty.

    Accepts dicts or Pydantic message objects (e.g. ``litellm.Message``); the
    same applies to each tool_call entry.
    """
    tool_calls: Final = _get_tool_calls(message)
    if not tool_calls:
        return
    for tc_idx, raw_tc in enumerate(tool_calls):
        tc = _normalize_tool_call(raw_tc)
        if tc is None:
            continue
        tc_prefix = f"{prefix}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{tc_idx}"
        if tc["id"]:
            safe_set_attribute(span, f"{tc_prefix}.{ToolCallAttributes.TOOL_CALL_ID}", tc["id"])
        fn = tc["function"]
        if fn["name"]:
            safe_set_attribute(
                span,
                f"{tc_prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_NAME}",
                fn["name"],
            )
        if fn["arguments"] is not None:
            safe_set_attribute(
                span,
                f"{tc_prefix}.{ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON}",
                fn["arguments"],
            )


def _emit_input_message_extras(span: "Span", prefix: str, message: object) -> None:
    """Emit additive attributes for an input message:

    - `MESSAGE_NAME` and `MESSAGE_TOOL_CALL_ID` (commonly set on tool-result
      messages so traces show which tool produced which result).
    - `MESSAGE_TOOL_CALLS.*` when an assistant message requested tools.
    - `MESSAGE_CONTENTS.*` structured content for list-shaped content
      (multimodal text + image parts). The plain `MESSAGE_CONTENT` write is
      still performed by the caller, so renderers that only read the legacy
      key continue to work.
    """
    message_map: Final = _as_dict(message)
    if message_map is None:
        return

    name: Final = message_map.get("name")
    if name:
        safe_set_attribute(span, f"{prefix}.{MessageAttributes.MESSAGE_NAME}", name)

    tool_call_id: Final = message_map.get("tool_call_id")
    if tool_call_id:
        safe_set_attribute(
            span,
            f"{prefix}.{MessageAttributes.MESSAGE_TOOL_CALL_ID}",
            tool_call_id,
        )

    _emit_message_tool_calls(span, prefix, message)

    content: Final = as_object_list(message_map.get("content"))
    if content is not None:
        contents_prefix: Final = f"{prefix}.{MessageAttributes.MESSAGE_CONTENTS}"
        for part_idx, raw_part in enumerate(content):
            part = _as_dict(raw_part)
            if part is None:
                continue
            part_prefix = f"{contents_prefix}.{part_idx}"
            part_type = part.get("type")
            if part_type in ("text", "input_text"):
                text = part.get("text")
                if isinstance(text, str):
                    safe_set_attribute(
                        span,
                        f"{part_prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}",
                        "text",
                    )
                    safe_set_attribute(
                        span,
                        f"{part_prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}",
                        text,
                    )
            elif part_type in ("image_url", "image", "input_image"):
                url: object = None
                image = part.get("image_url")
                image_map = _as_dict(image)
                if image_map is not None:
                    url = image_map.get("url")
                elif isinstance(image, str):
                    url = image
                if not url:
                    # Anthropic-style source.{type=base64,media_type,data}
                    source = _as_dict(part.get("source"))
                    if source is not None and source.get("data"):
                        media_type = source.get("media_type", "image/jpeg")
                        url = f"data:{media_type};base64,{source['data']}"
                    elif isinstance(part.get("url"), str):
                        url = part["url"]
                if url:
                    safe_set_attribute(
                        span,
                        f"{part_prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}",
                        "image",
                    )
                    safe_set_attribute(
                        span,
                        f"{part_prefix}.message_content.image.image.url",
                        url,
                    )


def _set_session_and_user_attrs(span: "Span", kwargs: Mapping[str, object], standard_logging_payload: object) -> None:
    """Emit `SESSION_ID` / `USER_ID` / team metadata when source data exists.

    `SESSION_ID` is emitted only when an explicit end-user identifier exists
    (`metadata.user_api_key_end_user_id`). We deliberately do NOT fall back
    to `trace_id`, because that would create a distinct "session" for every
    single request and distort Arize's Session-grouping analytics. The
    `trace_id` is still emitted under its own `litellm.trace_id` key so
    spans remain filterable by trace.

    USER_ID is *only* emitted when no upstream path (model_params.user or
    optional_params.user) has already set it, to avoid overwriting an
    existing value with a possibly-different one from API-key metadata.
    """
    payload: Final = _as_dict(standard_logging_payload)
    if payload is None:
        return
    metadata: Final = _as_dict(payload.get("metadata") or {})
    if metadata is None:
        return

    session_id: Final = metadata.get("user_api_key_end_user_id")
    if session_id:
        safe_set_attribute(span, SpanAttributes.SESSION_ID, str(session_id))

    trace_id: Final = payload.get("trace_id")
    if trace_id:
        safe_set_attribute(span, "litellm.trace_id", str(trace_id))

    optional_params: Final = _as_dict(kwargs.get("optional_params") or {})
    model_params: Final = _as_dict(payload.get("model_parameters") or {})
    has_user_already: Final = bool(
        (optional_params is not None and optional_params.get("user"))
        or (model_params is not None and model_params.get("user"))
    )
    if not has_user_already:
        user_id: Final = metadata.get("user_api_key_user_id")
        if user_id:
            safe_set_attribute(span, SpanAttributes.USER_ID, str(user_id))

    team_id: Final = metadata.get("user_api_key_team_id")
    if team_id:
        safe_set_attribute(span, "litellm.team_id", str(team_id))
    team_alias: Final = metadata.get("user_api_key_team_alias")
    if team_alias:
        safe_set_attribute(span, "litellm.team_alias", str(team_alias))
    key_alias: Final = metadata.get("user_api_key_alias")
    if key_alias:
        safe_set_attribute(span, "litellm.key_alias", str(key_alias))


def _set_response_cost_attr(span: "Span", standard_logging_payload: Mapping[str, object] | None) -> None:
    """Emit cost attributes from the StandardLoggingPayload when present.

    Uses the OpenInference `llm.cost.total` key so Arize / Phoenix can
    surface the cost in their "Total Cost" column. LiteLLM only tracks a
    single total in `StandardLoggingPayload.response_cost`, so we cannot
    split it into prompt/completion. We also keep the legacy
    `llm.response.cost` key for back-compat with any consumer querying it.
    When the price lookup failed, the call's total is unknown, so no cost is
    emitted and the backend does not record the call as free. A guardrail fee
    in `response_cost` stays on the guardrail span, as in OTel v2.
    """
    if not isinstance(standard_logging_payload, dict):
        return
    cost: Final = standard_logging_payload.get("response_cost")
    cost_lookup_failed: Final = (
        standard_logging_payload.get("response_cost_failure_debug_info") is not None
        and standard_logging_payload.get("cache_hit") is not True
    )
    if not isinstance(cost, (int, float, str)) or cost_lookup_failed:
        return
    try:
        cost_value: Final = float(cost)
    except ValueError:
        return
    safe_set_attribute(span, "llm.cost.total", cost_value)
    safe_set_attribute(span, "llm.response.cost", cost_value)
    # Langfuse's OTel ingestion maps generation cost from gen_ai.usage.cost,
    # not the OpenInference keys above; without it langfuse_otel generations
    # land at $0.00 unless Langfuse can re-price the model name itself.
    safe_set_attribute(span, "gen_ai.usage.cost", cost_value)


def _is_passthrough_call_type(call_type: object) -> bool:
    if not call_type:
        return False
    lowered: Final = str(call_type).lower()
    return "passthrough" in lowered or "pass_through" in lowered


def _maybe_normalize_passthrough(
    span: "Span",
    kwargs: dict[str, object],
    raw_response_obj: object,
    coerced_response_obj: object,
    standard_logging_payload: object,
) -> None:
    """Surface input/output text for passthrough routes (e.g. Bedrock
    InvokeModel) so the parent span renders as more than `usage` numbers.

    Only runs when `call_type` is a passthrough variant. Reads from:
      - `kwargs["additional_args"]["complete_input_dict"]` for input
      - the coerced response (or `kwargs["original_response"]`) for output

    All emits are best-effort: if the provider shape isn't recognized the
    helper exits silently. Existing chat/completion paths never enter this
    helper because their call_type doesn't contain "passthrough".

    TEMPORARY BRIDGE: passthrough handlers don't populate the
    StandardLoggingPayload `messages` field today (they call
    `transform_response(messages=[])`), so the input is only available via
    `additional_args.complete_input_dict`. The proper fix is upstream in
    `base_passthrough_logging_handler._create_response_logging_payload()`:
    once that populates SLP `messages`/`response`, every callback gets
    passthrough I/O (with central redaction) for free and this helper's
    `complete_input_dict` fallback can be deleted. See follow-up issue.
    """
    payload: Final = _as_dict(standard_logging_payload)
    call_type: Final = payload.get("call_type") if payload is not None else None
    if not _is_passthrough_call_type(call_type):
        return

    # Respect LiteLLM's central message-redaction contract. The normal
    # chat/completion path is redacted by `perform_redaction` before
    # callbacks run, but `complete_input_dict` (read below) is NOT covered by
    # that layer — so without this gate, an operator who enabled redaction
    # would still see raw passthrough prompts in Arize. Skip entirely when
    # redaction is on so neither input nor output leaks through this bridge.
    if should_redact_message_logging(kwargs):
        return

    # --- INPUT --------------------------------------------------------------
    additional_args: Final = _as_dict(kwargs.get("additional_args") or {})
    complete_input_dict: Final = (
        _as_dict(additional_args.get("complete_input_dict")) if additional_args is not None else None
    )
    if complete_input_dict is not None:
        _set_passthrough_input_attributes(span, complete_input_dict.get("messages"))

    # --- OUTPUT -------------------------------------------------------------
    parsed_response: Final = _as_dict(_parse_passthrough_response(raw_response_obj, coerced_response_obj, kwargs))
    if parsed_response is None:
        return

    _set_passthrough_output_attributes(span, parsed_response)


def _set_passthrough_input_attributes(span: "Span", messages: object) -> None:
    """Render passthrough request messages into INPUT_VALUE + LLM_INPUT_MESSAGES."""
    message_list: Final = as_object_list(messages)
    if not message_list:
        return
    # Set INPUT_VALUE from the last user message text if discoverable.
    last_text = None
    for raw_msg in reversed(message_list):
        msg = _as_dict(raw_msg)
        if msg is not None:
            last_text = _coerce_text(msg.get("content"))
            if last_text:
                break
    if last_text:
        safe_set_attribute(span, SpanAttributes.INPUT_VALUE, last_text)
    # Mirror messages into LLM_INPUT_MESSAGES so the input pane renders.
    for idx, raw_msg in enumerate(message_list):
        msg = _as_dict(raw_msg)
        if msg is None:
            continue
        prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{idx}"
        role = msg.get("role")
        if role:
            safe_set_attribute(
                span,
                f"{prefix}.{MessageAttributes.MESSAGE_ROLE}",
                role,
            )
        text = _coerce_text(msg.get("content"))
        if text is not None:
            safe_set_attribute(
                span,
                f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}",
                text,
            )


def _set_passthrough_output_attributes(span: "Span", parsed_response: Mapping[object, object]) -> None:
    """Render passthrough response into OUTPUT_VALUE + LLM_OUTPUT_MESSAGES."""
    # Anthropic / Bedrock-Anthropic: `content` is a list of typed parts.
    content_list: Final = as_object_list(parsed_response.get("content"))
    if content_list:
        texts: Final[list[str]] = []
        for part in content_list:
            part_map = _as_dict(part)
            part_text = part_map.get("text") if part_map is not None else None
            if isinstance(part_text, str):
                texts.append(part_text)
        joined: Final = "\n\n".join(t for t in texts if t)
        if joined:
            safe_set_attribute(span, SpanAttributes.OUTPUT_VALUE, joined)
            prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
            safe_set_attribute(
                span,
                f"{prefix}.{MessageAttributes.MESSAGE_ROLE}",
                parsed_response.get("role", "assistant"),
            )
            safe_set_attribute(
                span,
                f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}",
                joined,
            )

    # OpenAI-style passthrough: `choices[0].message.content`
    choices: Final = as_object_list(parsed_response.get("choices"))
    if choices:
        first: Final = _as_dict(choices[0])
        if first is not None:
            msg: Final = _as_dict(first.get("message"))
            if msg is not None:
                text: Final = _coerce_text(msg.get("content"))
                if text:
                    safe_set_attribute(span, SpanAttributes.OUTPUT_VALUE, text)
                    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
                    safe_set_attribute(
                        span,
                        f"{prefix}.{MessageAttributes.MESSAGE_ROLE}",
                        msg.get("role", "assistant"),
                    )
                    safe_set_attribute(
                        span,
                        f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}",
                        text,
                    )


def _parse_passthrough_response(raw_response_obj: object, coerced_response_obj: object, kwargs: object) -> object:
    """Return a dict view of the provider response for passthrough routes."""
    # Prefer the coerced view (already JSON-parsed for httpx.Response).
    candidates: Final = tuple(
        candidate
        for candidate in (
            _as_dict(coerced_response_obj),
            _as_dict(raw_response_obj) if raw_response_obj is not coerced_response_obj else None,
        )
        if candidate is not None
    )

    for candidate in candidates:
        # StandardPassThroughResponseObject wrapper: {"response": "..."}.
        if "response" in candidate and "content" not in candidate and "choices" not in candidate:
            inner = candidate.get("response")
            if isinstance(inner, str):
                try:
                    return _JSON_OBJECT.validate_python(json.loads(inner))
                except Exception:
                    continue
            inner_map = _as_dict(inner)
            if inner_map is not None:
                return inner_map
        else:
            return candidate

    # Fallback: kwargs["original_response"] from the OTel base path.
    kwargs_map: Final = _as_dict(kwargs)
    original: Final = kwargs_map.get("original_response") if kwargs_map is not None else None
    original_map: Final = _as_dict(original)
    if original_map is not None:
        return original_map
    if isinstance(original, str):
        try:
            return _JSON_OBJECT.validate_python(json.loads(original))
        except Exception:
            return None
    return None


def _maybe_set_mcp_tool_attrs(
    span: "Span",
    kwargs: Mapping[str, object],
    standard_logging_payload: StandardLoggingPayload | None,
    coerced_response_obj: object,
) -> None:
    """Render `call_mcp_tool` spans as OpenInference TOOL spans.

    MCP tool calls carry neither `messages` nor `choices`, so the generic
    extraction paths leave Input/Output blank. The tool name and arguments live
    in `metadata.mcp_tool_call_metadata`; the result is an MCP `CallToolResult`
    whose `content` is a list of typed parts.
    """
    if standard_logging_payload is None:
        return
    if standard_logging_payload.get("call_type") != CallTypes.call_mcp_tool.value:
        return

    metadata: Final = standard_logging_payload.get("metadata")
    mcp_meta: Final[StandardLoggingMCPToolCall | None] = metadata.get("mcp_tool_call_metadata") if metadata else None
    if mcp_meta is None:
        return

    tool_name: Final = mcp_meta.get("name") or mcp_meta.get("namespaced_tool_name")
    if tool_name:
        safe_set_attribute(span, SpanAttributes.TOOL_NAME, tool_name)

    if should_redact_message_logging(kwargs):  # pyright: ignore[reportArgumentType]  # reads, never mutates
        return

    arguments: Final[object] = mcp_meta.get("arguments")
    if arguments is not None:
        safe_set_attribute(span, SpanAttributes.INPUT_VALUE, safe_dumps(arguments))
        safe_set_attribute(span, SpanAttributes.INPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)

    _set_mcp_tool_output(span, coerced_response_obj)


def _has_only_text_parts(content: object) -> bool:
    listed: Final = as_object_list(content)
    return listed is None or all(_coerce_text([part]) is not None for part in listed)


def _set_mcp_tool_output(span: "Span", coerced_response_obj: object) -> None:
    if not isinstance(coerced_response_obj, Mapping):
        return

    content: Final[object] = coerced_response_obj.get("content")
    text: Final[str | None] = _coerce_text(content)
    if text and _has_only_text_parts(content):
        safe_set_attribute(span, SpanAttributes.OUTPUT_VALUE, text)
        safe_set_attribute(span, SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value)
        return

    structured: Final[object] = coerced_response_obj.get(
        "structured_content",
        coerced_response_obj.get("structuredContent"),  # pyright: ignore[reportUnknownMemberType]  # tolerant dual-spelling lookup on untyped payloads
    )
    payload: Final[object] = content if content else structured if structured is not None else content
    if payload is None:
        return

    safe_set_attribute(span, SpanAttributes.OUTPUT_VALUE, safe_dumps(payload))
    safe_set_attribute(span, SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
