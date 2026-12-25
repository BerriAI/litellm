import secrets
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.anthropic_beta_gated_fields import strip_beta_gated_request_body
from litellm.anthropic_beta_headers_manager import filter_and_transform_beta_headers
from litellm.constants import DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS
from litellm.cost.shared.guardrail_cost import object_mapping
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.prompt_templates.factory import (
    convert_to_anthropic_image_obj,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    RemoteMedia,
    async_inline_remote_media,
    convert_url_to_base64,
    inline_every_remote_url,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, mapped_max_output_tokens
from litellm.llms.anthropic.common_utils import (
    OBJECT_MAPPING_ADAPTER,
    AnthropicModelInfo,
    carried_thinking_keys,
    replays_tool_search,
)
from litellm.llms.bedrock.chat.converse_transformation import message_with_guarded_text_as_text
from litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation import (
    AmazonInvokeConfig,
)
from litellm.llms.bedrock.common_utils import (
    BEDROCK_INVOKE_TRACE_FIELD,
    BedrockModelInfo,
    apply_bedrock_invoke_structured_output,
    bedrock_capability_model,
    bedrock_chat_uses_native_structured_output,
    bedrock_cleaned_output_schema,
    bedrock_native_output_retry_requested,
    bedrock_supports_per_turn_effort,
    bedrock_supports_tool_search,
    deployment_model_info,
    get_anthropic_beta_from_headers,
    normalize_bedrock_opus_output_config_effort,
    normalize_custom_field_on_tools,
    normalize_tool_input_schema_types_for_bedrock_invoke,
    strip_bedrock_routing_prefix,
    strip_unsupported_bedrock_invoke_output_config_keys,
    tools_without_eager_input_streaming,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER,
    ANTHROPIC_TOOL_SEARCH_BETA_HEADER,
    AnthropicThinkingParam,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_NON_DEFAULT_PARAMS: Final = TypeAdapter(Mapping[str, object])
_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


def _anthropic_config_max_tokens() -> int | None:
    return litellm.AnthropicConfig.max_tokens


_GUARDRAIL_IDENTIFIER_HEADER: Final = "x-amzn-bedrock-guardrailidentifier"


def _new_guard_tag_suffix() -> str:
    return secrets.token_hex(8)


def _is_guarded_part(part: object) -> bool:
    return message_field(part, "type") == "guarded_text"


def _has_guarded_part(message: object) -> bool:
    return any(map(_is_guarded_part, parts_of(message_field(message, "content"))))


def _is_guarded_user_turn(message: object) -> bool:
    return message_field(message, "role") == "user" and _has_guarded_part(message)


def _is_non_string_guarded_part(part: object) -> bool:
    return _is_guarded_part(part) and not isinstance(message_field(part, "text"), str)


def _carries_guardrail(headers: Mapping[str, object]) -> bool:
    return any(name.lower() == _GUARDRAIL_IDENTIFIER_HEADER for name in headers)


def _guard_tagged(tag_suffix: str) -> Callable[[str], str]:
    def tagged(text: str) -> str:
        if not text.strip():
            return text
        tag: Final = f"amazon-bedrock-guardrails-guardContent_{tag_suffix}"
        return f"<{tag}>{text}</{tag}>"

    return tagged


def _with_guarded_parts_as_text(message: AllMessageValues, model: str, tag_suffix: str | None) -> AllMessageValues:
    malformed: Final = next(filter(_is_non_string_guarded_part, parts_of(message_field(message, "content"))), None)
    if malformed is not None:
        raise BadRequestError(
            message=f"Bedrock needs a string `text` in every guarded_text part, got {malformed!r}",
            model=model,
            llm_provider="bedrock",
        )
    if tag_suffix is None:
        return message_with_guarded_text_as_text(message)
    return message_with_guarded_text_as_text(message, _guard_tagged(tag_suffix))


def _bedrock_tool_search_tool(tool: Mapping[str, object]) -> Mapping[str, object]:
    match tool.get("type"):
        case "tool_search_tool_regex_20251119":
            return {**tool, "type": "tool_search_tool_regex"}
        case "tool_search_tool_bm25_20251119":
            return {**tool, "type": "tool_search_tool_bm25"}
        case _:
            return tool


class AmazonAnthropicClaudeConfig(AmazonInvokeConfig, AnthropicConfig):
    """
    Reference:
        https://us-west-2.console.aws.amazon.com/bedrock/home?region=us-west-2#/providers?model=claude
        https://docs.anthropic.com/claude/docs/models-overview#model-comparison
        https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.html

    Supported Params for the Amazon / Anthropic Claude models (Claude 3, Claude 4, etc.):
    Supports anthropic_beta parameter for beta features like:
    - computer-use-2025-01-24 (Claude 3.7 Sonnet)
    - computer-use-2024-10-22 (Claude 3.5 Sonnet v2)
    - token-efficient-tools-2025-02-19 (Claude 3.7 Sonnet)
    - interleaved-thinking-2025-05-14 (Claude 4 models)
    - output-128k-2025-02-19 (Claude 3.7 Sonnet)
    - dev-full-thinking-2025-05-14 (Claude 4 models)
    - context-1m-2025-08-07 (Claude Sonnet 4)
    """

    anthropic_version: str = "bedrock-2023-05-31"

    def __init__(
        self,
        model_info: Mapping[str, object] | None = None,
        read_configured_max_tokens: Callable[[], int | None] = _anthropic_config_max_tokens,
        new_guard_tag_suffix: Callable[[], str] = _new_guard_tag_suffix,
    ) -> None:
        super().__init__()
        self._deployment_model_info: Final = model_info
        self._read_configured_max_tokens: Final = read_configured_max_tokens
        self._new_guard_tag_suffix: Final = new_guard_tag_suffix

    @classmethod
    def get_config(
        cls,
        *,
        model: str | None = None,
        configured_max_output_tokens: int | None = None,
        custom_llm_provider: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: overrides BaseConfig's dict
        return {
            key: value
            for key, value in super()
            .get_config(
                model=model,
                configured_max_output_tokens=configured_max_output_tokens,
                custom_llm_provider=custom_llm_provider,
            )
            .items()
            if key != "max_tokens"
        }

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock"

    def should_strip_malformed_billing_metadata(self) -> bool:
        return True

    def inlines_remote_media(self, media: RemoteMedia) -> bool:
        return inline_every_remote_url(media)

    def get_supported_openai_params(self, model: str) -> list[str]:
        return AnthropicConfig.get_supported_openai_params(self, model)

    def native_output_format_schema(self, json_schema: Mapping[str, object]) -> Mapping[str, object] | None:
        return AnthropicConfig.native_output_schema(json_schema)

    def uses_native_structured_output_for_schema(
        self,
        model: str,
        json_schema: Mapping[str, object] | None,
        request_params: Mapping[str, object],
    ) -> bool:
        return self.chat_uses_native_structured_output(model, request_params, self._deployment_model_info) and (
            json_schema is None or bedrock_cleaned_output_schema(model, json_schema) is not None
        )

    def chat_uses_native_structured_output(
        self, model: str, request_params: Mapping[str, object], model_info: Mapping[str, object] | None
    ) -> bool:
        return bedrock_chat_uses_native_structured_output(model, "bedrock", model_info)

    def native_output_route_model(self, model: str) -> str:
        return model

    def uses_native_output(
        self, model: str, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
    ) -> bool:
        return bedrock_native_output_retry_requested(
            model, optional_params, model_info=deployment_model_info(litellm_params)
        )

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        requested_thinking: Final = non_default_params.get("thinking")
        requested_display_updates: Final = self.is_thinking_display_updates_used(requested_thinking)

        # Clamp ``reasoning_effort`` to the Bedrock effort ceiling before the
        # parent mapping converts it to ``output_config.effort`` and the
        # downstream effort gate runs. Mirrors the converse path's
        # ``_handle_reasoning_effort_parameter`` and the messages path's
        # ``_clamp_adaptive_reasoning_effort_for_bedrock`` so adaptive Claude
        # requests degrade ``xhigh`` -> ``max`` rather than 400-ing on
        # models like Opus 4.6 that don't natively advertise xhigh.
        self._clamp_adaptive_reasoning_effort_for_bedrock(model=model, params=non_default_params)

        mapped_params: Final = AnthropicConfig.map_openai_params(
            self,
            {
                **non_default_params,
                **self._tools_param_with_openai_tool_search_mapped(
                    _NON_DEFAULT_PARAMS.validate_python(non_default_params), model, drop_params
                ),
            },
            optional_params,
            model,
            drop_params,
        )

        AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model(
            model=model, optional_params=mapped_params, custom_llm_provider="bedrock", drop_params=drop_params
        )
        translated_thinking: Final = mapped_params.get("thinking")
        if (
            requested_display_updates
            and isinstance(translated_thinking, dict)
            and translated_thinking.get("type") == "adaptive"
        ):
            mapped_params["thinking"] = {
                **carried_thinking_keys(
                    OBJECT_MAPPING_ADAPTER.validate_python(translated_thinking),
                    rebuilt_keys=frozenset(("display",)),
                    drop_params=drop_params,
                ),
                "display": "updates",
            }

        return mapped_params

    @staticmethod
    def _clamp_adaptive_reasoning_effort_for_bedrock(model: str, params: dict[str, object]) -> None:
        """Lower ``reasoning_effort`` to the Bedrock effort ceiling before mapping.

        Bedrock's adaptive Claude models accept the OpenAI-style
        ``reasoning_effort`` tier, but the request validator can reject tiers
        the model does not natively advertise (e.g. ``xhigh`` on Opus 4.6).
        Clamp the raw tier to the model's
        ``bedrock_output_config_effort_ceiling`` so Claude Code "goal mode"
        keeps working. Non-adaptive models and models without a ceiling are
        left untouched.
        """
        if not AnthropicConfig._is_adaptive_thinking_model(model, "bedrock"):
            return
        effort: Final = params.get("reasoning_effort")
        if not isinstance(effort, str):
            return
        clamped: Final = {"effort": effort}
        normalize_bedrock_opus_output_config_effort(model=model, output_config=clamped)
        params["reasoning_effort"] = clamped["effort"]

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        _anthropic_request: Final = self._build_bedrock_anthropic_request_base(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        self._convert_document_url_sources_to_base64(_anthropic_request)
        beta_list: Final = self._compute_bedrock_invoke_beta_headers(
            model=model,
            messages=messages,
            optional_params=optional_params,
            headers=headers,
            thinking=_anthropic_request.get("thinking"),
            history_holds_tool_search=replays_tool_search(
                OBJECT_MAPPING_ADAPTER.validate_python(_anthropic_request).get("messages")
            ),
        )
        if beta_list:
            _anthropic_request["anthropic_beta"] = beta_list

        return dict(
            strip_beta_gated_request_body(
                _anthropic_request,  # pyright: ignore[reportUnknownArgumentType]  # built by the base signature's bare dict transform
                {},
                drop_params=litellm_params.get("drop_params"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # litellm_params is the base signature's bare dict
                model=model,
                provider="bedrock_invoke",
                supports_per_turn_effort=bedrock_supports_per_turn_effort(model, litellm_params),
            )
        )

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        unguarded: Final = AnthropicConfig.transform_extra_body(
            self, extra_body=extra_body, request=request, model=model, litellm_params=litellm_params
        )
        stripped: Final = strip_beta_gated_request_body(
            {**request, **unguarded},
            {},
            drop_params=litellm_params.get("drop_params"),
            model=model,
            provider="bedrock_invoke",
            supports_per_turn_effort=bedrock_supports_per_turn_effort(model, litellm_params),
        )
        return {key: stripped[key] for key in unguarded if key in stripped}

    @property
    def uses_async_transform_request(self) -> bool:
        return True

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        return self.transform_request(
            model=model,
            messages=await async_inline_remote_media(messages),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def _default_max_tokens_models(self, model: str, litellm_params: Mapping[str, object]) -> tuple[str, ...]:
        return (
            BedrockModelInfo.get_base_model(
                bedrock_capability_model(strip_bedrock_routing_prefix(model), litellm_params.get("base_model"))
            ),
        )

    def _default_max_tokens(self, model: str, litellm_params: Mapping[str, object]) -> int:
        configured_max_tokens: Final = self._read_configured_max_tokens()
        match deployment_model_info(litellm_params).get("max_output_tokens"):
            case int() as deployment_max_tokens:
                return (
                    deployment_max_tokens
                    if configured_max_tokens is None
                    else min(deployment_max_tokens, configured_max_tokens)
                )
            case _ if configured_max_tokens is not None:
                return configured_max_tokens
            case _:
                return next(
                    (
                        max_tokens
                        for max_tokens in map(
                            mapped_max_output_tokens, self._default_max_tokens_models(model, litellm_params)
                        )
                        if max_tokens is not None
                    ),
                    DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS,
                )

    def applies_bedrock_guardrail_headers(self) -> bool:
        return True

    def _guard_tag_suffix(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> str | None:
        if not any(map(_has_guarded_part, messages)):
            return None
        if self.applies_bedrock_guardrail_headers() and _carries_guardrail(headers):
            return self._new_guard_tag_suffix() if any(map(_is_guarded_user_turn, messages)) else None
        if litellm.drop_params is True or litellm_params.get("drop_params") is True:
            return None
        raise BadRequestError(
            message=(
                "guarded_text parts need a Bedrock guardrail to check them, and none applies to this request. "
                "Add `guardrailConfig` to a `bedrock/invoke/` deployment (Bedrock Mantle applies no guardrail), "
                "or set `drop_params` to send them as plain text."
            ),
            model=model,
            llm_provider="bedrock",
        )

    def _build_bedrock_anthropic_request_base(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        filtered_params = {k: v for k, v in optional_params.items() if k not in self.aws_authentication_params}
        output_config: Final = filtered_params.get("output_config")
        if isinstance(output_config, dict):
            filtered_params["output_config"] = dict(output_config)
            normalize_bedrock_opus_output_config_effort(
                model=model,
                output_config=filtered_params["output_config"],
            )
        normalized_params: Final = self._normalize_bedrock_tool_search_tools(filtered_params)
        default_max_tokens: Final = (
            None
            if "max_tokens" in normalized_params
            else self._default_max_tokens(model, _LITELLM_PARAMS.validate_python(litellm_params))
        )
        request_params: Final = (
            normalized_params if default_max_tokens is None else {**normalized_params, "max_tokens": default_max_tokens}
        )

        guard_tag_suffix: Final = self._guard_tag_suffix(model, messages, litellm_params, headers)
        anthropic_request: Final = AnthropicConfig.transform_request(
            self,
            model=model,
            messages=[_with_guarded_parts_as_text(message, model, guard_tag_suffix) for message in messages],
            optional_params=request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        if guard_tag_suffix is not None:
            anthropic_request["amazon-bedrock-guardrailConfig"] = {"tagSuffix": guard_tag_suffix}

        anthropic_request.pop("model", None)
        anthropic_request.pop("stream", None)
        model_info: Final = deployment_model_info(_LITELLM_PARAMS.validate_python(litellm_params))
        apply_bedrock_invoke_structured_output(
            model=self.native_output_route_model(model),
            request_body=anthropic_request,
            model_info=model_info,
            custom_llm_provider=self.custom_llm_provider or "bedrock",
        )
        strip_unsupported_bedrock_invoke_output_config_keys(
            model=model,
            request_body=anthropic_request,
        )
        if "anthropic_version" not in anthropic_request:
            anthropic_request["anthropic_version"] = self.anthropic_version

        # Hoist `custom.defer_loading` then drop `custom` (Bedrock doesn't support it)
        normalize_custom_field_on_tools(anthropic_request)
        normalize_tool_input_schema_types_for_bedrock_invoke(anthropic_request)
        outbound_tools: Final = tools_without_eager_input_streaming(anthropic_request)
        if outbound_tools is not None:
            anthropic_request["tools"] = outbound_tools
        return anthropic_request

    def _compute_bedrock_invoke_beta_headers(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        headers: dict[str, object],
        thinking: AnthropicThinkingParam | None,
        history_holds_tool_search: bool,
    ) -> list[str]:
        tools: Final = optional_params.get("tools")
        tool_search_used: Final = self.is_tool_search_used(tools) or history_holds_tool_search
        programmatic_tool_calling_used: Final = self.is_programmatic_tool_calling_used(tools)
        input_examples_used: Final = self.is_input_examples_used(tools)
        is_mid_conversation_output_config_used: Final = self.is_mid_conversation_output_config_used(messages)

        client_beta_set: Final = set(get_anthropic_beta_from_headers(headers))
        user_beta_set: Final = (
            client_beta_set
            if "safeguards" in optional_params
            else client_beta_set - {ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value}
        )
        beta_set: Final = set(user_beta_set)
        auto_betas: Final = self.get_anthropic_beta_list(
            model=model,
            optional_params=optional_params,
            computer_tool_used=self.is_computer_tool_used(tools),
            prompt_caching_set=False,
            file_id_used=self.is_file_id_used(messages),
            mcp_server_used=self.is_mcp_server_used(optional_params.get("mcp_servers")),
            custom_llm_provider="bedrock",
            is_mid_conversation_output_config_used=is_mid_conversation_output_config_used,
            thinking=thinking,
        )
        beta_set.update(auto_betas)

        if tool_search_used and not (programmatic_tool_calling_used or input_examples_used):
            beta_set.discard(ANTHROPIC_TOOL_SEARCH_BETA_HEADER)
            if bedrock_supports_tool_search(model):
                beta_set.add("tool-search-tool-2025-10-19")

        if self.is_eager_input_streaming_used(tools):
            beta_set.add(ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER)

        auto_beta_list: Final = filter_and_transform_beta_headers(
            beta_headers=list(beta_set - user_beta_set),
            provider="bedrock",
        )
        return sorted(user_beta_set.union(set(auto_beta_list)))

    def _convert_document_url_sources_to_base64(self, anthropic_request: Mapping[str, object]) -> None:
        """
        Bedrock Invoke does not accept document URL sources. Convert to base64 payloads.
        """
        messages: Final = anthropic_request.get("messages")
        if not isinstance(messages, list):
            return

        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue

            for block in content:
                if not isinstance(block, dict) or block.get("type") != "document":
                    continue
                source = block.get("source")
                if not isinstance(source, dict) or source.get("type") != "url":
                    continue
                source_url = source.get("url")
                if not isinstance(source_url, str):
                    continue

                inferred_format: str | None = None
                if source_url.lower().endswith(".pdf"):
                    inferred_format = "application/pdf"
                base64_url = convert_url_to_base64(url=source_url)
                image_chunk = convert_to_anthropic_image_obj(
                    openai_image_url=base64_url,
                    format=inferred_format,
                )
                block["source"] = {
                    "type": "base64",
                    "media_type": image_chunk["media_type"],
                    "data": image_chunk["data"],
                }

    def _normalize_bedrock_tool_search_tools(self, optional_params: dict[str, object]) -> dict[str, object]:
        """
        Convert tool search entries to the format supported by the Bedrock Invoke API.
        """
        tools: Final = optional_params.get("tools")
        if not tools or not isinstance(tools, list):
            return optional_params

        return {**optional_params, "tools": [_bedrock_tool_search_tool(tool) for tool in tools]}

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response: Final = AnthropicConfig.transform_response(
            self,
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
        body: Final = object_mapping(_DECODED_JSON.validate_python(raw_response.json())) or {}
        trace: Final = object_mapping(body.get(BEDROCK_INVOKE_TRACE_FIELD))
        if trace is not None:
            setattr(response, BEDROCK_INVOKE_TRACE_FIELD, trace)
            logging_obj.record_native_bedrock_guardrail(response)
        return response
