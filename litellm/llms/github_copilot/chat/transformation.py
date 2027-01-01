import json
import os
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast  # noqa: TID251  # spread dict loses the role literal without a cast

import httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_text_only_content_lists_as_str,
    without_text_offsets,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    drop_non_python_regex_patterns,
    schema_has_node_matching,
    tool_with_sanitized_parameters,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.llms.openai.openai import OpenAIConfig, WarningLogger
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallChunk
from litellm.types.utils import ModelResponse

from ..authenticator import Authenticator
from ..common_utils import (
    DEFAULT_GITHUB_COPILOT_API_BASE,
    GetAccessTokenError,
    get_copilot_default_headers,
    pin_session_authorization,
    with_caller_headers,
)
from ..per_user_auth import require_github_copilot_user_session
from ..usage import chat_usage_with_copilot_cache

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding

_DECODED_JSON: Final = TypeAdapter(object)
_UNSAFE_SCHEMA_KEYWORDS: Final = frozenset({"$ref", "oneOf", "not", "if", "then", "else"})


def _skip_schema_sanitization(node: Mapping[str, object]) -> bool:
    return not _UNSAFE_SCHEMA_KEYWORDS.isdisjoint(node) or (
        isinstance(node.get("additionalProperties"), dict) and bool(as_str_mapping(node.get("patternProperties")))
    )


def _sanitize_tool_schema(schema: Mapping[str, object]) -> Mapping[str, object]:
    if schema_has_node_matching(schema, _skip_schema_sanitization):
        return schema
    return drop_non_python_regex_patterns(schema)


def _block_cache_control(message: Mapping[str, object]) -> object:
    if "cache_control" in message:
        return None
    parts: Final = as_object_list(message.get("content"))
    return next(
        (
            block["cache_control"]
            for part in reversed(parts or ())
            if (block := as_str_mapping(part)) is not None and "cache_control" in block
        ),
        None,
    )


def _system_message_for_copilot(message: AllMessageValues, role: str) -> AllMessageValues:
    (normalized,) = handle_messages_with_text_only_content_lists_as_str((message,))
    if normalized is message and role == "system":
        return message
    cache_control: Final = _block_cache_control(message) if normalized is not message else None
    return cast(  # cast-ok: keeps the message fields with a valid Copilot role and optional cache marker
        AllMessageValues,
        {**normalized, "role": role, **({"cache_control": cache_control} if cache_control is not None else {})},
    )


def _tool_message_for_copilot(message: AllMessageValues) -> AllMessageValues:
    (normalized,) = handle_messages_with_text_only_content_lists_as_str((message,))
    cache_control: Final = _block_cache_control(message) if normalized is not message else None
    if cache_control is None:
        return normalized
    return cast(  # cast-ok: keeps the flattened tool message with the cache marker its text parts carried
        AllMessageValues, {**normalized, "cache_control": cache_control}
    )


def _message_for_copilot(message: AllMessageValues, system_role: str) -> AllMessageValues:
    match message.get("role"):
        case "system":
            return _system_message_for_copilot(message, system_role)
        case "tool":
            return _tool_message_for_copilot(message)
        case _:
            return message


class GithubCopilotConfig(OpenAIConfig):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        custom_llm_provider: str = "openai",
    ) -> None:
        super().__init__()
        self.authenticator = Authenticator()

    def api_base_without_login(self, api_base: str | None = None) -> str:
        return (
            api_base
            or self.authenticator.get_api_base()
            or os.getenv("GITHUB_COPILOT_API_BASE")
            or DEFAULT_GITHUB_COPILOT_API_BASE
        )

    def _get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
    ) -> tuple[str | None, str | None, str]:
        dynamic_api_base: Final = self.api_base_without_login(api_base)
        try:
            dynamic_api_key: Final = self.authenticator.get_api_key()
        except GetAccessTokenError as e:
            raise AuthenticationError(
                model=model,
                llm_provider=custom_llm_provider,
                message=str(e),
            )
        return dynamic_api_base, dynamic_api_key, custom_llm_provider

    def get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
    ) -> tuple[str | None, str | None, str]:
        return self._get_openai_compatible_provider_info(model, api_base, api_key, custom_llm_provider)

    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
    ) -> list[AllMessageValues]:
        import litellm

        role: Final = "system" if litellm.disable_copilot_system_to_assistant else "assistant"
        return [_message_for_copilot(without_text_offsets(message), role) for message in messages]

    def _transform_chat_request_params(
        self, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
    ) -> Mapping[str, object]:
        tools: Final = as_object_list(optional_params.get("tools"))
        if litellm_params.get("custom_llm_provider") != "github_copilot" or tools is None:
            return optional_params
        sanitized: Final = [
            tool_with_sanitized_parameters(tool_map, _sanitize_tool_schema)
            if (tool_map := as_str_mapping(tool)) is not None
            else tool
            for tool in tools
        ]
        return MappingProxyType({**optional_params, "tools": sanitized})

    def _copilot_headers(self, session_token: str | None) -> Mapping[str, str]:
        if session_token is not None:
            return get_copilot_default_headers(session_token)
        try:
            return get_copilot_default_headers(self.authenticator.get_api_key())
        except GetAccessTokenError:
            return {}

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        parent_headers: Final = cast(  # cast-ok: the parent validate_environment returns a plain dict at runtime
            "dict[str, str]",
            super().validate_environment(headers, model, messages, optional_params, litellm_params, api_key, api_base),
        )
        user_session: Final = require_github_copilot_user_session(
            cast("dict[str, object]", litellm_params)  # cast-ok: litellm_params arrives as an untyped request dict
        )
        session_token: Final = user_session.token if user_session is not None else None
        validated_headers: Final = with_caller_headers(self._copilot_headers(session_token), parent_headers)
        if user_session is not None:
            # the caller's stored session token wins unconditionally, even over a
            # caller-supplied api_key or the parent's placeholder Authorization
            pin_session_authorization(validated_headers, user_session.token, user_session.integration_id)

        # Add X-Initiator header based on message roles
        initiator: Final = self._determine_initiator(messages)
        validated_headers["X-Initiator"] = initiator

        # Add Copilot-Vision-Request header if request contains images
        if self._has_vision_content(messages):
            validated_headers["Copilot-Vision-Request"] = "true"

        return validated_headers

    @staticmethod
    def _extra_reasoning_params(model: str, base_params: Sequence[str]) -> tuple[str, ...]:
        """Return reasoning params Copilot adds beyond `OpenAIConfig` own params."""
        from litellm.utils import supports_reasoning

        model_lower: Final = model.lower()
        is_claude: Final = "claude" in model_lower
        model_supports_reasoning: Final = supports_reasoning(
            model=model,
            custom_llm_provider="github_copilot",
        ) or (is_claude and supports_reasoning(model=model_lower))
        if not model_supports_reasoning:
            return ()

        extras: Final[list[str]] = []
        if is_claude and "thinking" not in base_params:
            extras.append("thinking")
        if "reasoning_effort" not in base_params:
            extras.append("reasoning_effort")
        return tuple(extras)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get supported OpenAI parameters for GitHub Copilot.

        Includes `reasoning_effort` for any Copilot model whose catalog entry
        declares `supports_reasoning`, and `thinking` for reasoning-capable
        Claude models.
        """
        base_params: Final = super().get_supported_openai_params(model)
        extras: Final = self._extra_reasoning_params(model, base_params)
        if not extras:
            return base_params
        return [*base_params, *extras]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: OpenAIConfig.map_openai_params signature
        optional_params: dict[str, object],  # mutable-ok: OpenAIConfig.map_openai_params signature
        model: str,
        drop_params: bool,
        *,
        reasoning_drop_logger: WarningLogger = verbose_logger,
        declared_reasoning_efforts: Collection[str] | None = None,
        allowed_openai_params: Collection[str] = (),
    ) -> dict[str, object]:  # mutable-ok: OpenAIConfig.map_openai_params signature
        mapped_params: Final[dict[str, object]] = super().map_openai_params(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # OpenAIConfig.map_openai_params returns bare dict  # mutable-ok: mutates and returns optional_params
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            reasoning_drop_logger=reasoning_drop_logger,
            declared_reasoning_efforts=declared_reasoning_efforts,
            allowed_openai_params=allowed_openai_params,
        )
        # Fast path: skip catalog lookup when no extra Copilot reasoning param is pending.
        if not any(
            param in non_default_params and non_default_params[param] is not None and param not in mapped_params
            for param in ("reasoning_effort", "thinking")
        ):
            return mapped_params

        # Only forward params that OpenAIConfig itself does not handle (i.e. non-o-series /
        # non-gpt-5 reasoning models). Params already in super().get_supported_openai_params
        # are validated and potentially dropped by OpenAIConfig and must not be re-added.
        base_params: Final = super().get_supported_openai_params(model)
        for param in self._extra_reasoning_params(model, base_params):
            value = non_default_params.get(param)
            if value is not None and param not in mapped_params:
                mapped_params[param] = value
        return mapped_params

    def _determine_initiator(self, messages: list[AllMessageValues]) -> str:
        """
        Determine if request is user or agent initiated based on message roles.
        Returns 'agent' if any message has role 'tool' or 'assistant', otherwise 'user'.
        """
        for message in messages:
            role = message.get("role")
            if role in ["tool", "assistant"]:
                return "agent"
        return "user"

    def _has_vision_content(self, messages: list[AllMessageValues]) -> bool:
        """
        Check if any message contains vision content (images).
        Returns True if any message has content with vision-related types, otherwise False.

        Checks for:
        - image_url content type (OpenAI format)
        - Content items with type 'image_url'
        """
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                # Check if any content item indicates vision content
                for content_item in content:
                    if isinstance(content_item, dict):
                        # Check for image_url field (direct image URL)
                        if "image_url" in content_item:
                            return True
                        # Check for type field indicating image content
                        content_type = content_item.get("type")
                        if content_type == "image_url":
                            return True
        return False

    @staticmethod
    def _parse_anthropic_native_content(
        content_blocks: list[object],
    ) -> tuple[str, list[ChatCompletionToolCallChunk], Sequence[object] | None]:
        """
        Parse Anthropic-native content blocks into OpenAI-compatible fields.

        Concatenates all text blocks, extracts tool_use blocks as tool_calls, and
        preserves thinking blocks when present.
        """
        (
            text_content,
            _citations,
            thinking_blocks,
            _reasoning_content,
            tool_calls,
            _web_search_results,
            _tool_results,
            _compaction_blocks,
        ) = AnthropicConfig().extract_response_content(completion_response={"content": content_blocks})
        return text_content, tool_calls, thinking_blocks

    @staticmethod
    def _normalize_anthropic_usage(usage: Mapping[str, object]) -> dict[str, object]:
        normalized: Final = dict(usage)
        if "output_tokens" in usage and "completion_tokens" not in usage:
            normalized["completion_tokens"] = usage["output_tokens"]
        if isinstance(input_tokens := usage.get("input_tokens"), int) and "prompt_tokens" not in usage:
            cache_tokens: Final = sum(
                count
                for key in ("cache_read_input_tokens", "cache_creation_input_tokens")
                if isinstance(count := usage.get(key), int)
            )
            normalized["prompt_tokens"] = input_tokens + cache_tokens
            completion_tokens: Final = normalized.get("completion_tokens")
            if (
                cache_tokens > 0
                and isinstance(completion_tokens, int)
                and usage.get("total_tokens") == input_tokens + completion_tokens
            ):
                normalized["total_tokens"] = input_tokens + cache_tokens + completion_tokens
        if "total_tokens" not in normalized:
            normalized["total_tokens"] = sum(
                total_count
                for key in ("prompt_tokens", "completion_tokens")
                if isinstance(total_count := normalized.get(key), int)
            )
        return normalized

    @classmethod
    def _synthesize_choices_for_anthropic_native(cls, response_json: dict[str, object]) -> dict[str, object]:
        """
        Synthesize a `choices` array from an Anthropic-native Copilot response.

        Newer Copilot Claude models (e.g. opus-4.7, opus-4.8) return content
        blocks and `stop_reason` without an OpenAI-style `choices` array, and the
        max_tokens=1 probe returns no content at all. Returns the response
        unchanged when it already carries choices.

        See: https://github.com/BerriAI/litellm/issues/29391
        """
        if response_json.get("choices"):
            return response_json

        raw_content: Final = response_json.get("content")
        blocks: Final = as_object_list(raw_content)
        content, tool_calls, thinking_blocks = (
            cls._parse_anthropic_native_content(list(blocks))
            if blocks is not None
            else (raw_content if isinstance(raw_content, str) else "", (), None)
        )

        stop_reason: Final = response_json.get("stop_reason")
        finish_reason_map: Final = {
            "end_turn": "stop",
            "max_tokens": "length",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }
        if tool_calls:
            finish_reason = "tool_calls"
        elif isinstance(stop_reason, str) and stop_reason in finish_reason_map:
            finish_reason = finish_reason_map[stop_reason]
        elif content:
            finish_reason = "stop"
        else:
            finish_reason = "length"

        message: Final[dict[str, object]] = {
            "role": "assistant",
            "content": content if content or not tool_calls else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if thinking_blocks:
            message["thinking_blocks"] = thinking_blocks

        synthesized: Final[dict[str, object]] = {
            **response_json,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        }
        usage: Final = as_str_mapping(response_json.get("usage"))
        if usage is not None:
            synthesized["usage"] = cls._normalize_anthropic_usage(usage)
        return synthesized

    def transform_parsed_response_dict(self, parsed_response: dict[str, object]) -> dict[str, object]:
        """
        Repair the OpenAI-SDK-parsed response on the handler path that bypasses
        transform_response. See: https://github.com/BerriAI/litellm/issues/30927
        """
        usage: Final = as_str_mapping(parsed_response.get("usage"))
        normalized_usage: Final = (
            chat_usage_with_copilot_cache(usage, parsed_response.get("copilot_usage")) if usage is not None else usage
        )
        with_cache: Final = (
            {**parsed_response, "usage": normalized_usage} if normalized_usage is not usage else parsed_response
        )
        return self._synthesize_choices_for_anthropic_native(with_cache)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: "ModelResponse",
        logging_obj: "LiteLLMLoggingObj",
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Encoding | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        try:
            decoded_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            return super().transform_response(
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

        response_json: Final = dict(decoded_json_object(decoded_response))
        normalized: Final = self.transform_parsed_response_dict(response_json)
        if normalized is not response_json:
            raw_response = httpx.Response(
                status_code=raw_response.status_code,
                headers=raw_response.headers,
                content=json.dumps(normalized).encode(),
            )

        return super().transform_response(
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
