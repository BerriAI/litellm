import json
from collections.abc import Mapping, Sequence
from typing import ClassVar, Final

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.litellm_core_utils.prompt_templates.factory import get_dummy_thought_signature
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.opencode.chat.transformation import OpenCodeGeminiChatConfig, OpenCodeGoGeminiChatConfig
from litellm.llms.opencode.common_utils import OPENCODE_GO_PROVIDER, OPENCODE_PROVIDER, opencode_headers
from litellm.types.router import GenericLiteLLMParams

_FUNCTION_CALL_KEYS: Final = ("functionCall", "function_call")
_THOUGHT_SIGNATURE_KEYS: Final = ("thoughtSignature", "thought_signature")
_OBJECT_ENTRIES: Final = TypeAdapter(list[object])
_SSE_DATA_PREFIX: Final = "data:"
_DEFAULT_STREAM_ERROR_STATUS: Final = 500
_ASYNC_UNARY_ENTRYPOINT_MARKERS: Final = ("agenerate_content",)
_CHAT_PATH_GENERATION_SETTINGS: Final = frozenset(
    ("temperature", "maxOutputTokens", "max_output_tokens", "topP", "top_p", "stopSequences", "stop_sequences")
)
_FUNCTION_CALLING_CONFIG_KEYS: Final = ("functionCallingConfig", "function_calling_config")
_CHAT_PATH_TOOL_MODES: Final = frozenset(("AUTO", "ANY", "NONE"))
_CHAT_PATH_PART_KEYS: Final = frozenset(
    (
        "text",
        "inlineData",
        "inline_data",
        "fileData",
        "file_data",
        "functionCall",
        "function_call",
        "functionResponse",
        "function_response",
    )
)
_FUNCTION_TOOL_KEYS: Final = frozenset(("functionDeclarations", "function_declarations"))
_NATIVE_ONLY_REQUEST_FIELDS: Final = (
    "cachedContent",
    "cached_content",
    "safetySettings",
    "safety_settings",
    "labels",
    "continuationToken",
    "continuation_token",
)


def _entries(value: object) -> Sequence[object] | None:
    return _OBJECT_ENTRIES.validate_python(value) if isinstance(value, (list, tuple)) else None


def _is_unsigned_function_call(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    return (
        fields is not None
        and any(key in fields for key in _FUNCTION_CALL_KEYS)
        and not any(fields.get(key) for key in _THOUGHT_SIGNATURE_KEYS)
    )


def _is_function_call(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    return fields is not None and any(key in fields for key in _FUNCTION_CALL_KEYS)


def _with_signed_function_call(content: object) -> object:
    """Gemini rejects a model turn whose first functionCall part has no thought signature, so a turn the
    caller sent without one gets Google's documented placeholder, as the chat path already sends."""
    turn: Final = as_str_mapping(content)
    parts: Final = None if turn is None or turn.get("role") != "model" else _entries(turn.get("parts"))
    if turn is None or parts is None:
        return content
    first: Final = next((index for index, part in enumerate(parts) if _is_function_call(part)), None)
    if first is None or not _is_unsigned_function_call(parts[first]):
        return content
    signed: Final = {**(as_str_mapping(parts[first]) or {}), "thoughtSignature": get_dummy_thought_signature()}
    return {**turn, "parts": [signed if index == first else part for index, part in enumerate(parts)]}


def _with_signed_function_calls(contents: object) -> object:
    turns: Final = _entries(contents)
    return contents if turns is None else [_with_signed_function_call(turn) for turn in turns]


def _event_error(event: bytes) -> object | None:
    payload: Final = event.decode("utf-8", errors="replace").strip()
    if not payload.startswith(_SSE_DATA_PREFIX):
        return None
    data: Final = loads_json_object(payload[len(_SSE_DATA_PREFIX) :])
    return None if data is None else data.get("error")


def _error_status(error: object) -> int:
    code: Final = (as_str_mapping(error) or {}).get("code")
    return (
        code if isinstance(code, int) and not isinstance(code, bool) and code >= 400 else _DEFAULT_STREAM_ERROR_STATUS
    )


def _error_message(error: object) -> str:
    fields: Final = as_str_mapping(error)
    message: Final = error if fields is None else fields.get("message")
    return message if isinstance(message, str) else json.dumps(error)


def _first_present(fields: Mapping[str, object], names: Sequence[str]) -> object | None:
    return next((fields[name] for name in names if fields.get(name) is not None), None)


def _sets_tool_config_beyond_a_chat_mode(tool_config: object) -> bool:
    """A tool config the chat path cannot carry: anything other than a functionCallingConfig whose only setting is
    one of the modes in ``_CHAT_PATH_TOOL_MODES``, so allowedFunctionNames and VALIDATED stay native."""
    if tool_config is None:
        return False
    fields: Final = {
        key: value for key, value in (as_str_mapping(tool_config) or {"": None}).items() if value is not None
    }
    calling: Final = as_str_mapping(_first_present(fields, _FUNCTION_CALLING_CONFIG_KEYS)) or {}
    settings: Final = {key: value for key, value in calling.items() if value is not None}
    return (
        any(key not in _FUNCTION_CALLING_CONFIG_KEYS for key in fields)
        or any(key != "mode" for key in settings)
        or settings.get("mode", "AUTO") not in _CHAT_PATH_TOOL_MODES
    )


def _is_function_tool(tool: object) -> bool:
    fields: Final = as_str_mapping(tool)
    return fields is not None and all(key in _FUNCTION_TOOL_KEYS for key, value in fields.items() if value is not None)


def _has_a_tool_other_than_functions(tools: object) -> bool:
    """A tool such as googleSearch or codeExecution, which the chat path drops."""
    return not all(_is_function_tool(tool) for tool in (_entries(tools) or (() if tools is None else (tools,))))


def _is_a_part_the_chat_path_keeps(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    return isinstance(part, str) or (
        fields is not None and all(key in _CHAT_PATH_PART_KEYS for key, value in fields.items() if value is not None)
    )


def _is_a_turn_the_chat_path_keeps(turn: object) -> bool:
    fields: Final = as_str_mapping(turn)
    return isinstance(turn, str) or (
        fields is not None and all(_is_a_part_the_chat_path_keeps(part) for part in _entries(fields.get("parts")) or ())
    )


def _has_a_part_the_chat_path_drops(contents: object) -> bool:
    """A part such as executableCode, codeExecutionResult, a thought or a thought signature in the history."""
    return not all(
        _is_a_turn_the_chat_path_keeps(turn)
        for turn in (_entries(contents) or (() if contents is None else (contents,)))
    )


def _has_several_system_parts(system_instruction: object) -> bool:
    return len(_entries((as_str_mapping(system_instruction) or {}).get("parts")) or ()) > 1


def _sets_native_only_control(request_kwargs: Mapping[str, object], generation_config: Mapping[str, object]) -> bool:
    """Whether the request sets anything the chat path would drop. The chat path keeps text, media, function call and function response parts, function tools,
    a tool mode of AUTO, ANY or NONE, a one-part system instruction and the generation settings in ``_CHAT_PATH_GENERATION_SETTINGS``.
    Everything else, such as thinkingConfig, seed, topK, a googleSearch tool, allowedFunctionNames, cachedContent, safetySettings,
    labels and an ``extra_body``, reaches the model only on the native call."""
    return (
        any(key not in _CHAT_PATH_GENERATION_SETTINGS for key, value in generation_config.items() if value is not None)
        or _first_present(request_kwargs, _NATIVE_ONLY_REQUEST_FIELDS) is not None
        or bool(request_kwargs.get("extra_body"))
        or _has_a_tool_other_than_functions(request_kwargs.get("tools"))
        or _has_a_part_the_chat_path_drops(request_kwargs.get("contents"))
        or _has_several_system_parts(_first_present(request_kwargs, ("systemInstruction", "system_instruction")))
        or _sets_tool_config_beyond_a_chat_mode(_first_present(request_kwargs, ("toolConfig", "tool_config")))
    )


def _request_skips_response_cache(request_kwargs: Mapping[str, object]) -> bool:
    controls: Final = as_str_mapping(request_kwargs.get("cache")) or {}
    return request_kwargs.get("caching") is False or (
        controls.get("no-cache") is True and controls.get("no-store") is True
    )


def _is_async_unary_call(request_kwargs: Mapping[str, object]) -> bool:
    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    entrypoints: Final = as_str_mapping(
        (as_str_mapping(getattr(logging_obj, "model_call_details", None)) or {}).get("litellm_params")
    )
    return entrypoints is not None and any(
        entrypoints.get(marker) is True for marker in _ASYNC_UNARY_ENTRYPOINT_MARKERS
    )


def _response_cache_serves(request_kwargs: Mapping[str, object]) -> bool:
    cache: Final = litellm.cache
    if cache is None or _request_skips_response_cache(request_kwargs):
        return False
    return "acompletion" in (cache.supported_call_types or ()) and cache.should_use_cache(**request_kwargs)


class OpenCodeGoogleGenAIConfig(GoogleGenAIConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    _chat_config: ClassVar[type[OpenCodeGeminiChatConfig]] = OpenCodeGeminiChatConfig

    def map_generate_content_optional_params(
        self,
        generate_content_config_dict: Mapping[str, object],
        model: str,
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return dict(generate_content_config_dict)

    def validate_environment(
        self,
        api_key: str | None,
        headers: dict[str, object] | None,  # mutable-ok: mirrors override contract
        model: str,
        litellm_params: GenericLiteLLMParams | dict[str, object] | None,  # mutable-ok: mirrors override contract
    ) -> dict[str, object]:  # mutable-ok: the handler adds the caller's headers to the returned mapping
        return opencode_headers(headers or {}, litellm_params, api_key, model, self.llm_provider)

    def _headers_and_url(
        self, api_base: str | None, model: str, litellm_params: Mapping[str, object], stream: bool
    ) -> tuple[dict[str, object], str]:  # mutable-ok: the handler adds the caller's headers to the returned mapping
        api_key: Final = litellm_params.get("api_key")
        resolved_key: Final = api_key if isinstance(api_key, str) else None
        return (
            self.validate_environment(resolved_key, None, model, dict(litellm_params)),
            self._chat_config().get_complete_url(api_base, resolved_key, model, {}, litellm_params, stream),
        )

    def sync_get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
        stream: bool,
    ) -> tuple[dict[str, object], str]:  # mutable-ok: mirrors override contract
        return self._headers_and_url(api_base, model, litellm_params, stream)

    async def get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
        stream: bool,
    ) -> tuple[dict[str, object], str]:  # mutable-ok: mirrors override contract
        return self._headers_and_url(api_base, model, litellm_params, stream)

    def transform_generate_content_request(
        self,
        model: str,
        contents: object,
        tools: object | None,
        generate_content_config_dict: dict[str, object],  # mutable-ok: mirrors override contract
        system_instruction: object | None = None,
    ) -> dict[str, object]:  # mutable-ok: the handler adds the caller's top level fields to the returned body
        optional_fields: Final = {
            "tools": tools,
            "systemInstruction": system_instruction,
            "generationConfig": generate_content_config_dict,
        }
        return {
            "contents": _with_signed_function_calls(contents),
            **{name: value for name, value in optional_fields.items() if value},
        }

    def stream_event_error(self, event: bytes) -> Exception | None:
        error: Final = _event_error(event)
        if error is None:
            return None
        return BaseLLMException(status_code=_error_status(error), message=_error_message(error))


class OpenCodeGoGoogleGenAIConfig(OpenCodeGoogleGenAIConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER
    _chat_config: ClassVar[type[OpenCodeGeminiChatConfig]] = OpenCodeGoGeminiChatConfig

    def answers_through_chat_completion(
        self, request_kwargs: Mapping[str, object], generation_config: Mapping[str, object]
    ) -> bool:
        """The native call has no response cache, so a request the response cache serves keeps the chat path
        OpenCode Go used before the native call, where a repeat is answered from the cache at no charge.
        A request that sets a control only the native call forwards stays native and is not cached, and so
        does a synchronous SDK call, whose stream the chat path cannot return to a ``for`` loop, and every stream,
        which only the native iterator bills when the caller disconnects."""
        return (
            _is_async_unary_call(request_kwargs)
            and not _sets_native_only_control(request_kwargs, generation_config)
            and _response_cache_serves(request_kwargs)
        )
