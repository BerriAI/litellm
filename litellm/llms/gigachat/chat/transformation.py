"""
GigaChat Chat Transformation

Transforms OpenAI-format requests to GigaChat format and back.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    decoded_json_object,
    iter_items,
    require_attributes,
    require_get,
)
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException, ChatCallTarget
from litellm.llms.gigachat.utils import convert_usage, get_api_base
from litellm.llms.openai_like.dynamic_config import MapsAllowedOpenAIParams
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import Choices, Message, ModelResponse

from ..authenticator import get_access_token
from ..file_handler import upload_file_sync

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_EMPTY_FUNCTION: Final[Mapping[str, object]] = MappingProxyType({})
_JSON_VALUE: Final = TypeAdapter(object)
_CONTENT_PART: Final = TypeAdapter(Mapping[str, object])


class _KeywordFields(TypedDict, total=False, extra_items=object):
    pass


class _SupportsPop(Protocol):
    def pop(self, key: str, default: None, /) -> object: ...


class _MessageSlots(_SupportsPop, Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


def _file_part_data(part: Mapping[str, object]) -> str | None:
    match part:
        case {"type": "file", "file": {"file_data": str() as file_data}} if file_data:
            return file_data
        case _:
            return None


def is_valid_json(value: str) -> bool:
    """Checks whether the value passed is a valid serialized JSON string"""
    try:
        json.loads(value)
    except json.JSONDecodeError:
        return False
    else:
        return True


class GigaChatError(BaseLLMException):
    """GigaChat API error."""


class GigaChatConfig(BaseConfig, MapsAllowedOpenAIParams):
    """
    Configuration class for GigaChat API.

    GigaChat is Sber's (Russia's largest bank) LLM API.

    Supported parameters:
        temperature: Sampling temperature (0-2, default 0.87)
        top_p: Nucleus sampling parameter
        max_tokens: Maximum tokens to generate
        repetition_penalty: Repetition penalty factor
        profanity_check: Enable content filtering
        stream: Enable streaming
    """

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    repetition_penalty: float | None = None
    profanity_check: bool | None = None

    def __init__(
        self,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        repetition_penalty: float | None = None,
        profanity_check: bool | None = None,
    ) -> None:
        config_params: Final[Mapping[str, float | int | bool | None]] = MappingProxyType(
            {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "repetition_penalty": repetition_penalty,
                "profanity_check": profanity_check,
            }
        )
        for key, value in config_params.items():
            if value is not None:
                setattr(self.__class__, key, value)
        # Instance variables for current request context
        self._current_credentials: str | None = None
        self._current_api_base: str | None = None

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """Get complete API URL for chat completions."""
        return join_api_base(get_api_base(api_base), "chat/completions")

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: mutates in place per GigaChat OAuth setup
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: base class contract returns dict for httpx
        """
        Set up headers with OAuth token.
        """
        credentials: Final = api_key or get_secret_str("GIGACHAT_CREDENTIALS") or get_secret_str("GIGACHAT_API_KEY")
        access_token: Final = get_access_token(credentials=credentials, litellm_params=litellm_params)

        self._current_credentials = credentials
        self._current_api_base = api_base

        headers["Authorization"] = f"Bearer {access_token}"
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"

        return headers

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class contract returns list
        """Return list of supported OpenAI parameters."""
        return [
            "stream",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "tools",
            "tool_choice",
            "functions",
            "function_call",
            "response_format",
        ]

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],  # mutable-ok: mutated in place per GigaChat mapping
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: base class contract returns dict
        """Map OpenAI parameters to GigaChat parameters."""
        return self.map_openai_params_allowing(
            non_default_params=dict(non_default_params),
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            allowed_openai_params=(),
        )

    def map_openai_params_allowing(
        self,
        non_default_params: dict[str, object],  # mutable-ok: same caller dicts map_openai_params takes
        optional_params: dict[str, object],  # mutable-ok: mutated in place per GigaChat mapping
        model: str,
        drop_params: bool,
        allowed_openai_params: Collection[str],
    ) -> dict[str, object]:  # mutable-ok: get_optional_params keeps building on the mapped params
        request_params: Final = tool_params_without_hosted_mcp(
            dict(non_default_params),
            model=model,
            route="gigachat",
            drop_params=drop_params,
            handling=self.hosted_mcp_tool_handling(model),
        )
        for param, value in request_params.items():
            if param == "stream":
                optional_params["stream"] = value
            elif param == "temperature":
                # GigaChat: temperature 0 means use top_p=0 instead
                if value == 0:
                    optional_params["top_p"] = 0
                else:
                    optional_params["temperature"] = value
            elif param == "top_p":
                optional_params["top_p"] = value
            elif param in ("max_tokens", "max_completion_tokens"):
                optional_params["max_tokens"] = value
            elif param == "tools":
                # Convert tools to functions format
                if isinstance(value, Sequence):
                    optional_params["functions"] = self._convert_tools_to_functions(value)
            elif param == "tool_choice":
                # Map OpenAI tool_choice to GigaChat function_call
                if isinstance(value, (str, Mapping)):
                    mapped_choice = self._map_tool_choice(value)
                    if mapped_choice is not None:
                        optional_params["function_call"] = mapped_choice
            elif param == "functions":
                optional_params["functions"] = value
            elif param == "function_call":
                optional_params["function_call"] = value
            elif param == "response_format":
                # Handle structured output via function calling
                if isinstance(value, Mapping) and value.get("type") == "json_schema":
                    json_schema = value.get("json_schema", {})
                    schema_name = json_schema.get("name", "structured_output")
                    schema = json_schema.get("schema", {})

                    function_def = {
                        "name": schema_name,
                        "description": f"Output structured response: {schema_name}",
                        "parameters": schema,
                    }

                    existing_functions = optional_params.get("functions")
                    optional_params["functions"] = [
                        *(
                            existing_functions
                            if isinstance(existing_functions, Sequence) and not isinstance(existing_functions, str)
                            else ()
                        ),
                        function_def,
                    ]
                    optional_params["function_call"] = {"name": schema_name}
                    optional_params["_structured_output"] = True
                elif "response_format" not in allowed_openai_params:
                    unmapped_format = as_str_mapping(request_params.get("response_format"))
                    if unmapped_format is None or unmapped_format.get("type") == "text":
                        continue
                    if litellm.drop_params is True or drop_params is True:
                        verbose_logger.warning(
                            "Dropping unsupported response_format=%s for model=%s (drop_params=True) "
                            "because gigachat does not support it.",
                            dict(unmapped_format),
                            model,
                        )
                    else:
                        raise litellm.UnsupportedParamsError(
                            status_code=400,
                            message=(
                                f"gigachat does not support response_format={dict(unmapped_format)}, for model={model}. "
                                "Use response_format type `json_schema`, or to drop it, set "
                                "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
                            ),
                        )

        return optional_params

    def _convert_tools_to_functions(self, tools: Sequence[object]) -> Sequence[dict[str, object]]:
        """Convert OpenAI tools format to GigaChat functions format."""
        return [
            {
                "name": function.get("name", ""),
                "description": function.get("description", ""),
                "parameters": function.get("parameters", {}),
            }
            for function in (
                tool.get("function", _EMPTY_FUNCTION)
                for tool in tools
                if isinstance(tool, dict) and tool.get("type") == "function"
            )
        ]

    def _map_tool_choice(self, tool_choice: str | Mapping[str, object]) -> str | Mapping[str, object] | None:
        """
        Map OpenAI tool_choice to GigaChat function_call format.

        OpenAI format:
        - "auto": Call zero, one, or multiple functions (default)
        - "required": Call one or more functions
        - "none": Don't call any functions
        - {"type": "function", "function": {"name": "get_weather"}}: Force specific function

        GigaChat format:
        - "none": Disable function calls
        - "auto": Automatic mode (default)
        - {"name": "get_weather"}: Force specific function

        Args:
            tool_choice: OpenAI tool_choice value

        Returns:
            GigaChat function_call value or None
        """
        if tool_choice == "none":
            return "none"
        elif tool_choice == "auto":
            return "auto"
        elif tool_choice == "required":
            # GigaChat doesn't have a direct "required" equivalent
            # Use "auto" as the closest behavior
            return "auto"
        elif isinstance(tool_choice, dict):
            # OpenAI format: {"type": "function", "function": {"name": "func_name"}}
            # GigaChat format: {"name": "func_name"}
            if tool_choice.get("type") == "function":
                function_spec: Final = tool_choice.get("function")
                func_name: Final = function_spec.get("name") if isinstance(function_spec, Mapping) else None
                if isinstance(func_name, str) and func_name:
                    return {"name": func_name}

        # Default to None (don't set function_call)
        return None

    def _upload_image(self, image_url: str) -> object:
        """
        Upload image to GigaChat and return file_id.

        Args:
            image_url: URL or base64 data URL of the image

        Returns:
            file_id string or None if upload failed
        """
        try:
            return upload_file_sync(
                image_url=image_url,
                credentials=self._current_credentials,
                api_base=self._current_api_base,
            )
        except Exception as e:
            verbose_logger.error("Failed to upload image: %s", e)
            return None

    def _transform_list_content(self, content: Sequence[object]) -> tuple[str, Sequence[object]]:
        """
        Extract text, image and file attachments from a multimodal message content list.

        Args:
            content: List of content parts (OpenAI multimodal format)

        Returns:
            Tuple of (combined text, list of attachment file ids)
        """
        texts: Final[list[str]] = []  # mutable-ok: accumulator
        attachments: Final[list[object]] = []  # mutable-ok: accumulator
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    image_url: object = part.get("image_url", {})
                    upload_url: str
                    if isinstance(image_url, str):
                        upload_url = image_url
                    else:
                        upload_url = str(image_url.get("url", "")) if isinstance(image_url, dict) else ""
                    if upload_url:
                        file_id = self._upload_image(upload_url)
                        if file_id:
                            attachments.append(file_id)
                elif (file_data := _file_part_data(_CONTENT_PART.validate_python(part))) and (
                    uploaded_file_id := self._upload_image(file_data)
                ):
                    attachments.append(uploaded_file_id)
        text: Final = "\n".join(texts) if texts else ""
        return text, attachments

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: request payload sent to httpx
        """Transform OpenAI request to GigaChat format."""
        giga_messages: Final = self._transform_messages(messages)

        request_data: Final[dict[str, object]] = {
            "model": model.replace("gigachat/", ""),
            "messages": giga_messages,
        }

        for key in [
            "temperature",
            "top_p",
            "max_tokens",
            "stream",
            "repetition_penalty",
            "profanity_check",
        ]:
            if key in optional_params:
                request_data[key] = optional_params[key]

        if "stop" in optional_params:
            request_data["stop"] = optional_params["stop"]
        if "response_format" in optional_params and not optional_params.get("_structured_output"):
            request_data["response_format"] = optional_params["response_format"]

        if "functions" in optional_params:
            request_data["functions"] = optional_params["functions"]
        if "function_call" in optional_params:
            request_data["function_call"] = optional_params["function_call"]

        return request_data

    def _transform_messages(self, messages: Sequence[AllMessageValues]) -> Sequence[dict[str, object]]:
        """Transform OpenAI messages to GigaChat format."""
        transformed: Final[list[dict[str, object]]] = []  # mutable-ok: accumulator for building transformed messages

        for i, msg in enumerate(messages):
            message = dict(msg)

            message.pop("name", None)

            role = message.get("role", "user")
            if role == "developer":
                message["role"] = "system"
            elif role == "system" and i > 0:
                # GigaChat only allows system message as first message
                message["role"] = "user"
            elif role == "tool":
                message["role"] = "function"
                content = message.get("content", "")
                if not isinstance(content, str) or not is_valid_json(content):
                    message["content"] = json.dumps(content, ensure_ascii=False)

            if message.get("content") is None:
                message["content"] = ""

            content = message.get("content")
            if isinstance(content, list):
                message["content"], attachments = self._transform_list_content(content)
                if attachments:
                    message["attachments"] = attachments

            tool_calls = message.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list) and len(tool_calls) > 0:
                tool_call = tool_calls[0]
                func = tool_call.get("function", {})
                args = func.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = _JSON_VALUE.validate_python(json.loads(args))
                    except json.JSONDecodeError:
                        args = {}
                message["function_call"] = {
                    "name": func.get("name", ""),
                    "arguments": args,
                }
                message.pop("tool_calls", None)

            transformed.append(message)

        return transformed

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: Tokenizer | None,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        """Transform GigaChat response to OpenAI format."""
        try:
            response_json: Final = raw_response.json()
        except Exception:
            raise GigaChatError(
                status_code=raw_response.status_code,
                message=f"Invalid JSON response: {raw_response.text}",
            )

        is_structured_output: Final = optional_params.get("_structured_output", False)

        choices: Final[list[Choices]] = []  # mutable-ok: accumulator for building response choices
        for choice in iter_items(require_get(_JSON_VALUE.validate_python(response_json)).get("choices", [])):
            choice_fields = require_get(choice)
            message_data = choice_fields.get("message", {})
            finish_reason = choice_fields.get("finish_reason", "stop")

            function_call = (
                decoded_json_object(message_data).get("function_call") if finish_reason == "function_call" else None
            )
            if function_call:
                func_call = decoded_json_object(function_call)
                args = func_call.get("arguments", {})
                args_mapping = as_str_mapping(args)
                message_slots = require_attributes(message_data, _MessageSlots, "__setitem__", "pop")

                if is_structured_output:
                    message_slots["content"] = (
                        json.dumps(args_mapping, ensure_ascii=False) if args_mapping is not None else str(args)
                    )
                    finish_reason = "stop"
                else:
                    arguments = json.dumps(args_mapping, ensure_ascii=False) if args_mapping is not None else args
                    message_slots["tool_calls"] = [
                        {
                            "id": f"call_{uuid.uuid4().hex[:24]}",
                            "type": "function",
                            "function": {
                                "name": func_call.get("name", ""),
                                "arguments": arguments,
                            },
                        }
                    ]
                    finish_reason = "tool_calls"
                message_slots.pop("function_call", None)

            require_attributes(message_data, _SupportsPop, "pop").pop("functions_state_id", None)
            message_fields = require_get(message_data)

            choices.append(
                Choices(
                    **_KeywordFields(
                        index=choice_fields.get("index", 0),
                        message=Message(
                            **_KeywordFields(
                                role=message_fields.get("role", "assistant"),
                                content=message_fields.get("content"),
                                tool_calls=message_fields.get("tool_calls"),
                            )
                        ),
                        finish_reason=finish_reason,
                    )
                )
            )

        # Build usage
        usage_data: Final = response_json.get("usage", {})
        usage: Final = convert_usage(usage_data)

        model_response.id = response_json.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}")
        model_response.created = response_json.get("created", int(time.time()))
        model_response.model = model
        model_response.choices = choices
        setattr(model_response, "usage", usage)

        return model_response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        """Return GigaChat error class."""
        return GigaChatError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        """Return streaming response iterator."""
        from .streaming import GigaChatModelResponseIterator

        return GigaChatModelResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key
            or litellm.api_key
            or litellm.gigachat_key
            or get_secret_str("GIGACHAT_API_KEY")
            or get_secret_str("GIGACHAT_CREDENTIALS"),
            headers=target.headers or litellm.headers or {},
        )
