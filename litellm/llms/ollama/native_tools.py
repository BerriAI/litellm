from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Final
from urllib.parse import urlsplit

from httpx import Response
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_inline_remote_media,
    inline_remote_image_urls,
    inline_remote_media,
)
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.llms.ollama.chat.transformation import OllamaChatCompletionResponseIterator, OllamaChatConfig
from litellm.llms.ollama.common_utils import convert_image, server_lists_tools_for_model
from litellm.llms.ollama.completion.transformation import OllamaConfig, generate_api_base
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, ModelResponseStream, generate_id

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


@with_config(ConfigDict(extra="allow", strict=True))
class _ToolProperty(TypedDict):
    type: ReadOnly[NotRequired[str | Sequence[str] | None]]
    description: ReadOnly[NotRequired[str | None]]
    enum: ReadOnly[NotRequired[Sequence[object] | None]]
    anyOf: ReadOnly[NotRequired[Sequence["_ToolProperty"] | None]]
    properties: ReadOnly[NotRequired[Mapping[str, "_ToolProperty"] | None]]
    required: ReadOnly[NotRequired[Sequence[str] | None]]


@with_config(ConfigDict(extra="allow", strict=True))
class _ToolParameters(TypedDict):
    type: ReadOnly[NotRequired[str | None]]
    properties: ReadOnly[NotRequired[Mapping[str, _ToolProperty] | None]]
    required: ReadOnly[NotRequired[Sequence[str] | None]]


@with_config(ConfigDict(extra="allow", strict=True))
class _ToolFunction(TypedDict):
    name: ReadOnly[str]
    description: ReadOnly[NotRequired[str | None]]
    parameters: ReadOnly[NotRequired[_ToolParameters | None]]


@with_config(ConfigDict(extra="allow", strict=True))
class _Tool(TypedDict):
    function: ReadOnly[_ToolFunction]


_TOOLS: Final = TypeAdapter(Sequence[_Tool])
_DECODED_JSON: Final = TypeAdapter(object)
_GENERATE_ONLY_FIELDS: Final = frozenset({"prompt", "suffix", "system", "template", "context", "raw", "images"})


class OllamaNativeToolsConfig(OllamaChatConfig):
    _route: ClassVar[str] = "ollama"

    @property
    def uses_async_transform_request(self) -> bool:
        return True

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        return self.transform_request(
            model=model,
            messages=await async_inline_remote_media(messages, should_inline=inline_remote_image_urls),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        request: Final = super().transform_request(
            model=model,
            messages=inline_remote_media(messages, should_inline=inline_remote_image_urls),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        return {
            **request,
            "messages": [_with_readable_images(sent) for sent in as_object_list(request["messages"]) or ()],
        }

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response: Final = super().transform_response(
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
        reply: Final = response.choices[0].message
        if reply.tool_calls and not reply.content:
            reply.content = None
        return response

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(_ollama_server(api_base), "api/chat")

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return OllamaConfig().resolve_chat_call_target(target)

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "OllamaNativeToolsResponseIterator":
        return OllamaNativeToolsResponseIterator(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )


class OllamaNativeToolsResponseIterator(OllamaChatCompletionResponseIterator):
    @cached_property
    def response_id(self) -> str:
        return generate_id()

    def chunk_parser(self, chunk: dict[str, object]) -> ModelResponseStream:  # mutable-ok: base iterator signature
        parsed: Final = super().chunk_parser(  # pyright: ignore[reportUnknownMemberType]  # base takes a bare dict
            _with_tool_call_ids(chunk)
        )
        return parsed.model_copy(update={"id": self.response_id})


def _ollama_server(api_base: str | None) -> str:
    base: Final = generate_api_base(api_base).rstrip("/")
    return base.removesuffix("/api/generate") if urlsplit(base).path.endswith("/api/generate") else base


def _with_tool_call_ids(chunk: dict[str, object]) -> dict[str, object]:  # mutable-ok: base iterator signature
    message: Final = as_str_mapping(chunk.get("message")) or {}
    tool_calls: Final = as_object_list(message.get("tool_calls"))
    if not tool_calls:
        return chunk
    identified: Final = [{"id": f"call_{uuid.uuid4()}", **(as_str_mapping(call) or {})} for call in tool_calls]
    return {**chunk, "message": {**message, "tool_calls": identified}}


def _with_readable_images(message: object) -> object:
    fields: Final = as_str_mapping(message)
    images: Final = as_object_list(fields.get("images")) if fields is not None else None
    if fields is None or not images:
        return message
    return {**fields, "images": [convert_image(image) if isinstance(image, str) else image for image in images]}


def _needs_the_generate_endpoint(response_format: object, provider_params: Mapping[str, object]) -> bool:
    extra_body: Final = as_str_mapping(provider_params.get("extra_body")) or {}
    asks_for_text: Final = (as_str_mapping(response_format) or {}).get("type") == "text"
    asks_for_a_format: Final = (
        (response_format is not None and not asks_for_text)
        or provider_params.get("format") is not None
        or extra_body.get("format") is not None
    )
    return asks_for_a_format or not _GENERATE_ONLY_FIELDS.isdisjoint(extra_body)


def _fits_ollama_tools(tools: object) -> bool:
    try:
        return len(_TOOLS.validate_python(tools)) > 0
    except ValidationError:
        return False


def _is_json_other_than_an_object(arguments: object) -> bool:
    try:
        decoded: Final[object] = _DECODED_JSON.validate_json(arguments) if isinstance(arguments, str) else arguments
    except ValidationError:
        return False
    return decoded is not None and as_str_mapping(decoded) is None


def _fits_ollama_tool_call(call: object) -> bool:
    fields: Final = as_str_mapping(call) or {}
    function: Final = as_str_mapping(fields.get("function")) or {}
    return fields.get("type") == "function" and not _is_json_other_than_an_object(function.get("arguments"))


def _fits_ollama_message(message: object) -> bool:
    fields: Final = as_str_mapping(message) or {}
    return (
        fields.get("role") != "function"
        and not fields.get("function_call")
        and all(map(_fits_ollama_tool_call, as_object_list(fields.get("tool_calls")) or ()))
    )


def _awaits_a_reply(messages: Sequence[object]) -> bool:
    roles: Final = tuple((as_str_mapping(message) or {}).get("role") for message in messages)
    return "user" in roles and roles[-1] != "assistant"


def native_tools_config(
    *,
    model: str,
    messages: Sequence[object],
    tools: object,
    tool_choice: object,
    response_format: object,
    provider_params: Mapping[str, object],
    custom_prompts: Collection[str],
    api_base: str | None,
    bearer: str | None,
) -> OllamaNativeToolsConfig | None:
    if tool_choice not in (None, "auto", "none") or _needs_the_generate_endpoint(response_format, provider_params):
        return None
    if not _awaits_a_reply(messages) or not all(map(_fits_ollama_message, messages)) or not _fits_ollama_tools(tools):
        return None
    if model in (custom_prompts or litellm.custom_prompt_dict):  # pyright: ignore[reportUnknownMemberType]  # bare dict
        return None
    return OllamaNativeToolsConfig() if server_lists_tools_for_model(model, _ollama_server(api_base), bearer) else None
