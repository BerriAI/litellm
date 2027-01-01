"""
Support for gpt model family
"""

import asyncio
import json
from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping, Sequence
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Optional, Protocol, cast, overload
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm.constants import OPENAI_SYSTEM_MESSAGES_FIRST_PROVIDERS
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    drops_unsupported_params,
    map_finish_reason,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    decoded_json,
    extract_reasoning_content,
    handle_invalid_parallel_tool_calls,
    should_convert_tool_call_to_json_mode,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    drop_tool_reference_parts_from_tool_messages,
    fill_empty_content_on_reasoning_only_assistant_messages,
    get_tool_call_names,
    hoist_images_from_tool_messages,
    message_with_file_parts_as_image_urls,
    messages_with_file_parts_as_image_urls,
    strip_litellm_response_only_fields,
    strip_replayed_tool_call_response_only_fields,
    system_messages_first,
    with_text_offsets_beside_thinking_blocks,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_convert_url_to_base64,
    async_fetch_urls_to_base64,
    convert_url_to_base64,
    file_id_urls_before_an_unreadable_part,
    has_file_id_urls,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    drop_non_python_regex_patterns,
    flatten_combinators_and_drop_non_python_regex_patterns,
    strict_response_format_update,
    tool_with_sanitized_parameters,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    place_mid_conversation_system,
    split_leading_system_run,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    chat_completion_prompt_cache_breakpoints_for_wire,
    with_only_content_part_prompt_cache_breakpoints,
    without_prompt_cache_breakpoints,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers, provider_oauth_token
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.base_utils import (
    BaseLLMModelInfo,
    hoist_developer_messages_into_leading_system_message,
    map_developer_role_to_system_role,
)
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionFileObject,
    ChatCompletionFileObjectFile,
    ChatCompletionImageObject,
    ChatCompletionImageUrlObject,
    OpenAIChatCompletionChoices,
    OpenAIMessageContentListBlock,
)
from litellm.types.utils import (
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    Message,
    ModelResponse,
    ModelResponseStream,
    chat_completion_tool_call_from_dict,
)
from litellm.utils import convert_to_model_response_object, declares_system_first

from ..common_utils import (
    OpenAIError,
    RelayOnlyBodyOpenAIError,
    openai_api_base_from_secrets,
    without_cache_control,
)
from ..workload_identity import get_workload_identity_bearer_token, resolve_openai_workload_identity_config

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.llms.base_llm.base_utils import BaseTokenCounter
    from litellm.types.llms.openai import ChatCompletionToolParam

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_NO_TOOLS_UPDATE: Final[Mapping[str, object]] = MappingProxyType({})
_NO_RESPONSE_FORMAT_UPDATE: Final[Mapping[str, object]] = MappingProxyType({})

_ROLES_WHOSE_FILES_ARE_DOWNLOADED: Final = ("user", "tool")
_PDF_URL_STARTS: Final = ("https://", "http://", "www.")
_NOTHING_PREFETCHED: Final[Mapping[str, "str | litellm.ImageFetchError"]] = MappingProxyType({})
_prefetched_pdf_urls: Final[ContextVar[Mapping[str, "str | litellm.ImageFetchError"]]] = ContextVar(
    "prefetched_pdf_urls"
)


def _pdf_data_url(url: str) -> str:
    prefetched: Final = _prefetched_pdf_urls.get(_NOTHING_PREFETCHED).get(url)
    if isinstance(prefetched, litellm.ImageFetchError):
        raise prefetched
    return prefetched if prefetched is not None else convert_url_to_base64(url)


def _resolved_openai_api_base(api_base: str | None) -> str | None:
    return api_base or litellm.api_base or openai_api_base_from_secrets()


def targets_openai_hosted_endpoint(custom_llm_provider: str | None, api_base: str | None) -> bool:
    if custom_llm_provider != "openai":
        return False
    resolved_api_base: Final = _resolved_openai_api_base(api_base)
    if not resolved_api_base:
        return True
    hostname: Final = urlparse(resolved_api_base).hostname
    if hostname is None:
        return True
    return hostname == "openai.com" or hostname.endswith(".openai.com")


GEMINI_API_HOST: Final = "generativelanguage.googleapis.com"
VERTEX_AI_GLOBAL_HOST: Final = "aiplatform.googleapis.com"
VERTEX_AI_REGIONAL_HOST_SUFFIX: Final = "-aiplatform.googleapis.com"
GENERIC_OPENAI_COMPATIBLE_PROVIDERS: Final = frozenset({"openai", "custom_openai"})


def _targets_google_openai_compatible_endpoint(custom_llm_provider: str | None, api_base: str | None) -> bool:
    if custom_llm_provider not in GENERIC_OPENAI_COMPATIBLE_PROVIDERS:
        return False
    resolved_api_base: Final = _resolved_openai_api_base(api_base)
    if not resolved_api_base:
        return False
    hostname: Final = urlparse(resolved_api_base).hostname
    if hostname is None:
        return False
    return hostname in (GEMINI_API_HOST, VERTEX_AI_GLOBAL_HOST) or hostname.endswith(VERTEX_AI_REGIONAL_HOST_SUFFIX)


_GEMINI_COST_MAP_PROVIDERS: Final = frozenset({"gemini", "vertex_ai-language-models"})


def _mapping_or_empty(node: object) -> Mapping[str, object]:
    return node if isinstance(node, Mapping) else {}  # pyright: ignore[reportUnknownVariableType]  # read per key


def _untyped_cost_map() -> object:
    return litellm.model_cost  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # loaded untyped


def _cost_map_entry(model: str) -> Mapping[str, object]:
    return _mapping_or_empty(_mapping_or_empty(_untyped_cost_map()).get(model))


def _is_gemini_model_on_generic_openai_compatible_provider(custom_llm_provider: str | None, model: str) -> bool:
    if custom_llm_provider not in GENERIC_OPENAI_COMPATIBLE_PROVIDERS:
        return False
    if _cost_map_entry(model).get("litellm_provider") in _GEMINI_COST_MAP_PROVIDERS:
        return True
    return "gemini" in model.lower()


def _tool_result_file_parts_as_image_urls(messages: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...]:
    return tuple(
        cast(AllMessageValues, message_with_file_parts_as_image_urls(message))  # cast-ok: same message, image parts
        if message["role"] == "tool"
        else message
        for message in messages
    )


def _messages_for_endpoint(
    messages: Sequence[AllMessageValues], custom_llm_provider: str | None, api_base: str | None, model: str
) -> Sequence[AllMessageValues]:
    if _targets_google_openai_compatible_endpoint(custom_llm_provider, api_base):
        return messages_with_file_parts_as_image_urls(messages)
    if _is_gemini_model_on_generic_openai_compatible_provider(custom_llm_provider, model):
        return _tool_result_file_parts_as_image_urls(messages)
    return messages


def _roles(messages: Sequence[AllMessageValues]) -> tuple[str, ...]:
    return tuple(message["role"] for message in messages)


def _placed_for_system_first_model(messages: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...]:
    leading, conversation = split_leading_system_run(hoist_developer_messages_into_leading_system_message(messages))
    return (*leading, *place_mid_conversation_system(conversation, supports_mid_conversation_system=False))


def translate_developer_role_for_openai_compatible_endpoint(
    messages: Sequence[AllMessageValues],
    *,
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None,
    model_info: object,
) -> Sequence[AllMessageValues]:
    in_place: Final = map_developer_role_to_system_role(messages=messages)
    if targets_openai_hosted_endpoint(custom_llm_provider, api_base):
        return in_place
    if not any(message["role"] in ("system", "developer") for message in messages[1:]):
        return in_place
    if not declares_system_first(model, custom_llm_provider, model_info):
        return in_place
    placed: Final = _placed_for_system_first_model(messages)
    if _roles(placed) == _roles(in_place):
        return in_place
    return placed


_OBJECT_MAPPING: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_CHOICE_MAPPINGS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_DECODED_JSON: Final = TypeAdapter(object)
_OBJECTS: Final = TypeAdapter(tuple[object, ...])


class _ModelResponseStreamFields(TypedDict, total=False, extra_items=object):
    pass


class _SupportsGetWithDefault(Protocol):
    def get(self, key: str, default: str, /) -> object: ...


def _litellm_params_str(litellm_params: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = litellm_params.get(key) if litellm_params is not None else None
    return value if isinstance(value, str) else None


def _drops_params(litellm_params: Mapping[str, object]) -> bool:
    return drops_unsupported_params(litellm_params.get("drop_params"))


def names_claude(model: str, litellm_params: Mapping[str, object]) -> bool:
    base_model: Final = litellm_params.get("base_model")
    return "claude" in model.lower() or (isinstance(base_model, str) and "claude" in base_model.lower())


def _claude_messages_within_cache_control_cap(
    model: str,
    messages: Sequence[AllMessageValues],
    tools: Sequence["ChatCompletionToolParam"] | None,
    litellm_params: Mapping[str, object],
    request_params: Mapping[str, object],
) -> Sequence[AllMessageValues]:
    if not names_claude(model, litellm_params) or not _drops_params(litellm_params):
        return messages
    from litellm.integrations.anthropic_cache_control_hook import messages_within_cache_control_cap

    return list(messages_within_cache_control_cap(messages, tools, request_params.get("cache_control"), request_params))


def _tools_without_prompt_cache_breakpoints(tools: object) -> object:
    if not isinstance(tools, list):
        return tools
    return [
        without_prompt_cache_breakpoints(_OBJECT_MAPPING.validate_python(tool)) if isinstance(tool, dict) else tool
        for tool in _OBJECTS.validate_python(tools)
    ]


def _prompt_cache_options(optional_params: Mapping[str, object]) -> object | None:
    try:
        extra_body: Final = _OBJECT_MAPPING.validate_python(optional_params.get("extra_body"))
    except ValidationError:
        return None
    return extra_body.get("prompt_cache_options")


def _models_url(api_base: str | None) -> str:
    base_url: Final = httpx.URL((api_base.strip() if api_base else None) or "https://api.openai.com/v1")
    path: Final = base_url.path.rstrip("/").removesuffix("/chat/completions")
    models_path: Final = path if path.endswith("/models") else f"{path}/models" if path else "/v1/models"
    return str(base_url.copy_with(path=models_path))


def _litellm_params_mapping(litellm_params: Mapping[str, object] | None, key: str) -> Mapping[str, object] | None:
    if litellm_params is None:
        return None
    value: Final = litellm_params.get(key)
    if value is None:
        return None
    try:
        return _OBJECT_MAPPING.validate_python(value)
    except ValidationError:
        return None


def _litellm_params_ssl_verify(litellm_params: Mapping[str, object] | None) -> bool | str | None:
    value: Final = litellm_params.get("ssl_verify") if litellm_params is not None else None
    return value if isinstance(value, (bool, str)) else None


def _deployment_headers(litellm_params: Mapping[str, object] | None) -> Mapping[str, object] | None:
    headers: Final = _litellm_params_mapping(litellm_params, "headers") or {}
    extra_headers: Final = _litellm_params_mapping(litellm_params, "extra_headers") or {}
    if not headers and not extra_headers:
        return _OBJECT_MAPPING.validate_python(litellm.headers) if litellm.headers else None
    overridden: Final = frozenset(name.lower() for name in extra_headers)
    kept: Final = {name: value for name, value in headers.items() if name.lower() not in overridden}
    return MappingProxyType({**kept, **extra_headers})


def _without_authorization(headers: Mapping[str, object] | None) -> Mapping[str, object]:
    return MappingProxyType({name: value for name, value in (headers or {}).items() if name.lower() != "authorization"})


def _discovery_headers(
    bearer_token: str | None, extra_headers: Mapping[str, object] | None = None
) -> MappingProxyType[str, str]:
    custom: Final = {key: value for key, value in (extra_headers or {}).items() if isinstance(value, str)}
    if any(key.lower() == "authorization" for key in custom):
        return MappingProxyType(custom)
    return MappingProxyType({**custom, "Authorization": f"Bearer {bearer_token}"})


def _http_get_with_ssl_verify(url: str, headers: Mapping[str, str], ssl_verify: bool | str) -> httpx.Response:
    from litellm.llms.custom_httpx.http_handler import (
        get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy dict param lacks type args
    )

    client: Final = get_httpx_client(params={"ssl_verify": ssl_verify})
    return client.client.get(url=url, headers=headers, timeout=litellm.request_timeout)


_RESPONSES_API_ROUTE: Final = "responses/"


class OpenAIGPTConfig(BaseLLMModelInfo, BaseConfig):
    """
    Reference: https://platform.openai.com/docs/api-reference/chat/create

    The class `OpenAIConfig` provides configuration for the OpenAI's Chat API interface. Below are the parameters:

    - `frequency_penalty` (number or null): Defaults to 0. Allows a value between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far, thereby minimizing repetition.

    - `function_call` (string or object): This optional parameter controls how the model calls functions.

    - `functions` (array): An optional parameter. It is a list of functions for which the model may generate JSON inputs.

    - `logit_bias` (map): This optional parameter modifies the likelihood of specified tokens appearing in the completion.

    - `max_tokens` (integer or null): This optional parameter helps to set the maximum number of tokens to generate in the chat completion.

    - `n` (integer or null): This optional parameter helps to set how many chat completion choices to generate for each input message.

    - `presence_penalty` (number or null): Defaults to 0. It penalizes new tokens based on if they appear in the text so far, hence increasing the model's likelihood to talk about new topics.

    - `stop` (string / array / null): Specifies up to 4 sequences where the API will stop generating further tokens.

    - `temperature` (number or null): Defines the sampling temperature to use, varying between 0 and 2.

    - `top_p` (number or null): An alternative to sampling with temperature, used for nucleus sampling.
    """

    frequency_penalty: int | None = None
    function_call: str | dict | None = None
    functions: list | None = None
    logit_bias: dict | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: int | None = None
    stop: str | list | None = None
    temperature: int | None = None
    top_p: int | None = None
    response_format: dict | None = None

    def __init__(
        self,
        frequency_penalty: int | None = None,
        function_call: str | Mapping[str, object] | None = None,
        functions: Sequence[object] | None = None,
        logit_bias: Mapping[str, object] | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        response_format: Mapping[str, object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        base_params: Final = [
            "frequency_penalty",
            "logit_bias",
            "logprobs",
            "top_logprobs",
            "max_tokens",
            "max_completion_tokens",
            "modalities",
            "prediction",
            "n",
            "presence_penalty",
            "seed",
            "stop",
            "stream",
            "stream_options",
            "temperature",
            "top_p",
            "tools",
            "tool_choice",
            "function_call",
            "functions",
            "max_retries",
            "extra_headers",
            "parallel_tool_calls",
            "audio",
            "web_search_options",
            "service_tier",
            "safety_identifier",
            "prompt_cache_key",
            "prompt_cache_retention",
            "store",
        ]  # works across all models

        model_specific_params: Final = []
        if model != "gpt-3.5-turbo-16k" and model != "gpt-4":  # gpt-4 does not support 'response_format'
            model_specific_params.append("response_format")

        if OpenAIGPTConfig.is_openai_catalog_model(model):
            model_specific_params.append(
                "user"
            )  # user is not a param supported by all openai-compatible endpoints - e.g. azure ai
        return base_params + model_specific_params

    @staticmethod
    def is_openai_catalog_model(model: str) -> bool:
        model_for_check: Final = model.split("responses/", 1)[1] if "responses/" in model else model
        return (
            model_for_check in litellm.open_ai_chat_completion_models
            or model_for_check in litellm.open_ai_text_completion_models
        )

    def _map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        If any supported_openai_params are in non_default_params, add them to optional_params, so they are use in API call

        Args:
            non_default_params (dict): Non-default parameters to filter.
            optional_params (dict): Optional parameters to update.
            model (str): Model name for parameter support check.

        Returns:
            dict: Updated optional_params with supported non-default parameters.
        """
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        return self._map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )

    def contains_pdf_url(self, content_item: ChatCompletionFileObjectFile) -> bool:
        file_id: Final = content_item.get("file_id")
        if file_id and any(file_id.startswith(start) for start in _PDF_URL_STARTS):
            return True
        return False

    def _handle_pdf_url(self, content_item: ChatCompletionFileObjectFile) -> ChatCompletionFileObjectFile:
        content_copy: Final = content_item.copy()
        file_id: Final = content_copy.get("file_id")
        if file_id is not None:
            base64_data: Final = _pdf_data_url(file_id)
            content_copy["file_data"] = base64_data
            content_copy["filename"] = "my_file.pdf"
            content_copy.pop("file_id")
        return content_copy

    async def _async_handle_pdf_url(self, content_item: ChatCompletionFileObjectFile) -> ChatCompletionFileObjectFile:
        content_copy: Final = content_item.copy()
        file_id: Final = content_copy.get("file_id")
        if file_id is not None:  # check for file id being url done in _handle_pdf_url
            base64_data: Final = await async_convert_url_to_base64(file_id)
            content_copy["file_data"] = base64_data
            content_copy["filename"] = "my_file.pdf"
            content_copy.pop("file_id")
        return content_copy

    def _common_file_data_check(self, content_item: ChatCompletionFileObjectFile) -> ChatCompletionFileObjectFile:
        file_data: Final = content_item.get("file_data")
        filename: Final = content_item.get("filename")
        if file_data is not None and filename is None:
            return {**content_item, "filename": "my_file.pdf"}
        return content_item

    @staticmethod
    def _image_item_for_openai(content_item: ChatCompletionImageObject) -> ChatCompletionImageObject:
        image_url: Final = content_item["image_url"]
        if isinstance(image_url, str):
            return {**content_item, "image_url": {"url": image_url}}
        if not isinstance(image_url, dict):
            return content_item
        new_image_url_obj: Final = cast(
            ChatCompletionImageUrlObject,
            {k: v for k, v in image_url.items() if k not in {"format", "video_metadata"}},
        )
        return {**content_item, "image_url": new_image_url_obj}

    @staticmethod
    def _file_item_for_openai(content_item: ChatCompletionFileObject) -> ChatCompletionFileObject:
        litellm_specific_params: Final = {"format", "detail", "video_metadata"}
        file_obj: Final = content_item.get("file")
        if file_obj is None:
            raise litellm.BadRequestError(
                message="Content block has type='file' but is missing the required 'file' field",
                model=None,
                llm_provider="openai",
            )
        new_file_obj: Final = ChatCompletionFileObjectFile(
            **{k: v for k, v in file_obj.items() if k not in litellm_specific_params}
        )
        return {**content_item, "file": new_file_obj}

    def _apply_common_transform_content_item(
        self,
        content_item: OpenAIMessageContentListBlock,
    ) -> OpenAIMessageContentListBlock:
        if content_item.get("type") == "image_url":
            return self._image_item_for_openai(cast(ChatCompletionImageObject, content_item))
        if content_item.get("type") == "file":
            return self._file_item_for_openai(cast(ChatCompletionFileObject, content_item))
        return content_item

    def _transform_content_item(
        self,
        content_item: OpenAIMessageContentListBlock,
    ) -> OpenAIMessageContentListBlock:
        content_item = self._apply_common_transform_content_item(content_item)
        content_item_type: Final = content_item.get("type")
        potential_file_obj: Final = content_item.get("file")
        if content_item_type == "file" and potential_file_obj:
            file_obj = cast(ChatCompletionFileObjectFile, potential_file_obj)
            content_item_typed: Final = cast(ChatCompletionFileObject, content_item)
            if self.contains_pdf_url(file_obj):
                file_obj = self._handle_pdf_url(file_obj)
            file_obj = self._common_file_data_check(file_obj)
            content_item_typed["file"] = file_obj
            content_item = content_item_typed
        return content_item

    async def _async_transform_content_item(
        self, content_item: OpenAIMessageContentListBlock, is_async: bool = False
    ) -> OpenAIMessageContentListBlock:
        content_item = self._apply_common_transform_content_item(content_item)
        content_item_type: Final = content_item.get("type")
        potential_file_obj: Final = content_item.get("file")
        if content_item_type == "file" and potential_file_obj:
            file_obj = cast(ChatCompletionFileObjectFile, potential_file_obj)
            content_item_typed: Final = cast(ChatCompletionFileObject, content_item)
            if self.contains_pdf_url(file_obj):
                file_obj = await self._async_handle_pdf_url(file_obj)
            file_obj = self._common_file_data_check(file_obj)
            content_item_typed["file"] = file_obj
            content_item = content_item_typed
        return content_item

    # fmt: off

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]:
        ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]:
        ...

    # fmt: on

    @staticmethod
    def _without_litellm_reply_fields(message: AllMessageValues) -> AllMessageValues:
        stripped: Final = strip_replayed_tool_call_response_only_fields(strip_litellm_response_only_fields(message))
        return message if stripped == message else stripped

    def _forwards_litellm_reply_fields(self, custom_llm_provider: str | None, api_base: str | None) -> bool:
        """
        A custom OpenAI-compatible endpoint can be another LiteLLM proxy, which needs a
        replayed Claude turn's signed thinking_blocks, so only those routes keep them.
        """
        return custom_llm_provider == "custom_openai" or (
            custom_llm_provider == "openai" and not self._targets_openai_hosted_endpoint(custom_llm_provider, api_base)
        )

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        """OpenAI no longer supports image_url as a string, so we need to convert it to a dict"""
        stripped_messages: Final = drop_tool_reference_parts_from_tool_messages(messages)
        filled_messages: Final = fill_empty_content_on_reasoning_only_assistant_messages(stripped_messages)
        hoisted_messages: Final = hoist_images_from_tool_messages(filled_messages)

        async def _async_transform():
            return [await self._async_user_message_for_openai(message) for message in hoisted_messages]

        if is_async:
            return _async_transform()
        return [self._user_message_for_openai(message) for message in hoisted_messages]

    @staticmethod
    def _user_content_parts(message: AllMessageValues) -> Sequence[OpenAIMessageContentListBlock] | None:
        message_content: Final = message.get("content")
        if message.get("role") != "user" or not message_content or not isinstance(message_content, list):
            return None
        return cast(Sequence[OpenAIMessageContentListBlock], message_content)

    def _user_message_for_openai(self, message: AllMessageValues) -> AllMessageValues:
        parts: Final = self._user_content_parts(message)
        if parts is None:
            return message
        return cast(  # cast-ok: the same user message with each content part rebuilt for OpenAI
            AllMessageValues, {**message, "content": [self._transform_content_item(part) for part in parts]}
        )

    async def _async_user_message_for_openai(self, message: AllMessageValues) -> AllMessageValues:
        parts: Final = self._user_content_parts(message)
        if parts is None:
            return message
        return cast(  # cast-ok: the same user message with each content part rebuilt for OpenAI
            AllMessageValues, {**message, "content": [await self._async_transform_content_item(part) for part in parts]}
        )

    def transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        model: str,
        is_async: bool = False,
    ) -> (
        list[AllMessageValues]  # mutable-ok: mirrors override contract
        | Coroutine[object, object, list[AllMessageValues]]
    ):
        return self._transform_messages(messages, model, is_async)

    def remove_cache_control_flag_from_messages_and_tools(
        self,
        model: str,  # allows overrides to selectively run this
        messages: list[AllMessageValues],
        tools: list["ChatCompletionToolParam"] | None = None,
    ) -> tuple[list[AllMessageValues], list["ChatCompletionToolParam"] | None]:
        from litellm.types.llms.openai import ChatCompletionToolParam

        new_messages: Final = [cast(AllMessageValues, without_cache_control(message)) for message in messages]
        new_tools: Final = (
            [cast(ChatCompletionToolParam, without_cache_control(tool)) for tool in tools]
            if tools is not None
            else None
        )
        return new_messages, new_tools

    def translate_developer_role_to_system_role(
        self,
        messages: Sequence[AllMessageValues],
        *,
        model: str,
        custom_llm_provider: str | None,
        api_base: str | None,
        model_info: object,
    ) -> Sequence[AllMessageValues]:
        """
        A developer message only changes role, except on a model whose deployment or cost
        map declares `supports_mid_conversation_system` false, where the instructions are
        placed in one leading system message for its chat template and every later system
        message becomes a user turn in place.
        """
        return translate_developer_role_for_openai_compatible_endpoint(
            messages, model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, model_info=model_info
        )

    def _targets_openai_hosted_endpoint(
        self,
        custom_llm_provider: str | None,
        api_base: str | None,
    ) -> bool:
        return targets_openai_hosted_endpoint(custom_llm_provider, api_base)

    def _should_preserve_cache_control_for_endpoint(
        self,
        custom_llm_provider: str | None,
        api_base: str | None,
    ) -> bool:
        """
        The generic `openai` provider also reaches OpenAI-compatible endpoints
        (a LiteLLM proxy, vLLM, an Anthropic-compatible gateway) via a custom
        api_base. Those can understand cache_control, so it must survive there.
        Real OpenAI cannot, so it is still stripped for an openai.com host.
        """
        return custom_llm_provider == "openai" and not self._targets_openai_hosted_endpoint(
            custom_llm_provider, api_base
        )

    def _keeps_content_part_prompt_cache_breakpoints(self, model: str, litellm_params: Mapping[str, object]) -> bool:
        """Whether a target that does not read OpenAI's full breakpoint dialect still takes a content part's
        ``prompt_cache_breakpoint`` under drop_params."""
        return False

    def translates_prompt_cache_breakpoint_to_cache_control(
        self, model: str, litellm_params: Mapping[str, object]
    ) -> bool:
        return False

    def _prompt_cache_breakpoints_as_cache_control(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> Sequence[AllMessageValues]:
        if not self.translates_prompt_cache_breakpoint_to_cache_control(model, litellm_params):
            return messages
        from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook, cache_control_count

        sent_tool_params: Final = {
            **optional_params,
            "tools": _tools_without_prompt_cache_breakpoints(optional_params.get("tools")),
        }
        return AnthropicCacheControlHook.prompt_cache_breakpoints_as_capped_cache_control(
            messages,
            _drops_params(litellm_params),
            cache_control_count,
            lambda: AnthropicCacheControlHook.count_chat_external_cache_breakpoints(sent_tool_params),
        )

    def _messages_and_tools_in_cache_mark_dialect(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        tools: Sequence["ChatCompletionToolParam"] | None,
        prompt_cache_options: object,
        litellm_params: Mapping[str, object],
        request_params: Mapping[str, object],
    ) -> tuple[Sequence[AllMessageValues], Sequence["ChatCompletionToolParam"] | None]:
        """
        A deployment that reads OpenAI's ``prompt_cache_breakpoint`` (gpt-5.6+ on
        api.openai.com, or one opted in through ``prompt_cache_options``, its own
        ``model_info``, or the cost map) gets each
        Anthropic ``cache_control`` mark rewritten in place, and under drop_params each
        content part's ``prompt_cache_breakpoint`` cut down to what chat completions
        accepts. Any other endpoint keeps or strips the marks as before, and under
        drop_params also loses every ``prompt_cache_breakpoint`` it cannot read. A target that translates the marker
        to Claude's ``cache_control`` keeps every ``cache_control`` and loses every marker left untranslated.
        """
        from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook, routed_model_info

        if self.translates_prompt_cache_breakpoint_to_cache_control(model, litellm_params):
            unmarked_tools: Final = (
                None if tools is None else [without_prompt_cache_breakpoints(tool) for tool in tools]
            )
            return (
                _claude_messages_within_cache_control_cap(
                    model,
                    [without_prompt_cache_breakpoints(message) for message in messages],
                    unmarked_tools,
                    litellm_params,
                    request_params,
                ),
                unmarked_tools,
            )
        custom_llm_provider: Final = _litellm_params_str(litellm_params, "custom_llm_provider")
        api_base: Final = _litellm_params_str(litellm_params, "api_base")
        reads_breakpoints: Final = AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model,
            custom_llm_provider,
            api_base,
            prompt_cache_options,
            routed_model_info(litellm_params.get("model_info")),
        )
        if not reads_breakpoints and self._should_preserve_cache_control_for_endpoint(custom_llm_provider, api_base):
            return (
                _claude_messages_within_cache_control_cap(model, messages, tools, litellm_params, request_params),
                tools,
            )
        drop_params: Final = _drops_params(litellm_params)
        drops_breakpoints: Final = not reads_breakpoints and drop_params
        keeps_content_part_breakpoints: Final = drops_breakpoints and self._keeps_content_part_prompt_cache_breakpoints(
            model, litellm_params
        )
        renamed: Final = (
            [
                AnthropicCacheControlHook.cache_control_as_prompt_cache_breakpoints(
                    chat_completion_prompt_cache_breakpoints_for_wire(message, drop_params)
                )
                for message in messages
            ]
            if reads_breakpoints
            else [with_only_content_part_prompt_cache_breakpoints(message) for message in messages]
            if keeps_content_part_breakpoints
            else [without_prompt_cache_breakpoints(message) for message in messages]
            if drops_breakpoints
            else list(messages)
        )
        kept_tools: Final = (
            None
            if tools is None
            else [without_prompt_cache_breakpoints(tool) for tool in tools]
            if drops_breakpoints
            else list(tools)
        )
        sent_messages, sent_tools = self.remove_cache_control_flag_from_messages_and_tools(
            model=model, messages=renamed, tools=kept_tools
        )
        return (
            _claude_messages_within_cache_control_cap(model, sent_messages, sent_tools, litellm_params, request_params),
            sent_tools,
        )

    def _sanitized_tools_update_for_openai(
        self,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        """
        OpenAI's chat completions validator rejects tool `parameters` carrying
        'oneOf'/'anyOf'/'allOf'/'enum'/'const'/'not' at the top level for every
        model family, unlike the Responses API, where GPT-5+ accepts them, and
        a `pattern` Python's `re` cannot compile for every model family on both.
        A custom api_base on the `openai` provider is usually a proxy in front of
        the same validator, so regexes are dropped there too, while the lossier
        combinator flattening stays limited to api.openai.com hosts.
        """
        tools: Final = optional_params.get("tools")
        provider: Final = litellm_params.get("custom_llm_provider")
        if not isinstance(tools, list) or provider != "openai":
            return _NO_TOOLS_UPDATE
        raw_api_base: Final = litellm_params.get("api_base")
        sanitize: Final = (
            flatten_combinators_and_drop_non_python_regex_patterns
            if self._targets_openai_hosted_endpoint(
                provider if isinstance(provider, str) else None,
                raw_api_base if isinstance(raw_api_base, str) else None,
            )
            else drop_non_python_regex_patterns
        )
        sanitized: Final = [
            tool_with_sanitized_parameters(tool, sanitize) if isinstance(tool, dict) else tool for tool in tools
        ]
        return MappingProxyType({"tools": sanitized})

    def _strict_response_format_update_for_openai(
        self,
        optional_params: Mapping[str, object],
        custom_llm_provider: str | None,
        api_base: str | None,
    ) -> Mapping[str, object]:
        """
        Only api.openai.com hosts get the rewrite, since the other providers that share
        this config, and a custom api_base, may read the schema differently.
        """
        if custom_llm_provider != "openai" or not self._targets_openai_hosted_endpoint(custom_llm_provider, api_base):
            return _NO_RESPONSE_FORMAT_UPDATE
        return strict_response_format_update(optional_params)

    def _prompt_cache_ordered_messages(
        self, messages: list[AllMessageValues], litellm_params: Mapping[str, object]
    ) -> list[AllMessageValues]:
        if not litellm.openai_system_messages_first:
            return messages
        if litellm_params.get("custom_llm_provider") not in OPENAI_SYSTEM_MESSAGES_FIRST_PROVIDERS:
            return messages
        return system_messages_first(messages)

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        """
        Transform the overall request to be sent to the API.

        Returns:
            dict: The transformed request. Sent as the body of the API call.
        """
        request_params: Final = _OBJECT_MAPPING.validate_python(optional_params)
        request_litellm_params: Final = _OBJECT_MAPPING.validate_python(litellm_params)
        custom_llm_provider: Final = _litellm_params_str(request_litellm_params, "custom_llm_provider")
        api_base: Final = _litellm_params_str(request_litellm_params, "api_base")
        endpoint_messages: Final = list(_messages_for_endpoint(messages, custom_llm_provider, api_base, model))
        raw_transformed_messages: Final = self._transform_messages(
            messages=list(
                self._prompt_cache_breakpoints_as_cache_control(
                    model,
                    self._prompt_cache_ordered_messages(endpoint_messages, request_litellm_params),
                    request_params,
                    request_litellm_params,
                )
            ),
            model=model,
        )
        cleaned_messages: Final = (
            [with_text_offsets_beside_thinking_blocks(message) for message in raw_transformed_messages]
            if self._forwards_litellm_reply_fields(custom_llm_provider, api_base)
            else [self._without_litellm_reply_fields(message) for message in raw_transformed_messages]
        )
        transformed_messages, tools = self._messages_and_tools_in_cache_mark_dialect(
            model=model,
            messages=cleaned_messages,
            tools=optional_params.get("tools", []),
            prompt_cache_options=_prompt_cache_options(request_params),
            litellm_params=request_litellm_params,
            request_params=request_params,
        )
        if tools is not None and len(tools) > 0:
            optional_params["tools"] = tools

        optional_params.pop("max_retries", None)
        if not optional_params.get("tools") and not optional_params.get("functions"):
            optional_params.pop("tool_choice", None)

        return {
            "model": model,
            "messages": transformed_messages,
            **optional_params,
            **self._sanitized_tools_update_for_openai(optional_params, litellm_params),
            **self._strict_response_format_update_for_openai(request_params, custom_llm_provider, api_base),
        }

    def _flattens_content_lists(self) -> bool:
        return False

    def _with_provider_roles(self, messages: Sequence[AllMessageValues], model: str) -> Sequence[AllMessageValues]:
        return messages

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        if not has_file_id_urls(messages, _PDF_URL_STARTS):
            return self.transform_request(model, messages, optional_params, litellm_params, headers)
        sent_messages: Final = self._with_provider_roles(
            self._prompt_cache_ordered_messages(messages, litellm_params), model
        )
        pdf_urls: Final = file_id_urls_before_an_unreadable_part(
            (message for message in sent_messages if message.get("role") in _ROLES_WHOSE_FILES_ARE_DOWNLOADED),
            _PDF_URL_STARTS,
        )
        prefetched: Final = (
            _NOTHING_PREFETCHED if self._flattens_content_lists() else await async_fetch_urls_to_base64(pdf_urls)
        )
        reset_token: Final = _prefetched_pdf_urls.set(prefetched)
        try:
            return await asyncio.to_thread(
                self.transform_request, model, messages, optional_params, litellm_params, headers
            )
        finally:
            _prefetched_pdf_urls.reset(reset_token)

    def _passed_in_tools(self, optional_params: dict[str, object]) -> bool:
        return optional_params.get("tools", None) is not None

    def _check_and_fix_if_content_is_tool_call(
        self, content: str, optional_params: dict
    ) -> ChatCompletionMessageToolCall | None:
        """
        Check if the content is a tool call
        """
        import json

        if not self._passed_in_tools(optional_params):
            return None
        tool_call_names: Final = get_tool_call_names(optional_params.get("tools", []))
        try:
            json_content: Final[object] = _DECODED_JSON.validate_python(json.loads(content))
            if (
                isinstance(json_content, dict)
                and json_content.get("type") == "function"
                and json_content.get("name") in tool_call_names
            ):
                return ChatCompletionMessageToolCall(
                    function=Function(
                        name=json_content.get("name"),
                        arguments=json_content.get("arguments"),
                    )
                )
        except Exception:
            return None

        return None

    def _get_finish_reason(self, message: Message, received_finish_reason: str) -> str:
        if message.tool_calls is not None:
            return "tool_calls"
        else:
            return received_finish_reason

    def _transform_choices(
        self,
        choices: list[OpenAIChatCompletionChoices],
        json_mode: bool | None = None,
        optional_params: dict[str, object] | None = None,
    ) -> list[Choices]:
        transformed_choices: Final = []

        for choice in choices:
            ## HANDLE JSON MODE - anthropic returns single function call]
            tool_calls = choice["message"].get("tool_calls", None)
            new_tool_calls: list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] | None = None
            message_content = choice["message"].get("content", None)
            if tool_calls is not None:
                _openai_tool_calls = []
                for _tc in tool_calls:
                    _openai_tc = chat_completion_tool_call_from_dict(_tc)
                    _openai_tool_calls.append(_openai_tc)
                fixed_tool_calls = handle_invalid_parallel_tool_calls(_openai_tool_calls)

                if fixed_tool_calls is not None:
                    new_tool_calls = fixed_tool_calls
            elif optional_params is not None and message_content and isinstance(message_content, str):
                new_tool_call = self._check_and_fix_if_content_is_tool_call(message_content, optional_params)
                if new_tool_call is not None:
                    choice["message"]["content"] = None  # remove the content
                    new_tool_calls = [new_tool_call]

            translated_message: Message | None = None
            finish_reason: str | None = None
            if new_tool_calls and should_convert_tool_call_to_json_mode(
                tool_calls=new_tool_calls,
                convert_tool_call_to_json_mode=json_mode,
            ):
                # to support response_format on claude models
                tool_call_function = require_attributes(
                    subscript(new_tool_calls[0], "function"), _SupportsGetWithDefault, "get"
                )
                json_mode_content_str: str | None = str(tool_call_function.get("arguments", "")) or None
                if json_mode_content_str is not None:
                    translated_message = Message(content=json_mode_content_str)
                    finish_reason = "stop"

            if translated_message is None:
                ## get the reasoning content
                (
                    reasoning_content,
                    content_str,
                ) = extract_reasoning_content(cast(dict, choice["message"]))

                translated_message = Message(
                    role="assistant",
                    content=content_str,
                    reasoning_content=reasoning_content,
                    thinking_blocks=None,
                    tool_calls=new_tool_calls,
                )

            if finish_reason is None:
                finish_reason = choice["finish_reason"]

            translated_choice = Choices(
                finish_reason=finish_reason,
                index=choice["index"],
                message=translated_message,
                logprobs=None,
                enhancements=None,
            )

            translated_choice.finish_reason = map_finish_reason(
                self._get_finish_reason(translated_message, choice["finish_reason"])
            )
            transformed_choices.append(translated_choice)

        return transformed_choices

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
        """
        Transform the response from the API.

        Returns:
            dict: The transformed response.
        """

        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key=api_key,
            original_response=raw_response.text,
            additional_args={"complete_input_dict": request_data},
        )

        ## RESPONSE OBJECT
        try:
            completion_response: Final = decoded_json(raw_response)
        except Exception as e:
            response_headers: Final = getattr(raw_response, "headers", None)
            raise OpenAIError(
                message=f"Unable to get json response - {e}, Original Response: {raw_response.text}",
                status_code=raw_response.status_code,
                headers=response_headers,
            )
        raw_response_headers: Final = dict(raw_response.headers)
        final_response_obj: Final = convert_to_model_response_object(
            response_object=completion_response,
            model_response_object=model_response,
            hidden_params={"headers": raw_response_headers},
            _response_headers=raw_response_headers,
        )

        return cast(ModelResponse, final_response_obj)

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        return OpenAIError(
            status_code=status_code,
            message=error_message,
            headers=cast(httpx.Headers, headers),
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete URL for the API call.

        Returns:
            str: The complete URL for the API call.
        """
        if api_base is None:
            api_base = "https://api.openai.com"
        endpoint: Final = "chat/completions"

        # Remove trailing slash from api_base if present
        api_base = api_base.rstrip("/")

        # Check if endpoint is already in the api_base
        if endpoint in api_base:
            return api_base

        return join_api_base(api_base, endpoint)

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"

        # Ensure Content-Type is set to application/json
        if "content-type" not in headers and "Content-Type" not in headers:
            headers["Content-Type"] = "application/json"

        return headers

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        Calls OpenAI's `/v1/models` endpoint and returns the list of models.
        """
        return self._fetch_model_ids(
            api_base=api_base, bearer_token=get_secret_str("OPENAI_API_KEY") if api_key is None else api_key
        )

    def lists_served_model_ids(self) -> bool:
        return (
            type(self).get_models is OpenAIGPTConfig.get_models
            and type(self).discover_models is OpenAIGPTConfig.discover_models
        )

    def get_model_without_api_route(self, model: str) -> str:
        if type(self) is not OpenAIGPTConfig:
            return super().get_model_without_api_route(model)
        return model.removeprefix(_RESPONSES_API_ROUTE)

    def discover_models(
        self, litellm_params: Mapping[str, object] | None = None
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        if type(self) is not OpenAIGPTConfig:
            return super().discover_models(litellm_params)
        api_key: Final = _litellm_params_str(litellm_params, "api_key")
        api_base: Final = _litellm_params_str(litellm_params, "api_base")
        resolved_api_base: Final = self.get_api_base(api_base)
        extra_headers: Final = _deployment_headers(litellm_params)
        ssl_verify: Final = _litellm_params_ssl_verify(litellm_params)
        workload_identity_config: Final = resolve_openai_workload_identity_config(
            api_key=api_key, api_base=api_base, litellm_params=litellm_params
        )
        if workload_identity_config is not None:
            return self._fetch_model_ids(
                api_base=resolved_api_base,
                bearer_token=get_workload_identity_bearer_token(workload_identity_config),
                extra_headers=_without_authorization(extra_headers),
                ssl_verify=ssl_verify,
            )
        oauth_token: Final = provider_oauth_token(
            litellm_params or {},
            api_base=api_base,
            provider="openai",
            model=_litellm_params_str(litellm_params, "model") or "openai",
        )
        return self._fetch_model_ids(
            api_base=resolved_api_base,
            bearer_token=oauth_token or self.get_api_key(api_key),
            extra_headers=extra_headers if oauth_token is None else oauth_credential_free_headers(extra_headers),
            ssl_verify=ssl_verify,
        )

    @staticmethod
    def _fetch_model_ids(
        api_base: str | None,
        bearer_token: str | None,
        extra_headers: Mapping[str, object] | None = None,
        ssl_verify: bool | str | None = None,
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        headers: Final = _discovery_headers(bearer_token=bearer_token, extra_headers=extra_headers)
        url: Final = _models_url(api_base)
        response: Final = (
            _http_get_with_ssl_verify(url=url, headers=headers, ssl_verify=ssl_verify)
            if ssl_verify is not None
            else litellm.module_level_client.get(url=url, headers=headers)
        )
        if response.status_code != 200:
            raise Exception(f"Failed to get models: {response.text}")
        return [model["id"] for model in response.json()["data"]]

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or litellm.api_key or litellm.openai_key or get_secret_str("OPENAI_API_KEY")

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return (
            api_base
            or litellm.api_base
            or get_secret_str("OPENAI_BASE_URL")
            or get_secret_str("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )

    @staticmethod
    def get_base_model(model: str | None = None) -> str | None:
        return model

    def get_token_counter(self) -> Optional["BaseTokenCounter"]:
        from litellm.llms.openai.responses.count_tokens.token_counter import (
            OpenAITokenCounter,
        )

        return OpenAITokenCounter()

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> object:
        return OpenAIChatCompletionStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )


class OpenAIUnknownModelConfig(OpenAIGPTConfig):
    """A model the openai provider does not recognize is typically a LiteLLM proxy alias, so
    forward reasoning_effort and let the server decide whether it is supported."""

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        return super().get_supported_openai_params(model) + ["reasoning_effort"]


class OpenAIChatCompletionStreamingHandler(BaseModelResponseIterator):
    passthrough_top_level_fields: tuple[str, ...] = ()

    def __init__(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse | None,
        sync_stream: bool,
        json_mode: bool | None = False,
        *,
        passthrough_top_level_fields: tuple[str, ...] = (),
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # base iterator leaves streaming_response untyped
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )
        self.passthrough_top_level_fields = passthrough_top_level_fields

    def _map_reasoning_to_reasoning_content(self, choices: list) -> list:
        """
        Map 'reasoning' field to 'reasoning_content' field in delta.

        Some OpenAI-compatible providers (e.g., GLM-5, hosted_vllm) return
        delta.reasoning, but LiteLLM expects delta.reasoning_content.

        Args:
            choices: List of choice objects from the streaming chunk

        Returns:
            List of choices with reasoning field mapped to reasoning_content
        """
        for choice in choices:
            delta = choice.get("delta", {})
            if "reasoning" in delta:
                delta["reasoning_content"] = delta.pop("reasoning")
        return choices

    @staticmethod
    def _extract_error_from_chunk(chunk: Mapping[str, object]) -> tuple[str, int] | None:
        """OpenAI-compatible backends (vLLM, sglang) can return an HTTP 200
        stream whose body carries an error payload, e.g.
        ``data: {"error": {"message": "...", "code": 400}}``."""
        error: Final = chunk.get("error")
        if not error:
            return None
        if not isinstance(error, dict):
            return str(error), 500
        message: Final = error.get("message")
        code: Final = error.get("code")
        status_code: Final = code if isinstance(code, int) and 400 <= code < 600 else 500
        return (message if isinstance(message, str) else json.dumps(error)), status_code

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        try:
            error_details: Final = self._extract_error_from_chunk(chunk)
            if error_details is not None:
                error_message, error_status_code = error_details
                raise RelayOnlyBodyOpenAIError(
                    status_code=error_status_code,
                    message=error_message,
                    body=as_str_mapping(_OBJECT_MAPPING.validate_python(chunk).get("error")),
                )
            raw_choices: Final = chunk.get("choices") or []
            if any(choice.get("finish_reason") == "abort" for choice in _CHOICE_MAPPINGS.validate_python(raw_choices)):
                raise OpenAIError(
                    status_code=500,
                    message="Upstream generation aborted (finish_reason=abort)",
                )
            choices: Final = self._map_reasoning_to_reasoning_content(raw_choices)
            fingerprint: Final = _OBJECT_MAPPING.validate_python(chunk).get("system_fingerprint")

            kwargs: Final[dict[str, object]] = {
                "id": chunk.get("id"),
                "system_fingerprint": fingerprint,
                "object": "chat.completion.chunk",
                "created": chunk.get("created"),
                "model": chunk.get("model"),
                "choices": choices,
                **{
                    field: chunk[field]
                    for field in self.passthrough_top_level_fields
                    if field in chunk and chunk[field] is not None
                },
            }
            if "usage" in chunk and chunk["usage"] is not None:
                kwargs["usage"] = chunk["usage"]
            service_tier: Final = chunk.get("service_tier")
            if isinstance(service_tier, str) and service_tier:
                kwargs["service_tier"] = service_tier
            return ModelResponseStream(**_ModelResponseStreamFields(**kwargs))
        except Exception as e:
            raise e
