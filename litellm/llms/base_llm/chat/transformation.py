"""
Common base config for all LLM providers
"""

import types
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Union

import httpx
import openai
from pydantic import BaseModel, TypeAdapter

from litellm.constants import DEFAULT_MAX_TOKENS, RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionToolChoiceFunctionParam,
    ChatCompletionToolChoiceObjectParam,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.types.utils import ModelResponse

from ..base_utils import (
    map_developer_role_to_system_role,
    type_to_response_format_param,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


REQUEST_PARAMS: Final = TypeAdapter(Mapping[str, object])


class BaseLLMException(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | httpx.Headers | None = None,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        body: dict | None = None,
        status_code_is_synthesized: bool = False,
    ):
        self.status_code = status_code
        self.status_code_is_synthesized = status_code_is_synthesized
        self.message: str = message
        self.headers = headers
        if request:
            self.request = request
        else:
            self.request = httpx.Request(method="POST", url="https://docs.litellm.ai/docs")
        if response:
            self.response = response
        else:
            self.response = httpx.Response(status_code=status_code, request=self.request)
        self.body = body
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


class RelayOnlyBodyLLMException(BaseLLMException):
    pass


_NO_ATTRIBUTION_HEADERS: Final[Mapping[str, str]] = types.MappingProxyType({})


def _client_header_names(client: openai.OpenAI | openai.AsyncOpenAI | None) -> frozenset[str]:
    if client is None:
        return frozenset()
    sdk_user_agent: Final = f"{type(client).__name__}/Python {openai.__version__}"
    return frozenset(
        name.lower()
        for name, value in client.default_headers.items()
        if name != "User-Agent" or value != sdk_user_agent
    )


def with_attribution_headers(
    attribution_headers: Mapping[str, str],
    headers: dict[str, object] | None,  # mutable-ok: returned as-is when there is nothing to add
    client: openai.OpenAI | openai.AsyncOpenAI | None = None,
) -> dict[str, object] | None:  # mutable-ok: becomes the request's outbound headers
    """
    `headers` plus any attribution header the caller didn't already set, on the
    request or as a default header of its own OpenAI client (names compared
    case-insensitively). Builds a new dict; `headers` is never mutated.
    """
    if not attribution_headers:
        return headers
    caller_names: Final = {name.lower() for name in headers or {}} | _client_header_names(client)
    return {
        **{name: value for name, value in attribution_headers.items() if name.lower() not in caller_names},
        **(headers or {}),
    }


@dataclass(frozen=True, slots=True)
class ChatCallTarget:
    model: str
    api_key: str | None
    api_base: str | None
    headers: dict[str, object] | None  # mutable-ok: the http handler adds the provider's auth headers to it
    optional_params: dict[str, object]  # mutable-ok: the http handler pops extra_body and stream options off it
    litellm_params: dict[str, object]  # mutable-ok: the http handler forwards it to logging as is
    stream: bool | None
    extra_headers: Mapping[str, object] | None


def with_class_defaults(
    optional_params: dict[str, object],  # mutable-ok: logging holds this dict, so the defaults are added in place
    class_defaults: Mapping[str, object],
    merged_keys: frozenset[str] = frozenset(),
) -> dict[str, object]:  # mutable-ok: the http handler pops extra_body off the returned dict
    """Adds a config class's defaults to the call's params. The caller's own value for a param wins."""
    for name, default in class_defaults.items():
        current = optional_params.get(name)
        if name in merged_keys and isinstance(current, dict) and isinstance(default, Mapping):
            current.update(default)
        elif name not in optional_params:
            optional_params[name] = default  # rebind-ok: logging holds this dict, so the defaults are added in place
    return optional_params


class BaseConfig(ABC):
    def __init__(self):
        pass

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        """Where completion() sends the call: the provider's own key, base, and header fallbacks."""
        return target

    def openai_params_unsupported_at_api_base(self, api_base: str | None) -> Collection[str]:
        """The supported OpenAI params that the endpoint at `api_base` rejects, for providers with more than one API."""
        return ()

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("_")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                    property,
                ),
            )
            and v is not None
            and not callable(v)  # Filter out any callable objects including mocks
        }

    def get_attribution_headers(self) -> Mapping[str, str]:
        """
        Headers that tell the provider a request came through LiteLLM.

        Sent by default on every request; a caller header with the same name
        (any casing) wins. Override in a provider config to opt in.
        """
        return _NO_ATTRIBUTION_HEADERS

    def get_json_schema_from_pydantic_object(self, response_format: type[BaseModel] | dict | None) -> dict | None:
        return type_to_response_format_param(response_format=response_format)

    def is_thinking_enabled(self, non_default_params: Mapping[str, object]) -> bool:
        thinking: Final = non_default_params.get("thinking")
        thinking_type: Final = thinking.get("type") if isinstance(thinking, dict) else None
        return thinking is True or thinking_type == "enabled" or non_default_params.get("reasoning_effort") is not None

    def is_thinking_requested(self, non_default_params: Mapping[str, object]) -> bool:
        match non_default_params:
            case {"thinking": True | {"type": "enabled" | "adaptive"}}:
                return True
            case {"reasoning_effort": None | "none"}:
                return False
            case {"reasoning_effort": object()}:
                return True
            case _:
                return False

    def is_max_tokens_in_request(self, non_default_params: Mapping[str, object]) -> bool:
        """
        OpenAI spec allows max_tokens or max_completion_tokens to be specified.
        """
        return "max_tokens" in non_default_params or "max_completion_tokens" in non_default_params

    def update_optional_params_with_thinking_tokens(
        self, non_default_params: dict[str, object], optional_params: dict[str, object]
    ):
        """
        Handles scenario where max tokens is not specified. For anthropic models (anthropic api/bedrock/vertex ai), this requires having the max tokens being set and being greater than the thinking token budget.

        Checks 'non_default_params' for 'thinking' and 'max_tokens'

        if 'thinking' is enabled and 'max_tokens' or 'max_completion_tokens' is not specified, set 'max_tokens' to the thinking token budget + DEFAULT_MAX_TOKENS
        """
        is_thinking_enabled: Final = self.is_thinking_enabled(optional_params)
        if is_thinking_enabled and (
            "max_tokens" not in non_default_params and "max_completion_tokens" not in non_default_params
        ):
            thinking_value: Final = optional_params.get("thinking")
            thinking_token_budget: Final = (
                thinking_value.get("budget_tokens") if isinstance(thinking_value, dict) else None
            )
            if thinking_token_budget is not None:
                optional_params["max_tokens"] = thinking_token_budget + DEFAULT_MAX_TOKENS

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        """
        Returns True if the model/provider should fake stream
        """
        return False

    def _add_tools_to_optional_params(self, optional_params: dict, tools: Sequence[object]) -> dict:
        """
        Helper util to add tools to optional_params.
        """
        if "tools" not in optional_params:
            optional_params["tools"] = tools
        else:
            optional_params["tools"] = [
                *optional_params["tools"],
                *tools,
            ]
        return optional_params

    def add_tools_to_optional_params(
        self,
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        tools: list[ChatCompletionToolParam],  # mutable-ok: mirrors override contract
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return self._add_tools_to_optional_params(optional_params, tools)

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
        Translate `developer` role to `system` role for non-OpenAI providers.

        Overridden by OpenAI, which also places the instructions in one leading system
        message for an OpenAI-compatible model declared to reject a later system
        message, and by the o-series and Azure configs.
        """
        return map_developer_role_to_system_role(messages=messages)

    def should_retry_llm_api_inside_llm_translation_on_http_error(
        self, e: httpx.HTTPStatusError, litellm_params: dict[str, object]
    ) -> bool:
        """
        Returns True if the model/provider should retry the LLM API on UnprocessableEntityError

        Overriden by azure ai - where different models support different parameters
        """
        return False

    def get_http_error_retry_trigger(self, e: httpx.HTTPStatusError) -> str:
        return "http_error_retry"

    def transform_request_on_unprocessable_entity_error(
        self, e: httpx.HTTPStatusError, request_data: dict[str, object]
    ) -> dict[str, object]:
        """
        Transform the request data on UnprocessableEntityError
        """
        return request_data

    @property
    def max_retry_on_unprocessable_entity_error(self) -> int:
        """
        Returns the max retry count for UnprocessableEntityError

        Used if `should_retry_llm_api_inside_llm_translation_on_http_error` is True
        """
        return 0

    @abstractmethod
    def get_supported_openai_params(self, model: str) -> list:
        pass

    def _add_response_format_to_tools(
        self,
        optional_params: dict,
        value: dict,
        is_response_format_supported: bool,
        enforce_tool_choice: bool = True,
    ) -> dict[str, object]:
        """
        Follow similar approach to anthropic - translate to a single tool call.

        When using tools in this way: - https://docs.anthropic.com/en/docs/build-with-claude/tool-use#json-mode
        - You usually want to provide a single tool
        - You should set tool_choice (see Forcing tool use) to instruct the model to explicitly use that tool
        - Remember that the model will pass the input to the tool, so the name of the tool and description should be from the model’s perspective.

        Add response format to tools

        This is used to translate response_format to a tool call, for models/APIs that don't support response_format directly.
        """
        json_schema: dict | None = None
        if "response_schema" in value:
            json_schema = value["response_schema"]
        elif "json_schema" in value:
            json_schema = value["json_schema"]["schema"]

        if json_schema and not is_response_format_supported:
            _tool_choice: Final = ChatCompletionToolChoiceObjectParam(
                type="function",
                function=ChatCompletionToolChoiceFunctionParam(name=RESPONSE_FORMAT_TOOL_NAME),
            )

            _tool: Final = ChatCompletionToolParam(
                type="function",
                function=ChatCompletionToolParamFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, parameters=json_schema),
            )

            optional_params.setdefault("tools", [])
            optional_params["tools"].append(_tool)
            if enforce_tool_choice:
                optional_params["tool_choice"] = _tool_choice

            optional_params["json_mode"] = True
        elif is_response_format_supported:
            optional_params["response_format"] = value
        return optional_params

    @abstractmethod
    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        pass

    @abstractmethod
    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        pass

    def validate_extra_body(
        self,
        extra_body: Mapping[str, object],
        headers: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> None:
        return None

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        return extra_body

    def sign_request(
        self,
        headers: dict,
        optional_params: dict,
        request_data: dict,
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:
        """
        Some providers like Bedrock require signing the request. The sign request funtion needs access to `request_data` and `complete_url`
        Args:
            headers: dict
            optional_params: dict
            request_data: dict - the request body being sent in http request
            api_base: str - the complete url being sent in http request
        Returns:
            dict - the signed headers

        Update the headers with the signed headers in this function. The return values will be sent as headers in the http request.
        """
        return headers, None

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        if api_base is None:
            raise ValueError("api_base is required")
        return api_base

    @abstractmethod
    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        pass

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        headers: dict,
    ) -> dict:
        """
        Override to allow for http requests on async calls - e.g. converting url to base64

        Currently only used by openai.py
        """
        return self.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    @abstractmethod
    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: "ModelResponse",
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        pass

    def transform_parsed_response_dict(self, parsed_response: dict[str, object]) -> dict[str, object]:
        """
        Repair a parsed OpenAI-format response dict before generic conversion.

        Providers routed through the OpenAI SDK handler bypass transform_response,
        which calls convert_to_model_response_object directly on the SDK's parsed
        output. Override this to normalize a malformed response (e.g. github_copilot
        returning empty choices for Anthropic-native Claude responses).
        """
        return parsed_response

    @abstractmethod
    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        pass

    def get_model_response_iterator(
        self,
        streaming_response: Union[Iterator[str], AsyncIterator[str], "ModelResponse"],
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> object:
        pass

    def get_model_response_iterator_for_request(
        self,
        streaming_response: "Iterator[str] | AsyncIterator[str] | ModelResponse",
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> object:
        if sync_stream:
            return self.get_model_response_iterator(
                streaming_response=streaming_response, sync_stream=True, json_mode=json_mode
            )
        # FIXME: async streams never got json_mode, passing it changes every provider whose iterator reads it
        return self.get_model_response_iterator(streaming_response=streaming_response, sync_stream=False)

    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> "CustomStreamWrapper":
        raise NotImplementedError

    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> "CustomStreamWrapper":
        raise NotImplementedError

    @property
    def custom_llm_provider(self) -> str | None:
        return None

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return False

    @property
    def tracks_async_llm_api_timing(self) -> bool:
        """False while a provider's async non-stream call keeps going untimed, as its own handler left it."""
        return True

    @property
    def runs_agentic_chat_completion_hooks(self) -> bool:
        """False while a provider's async non-stream call keeps skipping the agentic loop hooks, as its own handler did."""
        return True

    @property
    def marks_statusless_errors_as_synthesized(self) -> bool:
        """False while a provider's failures without an HTTP status keep the plain 500 its own handler raised."""
        return True

    @property
    def attaches_provider_reply_to_errors(self) -> bool:
        """False while a provider's errors keep the empty `response` its own handler raised them with."""
        return True

    @property
    def uses_async_transform_request(self) -> bool:
        return False

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        """
        Some providers like Bedrock invoke do not support the stream parameter in the request body.

        By default, this is true for almost all providers.
        """
        return True

    def own_sync_client(self, timeout: float | httpx.Timeout) -> HTTPHandler | None:
        """The client a sync non-stream call uses when the caller gave none. None means the shared cached client."""
        return None

    def own_async_client(self) -> AsyncHTTPHandler | None:
        """The client an async non-stream call uses when the caller gave none. None means the shared cached client."""
        return None

    def streamed_chunk_model(self, model: str, optional_params: Mapping[str, object]) -> str:
        """The model name streamed chunks report."""
        return model

    def add_stream_param_to_request_body(
        self,
        data: dict[str, object],  # mutable-ok: the http handler sends this dict as the request body
        fake_stream: bool,
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this dict as the request body
        if fake_stream is True:
            return {name: value for name, value in data.items() if name != "stream"}
        if self.supports_stream_param_in_request_body is True:
            data["stream"] = True
        return data

    @property
    def accepts_reasoning_summary_in_reasoning_effort(self) -> bool:
        return False

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "forwards"

    def refuses_reasoning_effort(self, model: str, reasoning_effort: object, *, base_model: str | None) -> bool:
        return False

    def post_stream_processing(self, stream: object) -> object:
        """Hook for providers to post-process streaming responses. Default: pass-through."""
        return stream

    def apply_assembled_streaming_response_metadata(
        self,
        response: "ModelResponse",
        chunks: list[object],
    ) -> None:
        """Hook for providers to merge chunk metadata into assembled streaming responses."""
        return

    def calculate_additional_costs(self, model: str, prompt_tokens: int, completion_tokens: int) -> dict | None:
        """
        Calculate any additional costs beyond standard token costs.

        This is used for provider-specific infrastructure costs, routing fees, etc.

        Args:
            model: The model name
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens

        Returns:
            Optional dictionary with cost names and amounts, e.g.:
            {"Infrastructure Fee": 0.001, "Routing Cost": 0.0005}
            Returns None if no additional costs apply.
        """
        return None
