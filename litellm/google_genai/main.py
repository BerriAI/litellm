import asyncio
import base64
import contextvars
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Generator, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from pydantic_core import to_jsonable_python

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, request_timeout

# Import the adapter for fallback to completion format
from litellm.google_genai.adapters.handler import CUSTOM_PRICING_PARAMS, GenerateContentToCompletionHandler
from litellm.google_genai.adapters.transformation import (
    adapter_untranslated_generation_config,
    config_request_fields,
    config_without_top_level_twins,
    generate_content_body_to_completion,
    system_instruction_content,
)
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, optional_str
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params, has_attributes
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.per_call_pricing import per_call_model_info, request_set_prices
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.llms.base_llm.google_genai.transformation import (
    GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS,
    BaseGoogleGenAIGenerateContentConfig,
)
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.custom_llm import CustomLLM
from litellm.llms.vertex_ai.gemini.transformation import (
    snake_to_camel,
    tool_config_keeping_tool_choice,
    without_streamed_args_flag,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes, LlmProviders
from litellm.utils import ProviderConfigManager, client

if TYPE_CHECKING:
    from litellm.google_genai.streaming_iterator import (
        AsyncCustomGenerateContentStreamingIterator,
        CustomGenerateContentStreamingIterator,
    )
    from litellm.types.google_genai.main import (
        GenerateContentConfigDict,
        GenerateContentContentListUnionDict,
        GenerateContentResponse,
        ToolConfigDict,
    )
else:
    GenerateContentConfigDict = Any
    GenerateContentContentListUnionDict = Any
    GenerateContentResponse = Any
    ToolConfigDict = Any


####### ENVIRONMENT VARIABLES ###################
# Initialize any necessary instances or variables here
base_llm_http_handler = BaseLLMHTTPHandler()
_GENERATE_CONTENT_RESULT: Final = TypeAdapter(object)
_CUSTOM_GENERATE_CONTENT_BODY: Final = TypeAdapter(dict[str, object])
_CUSTOM_NATIVE_REQUEST_FIELDS: Final = (
    *GENERATE_CONTENT_REQUEST_TOP_LEVEL_FIELDS,
    "systemInstruction",
    "system_instruction",
)
_CONFIG_REQUEST_FIELDS: Final = ("systemInstruction", "tools")
_SYSTEM_INSTRUCTION_FIELDS: Final = ("systemInstruction", "system_instruction")
_SDK_CLIENT_CONFIG_FIELDS: Final = frozenset(
    {"httpOptions", "shouldReturnHttpResponse", "automaticFunctionCalling", "automaticContinuation"}
)
_SDK_CLIENT_CALL_FIELDS: Final = (
    "httpOptions",
    "http_options",
    "shouldReturnHttpResponse",
    "should_return_http_response",
)
_GUARDRAIL_CHECKED_FIELDS: Final = frozenset({"contents", "config", "systemInstruction", "system_instruction", "tools"})
_BUILT_IN_PROVIDERS: Final = frozenset(provider.value for provider in LlmProviders)
_CALLER_DATA_FIELDS: Final = frozenset({"args", "response"})
_SDK_ONLY_RESPONSE_FIELDS: Final = frozenset({"sdkHttpResponse", "automaticFunctionCallingHistory", "parsed"})
_STR_KEYED_MAPPING: Final = TypeAdapter(Mapping[str, object])
_OBJECT_SEQUENCE: Final = TypeAdapter(Sequence[object])
_JSON_VALUE: Final = TypeAdapter[JsonValue](JsonValue)
_GENERATE_CONTENT_PAYLOAD: Final = TypeAdapter(object)
_STREAM_END: Final = object()
#################################################


def _custom_generate_content_handler(provider: str) -> CustomLLM | None:
    if provider in _BUILT_IN_PROVIDERS:
        return None
    return ProviderConfigManager.get_custom_llm_handler(provider)


def _mark_async_entrypoint(raw_logging_obj: object, marker: str, is_async: object) -> None:
    if raw_logging_obj is not None:
        logging_obj_of(raw_logging_obj).model_call_details.setdefault("litellm_params", {})[marker] = is_async


class GenerateContentSetupResult(LiteLLMBaseModel):
    """Internal Type - Result of setting up a generate content call"""

    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    model: str
    request_body: dict[str, object]
    custom_llm_provider: str
    generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig | None
    generate_content_config_dict: dict[str, object]
    native_request_fields: dict[str, object]
    litellm_params: GenericLiteLLMParams
    litellm_logging_obj: LiteLLMLoggingObj
    litellm_call_id: str | None


class GenerateContentHelper:
    """Helper class for Google GenAI generate content operations"""

    @staticmethod
    def mock_generate_content_response(
        mock_response: str = "This is a mock response from Google GenAI generate_content.",
    ) -> dict[str, object]:
        """Mock response for generate_content for testing purposes"""
        return {
            "text": mock_response,
            "candidates": [
                {
                    "content": {"parts": [{"text": mock_response}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                    "safetyRatings": [],
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "totalTokenCount": 30,
            },
        }

    @staticmethod
    def setup_generate_content_call(
        model: str,
        contents: GenerateContentContentListUnionDict,
        config: GenerateContentConfigDict | None = None,
        custom_llm_provider: str | None = None,
        tools: ToolConfigDict | None = None,
        extra_body: Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> GenerateContentSetupResult:
        """
        Common setup logic for generate_content calls

        Args:
            model: The model name
            contents: The content to generate from
            config: Optional configuration
            custom_llm_provider: Optional custom LLM provider
            tools: Optional tools
            extra_body: Optional request fields the caller adds to the upstream body
            **kwargs: Additional keyword arguments

        Returns:
            GenerateContentSetupResult containing all setup information
        """
        raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_logging_obj: Final = None if raw_logging_obj is None else logging_obj_of(raw_logging_obj)
        litellm_call_id: Final = optional_str(kwargs.get("litellm_call_id", None))
        sent_config: Final = config or kwargs.get("generationConfig") or kwargs.get("generation_config")
        request_config: Final = (
            sent_config.model_dump(mode="json", exclude_none=True)
            if isinstance(sent_config, BaseModel)
            else sent_config
        )

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        ## MOCK RESPONSE LOGIC (only for non-streaming)
        if (
            not kwargs.get("stream", False)
            and litellm_params.mock_response
            and isinstance(litellm_params.mock_response, str)
        ):
            raise ValueError("Mock response should be handled by caller")

        (
            model,
            custom_llm_provider,
            dynamic_api_key,
            dynamic_api_base,
        ) = litellm.get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=litellm_params.api_base,
            api_key=litellm_params.api_key,
        )

        if litellm_params.custom_llm_provider is None:
            litellm_params.custom_llm_provider = custom_llm_provider

        if request_config is not None and not isinstance(request_config, Mapping):
            raise litellm.BadRequestError(
                message="generationConfig must be an object",
                model=model,
                llm_provider=custom_llm_provider,
            )

        custom_handler: Final = _custom_generate_content_handler(custom_llm_provider)
        # get provider config
        native_provider_config: Final[BaseGoogleGenAIGenerateContentConfig | None] = (
            ProviderConfigManager.get_provider_google_genai_generate_content_config(
                model=model,
                provider=litellm.LlmProviders(custom_llm_provider),
                litellm_params=litellm_params.model_dump(include={"base_model", "api_base"}),
            )
            if custom_handler is None
            else None
        )
        routed_request: Final[Mapping[str, object]] = {
            **_STR_KEYED_MAPPING.validate_python(kwargs),
            "extra_body": extra_body,
            "contents": _request_json(contents),  # pyright: ignore[reportUnknownArgumentType]  # GenerateContentContentListUnionDict is Any without google-genai installed
            "tools": _request_json(tools),  # pyright: ignore[reportUnknownArgumentType]  # ToolConfigDict is Any without google-genai installed
        }
        generate_content_provider_config: Final = (
            None
            if native_provider_config is None
            or native_provider_config.answers_through_chat_completion(
                routed_request,
                _STR_KEYED_MAPPING.validate_python(request_config or {}),
            )
            else native_provider_config
        )

        if generate_content_provider_config is None:
            # Use adapter to transform to completion format when provider config is None
            # Signal that we should use the adapter by returning special result
            if litellm_logging_obj is None:
                raise ValueError("litellm_logging_obj is required, but got None")
            if custom_handler is not None:
                request_kwargs: Final = _STR_KEYED_MAPPING.validate_python(kwargs)
                litellm_logging_obj.update_from_kwargs(  # pyright: ignore[reportUnknownMemberType]  # legacy logging interface is untyped
                    kwargs=kwargs,
                    model=model,
                    optional_params={
                        "generationConfig": _CUSTOM_GENERATE_CONTENT_BODY.validate_python(request_config or {})
                    },
                    litellm_params={
                        "litellm_call_id": litellm_call_id,
                        **{key: value for key, value in request_kwargs.items() if key in CUSTOM_PRICING_PARAMS},
                    },
                    custom_llm_provider=custom_llm_provider,
                )
                litellm_logging_obj.set_per_call_pricing(  # pyright: ignore[reportUnknownMemberType]  # ModelInfo has untyped fields
                    per_call_model_info(model, custom_llm_provider, request_kwargs, "chat"),
                    request_set_prices(request_kwargs),
                )
            return GenerateContentSetupResult(
                model=model,
                custom_llm_provider=custom_llm_provider,
                request_body={},  # Will be handled by adapter
                generate_content_provider_config=None,
                generate_content_config_dict=dict(
                    config_without_top_level_twins(
                        _STR_KEYED_MAPPING.validate_python(request_config or {}),
                        {
                            **{field: kwargs[field] for field in _CUSTOM_NATIVE_REQUEST_FIELDS if field in kwargs},
                            "tools": tools,
                        },
                    )
                ),
                native_request_fields={},
                litellm_params=litellm_params,
                litellm_logging_obj=litellm_logging_obj,
                litellm_call_id=litellm_call_id,
            )

        #########################################################################################
        # Construct request body
        #########################################################################################
        top_level_fields: Final = generate_content_provider_config.get_generate_content_request_top_level_fields()
        config_fields: Final = _STR_KEYED_MAPPING.validate_python(request_config or {})
        _require_droppable_sdk_call_options(config_fields, litellm_params, model, custom_llm_provider)
        request_field_names: Final = frozenset((*_CONFIG_REQUEST_FIELDS, *top_level_fields))
        loose_request_fields: Final = {field: kwargs[field] for field in top_level_fields if field in kwargs}
        sent_top_level_fields: Final = {
            **loose_request_fields,
            **{field: kwargs[field] for field in _SYSTEM_INSTRUCTION_FIELDS if field in kwargs},
            "tools": tools,
        }
        lifted_request_fields: Final = config_request_fields(
            config_without_top_level_twins(config_fields, sent_top_level_fields), request_field_names
        )
        generate_content_config_dict: Final = generate_content_provider_config.map_generate_content_optional_params(
            generate_content_config_dict={
                key: value
                for key, value in config_fields.items()
                if snake_to_camel(key) not in request_field_names | _SDK_CLIENT_CONFIG_FIELDS
            },
            model=model,
        )
        system_instruction: Final = _top_level_system_instruction(kwargs)
        # Native top-level REST fields arrive as loose kwargs and are otherwise dropped.
        native_request_fields: Final[dict[str, object]] = {**loose_request_fields, **lifted_request_fields}
        request_body: Final = generate_content_provider_config.transform_generate_content_request(
            model=model,
            contents=contents,
            tools=tools,
            generate_content_config_dict=generate_content_config_dict,
            system_instruction=system_instruction,
        )

        # Pre Call logging
        if litellm_logging_obj is None:
            raise ValueError("litellm_logging_obj is required, but got None")

        vertex_location: Final = VertexBase.explicit_vertex_ai_location(dict(litellm_params))
        litellm_logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            optional_params=dict(generate_content_config_dict),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **({"vertex_location": vertex_location} if vertex_location else {}),
            },
            custom_llm_provider=custom_llm_provider,
        )

        return GenerateContentSetupResult(
            model=model,
            custom_llm_provider=custom_llm_provider,
            request_body=request_body,
            generate_content_provider_config=generate_content_provider_config,
            generate_content_config_dict=generate_content_config_dict,
            native_request_fields=native_request_fields,
            litellm_params=litellm_params,
            litellm_logging_obj=litellm_logging_obj,
            litellm_call_id=litellm_call_id,
        )


def _top_level_system_instruction(kwargs: Mapping[str, object]) -> object | None:
    sent: Final = next((kwargs[key] for key in _SYSTEM_INSTRUCTION_FIELDS if kwargs.get(key) is not None), None)
    return None if sent is None else system_instruction_content(sent)


def _require_droppable_sdk_call_options(
    config_fields: Mapping[str, object], litellm_params: GenericLiteLLMParams, model: str, custom_llm_provider: str
) -> None:
    set_fields: Final = tuple(field for field in _SDK_CLIENT_CALL_FIELDS if config_fields.get(field))
    if not set_fields:
        return
    if litellm_params.drop_params or litellm.drop_params:
        return
    raise litellm.UnsupportedParamsError(
        message=(
            f"{', '.join(set_fields)} configures the google-genai client's own HTTP call, which LiteLLM does not "
            "make. Pass timeout, extra_headers, or extra_body to LiteLLM instead, or set drop_params=True to drop it."
        ),
        llm_provider=custom_llm_provider,
        model=model,
    )


def _merge_native_request_fields(
    native_request_fields: dict[str, object],
    extra_body: Mapping[str, object] | None,
) -> dict[str, object] | None:
    """
    Merge native top-level request fields into ``extra_body`` so the HTTP handler
    forwards them verbatim onto the outgoing request body. An explicit ``extra_body``
    value wins on conflict, except that a ``functionCallingConfig`` setting neither a mode
    nor allowed function names keeps the request's. Returns ``None`` only when there is genuinely nothing to
    forward (no native fields and no caller-supplied ``extra_body``), preserving the
    prior behavior without discarding an explicit ``extra_body={}``.
    """
    if not native_request_fields and extra_body is None:
        return None
    caller_fields: Final = extra_body or {}
    merged: Final = {**native_request_fields, **caller_fields}
    tool_config: Final = tool_config_keeping_tool_choice(
        native_request_fields.get("toolConfig"), caller_fields.get("toolConfig")
    )
    return merged if tool_config is None else {**merged, "toolConfig": tool_config}


def _unary_extra_body(
    setup_result: GenerateContentSetupResult, extra_body: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    merged: Final = _merge_native_request_fields(setup_result.native_request_fields, extra_body)
    if merged is None or not drops_unsupported_params(setup_result.litellm_params.drop_params):
        return merged
    return without_streamed_args_flag(merged)


def _custom_adapter_logging_obj(setup_result: GenerateContentSetupResult) -> LiteLLMLoggingObj | None:
    if _custom_generate_content_handler(setup_result.custom_llm_provider) is None:
        return None
    return setup_result.litellm_logging_obj


def _require_custom_stream_hook(setup_result: GenerateContentSetupResult, is_async: bool) -> None:
    custom_handler: Final = _custom_generate_content_handler(setup_result.custom_llm_provider)
    if custom_handler is None:
        return
    hook_name: Final = "astreaming" if is_async else "streaming"
    native_hook_name: Final = "agenerate_content_stream" if is_async else "generate_content_stream"
    if getattr(type(custom_handler), hook_name) is getattr(CustomLLM, hook_name):
        raise litellm.APIConnectionError(
            message=f"{setup_result.custom_llm_provider} implements neither {native_hook_name} nor {hook_name}, so it cannot stream generateContent",
            llm_provider=setup_result.custom_llm_provider,
            model=setup_result.model,
        )


def _require_adapter_generation_config(setup_result: GenerateContentSetupResult) -> None:
    if _custom_generate_content_handler(setup_result.custom_llm_provider) is None:
        return
    if setup_result.litellm_params.drop_params or litellm.drop_params:
        return
    untranslated: Final = adapter_untranslated_generation_config(setup_result.generate_content_config_dict)
    if untranslated:
        raise litellm.UnsupportedParamsError(
            message=(
                f"{setup_result.custom_llm_provider} has no generateContent hook, and the completion adapter cannot "
                f"send generationConfig {list(untranslated)}. Set drop_params=True to drop them."
            ),
            llm_provider=setup_result.custom_llm_provider,
            model=setup_result.model,
        )


def _plain_json_value(value: object) -> JsonValue:
    return _JSON_VALUE.validate_python(to_jsonable_python(value, fallback=str))


def _gemini_wire_value(value: object, camel_case_keys: bool, depth: int = 0) -> JsonValue:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return _plain_json_value(value)
    match value:
        case bytes():
            return base64.b64encode(value).decode()
        case str():
            return value
        case Mapping():
            return {
                (snake_to_camel(key) if camel_case_keys else key): _gemini_wire_value(
                    item, camel_case_keys and key not in _CALLER_DATA_FIELDS, depth + 1
                )
                for key, item in _STR_KEYED_MAPPING.validate_python(value).items()
                if item is not None or not camel_case_keys
            }
        case Sequence():
            return [
                _gemini_wire_value(item, camel_case_keys, depth + 1) for item in _OBJECT_SEQUENCE.validate_python(value)
            ]
        case _:
            return _plain_json_value(value)


def _custom_generate_content_wire_dict(response: object) -> Mapping[str, JsonValue] | None:
    wire_body: Final = _gemini_wire_value(
        _GENERATE_CONTENT_RESULT.validate_python(
            _GENERATE_CONTENT_RESULT.dump_python(response, by_alias=True, exclude_none=True)
        ),
        camel_case_keys=True,
    )
    if not isinstance(wire_body, dict):
        return None
    return {key: value for key, value in wire_body.items() if key not in _SDK_ONLY_RESPONSE_FIELDS}


def _custom_generate_content_wire_body(response: object) -> Mapping[str, JsonValue]:
    return _custom_generate_content_wire_dict(response) or {}


def _custom_stream_wire_chunk(chunk: object, hook: str) -> Mapping[str, JsonValue]:
    wire_body: Final = _custom_generate_content_wire_dict(chunk)
    if wire_body is None:
        raise TypeError(
            f"custom {hook} chunks must be GenerateContentResponse objects or dicts, got {type(chunk).__name__}"
        )
    return wire_body


def _log_custom_generate_content_response(
    response: object, logging_obj: LiteLLMLoggingObj, contents: object, api_key: str | None
) -> Mapping[str, JsonValue]:
    wire_body: Final = _custom_generate_content_wire_body(response)
    raw_response: Final = httpx.Response(status_code=200, json={"usageMetadata": {}, **wire_body})
    logging_obj.model_call_details["httpx_response"] = raw_response  # rebind-ok: success logging needs raw response
    logging_obj.post_call(input=contents, api_key=api_key, original_response=raw_response.text)  # pyright: ignore[reportUnknownMemberType]  # legacy logging interface is untyped
    return wire_body


class _NativeContentHook(Protocol):
    def __call__(
        self,
        *,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: GenericLiteLLMParams,
        logging_obj: LiteLLMLoggingObj,
        optional_params: Mapping[str, object],
        api_key: str | None,
        api_base: str | None,
        timeout: float | httpx.Timeout | None,
    ) -> object: ...


@runtime_checkable
class _AsyncChunkStream(Protocol):
    def __aiter__(self) -> AsyncIterator[object]: ...

    def __anext__(self) -> Awaitable[object]: ...


@runtime_checkable
class _ChunkStream(Protocol):
    def __iter__(self) -> Iterator[object]: ...

    def __next__(self) -> object: ...


@dataclass(frozen=True, slots=True)
class _CustomNativeCall:
    setup_result: GenerateContentSetupResult
    contents: object
    config: Mapping[str, object] | None
    tools: object
    optional_params: Mapping[str, object]
    timeout: float | httpx.Timeout

    def send(self, hook: _NativeContentHook) -> object:
        litellm_params: Final = self.setup_result.litellm_params
        self.setup_result.litellm_logging_obj.pre_call(  # pyright: ignore[reportUnknownMemberType]  # legacy logging interface is untyped
            input=self.contents,
            api_key=litellm_params.api_key,
            additional_args={
                "complete_input_dict": {"contents": self.contents, "generationConfig": self.config, "tools": self.tools}
            },
        )
        return hook(
            model=self.setup_result.model,
            contents=self.contents,
            config=self.config,
            tools=self.tools,
            litellm_params=litellm_params,
            logging_obj=self.setup_result.litellm_logging_obj,
            optional_params=self.optional_params,
            api_key=litellm_params.api_key,
            api_base=litellm_params.api_base,
            timeout=self.timeout,
        )

    def count_prompt_tokens(self) -> int:
        model: Final = self.setup_result.model
        contents: Final = _request_json(self.contents)
        config: Final = self.config or {}
        config_instruction: Final = {key: value for key, value in config.items() if key in _SYSTEM_INSTRUCTION_FIELDS}
        request: Final = generate_content_body_to_completion(
            {**self.optional_params, "config": config_instruction, "contents": _user_turn_if_text(contents)}, model
        )
        sent_tools: Final = self.tools if self.tools is not None else config.get("tools")
        tools_tokens: Final = (
            0 if sent_tools is None else token_counter(model=model, text=_prompt_text(_request_json(sent_tools)))
        )
        if request is None or not request["messages"]:
            return token_counter(model=model, text=_prompt_text(contents)) + tools_tokens
        return token_counter(model=model, messages=request["messages"]) + tools_tokens


def _request_json(value: object) -> JsonValue:
    return _JSON_VALUE.validate_python(to_jsonable_python(value, by_alias=True, exclude_none=True, fallback=str))


def _user_turn_if_text(contents: JsonValue) -> JsonValue:
    return [{"role": "user", "parts": [{"text": contents}]}] if isinstance(contents, str) else contents


def _prompt_text(value: JsonValue) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _custom_native_call(
    setup_result: GenerateContentSetupResult,
    contents: object,
    config: object,
    tools: object,
    request_kwargs: Mapping[str, object],
    extra_headers: Mapping[str, object] | None,
    extra_query: Mapping[str, object] | None,
    extra_body: Mapping[str, object] | None,
    timeout: float | httpx.Timeout | None,
) -> _CustomNativeCall:
    request_sent_config: Final = config is not None or any(
        request_kwargs.get(field) is not None for field in ("generationConfig", "generation_config")
    )
    return _CustomNativeCall(
        setup_result=setup_result,
        contents=contents,
        config=setup_result.generate_content_config_dict if request_sent_config else None,
        tools=tools,
        optional_params=_CUSTOM_GENERATE_CONTENT_BODY.validate_python(
            {
                **{field: request_kwargs[field] for field in _CUSTOM_NATIVE_REQUEST_FIELDS if field in request_kwargs},
                "extra_headers": extra_headers,
                "extra_query": extra_query,
                "extra_body": extra_body,
            }
        ),
        timeout=timeout or request_timeout,
    )


def _unchecked_extra_body(extra_body: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if extra_body is None:
        return None
    return {key: value for key, value in extra_body.items() if key not in _GUARDRAIL_CHECKED_FIELDS}


def _overrides_native_stream_hook(handler: CustomLLM, is_async: bool) -> bool:
    if is_async:
        return type(handler).agenerate_content_stream is not CustomLLM.agenerate_content_stream
    return type(handler).generate_content_stream is not CustomLLM.generate_content_stream


async def _awaited(result: Awaitable[object]) -> object:
    return await result


def _first_stream_wire_chunk(first: object, provider: str, hook: str) -> Mapping[str, JsonValue]:
    if first is _STREAM_END:
        raise ValueError(f"{provider} {hook} yielded no chunks")
    return _custom_stream_wire_chunk(first, hook)


async def _async_wire_chunks(
    first: Mapping[str, JsonValue], rest: _AsyncChunkStream
) -> AsyncGenerator[Mapping[str, JsonValue], None]:
    yield first
    async for chunk in rest:
        yield _custom_stream_wire_chunk(chunk, "agenerate_content_stream")


def _wire_chunks(first: Mapping[str, JsonValue], rest: _ChunkStream) -> Generator[Mapping[str, JsonValue], None, None]:
    yield first
    yield from (_custom_stream_wire_chunk(chunk, "generate_content_stream") for chunk in rest)


async def _open_async_custom_stream(
    hook_result: object, native_call: _CustomNativeCall
) -> "AsyncCustomGenerateContentStreamingIterator":
    from litellm.google_genai.streaming_iterator import AsyncClosable, AsyncCustomGenerateContentStreamingIterator

    setup_result: Final = native_call.setup_result
    stream: Final = await _awaited(hook_result) if asyncio.iscoroutine(hook_result) else hook_result
    if not isinstance(stream, _AsyncChunkStream):
        raise TypeError(
            f"{setup_result.custom_llm_provider} agenerate_content_stream must return an async iterator, "
            f"got {type(stream).__name__}"
        )
    try:
        first: Final = _first_stream_wire_chunk(
            await anext(stream, _STREAM_END), setup_result.custom_llm_provider, "agenerate_content_stream"
        )
    except BaseException:
        if isinstance(stream, AsyncClosable):
            with suppress(Exception):
                await stream.aclose()
        raise
    return AsyncCustomGenerateContentStreamingIterator(
        chunks=_async_wire_chunks(first, stream),
        source=stream if isinstance(stream, AsyncClosable) else None,
        logging_obj=setup_result.litellm_logging_obj,
        model=setup_result.model,
        custom_llm_provider=setup_result.custom_llm_provider,
        count_prompt_tokens=native_call.count_prompt_tokens,
    )


def _open_custom_stream(
    hook_result: object, native_call: _CustomNativeCall
) -> "CustomGenerateContentStreamingIterator":
    from litellm.google_genai.streaming_iterator import Closable, CustomGenerateContentStreamingIterator

    setup_result: Final = native_call.setup_result
    if not isinstance(hook_result, _ChunkStream):
        raise TypeError(
            f"{setup_result.custom_llm_provider} generate_content_stream must return an iterator, "
            f"got {type(hook_result).__name__}"
        )
    try:
        first: Final = _first_stream_wire_chunk(
            next(hook_result, _STREAM_END), setup_result.custom_llm_provider, "generate_content_stream"
        )
    except BaseException:
        if isinstance(hook_result, Closable):
            with suppress(Exception):
                hook_result.close()
        raise
    return CustomGenerateContentStreamingIterator(
        chunks=_wire_chunks(first, hook_result),
        source=hook_result if isinstance(hook_result, Closable) else None,
        logging_obj=setup_result.litellm_logging_obj,
        model=setup_result.model,
        custom_llm_provider=setup_result.custom_llm_provider,
        count_prompt_tokens=native_call.count_prompt_tokens,
    )


async def _await_custom_generate_content_response(
    response: Awaitable[object], logging_obj: LiteLLMLoggingObj, contents: object, api_key: str | None
) -> Mapping[str, JsonValue]:
    result: Final = await response
    return _log_custom_generate_content_response(result, logging_obj, contents, api_key)


def _finish_custom_generate_content_response(
    response: object, logging_obj: LiteLLMLoggingObj, contents: object, api_key: str | None
) -> object:
    if asyncio.iscoroutine(response):
        return _await_custom_generate_content_response(response, logging_obj, contents, api_key)
    return _log_custom_generate_content_response(response, logging_obj, contents, api_key)


@client
async def agenerate_content(
    model: str,
    contents: GenerateContentContentListUnionDict,
    config: GenerateContentConfigDict | None = None,
    tools: ToolConfigDict | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> object:
    """
    Async: Generate content using Google GenAI
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["agenerate_content"] = True

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model,
                custom_llm_provider=custom_llm_provider,
            )

        func: Final = partial(
            generate_content,
            model=model,
            contents=contents,
            config=config,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = _GENERATE_CONTENT_RESULT.validate_python(await init_response)
        else:
            response = init_response

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def generate_content(
    model: str,
    contents: GenerateContentContentListUnionDict,
    config: GenerateContentConfigDict | None = None,
    tools: ToolConfigDict | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> object:
    """
    Generate content using Google GenAI
    """
    local_vars: Final = locals()
    try:
        _is_async: Final = kwargs.pop("agenerate_content", False)

        _mark_async_entrypoint(kwargs.get("litellm_logging_obj"), CallTypes.agenerate_content.value, _is_async)

        # Check for mock response first
        litellm_params: Final = GenericLiteLLMParams(**kwargs)
        if litellm_params.mock_response and isinstance(litellm_params.mock_response, str):
            return GenerateContentHelper.mock_generate_content_response(mock_response=litellm_params.mock_response)

        # Setup the call
        setup_result: Final = GenerateContentHelper.setup_generate_content_call(
            model=model,
            contents=contents,
            config=config,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            extra_body=extra_body,
            **kwargs,
        )

        custom_handler: Final = _custom_generate_content_handler(setup_result.custom_llm_provider)
        native_hook_overridden: Final = custom_handler is not None and (
            type(custom_handler).agenerate_content is not CustomLLM.agenerate_content
            if _is_async
            else type(custom_handler).generate_content is not CustomLLM.generate_content
        )
        if custom_handler is not None and native_hook_overridden:
            native_call: Final = _custom_native_call(
                setup_result,
                _GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                _GENERATE_CONTENT_PAYLOAD.validate_python(config),
                _GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                kwargs,
                extra_headers,
                extra_query,
                extra_body,
                timeout,
            )
            return _finish_custom_generate_content_response(
                native_call.send(custom_handler.agenerate_content if _is_async else custom_handler.generate_content),
                setup_result.litellm_logging_obj,
                native_call.contents,
                setup_result.litellm_params.api_key,
            )

        system_instruction: Final = _top_level_system_instruction(kwargs)

        # Check if we should use the adapter (when provider config is None)
        if setup_result.generate_content_provider_config is None:
            _require_adapter_generation_config(setup_result)
            # Use the adapter to convert to completion format
            adapter_response: Final = GenerateContentToCompletionHandler.generate_content_handler(
                model=model,
                contents=contents,
                config=setup_result.generate_content_config_dict,
                tools=tools,
                _is_async=bool(_is_async),
                litellm_params=setup_result.litellm_params,
                extra_headers=extra_headers,
                custom_logging_obj=setup_result.litellm_logging_obj if custom_handler is not None else None,
                timeout=timeout,
                **kwargs,
            )
            if custom_handler is not None:
                return _finish_custom_generate_content_response(
                    adapter_response,
                    setup_result.litellm_logging_obj,
                    _GENERATE_CONTENT_RESULT.validate_python(contents),
                    setup_result.litellm_params.api_key,
                )
            return adapter_response

        # Call the standard handler
        response: Final = _GENERATE_CONTENT_RESULT.validate_python(
            base_llm_http_handler.generate_content_handler(
                model=setup_result.model,
                contents=_GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                tools=_GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                generate_content_provider_config=setup_result.generate_content_provider_config,
                generate_content_config_dict=setup_result.generate_content_config_dict,
                custom_llm_provider=setup_result.custom_llm_provider,
                litellm_params=setup_result.litellm_params,
                logging_obj=setup_result.litellm_logging_obj,
                extra_headers=extra_headers,
                extra_body=_unary_extra_body(setup_result, extra_body),
                timeout=timeout or request_timeout,
                _is_async=bool(_is_async),
                client=http_client_of(kwargs.get("client")),
                litellm_metadata=(
                    metadata
                    if has_attributes(metadata := kwargs.get("litellm_metadata", {}), dict[str, object], "get")
                    else None
                ),
                system_instruction=system_instruction,
            )
        )

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def agenerate_content_stream(
    model: str,
    contents: GenerateContentContentListUnionDict,
    config: GenerateContentConfigDict | None = None,
    tools: ToolConfigDict | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> object:
    """
    Async: Generate content using Google GenAI with streaming response
    """
    local_vars: Final = locals()
    try:
        kwargs["agenerate_content_stream"] = True

        _mark_async_entrypoint(kwargs.get("litellm_logging_obj"), CallTypes.agenerate_content_stream.value, True)

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model, api_base=local_vars.get("base_url", None)
            )

        # Setup the call
        setup_result: Final = GenerateContentHelper.setup_generate_content_call(
            model=model,
            contents=contents,
            config=config,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            extra_body=extra_body,
            **kwargs,
        )

        custom_handler: Final = _custom_generate_content_handler(setup_result.custom_llm_provider)
        if custom_handler is not None and _overrides_native_stream_hook(custom_handler, is_async=True):
            native_call: Final = _custom_native_call(
                setup_result,
                _GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                _GENERATE_CONTENT_PAYLOAD.validate_python(config),
                _GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                kwargs,
                extra_headers,
                extra_query,
                _unchecked_extra_body(extra_body),
                timeout,
            )
            return await _open_async_custom_stream(
                native_call.send(custom_handler.agenerate_content_stream), native_call
            )

        system_instruction: Final = _top_level_system_instruction(kwargs)

        # Check if we should use the adapter (when provider config is None)
        if setup_result.generate_content_provider_config is None:
            if "stream" in kwargs:
                kwargs.pop("stream", None)
            _require_custom_stream_hook(setup_result, is_async=True)
            _require_adapter_generation_config(setup_result)

            # Use the adapter to convert to completion format
            return await GenerateContentToCompletionHandler.async_generate_content_handler(
                model=model,
                contents=contents,
                config=setup_result.generate_content_config_dict,
                litellm_params=setup_result.litellm_params,
                tools=tools,
                stream=True,
                extra_headers=extra_headers,
                custom_logging_obj=_custom_adapter_logging_obj(setup_result),
                timeout=timeout,
                **kwargs,
            )

        # Call the handler with async enabled and streaming
        # Return the coroutine directly for the router to handle
        return _GENERATE_CONTENT_RESULT.validate_python(
            await base_llm_http_handler.generate_content_handler(
                model=setup_result.model,
                contents=_GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                generate_content_provider_config=setup_result.generate_content_provider_config,
                generate_content_config_dict=setup_result.generate_content_config_dict,
                tools=_GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                custom_llm_provider=setup_result.custom_llm_provider,
                litellm_params=setup_result.litellm_params,
                logging_obj=setup_result.litellm_logging_obj,
                extra_headers=extra_headers,
                extra_body=_merge_native_request_fields(setup_result.native_request_fields, extra_body),
                timeout=timeout or request_timeout,
                _is_async=True,
                client=http_client_of(kwargs.get("client")),
                stream=True,
                litellm_metadata=(
                    metadata
                    if has_attributes(metadata := kwargs.get("litellm_metadata", {}), dict[str, object], "get")
                    else None
                ),
                system_instruction=system_instruction,
            )
        )

    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def generate_content_stream(
    model: str,
    contents: GenerateContentContentListUnionDict,
    config: GenerateContentConfigDict | None = None,
    tools: ToolConfigDict | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> object:
    """
    Generate content using Google GenAI with streaming response
    """
    local_vars: Final = locals()
    try:
        # Remove any async-related flags since this is the sync function
        _is_async: Final = kwargs.pop("agenerate_content_stream", False)

        _mark_async_entrypoint(kwargs.get("litellm_logging_obj"), CallTypes.agenerate_content_stream.value, _is_async)

        # Setup the call
        setup_result: Final = GenerateContentHelper.setup_generate_content_call(
            model=model,
            contents=contents,
            config=config,
            custom_llm_provider=custom_llm_provider,
            tools=tools,
            extra_body=extra_body,
            **kwargs,
        )

        custom_handler: Final = _custom_generate_content_handler(setup_result.custom_llm_provider)
        if custom_handler is not None and _overrides_native_stream_hook(custom_handler, is_async=_is_async is True):
            native_call: Final = _custom_native_call(
                setup_result,
                _GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                _GENERATE_CONTENT_PAYLOAD.validate_python(config),
                _GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                kwargs,
                extra_headers,
                extra_query,
                _unchecked_extra_body(extra_body),
                timeout,
            )
            if _is_async is True:
                return _open_async_custom_stream(native_call.send(custom_handler.agenerate_content_stream), native_call)
            return _open_custom_stream(native_call.send(custom_handler.generate_content_stream), native_call)

        system_instruction: Final = _top_level_system_instruction(kwargs)

        # Check if we should use the adapter (when provider config is None)
        if setup_result.generate_content_provider_config is None:
            if "stream" in kwargs:
                kwargs.pop("stream", None)
            _require_custom_stream_hook(setup_result, is_async=_is_async is True)
            _require_adapter_generation_config(setup_result)

            # Use the adapter to convert to completion format
            return GenerateContentToCompletionHandler.generate_content_handler(
                model=model,
                contents=contents,
                config=setup_result.generate_content_config_dict,
                _is_async=bool(_is_async),
                litellm_params=setup_result.litellm_params,
                stream=True,
                extra_headers=extra_headers,
                custom_logging_obj=_custom_adapter_logging_obj(setup_result),
                timeout=timeout,
                **kwargs,
            )

        # Call the handler with streaming enabled (sync version)
        return _GENERATE_CONTENT_RESULT.validate_python(
            base_llm_http_handler.generate_content_handler(
                model=setup_result.model,
                contents=_GENERATE_CONTENT_PAYLOAD.validate_python(contents),
                generate_content_provider_config=setup_result.generate_content_provider_config,
                generate_content_config_dict=setup_result.generate_content_config_dict,
                tools=_GENERATE_CONTENT_PAYLOAD.validate_python(tools),
                custom_llm_provider=setup_result.custom_llm_provider,
                litellm_params=setup_result.litellm_params,
                logging_obj=setup_result.litellm_logging_obj,
                extra_headers=extra_headers,
                extra_body=_merge_native_request_fields(setup_result.native_request_fields, extra_body),
                timeout=timeout or request_timeout,
                _is_async=bool(_is_async),
                client=http_client_of(kwargs.get("client")),
                stream=True,
                litellm_metadata=(
                    metadata
                    if has_attributes(metadata := kwargs.get("litellm_metadata", {}), dict[str, object], "get")
                    else None
                ),
                system_instruction=system_instruction,
            )
        )

    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )
