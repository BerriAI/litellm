import asyncio
import contextvars
import importlib
import math
from collections.abc import Callable, Collection, Coroutine, Mapping
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, TypeVar, cast, get_type_hints, overload

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from litellm.images.utils import ImageEditRequestUtils

import httpx
import openai

import litellm

# client is imported from litellm as it's a decorator
from litellm import client
from litellm.constants import request_timeout as DEFAULT_REQUEST_TIMEOUT
from litellm.exceptions import LiteLLMUnknownProvider
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, optional_str
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    callable_of,
    drops_unsupported_params,
    require_attributes,
    str_param,
)
from litellm.litellm_core_utils.get_llm_provider_logic import (
    invalid_provider_routing_hints_message,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_request_utils import flatten_form_field_values
from litellm.litellm_core_utils.mock_functions import mock_image_generation
from litellm.llms.azure.common_utils import AZURE_V1_API_VERSION, is_azure_openai_v1_base
from litellm.llms.base_llm import BaseImageEditConfig, BaseImageGenerationConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, handler_for_httpx_client
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.utils import exception_type, filter_out_litellm_params, get_litellm_params, header_auth_params

#################### Initialize provider clients ####################
llm_http_handler: BaseLLMHTTPHandler = BaseLLMHTTPHandler()
from openai.types.audio.transcription_create_params import FileTypes

# BFL handlers
from litellm.llms.black_forest_labs.image_edit.handler import bfl_image_edit
from litellm.llms.black_forest_labs.image_generation.handler import bfl_image_generation
from litellm.llms.openai.workload_identity import resolve_openai_workload_identity_config
from litellm.llms.openai_like.common_utils import (
    accepts_openai_key,
    missing_json_provider_key_error,
    missing_openai_compatible_provider_key_error,
    with_canonical_authorization,
)
from litellm.main import (
    azure_chat_completions,
    base_llm_aiohttp_handler,
    base_llm_http_handler,
    bedrock_image_edit,
    bedrock_image_generation,
    openai_chat_completions,
    openai_image_variations,
)

###########################################
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import IMAGE_CONFIG_FIELDS, ImageEditOptionalRequestParams, UnsupportedImageParam
from litellm.types.llms.openai import ImageGenerationRequestQuality
from litellm.types.router import CustomPricingLiteLLMParams, GenericLiteLLMParams
from litellm.types.utils import (
    LITELLM_IMAGE_VARIATION_PROVIDERS,
    DynamicPromptManagementParamLiteral,
    LlmProviders,
    ProviderRoutingHints,
)
from litellm.utils import (
    EXTRA_BODY_ROUTING_KEYS,
    ImageResponse,
    ProviderConfigManager,
    get_llm_provider,
    get_optional_params_image_gen,
)

_PROVIDER_ROUTING_HINTS: Final = TypeAdapter(ProviderRoutingHints)
_OPTIONAL_OBJECT_DICT_ADAPTER: Final = TypeAdapter[dict[str, object] | None](dict[str, object] | None)
_OPTIONAL_STRING_DICT_ADAPTER: Final = TypeAdapter[dict[str, str] | None](dict[str, str] | None)
_OBJECT_DICT_ADAPTER: Final = TypeAdapter[dict[str, object]](dict[str, object])
_MAX_RETRIES: Final = TypeAdapter(int)
_ASYNC_IMAGE_HANDLER_PROVIDERS: Final = frozenset({LlmProviders.REPLICATE.value, LlmProviders.VOLCENGINE.value})


_UNSET_IMAGE_GENERATION_TIMEOUT: Final = 600.0
_TimeoutT = TypeVar("_TimeoutT")
_UnsetT = TypeVar("_UnsetT")


def _own_key_fallback(custom_llm_provider: str | None) -> str | None:
    if accepts_openai_key(custom_llm_provider):
        return None
    if custom_llm_provider == "xinference":
        return litellm.api_key or get_secret_str("XINFERENCE_API_KEY") or "stub-xinference-key"
    return litellm.api_key


def _seconds_or(timeout: _TimeoutT | str, unset: _UnsetT) -> _TimeoutT | float | _UnsetT:
    if not isinstance(timeout, str):
        return timeout
    try:
        seconds: Final = float(timeout)
    except ValueError:
        return unset
    return seconds if math.isfinite(seconds) and seconds >= 0 else unset


def _sdk_max_retries(max_retries: object, is_router_call: bool) -> int:
    if is_router_call:
        return 0
    return openai.DEFAULT_MAX_RETRIES if max_retries is None else _MAX_RETRIES.validate_python(max_retries)


def _supplied_openai_client(client: object) -> openai.OpenAI | openai.AsyncOpenAI | None:
    return client if isinstance(client, openai.OpenAI | openai.AsyncOpenAI) else None


def _image_http_handler(
    supplied_openai_client: openai.OpenAI | openai.AsyncOpenAI | None, client: object
) -> HTTPHandler | AsyncHTTPHandler | None:
    if supplied_openai_client is not None:
        return handler_for_httpx_client(supplied_openai_client._client)  # pyright: ignore[reportPrivateUsage]  # the SDK keeps the caller's http_client only here
    return client if isinstance(client, HTTPHandler | AsyncHTTPHandler) else None


_STRING_DICT_ADAPTER: Final = TypeAdapter[dict[str, str]](dict[str, str])
_PROVIDERS_RESOLVING_THEIR_OWN_IMAGE_BASE: Final = (
    LlmProviders.DASHSCOPE,
    LlmProviders.QWENCLOUD,
    LlmProviders.QWEN_AI_PLATFORM,
    LlmProviders.VOLCENGINE,
)

# Cache for ImageEditRequestUtils to avoid repeated __getattr__ calls
_ImageEditRequestUtils_cache: type["ImageEditRequestUtils"] | None = None


def _get_ImageEditRequestUtils() -> type["ImageEditRequestUtils"]:
    """Get ImageEditRequestUtils, loading it lazily if needed."""
    global _ImageEditRequestUtils_cache
    if _ImageEditRequestUtils_cache is None:
        # Access via module to trigger __getattr__ if not cached
        from litellm.images import main as images_main

        _ImageEditRequestUtils_cache = images_main.ImageEditRequestUtils
    assert _ImageEditRequestUtils_cache is not None  # Type narrowing for type checker
    return _ImageEditRequestUtils_cache


def _chatgpt_image_params(kwargs: Mapping[str, object]) -> GenericLiteLLMParams:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    headers: Final = ResponsesAPIRequestUtils.merge_client_forwarded_headers(
        _OPTIONAL_OBJECT_DICT_ADAPTER.validate_python(kwargs.get("extra_headers")),
        _OPTIONAL_STRING_DICT_ADAPTER.validate_python(kwargs.get("headers")),
    )
    return GenericLiteLLMParams.model_validate({**kwargs, "extra_headers": headers})


def _chatgpt_image_headers(model: str, params: GenericLiteLLMParams, headers: Mapping[str, str]) -> Mapping[str, str]:
    from litellm.llms.chatgpt.common_utils import get_chatgpt_request_credential
    from litellm.llms.chatgpt.responses.transformation import ChatGPTResponsesAPIConfig

    credential: Final = get_chatgpt_request_credential(params)
    credential_headers: Final = (
        {
            "Authorization": f"Bearer {credential.access_token}",
            **({"ChatGPT-Account-Id": credential.account_id} if credential.account_id else {}),
        }
        if credential is not None
        else {}
    )
    explicit_account_id: Final = next(
        (value for name, value in headers.items() if name.lower() == "chatgpt-account-id"), None
    )
    auth_headers: Final = ChatGPTResponsesAPIConfig().validate_environment(
        headers=credential_headers, model=model, litellm_params=params
    )
    return {
        **{k: v for k, v in auth_headers.items() if k.lower() not in ("content-type", "accept")},
        **{
            k: v
            for k, v in headers.items()
            if k.lower() not in ("authorization", "chatgpt-account-id", "cookie", "x-litellm-api-key")
        },
        **({"ChatGPT-Account-Id": explicit_account_id} if credential is None and explicit_account_id else {}),
        "Accept": "application/json",
    }


##### Image Generation #######################
def _token_provider_of(value: object) -> Callable[..., object] | None:
    return value if callable(value) else None


def _openai_client_of(value: object) -> openai.OpenAI | openai.AsyncOpenAI | None:
    if value is None or isinstance(value, (openai.OpenAI, openai.AsyncOpenAI)):
        return value
    return require_attributes(value, openai.OpenAI, "images")


@client
async def aimage_generation(*args, **kwargs: object) -> ImageResponse | AsyncImageStream:
    """
    Asynchronously calls the `image_generation` function with the given arguments and keyword arguments.

    Parameters:
    - `args` (tuple): Positional arguments to be passed to the `image_generation` function.
    - `kwargs` (dict): Keyword arguments to be passed to the `image_generation` function.

    Returns:
    - `response` (Any): The response returned by the `image_generation` function.
    """
    loop: Final = asyncio.get_event_loop()
    model: Final = args[0] if len(args) > 0 else kwargs["model"]
    ### PASS ARGS TO Image Generation ###
    kwargs["aimg_generation"] = True
    try:
        provider_hints: Final = _PROVIDER_ROUTING_HINTS.validate_python(kwargs)
    except ValidationError as error:
        raise litellm.BadRequestError(
            message=invalid_provider_routing_hints_message(error), model=optional_str(model), llm_provider=""
        ) from error
    custom_llm_provider = None
    try:
        # Use a partial function to pass your keyword arguments
        func: Final = partial(image_generation, *args, **kwargs)

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)

        _, custom_llm_provider, _, _ = get_llm_provider(
            model=require_attributes(model, str, "startswith"),
            custom_llm_provider=provider_hints.get("custom_llm_provider"),
            api_base=provider_hints.get("api_base"),
            litellm_params=(
                _chatgpt_image_params(_OBJECT_DICT_ADAPTER.validate_python(kwargs))
                if provider_hints.get("custom_llm_provider") == "chatgpt"
                or (isinstance(model, str) and model.startswith("chatgpt/"))
                else None
            ),
        )

        # Await normally
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        response: ImageResponse | AsyncImageStream | None = None
        if isinstance(init_response, dict):
            response = ImageResponse(**init_response)
        elif isinstance(init_response, ImageResponse):  ## CACHING SCENARIO
            response = init_response
        elif asyncio.iscoroutine(init_response):
            response = await init_response

        if response is None:
            raise ValueError("Unable to get Image Response. Please pass a valid llm_provider.")

        return response
    except Exception as e:
        custom_llm_provider = custom_llm_provider or "openai"
        raise exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=args,
            extra_kwargs=kwargs,
        )


# fmt: off

# Overload for when aimg_generation=True (returns Coroutine)
@overload
def image_generation(
    prompt: str,
    model: str | None = None,
    n: int | None = None,
    quality: str | ImageGenerationRequestQuality | None = None,
    response_format: str | None = None,
    size: str | None = None,
    style: str | None = None,
    user: str | None = None,
    timeout: float = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: str | None = None,
    *,
    aimg_generation: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, ImageResponse | AsyncImageStream]:
    ...



# Overload for when aimg_generation=False or not specified (returns ImageResponse)
@overload
def image_generation(
    prompt: str,
    model: str | None = None,
    n: int | None = None,
    quality: str | ImageGenerationRequestQuality | None = None,
    response_format: str | None = None,
    size: str | None = None,
    style: str | None = None,
    user: str | None = None,
    timeout: float = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: str | None = None,
    *,
    aimg_generation: Literal[False] = False,
    **kwargs: object,
) -> ImageResponse: 
    ...

# fmt: on


@client
def image_generation(
    prompt: str,
    model: str | None = None,
    n: int | None = None,
    quality: str | ImageGenerationRequestQuality | None = None,
    response_format: str | None = None,
    size: str | None = None,
    style: str | None = None,
    user: str | None = None,
    timeout: float = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> ImageResponse | ImageStream | Coroutine[object, object, ImageResponse | AsyncImageStream]:
    """
    Maps the https://api.openai.com/v1/images/generations endpoint.

    Currently supports just Azure + OpenAI.
    """
    try:
        args: Final = locals()
        requested_api_base: Final = api_base
        timeout_limit: Final = _seconds_or(timeout, _UNSET_IMAGE_GENERATION_TIMEOUT)
        aimg_generation: Final = kwargs.get("aimg_generation", False)
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        logger_fn: Final = kwargs.get("logger_fn", None)
        raw_mock_response: Final = kwargs.get("mock_response", None)
        proxy_server_request: Final = kwargs.get("proxy_server_request", None)
        azure_ad_token_provider = kwargs.get("azure_ad_token_provider", None)
        model_info: Final = kwargs.get("model_info", None)
        metadata: Final = kwargs.get("metadata", {})
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        client: Final = kwargs.get("client", None)
        extra_headers: Final = kwargs.get("extra_headers", None)
        supplied_headers: Final = as_str_mapping(kwargs.get("headers"))
        headers: Final = require_attributes(
            supplied_headers.copy() if isinstance(supplied_headers, httpx.Headers) else dict(supplied_headers or {}),
            dict[str, str],
            "update",
        )
        base_model: Final = str_param(kwargs, "base_model")
        call_kwargs: Final[Mapping[str, object]] = kwargs
        max_retries: Final = call_kwargs.get("max_retries")
        is_router_call: Final = any(
            isinstance(call_metadata := call_kwargs.get(k), Mapping) and "model_group" in call_metadata
            for k in ("metadata", "litellm_metadata")
        )
        if extra_headers is not None:
            callable_of(headers.update)(extra_headers)
        model_response: ImageResponse = litellm.utils.ImageResponse()
        chatgpt_params: Final = (
            _chatgpt_image_params(_OBJECT_DICT_ADAPTER.validate_python({**kwargs, "api_key": api_key}))
            if custom_llm_provider == "chatgpt" or (model is not None and model.startswith("chatgpt/"))
            else None
        )
        if model is None and custom_llm_provider is None:
            raise litellm.BadRequestError(message="model is required", model="", llm_provider="")
        model, custom_llm_provider, dynamic_api_key, api_base = get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            litellm_params=chatgpt_params,
        )
        model_response.hidden_params["model"] = model
        openai_params: Final = [
            "user",
            "request_timeout",
            "api_base",
            "api_version",
            "api_key",
            "deployment_id",
            "organization",
            "base_url",
            "default_headers",
            "timeout",
            "max_retries",
            "n",
            "quality",
            "size",
            "style",
        ]
        non_default_params: Final = filter_out_litellm_params(
            kwargs,
            excluding=(
                *openai_params,
                *(("extra_headers", "headers") if chatgpt_params is not None else ()),
                *DynamicPromptManagementParamLiteral.list_all_params(),
            ),
        )

        image_generation_config: BaseImageGenerationConfig | None = None
        if custom_llm_provider is not None and custom_llm_provider in LlmProviders._member_map_.values():
            image_generation_config = ProviderConfigManager.get_provider_image_generation_config(
                model=base_model or model,
                provider=LlmProviders(custom_llm_provider),
            )

        optional_params: Final = get_optional_params_image_gen(
            model=base_model or model,
            n=n,
            quality=quality,
            response_format=response_format,
            size=size,
            style=style,
            user=user,
            custom_llm_provider=custom_llm_provider,
            provider_config=image_generation_config,
            **non_default_params,
        )

        litellm_params_dict: Final = get_litellm_params(**kwargs)

        logging: Final[Logging] = litellm_logging_obj
        logging.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            user=user,
            optional_params=optional_params,
            litellm_params={
                "timeout": timeout_limit,
                "azure": False,
                "litellm_call_id": litellm_call_id,
                "logger_fn": logger_fn,
                "proxy_server_request": proxy_server_request,
                "model_info": model_info,
                "preset_cache_key": None,
                "stream_response": {},
                **{
                    field: kwargs[field]
                    for field in CustomPricingLiteLLMParams.model_fields
                    if field in kwargs and kwargs[field] is not None
                },
            },
            custom_llm_provider=custom_llm_provider,
        )
        if "custom_llm_provider" not in logging.model_call_details:
            logging.model_call_details["custom_llm_provider"] = custom_llm_provider
        if raw_mock_response is not None:
            return mock_image_generation(
                model=model, mock_response=require_attributes(raw_mock_response, str, "startswith")
            )

        if custom_llm_provider == "azure":
            # azure configs
            api_type: Final = get_secret_str("AZURE_API_TYPE") or "azure"

            api_base = api_base or litellm.api_base or get_secret_str("AZURE_API_BASE")

            api_version = (
                api_version
                or litellm.api_version
                or (AZURE_V1_API_VERSION if is_azure_openai_v1_base(api_base) else get_secret_str("AZURE_API_VERSION"))
            )

            from litellm.llms.azure.common_utils import (
                get_azure_ad_token_from_entra_id,
                has_explicit_azure_entra_credentials,
                resolve_azure_api_key,
            )

            azure_ad_token_param: Final = optional_params.pop("azure_ad_token", None)
            request_azure_ad_token: Final = (
                azure_ad_token_param if isinstance(azure_ad_token_param, str) and azure_ad_token_param else None
            )
            azure_ad_token: Final = request_azure_ad_token or get_secret_str("AZURE_AD_TOKEN")

            if not api_key and not (
                request_azure_ad_token
                or azure_ad_token_provider is not None
                or has_explicit_azure_entra_credentials(optional_params)
                or has_explicit_azure_entra_credentials(kwargs)
                or bool(str_param(litellm_params_dict, "azure_ad_token"))  # pyright: ignore[reportUnknownArgumentType]  # get_litellm_params returns untyped dict
                or (
                    bool(str_param(litellm_params_dict, "tenant_id"))  # pyright: ignore[reportUnknownArgumentType]  # get_litellm_params returns untyped dict
                    and bool(str_param(litellm_params_dict, "client_id"))  # pyright: ignore[reportUnknownArgumentType]  # get_litellm_params returns untyped dict
                    and bool(str_param(litellm_params_dict, "client_secret"))  # pyright: ignore[reportUnknownArgumentType]  # get_litellm_params returns untyped dict
                )
            ):
                api_key = resolve_azure_api_key(api_key)

            # Create azure_ad_token_provider from tenant_id, client_id, client_secret if not already provided
            if azure_ad_token_provider is None:
                # Extract Azure AD credentials from litellm_params
                tenant_id: Final = litellm_params_dict.get("tenant_id")
                client_id: Final = litellm_params_dict.get("client_id")
                client_secret: Final = litellm_params_dict.get("client_secret")
                azure_scope = litellm_params_dict.get("azure_scope") or "https://cognitiveservices.azure.com/.default"

                # Create token provider if credentials are available
                if tenant_id and client_id and client_secret:
                    azure_ad_token_provider = get_azure_ad_token_from_entra_id(
                        tenant_id=tenant_id,
                        client_id=client_id,
                        client_secret=client_secret,
                        scope=azure_scope,
                    )

            default_headers = {
                "Content-Type": "application/json",
            }
            # Only add api-key header if api_key is not None
            # Azure AD authentication will use Authorization header instead
            if api_key is not None:
                default_headers["api-key"] = api_key

            for k, v in default_headers.items():
                if k not in headers:
                    headers[k] = v

            model_response = azure_chat_completions.image_generation(
                model=model,
                prompt=prompt,
                timeout=timeout_limit,
                api_key=api_key,
                api_base=api_base,
                azure_ad_token=azure_ad_token,
                azure_ad_token_provider=_token_provider_of(azure_ad_token_provider),
                logging_obj=litellm_logging_obj,
                optional_params=optional_params,
                model_response=model_response,
                api_version=api_version,
                aimg_generation=aimg_generation,
                client=client,
                headers=headers,
                litellm_params=litellm_params_dict,
            )
        #########################################################
        # Providers using llm_http_handler
        #########################################################
        elif custom_llm_provider in (
            litellm.LlmProviders.RECRAFT,
            litellm.LlmProviders.AIML,
            litellm.LlmProviders.GEMINI,
            litellm.LlmProviders.FAL_AI,
            litellm.LlmProviders.REPLICATE,
            litellm.LlmProviders.STABILITY,
            litellm.LlmProviders.RUNWAYML,
            litellm.LlmProviders.VERTEX_AI,
            litellm.LlmProviders.OPENROUTER,
            litellm.LlmProviders.DASHSCOPE,
            litellm.LlmProviders.QWENCLOUD,
            litellm.LlmProviders.QWEN_AI_PLATFORM,
            litellm.LlmProviders.EDENAI,
            litellm.LlmProviders.MINIMAX,
            litellm.LlmProviders.VOLCENGINE,
            litellm.LlmProviders.CLOUDFLARE,
        ) or (custom_llm_provider == litellm.LlmProviders.TENCENT and image_generation_config is not None):
            from litellm.llms.vertex_ai.image_generation.vertex_gemini_transformation import (
                VertexAIGeminiImageGenerationConfig,
            )

            if image_generation_config is None:
                raise ValueError(f"image generation config is not supported for {custom_llm_provider}")

            supplied_openai_client: Final = (
                _supplied_openai_client(call_kwargs.get("client"))
                if custom_llm_provider == litellm.LlmProviders.VOLCENGINE
                else None
            )
            # Resolve api_base from litellm.api_base if not explicitly provided
            _api_base: Final = (
                str(supplied_openai_client.base_url)
                if supplied_openai_client is not None
                else requested_api_base
                if custom_llm_provider in _PROVIDERS_RESOLVING_THEIR_OWN_IMAGE_BASE
                else api_base or litellm.api_base
            )
            litellm_params_dict["api_base"] = _api_base
            http_handler: Final = _image_http_handler(supplied_openai_client, call_kwargs.get("client"))
            vertex_gemini: Final = isinstance(image_generation_config, VertexAIGeminiImageGenerationConfig)

            return llm_http_handler.image_generation_handler(
                api_key=api_key if supplied_openai_client is None else supplied_openai_client.api_key,
                model=model,
                prompt=prompt,
                image_generation_provider_config=image_generation_config,
                image_generation_optional_request_params=(
                    {**optional_params, "extra_headers": headers}
                    if custom_llm_provider == litellm.LlmProviders.VOLCENGINE and headers
                    else optional_params
                ),
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params_dict,
                logging_obj=litellm_logging_obj,
                timeout=timeout_limit,
                client=http_handler,
                extra_headers=(
                    {
                        "Accept-Encoding": value
                        for name, value in chain(
                            (supplied_headers or {}).items(),
                            (as_str_mapping(optional_params.get("extra_headers")) or {}).items(),
                        )
                        if name.lower() == "accept-encoding"
                    }
                    if vertex_gemini
                    else None
                ),
                _is_async=aimg_generation is True
                and (
                    custom_llm_provider in _ASYNC_IMAGE_HANDLER_PROVIDERS
                    or (isinstance(http_handler, AsyncHTTPHandler) and vertex_gemini)
                ),
                max_retries=(
                    _sdk_max_retries(max_retries, is_router_call)
                    if custom_llm_provider == litellm.LlmProviders.VOLCENGINE
                    else 0
                ),
            )
        elif custom_llm_provider == "black_forest_labs":
            # Route to BFL-specific handler (polling required)
            if model is None:
                raise Exception("Model needs to be set for black_forest_labs")
            return bfl_image_generation.image_generation(
                model=model,
                prompt=prompt,
                model_response=model_response,
                optional_params=optional_params,
                litellm_params=litellm_params_dict,
                logging_obj=litellm_logging_obj,
                timeout=timeout_limit,
                extra_headers=require_attributes(extra_headers, dict[str, str], "keys") if extra_headers else None,
                client=http_client_of(client),
                aimg_generation=bool(aimg_generation),
            )
        elif custom_llm_provider == "azure_ai":
            from litellm.llms.azure_ai.common_utils import (
                AzureFoundryModelInfo,
                get_azure_ai_auth_headers,
            )

            api_base = AzureFoundryModelInfo.get_api_base(api_base)
            api_key = AzureFoundryModelInfo.get_api_key(api_key, litellm_params=litellm_params_dict)
            if extra_headers is not None:
                optional_params["extra_headers"] = extra_headers

            caller_header_names = frozenset(name.lower() for name in headers)
            caller_set_auth = "api-key" in caller_header_names or "authorization" in caller_header_names
            auth_headers = (
                headers
                if caller_set_auth
                else get_azure_ai_auth_headers(
                    api_key=api_key,
                    litellm_params=litellm_params_dict,
                    api_key_header="api-key",
                )
            )
            request_headers: Final = {
                "Content-Type": "application/json",
                **auth_headers,
                **headers,
            }

            model_response = azure_chat_completions.image_generation(
                model=model,
                prompt=prompt,
                timeout=timeout_limit,
                api_key=api_key,
                api_base=api_base,
                azure_ad_token=None,
                azure_ad_token_provider=_token_provider_of(azure_ad_token_provider),
                logging_obj=litellm_logging_obj,
                optional_params=optional_params,
                model_response=model_response,
                api_version=api_version,
                aimg_generation=aimg_generation,
                client=client,
                headers=request_headers,
                litellm_params=litellm_params_dict,
            )
        elif (
            custom_llm_provider == "openai"
            or custom_llm_provider == LlmProviders.LITELLM_PROXY.value
            or custom_llm_provider in litellm.openai_compatible_providers
        ):
            if (
                missing_key_error := missing_json_provider_key_error(
                    custom_llm_provider,
                    model,
                    api_key or dynamic_api_key,
                    isinstance(client, openai.OpenAI | openai.AsyncOpenAI),
                    _OBJECT_DICT_ADAPTER.validate_python(headers),
                )
            ) is not None:
                raise missing_key_error
            image_api_key: Final = api_key or dynamic_api_key or _own_key_fallback(custom_llm_provider)
            if (
                chatgpt_params is None
                and (
                    no_image_key_error := missing_openai_compatible_provider_key_error(
                        custom_llm_provider,
                        model,
                        image_api_key,
                        isinstance(client, openai.OpenAI | openai.AsyncOpenAI),
                        _OBJECT_DICT_ADAPTER.validate_python(headers),
                        _OPTIONAL_OBJECT_DICT_ADAPTER.validate_python(extra_headers),
                    )
                )
                is not None
            ):
                raise no_image_key_error
            if extra_headers is not None and chatgpt_params is None:
                optional_params["extra_headers"] = with_canonical_authorization(
                    custom_llm_provider, image_api_key, require_attributes(extra_headers, dict[str, object], "items")
                )
            # Forward OpenAI organization if present (set by proxy pre-call utils)
            organization: Final = str_param(kwargs, "organization")
            sdk_max_retries: Final = 0 if is_router_call else max_retries
            return openai_chat_completions.image_generation(
                model=model,
                prompt=prompt,
                timeout=timeout_limit,
                api_key=image_api_key,
                api_base=(
                    api_base or litellm.api_base or get_secret_str("XINFERENCE_API_BASE") or "http://127.0.0.1:9997/v1"
                    if custom_llm_provider == "xinference"
                    else api_base
                ),
                logging_obj=litellm_logging_obj,
                optional_params=(
                    optional_params if sdk_max_retries is None else {**optional_params, "max_retries": sdk_max_retries}
                ),
                model_response=model_response,
                organization=organization,
                aimg_generation=aimg_generation is True,
                client=_openai_client_of(client),
                headers=(
                    dict(
                        _chatgpt_image_headers(
                            model,
                            chatgpt_params.model_copy(update={"api_key": dynamic_api_key or api_key}),
                            _STRING_DICT_ADAPTER.validate_python(headers),
                        )
                    )
                    if chatgpt_params is not None
                    else with_canonical_authorization(custom_llm_provider, image_api_key, headers)
                ),
                litellm_params=litellm_params_dict,
            )
        elif custom_llm_provider == "bedrock":
            if model is None:
                raise Exception("Model needs to be set for bedrock")
            model_response = bedrock_image_generation.image_generation(
                model=model,
                prompt=prompt,
                timeout=timeout_limit,
                logging_obj=litellm_logging_obj,
                optional_params=optional_params,
                model_response=model_response,
                aimg_generation=aimg_generation is True,
                client=http_client_of(client),
                api_base=api_base,
                api_key=api_key,
            )
        elif custom_llm_provider in litellm._custom_providers:  # Assume custom LLM provider
            # Get the Custom Handler
            custom_handler: Final = ProviderConfigManager.get_custom_llm_handler(custom_llm_provider)

            if custom_handler is None:
                raise LiteLLMUnknownProvider(model=model, custom_llm_provider=custom_llm_provider)

            ## ROUTE LLM CALL ##
            if aimg_generation is True:
                async_custom_client: AsyncHTTPHandler | None = None
                if client is not None and isinstance(client, AsyncHTTPHandler):
                    async_custom_client = client

                ## CALL FUNCTION
                model_response = custom_handler.aimage_generation(
                    model=model,
                    prompt=prompt,
                    api_key=api_key,
                    api_base=api_base,
                    model_response=model_response,
                    optional_params=optional_params,
                    logging_obj=litellm_logging_obj,
                    timeout=timeout_limit,
                    client=async_custom_client,
                )
            else:
                custom_client: HTTPHandler | None = None
                if client is not None and isinstance(client, HTTPHandler):
                    custom_client = client

                ## CALL FUNCTION
                model_response = custom_handler.image_generation(
                    model=model,
                    prompt=prompt,
                    api_key=api_key,
                    api_base=api_base,
                    model_response=model_response,
                    optional_params=optional_params,
                    logging_obj=litellm_logging_obj,
                    timeout=timeout_limit,
                    client=custom_client,
                )
        elif custom_llm_provider == LlmProviders.KYMA.value:
            raise LiteLLMUnknownProvider(model=model, custom_llm_provider=custom_llm_provider)

        return model_response
    except Exception as e:
        ## Map to OpenAI Exception
        raise exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=locals(),
            extra_kwargs=kwargs,
        )


@client
async def aimage_variation(*args: object, **kwargs: object) -> ImageResponse:
    """
    Asynchronously calls the `image_variation` function with the given arguments and keyword arguments.

    Parameters:
    - `args` (tuple): Positional arguments to be passed to the `image_variation` function.
    - `kwargs` (dict): Keyword arguments to be passed to the `image_variation` function.

    Returns:
    - `response` (Any): The response returned by the `image_variation` function.
    """
    loop: Final = asyncio.get_event_loop()
    model: Final = kwargs.get("model", None)
    custom_llm_provider = kwargs.get("custom_llm_provider", None)
    ### PASS ARGS TO Image Generation ###
    kwargs["async_call"] = True
    try:
        # Use a partial function to pass your keyword arguments
        func: Final = partial(image_variation, *args, **kwargs)

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)

        if custom_llm_provider is None and model is not None:
            _, custom_llm_provider, _, _ = get_llm_provider(
                model=require_attributes(model, str, "startswith"), api_base=str_param(kwargs, "api_base")
            )

        # Await normally
        init_response = await loop.run_in_executor(None, func_with_context)
        if isinstance(init_response, dict) or isinstance(init_response, ImageResponse):  ## CACHING SCENARIO
            if isinstance(init_response, dict):
                init_response = _image_response_from_fields(init_response)
            response = init_response
        elif asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            # Call the synchronous function using run_in_executor
            response = await loop.run_in_executor(None, func_with_context)
        return response
    except Exception as e:
        custom_llm_provider = custom_llm_provider or "openai"
        raise exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=args,
            extra_kwargs=kwargs,
        )


class _ImageResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _image_response_from_fields(fields: Mapping[str, object]) -> ImageResponse:
    return ImageResponse(**_ImageResponseFields(**fields))


@client
def image_variation(
    image: FileTypes,
    model: str | None = None,
    n: int = 1,
    response_format: Literal["url", "b64_json"] = "url",
    size: str | None = None,
    user: str | None = None,
    **kwargs: object,
) -> ImageResponse:
    # get non-default params
    client: Final = kwargs.get("client", None)
    # get logging object
    litellm_logging_obj: Final = cast(LiteLLMLoggingObj, kwargs.get("litellm_logging_obj"))

    # get the litellm params
    litellm_params: Final = get_litellm_params(**kwargs)
    # get the custom llm provider
    model, custom_llm_provider, dynamic_api_key, api_base = get_llm_provider(
        model=model or "",
        custom_llm_provider=litellm_params.get("custom_llm_provider", None),
        api_base=litellm_params.get("api_base", None),
        api_key=litellm_params.get("api_key", None),
        litellm_params=GenericLiteLLMParams(**litellm_params),
    )

    # route to the correct provider w/ the params
    try:
        llm_provider: Final = LlmProviders(custom_llm_provider)
        image_variation_provider: Final = LITELLM_IMAGE_VARIATION_PROVIDERS(llm_provider)
    except ValueError:
        raise ValueError(
            f"Invalid image variation provider: {custom_llm_provider}. Supported providers are: {LITELLM_IMAGE_VARIATION_PROVIDERS}"
        )
    model_response: Final = ImageResponse()

    response: ImageResponse | None = None

    provider_config: Final = ProviderConfigManager.get_provider_model_info(
        model=model,
        provider=llm_provider,
    )

    if provider_config is None:
        raise ValueError(
            f"image variation provider has no known model info config - required for getting api keys, etc.: {custom_llm_provider}. Supported providers are: {LITELLM_IMAGE_VARIATION_PROVIDERS}"
        )

    api_key: Final = provider_config.get_api_key(litellm_params.get("api_key", None))
    api_base = provider_config.get_api_base(litellm_params.get("api_base", None))

    if image_variation_provider == LITELLM_IMAGE_VARIATION_PROVIDERS.OPENAI:
        if api_base is None:
            raise ValueError("API base is required for OpenAI image variations")
        if api_key is None and (
            resolve_openai_workload_identity_config(api_key=api_key, api_base=api_base, litellm_params=litellm_params)
            is None
        ):
            raise ValueError("API key is required for OpenAI image variations")

        response = openai_image_variations.image_variations(
            model_response=model_response,
            api_key=api_key,
            api_base=api_base,
            model=model or None,
            image=image,
            timeout=litellm_params.get("timeout", None),
            custom_llm_provider=custom_llm_provider,
            logging_obj=litellm_logging_obj,
            optional_params={},
            litellm_params=litellm_params,
        )
    elif image_variation_provider == LITELLM_IMAGE_VARIATION_PROVIDERS.TOPAZ:
        if api_key is None:
            raise ValueError("API key is required for Topaz image variations")
        if api_base is None:
            raise ValueError("API base is required for Topaz image variations")

        response = base_llm_aiohttp_handler.image_variations(
            model_response=model_response,
            api_key=api_key,
            api_base=api_base,
            model=model or None,
            image=image,
            timeout=litellm_params.get("timeout", None) or DEFAULT_REQUEST_TIMEOUT,
            custom_llm_provider=custom_llm_provider,
            logging_obj=litellm_logging_obj,
            optional_params={},
            litellm_params=litellm_params,
            client=client,
        )

    # return the response
    if response is None:
        raise ValueError(
            f"Invalid image variation provider: {custom_llm_provider}. Supported providers are: {LITELLM_IMAGE_VARIATION_PROVIDERS}"
        )
    return response


_IMAGE_EDIT_OPENAI_PARAMS: Final = frozenset(get_type_hints(ImageEditOptionalRequestParams))
_DROP_PARAM_KWARGS: Final = frozenset({"drop_params", "additional_drop_params"})
_ADDITIONAL_DROP_PARAMS: Final = TypeAdapter[tuple[object, ...]](tuple[object, ...])
_PASSTHROUGH_EDIT_PROVIDERS: Final = frozenset(
    {litellm.LlmProviders.TENCENT.value, litellm.LlmProviders.MINIMAX.value, litellm.LlmProviders.VOLCENGINE.value}
)


def _listed_drop_params(additional_drop_params: object) -> tuple[str, ...]:
    try:
        return tuple(
            item for item in _ADDITIONAL_DROP_PARAMS.validate_python(additional_drop_params) if isinstance(item, str)
        )
    except ValidationError:
        return ()


def _passthrough_edit_params(
    non_default_params: Mapping[str, object],
    extra_body: Mapping[str, object] | None,
    mapped_params: Collection[str],
    additional_drop_params: Collection[str] | None,
) -> Mapping[str, object]:
    dropped: Final = frozenset(additional_drop_params or ())
    unmapped_excluded: Final = _DROP_PARAM_KWARGS | _IMAGE_EDIT_OPENAI_PARAMS | frozenset(mapped_params) | dropped
    body_fields: Final = {} if "extra_body" in dropped else (extra_body or {})
    return {
        **{key: value for key, value in non_default_params.items() if key not in unmapped_excluded},
        **{key: value for key, value in body_fields.items() if key not in dropped | EXTRA_BODY_ROUTING_KEYS},
    }


def _forwarded_image_edit_headers(headers: object, config: BaseImageEditConfig) -> Mapping[str, object]:
    forwarded: Final = as_str_mapping(headers)
    if not forwarded or isinstance(forwarded, dict):
        return forwarded or {}

    from litellm.llms.vertex_ai.image_edit.vertex_gemini_transformation import VertexAIGeminiImageEditConfig

    if not isinstance(config, VertexAIGeminiImageEditConfig):
        return {}
    return {name: value for name, value in forwarded.items() if name.lower() == "accept-encoding"}


def _custom_handler_edit_params(
    kwargs: Mapping[str, object], openai_params: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: CustomLLM.image_edit takes optional_params as a dict
    dropped: Final = frozenset(_listed_drop_params(kwargs.get("additional_drop_params")))
    requested: Final = {key: value for key, value in openai_params.items() if value is not None}
    return {key: value for key, value in {**kwargs, **requested}.items() if key not in dropped}


_ROUTER_OWNED_METADATA_KEYS: Final = ("model_group", "model_group_alias", "deployment", "api_base")


def _custom_edit_logging_kwargs(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """Fold the router's ``litellm_metadata`` into the proxy's ``metadata`` for a custom handler edit.

    Spend tracking reads ``litellm_metadata`` when both buckets are logged and carries over only the
    ``user_api_key`` keys, which drops the caller IP, user agent and customer budget held in ``metadata``.
    The router's own fields win, so a caller's ``metadata`` cannot relabel the deployment that served the edit.
    """
    metadata: Final = as_str_mapping(kwargs.get("metadata"))
    litellm_metadata: Final = as_str_mapping(kwargs.get("litellm_metadata"))
    if metadata is None or litellm_metadata is None:
        return kwargs
    routed: Final = {key: litellm_metadata[key] for key in _ROUTER_OWNED_METADATA_KEYS if key in litellm_metadata}
    return {"metadata": {**litellm_metadata, **metadata, **routed}}


@client
def image_edit(
    image: FileTypes | list[FileTypes] | None = None,
    prompt: str | None = None,
    model: str | None = None,
    mask: str | None = None,
    n: int | None = None,
    quality: str | ImageGenerationRequestQuality | None = None,
    response_format: str | None = None,
    size: str | None = None,
    user: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    markup: FileTypes | list[FileTypes] | None = None,  # mutable-ok: a tuple is one upload, a list is several
    **kwargs: object,
) -> ImageResponse | ImageStream | Coroutine[object, object, ImageResponse | AsyncImageStream]:
    """
    Maps the image edit functionality, similar to OpenAI's images/edits endpoint.
    """
    local_vars: Final = locals()
    try:
        timeout_limit: Final = _seconds_or(timeout, None)
        openai_params: Final = [
            "user",
            "request_timeout",
            "api_base",
            "api_version",
            "api_key",
            "deployment_id",
            "organization",
            "base_url",
            "default_headers",
            "timeout",
            "max_retries",
            "n",
            "quality",
            "size",
            "style",
            "async_call",
        ]
        non_default_params: Final = filter_out_litellm_params(
            kwargs, excluding=(*openai_params, *DynamicPromptManagementParamLiteral.list_all_params())
        )
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        model_info: Final = kwargs.get("model_info", None)
        metadata: Final = kwargs.get("metadata", {})
        _is_async: Final = kwargs.pop("async_call", False) is True

        # add images / or return a single image
        images: Final = image if isinstance(image, list) else ([image] if image is not None else [])

        # get llm provider logic
        model, custom_llm_provider, _, _ = get_llm_provider(
            model=model or "",
            custom_llm_provider=custom_llm_provider,
        )
        litellm_params: Final = GenericLiteLLMParams(**kwargs, custom_llm_provider=custom_llm_provider)

        # Check for custom provider
        if custom_llm_provider in litellm._custom_providers:
            custom_handler: Final = ProviderConfigManager.get_custom_llm_handler(custom_llm_provider)

            if custom_handler is None:
                raise LiteLLMUnknownProvider(model=model, custom_llm_provider=custom_llm_provider)

            model_response: Final = ImageResponse()
            openai_edit_params: Final[Mapping[str, object]] = {
                "n": n,
                "quality": quality,
                "response_format": response_format,
                "size": size,
                "user": user,
            }
            custom_optional_params: Final = _custom_handler_edit_params(
                _OBJECT_DICT_ADAPTER.validate_python(kwargs),
                {"markup": markup, "mask": mask, **openai_edit_params},
            )
            litellm_logging_obj.update_from_kwargs(
                kwargs=_custom_edit_logging_kwargs(kwargs),
                model=model,
                user=user,
                optional_params={
                    key: value for key, value in custom_optional_params.items() if key in openai_edit_params
                },
                litellm_params={
                    **litellm_params.model_dump(
                        include=set(CustomPricingLiteLLMParams.model_fields), exclude_none=True
                    ),
                    "litellm_call_id": litellm_call_id,
                    "model_info": model_info,
                },
                custom_llm_provider=custom_llm_provider,
            )

            if _is_async:
                async_custom_client: Final = http_client_of(kwargs.get("client"))

                return custom_handler.aimage_edit(
                    model=model,
                    image=images,
                    prompt=prompt,
                    model_response=model_response,
                    api_key=str_param(kwargs, "api_key"),
                    api_base=str_param(kwargs, "api_base"),
                    optional_params=custom_optional_params,
                    logging_obj=litellm_logging_obj,
                    timeout=timeout_limit,
                    client=async_custom_client if isinstance(async_custom_client, AsyncHTTPHandler) else None,
                )
            else:
                custom_client: Final = http_client_of(kwargs.get("client"))

                return custom_handler.image_edit(
                    model=model,
                    image=images,
                    prompt=prompt,
                    model_response=model_response,
                    api_key=str_param(kwargs, "api_key"),
                    api_base=str_param(kwargs, "api_base"),
                    optional_params=custom_optional_params,
                    logging_obj=litellm_logging_obj,
                    timeout=timeout_limit,
                    client=custom_client if isinstance(custom_client, HTTPHandler) else None,
                )

        # get provider config
        image_edit_provider_config: BaseImageEditConfig | None = ProviderConfigManager.get_provider_image_edit_config(
            model=model,
            provider=litellm.LlmProviders(custom_llm_provider),
        )

        if image_edit_provider_config is None:
            raise ValueError(f"image edit is not supported for {custom_llm_provider}")

        forwarded: Final = _forwarded_image_edit_headers(kwargs.get("headers"), image_edit_provider_config)
        overrides: Final = extra_headers or {}
        if forwarded or overrides:
            extra_headers = {**{k: v for k, v in forwarded.items() if k not in overrides}, **overrides}

        local_vars.update(kwargs)
        provider_supported_params: Final[frozenset[str]] = frozenset(
            image_edit_provider_config.get_supported_openai_params(model)
        )
        should_drop_params: Final = drops_unsupported_params(kwargs.get("drop_params"))
        additional_drop_params: Final = _listed_drop_params(kwargs.get("additional_drop_params"))
        kept_params: Final = {
            key: value
            for key, value in non_default_params.items()
            if key not in additional_drop_params and key.split("[", 1)[0] not in additional_drop_params
        }
        requested_params: Final = _get_ImageEditRequestUtils().fold_bracket_form_fields(
            kept_params,
            tuple(field for field in IMAGE_CONFIG_FIELDS if field in provider_supported_params),
            should_drop_params,
        )
        if isinstance(requested_params, UnsupportedImageParam):
            raise litellm.UnsupportedParamsError(
                model=model,
                llm_provider=custom_llm_provider,
                message=f"`{requested_params.param}` {requested_params.reason} for {model}. "
                "To drop it from the call, set `litellm.drop_params = True`.",
            )
        # Get ImageEditOptionalRequestParams with only valid parameters
        image_edit_optional_params: Final[ImageEditOptionalRequestParams] = (
            _get_ImageEditRequestUtils().get_requested_image_edit_optional_param(
                {**local_vars, **requested_params},
                provider_supported_params=provider_supported_params.intersection(requested_params),
            )
        )
        # Get optional parameters for the responses API
        image_edit_request_params: Final[dict[str, object]] = (
            _get_ImageEditRequestUtils().get_optional_params_image_edit(
                model=model,
                image_edit_provider_config=image_edit_provider_config,
                image_edit_optional_params=image_edit_optional_params,
                drop_params=kwargs.get("drop_params"),
                additional_drop_params=additional_drop_params,
            )
        )

        if image_edit_provider_config.use_multipart_form_data() and (
            custom_llm_provider == "openai"
            or custom_llm_provider == "azure"
            or custom_llm_provider in litellm.openai_compatible_providers
        ):
            dropped_form_params: Final = header_auth_params(custom_llm_provider)
            drops_for_upstream: Final = custom_llm_provider != LlmProviders.LITELLM_PROXY.value
            unsupported_edit_params: Final[frozenset[str]] = (
                _IMAGE_EDIT_OPENAI_PARAMS - provider_supported_params if drops_for_upstream else frozenset()
            )
            dropped_edit_params: Final = (
                dropped_form_params
                | (_DROP_PARAM_KWARGS if drops_for_upstream else frozenset[str]())
                | unsupported_edit_params
            )
            dropped_form_field_roots: Final[frozenset[str]] = (
                unsupported_edit_params if should_drop_params else frozenset()
            )
            caller_fields: Final = {
                key: value
                for key, value in kept_params.items()
                if key not in dropped_edit_params and key.split("[", 1)[0] not in dropped_form_field_roots
            }
            extra_body_fields: Final = (
                {key: value for key, value in extra_body.items() if key not in dropped_form_params}
                if isinstance(extra_body, dict)
                else None
            )
            json_fields: Final = {**caller_fields, **(extra_body_fields or {})}
            image_edit_request_params.update(
                json_fields
                if image_edit_provider_config.uses_json_body(images, {**image_edit_request_params, **json_fields})
                else flatten_form_field_values(caller_fields, extra_body_fields)
            )

        # Pre Call logging
        litellm_logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            user=user,
            optional_params=dict(image_edit_request_params),
            litellm_params={
                **image_edit_request_params,
                **litellm_params.model_dump(include=set(CustomPricingLiteLLMParams.model_fields), exclude_none=True),
                "litellm_call_id": litellm_call_id,
                "model_info": model_info,
                "vertex_location": litellm_params.vertex_location,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Route bedrock to its specific handler (AWS signing required)
        if custom_llm_provider == "bedrock":
            if model is None:
                raise Exception("Model needs to be set for bedrock")
            image_edit_request_params.update(non_default_params)
            return bedrock_image_edit.image_edit(
                model=model,
                image=images,
                prompt=prompt,
                timeout=timeout_limit,
                logging_obj=litellm_logging_obj,
                optional_params=image_edit_request_params,
                model_response=ImageResponse(),
                aimage_edit=_is_async,
                client=http_client_of(kwargs.get("client")),
                api_base=str_param(kwargs, "api_base"),
                extra_headers=extra_headers,
                api_key=str_param(kwargs, "api_key"),
            )
        elif custom_llm_provider == "stability":
            image_edit_request_params.update(non_default_params)
            return base_llm_http_handler.image_edit_handler(
                model=model,
                image=images,
                prompt=prompt,
                image_edit_provider_config=image_edit_provider_config,
                image_edit_optional_request_params=image_edit_request_params,
                custom_llm_provider=custom_llm_provider,
                litellm_params=litellm_params,
                logging_obj=litellm_logging_obj,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=timeout_limit or DEFAULT_REQUEST_TIMEOUT,
                _is_async=_is_async,
                client=http_client_of(kwargs.get("client")),
            )
        elif custom_llm_provider == "black_forest_labs":
            # Route to BFL-specific handler (polling required)
            if model is None:
                raise Exception("Model needs to be set for black_forest_labs")
            image_edit_request_params.update(non_default_params)
            return bfl_image_edit.image_edit(
                model=model,
                image=images,
                prompt=prompt,
                image_edit_optional_request_params=image_edit_request_params,
                litellm_params=litellm_params,
                logging_obj=litellm_logging_obj,
                timeout=timeout_limit or DEFAULT_REQUEST_TIMEOUT,
                extra_headers=extra_headers,
                client=http_client_of(kwargs.get("client")),
                aimage_edit=_is_async,
            )
        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.image_edit_handler(
            model=model,
            image=images,
            prompt=prompt,
            image_edit_provider_config=image_edit_provider_config,
            image_edit_optional_request_params={
                **image_edit_request_params,
                **(
                    _passthrough_edit_params(
                        kept_params,
                        extra_body if isinstance(extra_body, dict) else None,
                        provider_supported_params,
                        (
                            (*additional_drop_params, "stream")
                            if should_drop_params and custom_llm_provider == litellm.LlmProviders.VOLCENGINE
                            else additional_drop_params
                        ),
                    )
                    if custom_llm_provider in _PASSTHROUGH_EDIT_PROVIDERS
                    else {}
                ),
            },
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout_limit or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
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
async def aimage_edit(
    image: FileTypes | list[FileTypes] | None,
    model: str,
    prompt: str,
    mask: str | None = None,
    n: int | None = None,
    quality: str | ImageGenerationRequestQuality | None = None,
    response_format: str | None = None,
    size: str | None = None,
    user: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    markup: FileTypes | list[FileTypes] | None = None,  # mutable-ok: a tuple is one upload, a list is several
    **kwargs: object,
) -> ImageResponse | AsyncImageStream | ImageStream:
    """
    Asynchronously calls the `image_edit` function with the given arguments and keyword arguments.

    Parameters:
    - `args` (tuple): Positional arguments to be passed to the `image_edit` function.
    - `kwargs` (dict): Keyword arguments to be passed to the `image_edit` function.

    Returns:
    - `response` (Any): The response returned by the `image_edit` function.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model, api_base=local_vars.get("base_url", None)
            )

        images: Final = image if isinstance(image, list) else ([image] if image is not None else [])

        func: Final = partial(
            image_edit,
            image=images,
            prompt=prompt,
            mask=mask,
            markup=markup,
            model=model,
            n=n,
            quality=quality,
            response_format=response_format,
            size=size,
            user=user,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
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


def __getattr__(name: str) -> type["ImageEditRequestUtils"]:
    """Lazy import handler for images.main module"""
    if name == "ImageEditRequestUtils":
        # Lazy load ImageEditRequestUtils to avoid heavy import from images.utils at module load time
        from .utils import ImageEditRequestUtils as _ImageEditRequestUtils

        # Cache it in the module's __dict__ for subsequent accesses
        module: Final = importlib.import_module(__name__)
        module.__dict__["ImageEditRequestUtils"] = _ImageEditRequestUtils
        return _ImageEditRequestUtils
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
