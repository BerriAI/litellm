import asyncio
import contextvars
import json
from collections.abc import Coroutine, Mapping
from functools import partial
from typing import Final, Literal, overload

import httpx
from httpx._types import FileContent
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.constants import DEFAULT_VIDEO_ENDPOINT_MODEL
from litellm.constants import request_timeout as DEFAULT_REQUEST_TIMEOUT
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, optional_str
from litellm.litellm_core_utils.core_helpers import iter_items, keyword_arguments
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.main import base_llm_http_handler
from litellm.types.router import CustomPricingLiteLLMParams, GenericLiteLLMParams
from litellm.types.utils import CallTypes, FileTypes
from litellm.types.videos.main import (
    CharacterObject,
    VideoCreateOptionalRequestParams,
    VideoObject,
)
from litellm.types.videos.utils import decode_video_id_with_provider
from litellm.utils import ProviderConfigManager, client
from litellm.videos.utils import VideoGenerationRequestUtils

_DECODED_JSON: Final = TypeAdapter(object)


class _VideoObjectFields(TypedDict, total=False, extra_items=object):
    pass


class _CharacterObjectFields(TypedDict, total=False, extra_items=object):
    pass


def _unsupported_video_call(
    call_name: str, custom_llm_provider: str, model: str | None = None
) -> litellm.BadRequestError:
    return litellm.BadRequestError(
        message=f"{call_name} is not supported for {custom_llm_provider}",
        model=model or "",
        llm_provider=custom_llm_provider,
    )


#################### Initialize provider clients ####################
llm_http_handler: BaseLLMHTTPHandler = BaseLLMHTTPHandler()


##### Video Generation #######################
@client
async def avideo_generation(
    prompt: str,
    model: str | None = None,
    input_reference: FileTypes | None = None,
    seconds: str | None = None,
    size: str | None = None,
    user: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously calls the `video_generation` function with the given arguments and keyword arguments.

    Parameters:
    - `prompt` (str): Text prompt that describes the video to generate
    - `model` (Optional[str]): The video generation model to use
    - `input_reference` (Optional[FileTypes]): Optional image reference that guides generation
    - `seconds` (Optional[str]): Clip duration in seconds
    - `size` (Optional[str]): Output resolution formatted as width x height
    - `user` (Optional[str]): A unique identifier representing your end-user
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (VideoResponse): The response returned by the `video_generation` function.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model or DEFAULT_VIDEO_ENDPOINT_MODEL,
                api_base=local_vars.get("api_base", None),
            )

        func: Final = partial(
            video_generation,
            prompt=prompt,
            model=model,
            input_reference=input_reference,
            seconds=seconds,
            size=size,
            user=user,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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


# fmt: off

# Overload for when avideo_generation=True (returns Coroutine)
@overload
def video_generation(
    prompt: str,
    model: str | None = None,
    input_reference: FileTypes | None = None,
    seconds: str | None = None,
    size: str | None = None,
    user: str | None = None,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_generation: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, VideoObject]:
    ...


@overload
def video_generation(
    prompt: str,
    model: str | None = None,
    input_reference: FileTypes | None = None,
    seconds: str | None = None,
    size: str | None = None,
    user: str | None = None,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_generation: Literal[False] = False,
    **kwargs: object,
) -> VideoObject:
    ...

# fmt: on


@client
def video_generation(
    prompt: str,
    model: str | None = None,
    input_reference: FileTypes | None = None,
    seconds: str | None = None,
    size: str | None = None,
    user: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Maps the https://api.openai.com/v1/videos endpoint.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = VideoObject.model_validate(
                _VideoObjectFields(**keyword_arguments(mock_response, VideoObject))
            )
            return response

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)
        model, custom_llm_provider, _, _ = get_llm_provider(
            model=model or DEFAULT_VIDEO_ENDPOINT_MODEL,
            custom_llm_provider=custom_llm_provider,
        )

        # get provider config
        video_generation_provider_config: BaseVideoConfig | None = ProviderConfigManager.get_provider_video_config(
            model=model,
            provider=custom_llm_provider,
        )

        if video_generation_provider_config is None:
            raise _unsupported_video_call("video generation", custom_llm_provider, model)

        local_vars.update(kwargs)
        # Get VideoGenerationOptionalRequestParams with only valid parameters
        video_generation_optional_params: Final[VideoCreateOptionalRequestParams] = (
            VideoGenerationRequestUtils.get_requested_video_generation_optional_param(local_vars)
        )

        # Get optional parameters for the video generation API
        video_generation_request_params: Final[dict] = VideoGenerationRequestUtils.get_optional_params_video_generation(
            model=model,
            video_generation_provider_config=video_generation_provider_config,
            video_generation_optional_params=video_generation_optional_params,
            drop_params=litellm_params.drop_params is True,
        )

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model=model,
            user=user,
            optional_params=dict(video_generation_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_generation_request_params,
                **litellm_params.model_dump(include=set(CustomPricingLiteLLMParams.model_fields)),
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type for video generation
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.create_video.value

        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.video_generation_handler(
            model=model,
            prompt=prompt,
            video_generation_provider_config=video_generation_provider_config,
            video_generation_optional_request_params=video_generation_request_params,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model=model or DEFAULT_VIDEO_ENDPOINT_MODEL,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def video_content(
    video_id: str,
    timeout: float | None = None,
    custom_llm_provider: str | None = None,
    variant: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> bytes | Coroutine[object, object, bytes]:
    """
    Download video content from OpenAI's video API.

    Args:
        video_id (str): The identifier of the video whose content to download.
        api_key (Optional[str]): The API key to use for authentication.
        api_base (Optional[str]): The base URL for the API.
        timeout (Optional[float]): The timeout for the request in seconds.
        custom_llm_provider (Optional[str]): The LLM provider to use. If not provided, will be auto-detected.
        variant (Optional[str]): Which downloadable asset to return. Defaults to the MP4 video.
        extra_headers (Optional[Dict[str, Any]]): Additional headers to include in the request.
        extra_query (Optional[Dict[str, Any]]): Additional query parameters.
        extra_body (Optional[Dict[str, Any]]): Additional body parameters.

    Returns:
        bytes: The raw video content as bytes.

    Example:
        ```python
        import litellm

        video_bytes = litellm.video_content(
            video_id="video_123"
        )

        with open("video.mp4", "wb") as f:
            f.write(video_bytes)
        ```
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Try to decode provider from video_id if not explicitly provided
        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get provider config
        video_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if video_provider_config is None:
            raise _unsupported_video_call("video support download", custom_llm_provider)

        local_vars.update(kwargs)
        # For video content download, we don't need complex optional parameter handling
        # Just pass the basic parameters that are relevant for content download
        video_content_request_params: Final[Mapping[str, object]] = {
            "video_id": video_id,
        }

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(video_content_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_content_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.video_content_handler(
            video_id=video_id,
            video_content_provider_config=video_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            extra_headers=extra_headers,
            client=http_client_of(kwargs.get("client")),
            _is_async=_is_async,
            variant=variant,
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Video Content Download #######################
@client
async def avideo_content(
    video_id: str,
    timeout: float | None = None,
    custom_llm_provider: str | None = None,
    variant: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> bytes:
    """
    Asynchronously download video content.

    Parameters:
    - `video_id` (str): The identifier of the video whose content to download
    - `timeout` (Optional[float]): The timeout for the request in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `bytes`: The raw video content as bytes
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        # Try to decode provider from video_id if not explicitly provided
        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        func: Final = partial(
            video_content,
            video_id=video_id,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            variant=variant,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Video Remix #######################
@client
async def avideo_remix(
    video_id: str,
    prompt: str,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously calls the `video_remix` function with the given arguments and keyword arguments.

    Parameters:
    - `video_id` (str): The identifier of the completed video to remix
    - `prompt` (str): Updated text prompt that directs the remix generation
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (VideoObject): The response returned by the `video_remix` function.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_remix,
            video_id=video_id,
            prompt=prompt,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


# fmt: off

# Overload for when avideo_remix=True (returns Coroutine)
@overload
def video_remix(
    video_id: str,
    prompt: str,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_remix: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, VideoObject]:
    ...


@overload
def video_remix(
    video_id: str,
    prompt: str,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_remix: Literal[False] = False,
    **kwargs: object,
) -> VideoObject:
    ...

# fmt: on


@client
def video_remix(
    video_id: str,
    prompt: str,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Maps the https://api.openai.com/v1/videos/{video_id}/remix endpoint.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = VideoObject.model_validate(
                _VideoObjectFields(**keyword_arguments(mock_response, VideoObject))
            )
            return response

        # Try to decode provider from video_id if not explicitly provided
        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get provider config
        video_remix_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if video_remix_provider_config is None:
            raise _unsupported_video_call("video remix", custom_llm_provider)

        local_vars.update(kwargs)
        # For video remix, we need the video_id and prompt
        video_remix_request_params: Final[Mapping[str, object]] = {
            "video_id": video_id,
            "prompt": prompt,
        }

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(video_remix_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_remix_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type for video remix
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_remix.value

        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.video_remix_handler(
            video_id=video_id,
            prompt=prompt,
            video_remix_provider_config=video_remix_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Video List #######################
@client
async def avideo_list(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    api_key: str | None = None,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> list[VideoObject]:
    """
    Asynchronously calls the `video_list` function with the given arguments and keyword arguments.

    Parameters:
    - `after` (Optional[str]): Identifier for the last item from the previous pagination request
    - `limit` (Optional[int]): Number of items to retrieve
    - `order` (Optional[str]): Sort order of results by timestamp. Use asc for ascending order or desc for descending order
    - `api_key` (Optional[str]): The API key to use for authentication
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (Dict[str, Any]): The response returned by the `video_list` function.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(model="", api_base=local_vars.get("api_base", None))

        func: Final = partial(
            video_list,
            after=after,
            limit=limit,
            order=order,
            api_key=api_key,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


# fmt: off

# Overload for when avideo_list=True (returns Coroutine)
@overload
def video_list(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_list: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, list[VideoObject]]:
    ...


@overload
def video_list(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_list: Literal[False] = False,
    **kwargs: object,
) -> list[VideoObject]:
    ...

# fmt: on


@client
def video_list(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> list[VideoObject] | Coroutine[object, object, list[VideoObject]]:
    """
    Maps the https://api.openai.com/v1/videos endpoint.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))
            return [
                VideoObject.model_validate(_VideoObjectFields(**keyword_arguments(item, VideoObject)))
                for item in iter_items(mock_response)
            ]

        # Ensure custom_llm_provider is not None - default to openai if not provided
        if custom_llm_provider is None:
            custom_llm_provider = "openai"

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get provider config
        video_list_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if video_list_provider_config is None:
            raise _unsupported_video_call("video list", custom_llm_provider)

        local_vars.update(kwargs)
        # For video list, we need the query parameters
        video_list_request_params: Final[Mapping[str, object]] = {
            "after": after,
            "limit": limit,
            "order": order,
        }

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(video_list_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_list_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type for video list
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_list.value

        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.video_list_handler(
            after=after,
            limit=limit,
            order=order,
            video_list_provider_config=video_list_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Video Status/Retrieve #######################
@client
async def avideo_status(
    video_id: str,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously retrieve video status from OpenAI's video API.

    Parameters:
    - `video_id` (str): The identifier of the video whose status to retrieve
    - `model` (Optional[str]): The model to use. If not provided, will be auto-detected
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (VideoObject): The response returned by the `video_status` function.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_status,
            video_id=video_id,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


# fmt: off

# Overload for when avideo_status=True (returns Coroutine)
@overload
def video_status(
    video_id: str,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_status: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, VideoObject]:
    ...

# Overload for when avideo_status=False (returns VideoObject)
@overload
def video_status(
    video_id: str,
    timeout: int = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_status: Literal[False] = False,
    **kwargs: object,
) -> VideoObject:
    ...

# fmt: on


@client
def video_status(
    video_id: str,
    timeout: float = 600,  # default to 10 minutes
    custom_llm_provider: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Retrieve video status from OpenAI's video API.

    Args:
        video_id (str): The identifier of the video whose status to retrieve.
        timeout (int): The timeout for the request in seconds.
        custom_llm_provider (Optional[str]): The LLM provider to use. If not provided, will be auto-detected.
        extra_headers (Optional[Dict[str, Any]]): Additional headers to include in the request.
        extra_query (Optional[Dict[str, Any]]): Additional query parameters.
        extra_body (Optional[Dict[str, Any]]): Additional body parameters.

    Returns:
        VideoObject: The video status information.

    Example:
        ```python
        import litellm

        # Get video status
        video_status = litellm.video_status(
            video_id="video_123"
        )

        print(f"Video status: {video_status.status}")
        print(f"Progress: {video_status.progress}%")
        ```
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = VideoObject.model_validate(
                _VideoObjectFields(**keyword_arguments(mock_response, VideoObject))
            )
            return response

        # Try to decode provider from video_id if not explicitly provided
        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get provider config
        video_status_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if video_status_provider_config is None:
            raise _unsupported_video_call("video status", custom_llm_provider)

        local_vars.update(kwargs)
        # For video status, we need the video_id
        video_status_request_params: Final[Mapping[str, object]] = {
            "video_id": video_id,
        }

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(video_status_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_status_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type for video status
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_retrieve.value

        # Call the handler with _is_async flag instead of directly calling the async handler
        return base_llm_http_handler.video_status_handler(
            video_id=video_id,
            video_status_provider_config=video_status_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Video Delete #######################
@client
async def avideo_delete(
    video_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously delete or cancel a video generation task.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_delete,
            video_id=video_id,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


# fmt: off

# Overload for when avideo_delete=True (returns Coroutine)
@overload
def video_delete(
    video_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_delete: Literal[True],
    **kwargs: object,
) -> Coroutine[object, object, VideoObject]:
    ...


# Overload for when avideo_delete=False (returns VideoObject)
@overload
def video_delete(
    video_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    avideo_delete: Literal[False] = False,
    **kwargs: object,
) -> VideoObject:
    ...

# fmt: on


@client
def video_delete(
    video_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Delete or cancel a video generation task.
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = VideoObject.model_validate(
                _VideoObjectFields(**keyword_arguments(mock_response, VideoObject))
            )
            return response

        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        video_delete_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if video_delete_provider_config is None:
            raise _unsupported_video_call("video delete", custom_llm_provider)

        local_vars.update(kwargs)
        video_delete_request_params: Final[Mapping[str, object]] = {
            "video_id": video_id,
        }

        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(video_delete_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **video_delete_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_delete.value

        return base_llm_http_handler.video_delete_handler(
            video_id=video_id,
            video_delete_provider_config=video_delete_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def avideo_create_character(
    name: str,
    video: FileTypes,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> CharacterObject:
    """
    Asynchronously create a character from an uploaded video file.
    Maps to POST /v1/videos/characters
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        if custom_llm_provider is None:
            custom_llm_provider = "openai"

        func: Final = partial(
            video_create_character,
            name=name,
            video=video,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def video_create_character(
    name: str,
    video: FileTypes,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> CharacterObject | Coroutine[object, object, CharacterObject]:
    """
    Create a character from an uploaded video file.
    Maps to POST /v1/videos/characters
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))
            return CharacterObject.model_validate(
                _CharacterObjectFields(**keyword_arguments(mock_response, CharacterObject))
            )

        if custom_llm_provider is None:
            custom_llm_provider = "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if provider_config is None:
            raise _unsupported_video_call("video create character", custom_llm_provider)

        local_vars.update(kwargs)
        request_params: Final[Mapping[str, object]] = {"name": name}

        logging_obj_of(litellm_logging_obj).update_environment_variables(
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(request_params),
            litellm_params={"litellm_call_id": litellm_call_id, **request_params},
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_create_character.value

        return base_llm_http_handler.video_create_character_handler(
            name=name,
            video=video,
            video_provider_config=provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def avideo_get_character(
    character_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> CharacterObject:
    """
    Asynchronously retrieve a character by ID.
    Maps to GET /v1/videos/characters/{character_id}
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_get_character,
            character_id=character_id,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def video_get_character(
    character_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> CharacterObject | Coroutine[object, object, CharacterObject]:
    """
    Retrieve a character by ID.
    Maps to GET /v1/videos/characters/{character_id}
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))
            return CharacterObject.model_validate(
                _CharacterObjectFields(**keyword_arguments(mock_response, CharacterObject))
            )

        if custom_llm_provider is None:
            custom_llm_provider = "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if provider_config is None:
            raise _unsupported_video_call("video get character", custom_llm_provider)

        local_vars.update(kwargs)
        request_params: Final[Mapping[str, object]] = {"character_id": character_id}

        logging_obj_of(litellm_logging_obj).update_environment_variables(
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(request_params),
            litellm_params={"litellm_call_id": litellm_call_id, **request_params},
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_get_character.value

        return base_llm_http_handler.video_get_character_handler(
            character_id=character_id,
            video_provider_config=provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def avideo_edit(
    video_id: str,
    prompt: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    video: FileContent | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously create a video edit job.
    Maps to POST /v1/videos/edits
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_edit,
            video_id=video_id,
            prompt=prompt,
            video=video,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def video_edit(
    video_id: str,
    prompt: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    *,
    video: FileContent | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Create a video edit job.
    Maps to POST /v1/videos/edits
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))
            return VideoObject.model_validate(_VideoObjectFields(**keyword_arguments(mock_response, VideoObject)))

        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if provider_config is None:
            raise _unsupported_video_call("video edit", custom_llm_provider)

        local_vars.update(kwargs)
        request_params: Final[Mapping[str, object]] = {"video_id": video_id, "prompt": prompt}

        logging_obj_of(litellm_logging_obj).update_environment_variables(
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(request_params),
            litellm_params={"litellm_call_id": litellm_call_id, **request_params},
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_edit.value

        return base_llm_http_handler.video_edit_handler(
            prompt=prompt,
            video_id=video_id,
            video_file=video,
            video_provider_config=provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def avideo_extension(
    video_id: str,
    prompt: str,
    seconds: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously create a video extension.
    Maps to POST /v1/videos/extensions
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            video_extension,
            video_id=video_id,
            prompt=prompt,
            seconds=seconds,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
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
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def video_extension(
    video_id: str,
    prompt: str,
    seconds: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject | Coroutine[object, object, VideoObject]:
    """
    Create a video extension.
    Maps to POST /v1/videos/extensions
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)
        _is_async: Final = kwargs.pop("async_call", False) is True

        mock_response = kwargs.get("mock_response", None)
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))
            return VideoObject.model_validate(_VideoObjectFields(**keyword_arguments(mock_response, VideoObject)))

        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )

        if provider_config is None:
            raise _unsupported_video_call("video extension", custom_llm_provider)

        local_vars.update(kwargs)
        request_params: Final[Mapping[str, object]] = {
            "video_id": video_id,
            "prompt": prompt,
            "seconds": seconds,
        }

        logging_obj_of(litellm_logging_obj).update_environment_variables(
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(request_params),
            litellm_params={"litellm_call_id": litellm_call_id, **request_params},
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_extension.value

        return base_llm_http_handler.video_extension_handler(
            prompt=prompt,
            video_id=video_id,
            seconds=seconds,
            video_provider_config=provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )
