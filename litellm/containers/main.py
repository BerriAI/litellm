import asyncio
import contextvars
import json
from collections.abc import Callable, Coroutine, Mapping
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, overload

import httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.constants import request_timeout as DEFAULT_REQUEST_TIMEOUT
from litellm.containers.utils import (
    ContainerRequestUtils,
    decode_managed_container_id_for_request,
)
from litellm.litellm_core_utils.call_kwargs import logging_obj_of
from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    json_contains,
    keyword_arguments,
    require_get,
    set_item,
    subscript,
)
from litellm.llms.base_llm.containers.transformation import BaseContainerConfig
from litellm.main import base_llm_http_handler
from litellm.types.containers.main import (
    ContainerCreateOptionalRequestParams,
    ContainerFileListResponse,
    ContainerFileObject,
    ContainerListOptionalRequestParams,
    ContainerListResponse,
    ContainerObject,
    DeleteContainerResult,
)
from litellm.types.llms.openai import FileTypes
from litellm.types.generic_litellm_params import GenericLiteLLMParams
from litellm.types.utils import CallTypes
from litellm.utils import ProviderConfigManager, client

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.container_handler import ContainerEndpointResponse

__all__ = [
    "acreate_container",
    "adelete_container",
    "alist_container_files",
    "alist_containers",
    "aretrieve_container",
    "aupload_container_file",
    "create_container",
    "delete_container",
    "list_container_files",
    "list_containers",
    "retrieve_container",
    "upload_container_file",
]

_DECODED_JSON: Final = TypeAdapter(object)


class _MockResponseFields(TypedDict, total=False, extra_items=object):
    pass


##### Container Create #######################
async def _encode_created_container_id(
    pending: Coroutine[object, object, ContainerObject],
    encode: Callable[[ContainerObject], ContainerObject],
) -> ContainerObject:
    return encode(await pending)


@client
async def acreate_container(
    name: str,
    expires_after: Mapping[str, object] | None = None,
    file_ids: list[str] | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    # LiteLLM specific params,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerObject:
    """Asynchronously calls the `create_container` function with the given arguments and keyword arguments.

    Parameters:
    - `name` (str): Name of the container to create
    - `expires_after` (Optional[Dict[str, Any]]): Container expiration time settings
    - `file_ids` (Optional[List[str]]): IDs of files to copy to the container
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Optional[Literal["openai"]]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (ContainerObject): The created container object
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            create_container,
            name=name,
            expires_after=expires_after,
            file_ids=file_ids,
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


def _routing_metadata(value: object) -> SupportsGet | None:
    return require_get(value) if value else None


# fmt: off

# Overload for when acreate_container=True (returns Coroutine)
@overload
def create_container(
    name: str,
    expires_after: Mapping[str, object] | None = None,
    file_ids: list[str] | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    acreate_container: Literal[True],
    **kwargs,
) -> Coroutine[object, object, ContainerObject]:
    ...


@overload
def create_container(
    name: str,
    expires_after: Mapping[str, object] | None = None,
    file_ids: list[str] | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    acreate_container: Literal[False] = False,
    **kwargs,
) -> ContainerObject:
    ...

# fmt: on


@client
def create_container(
    name: str,
    expires_after: Mapping[str, object] | None = None,
    file_ids: list[str] | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerObject | Coroutine[object, object, ContainerObject]:
    """Create a container using the OpenAI Container API.

    Currently supports OpenAI

    Example:
    ```python
    import litellm

    response = litellm.create_container(
        name="My Container",
        custom_llm_provider="openai",
    )
    print(response)
    ```
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = ContainerObject.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, ContainerObject))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params: Final = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )
        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"container operations are not supported for {custom_llm_provider}")

        local_vars.update(kwargs)
        # Get ContainerCreateOptionalRequestParams with only valid parameters
        container_create_optional_params: Final[ContainerCreateOptionalRequestParams] = (
            ContainerRequestUtils.get_requested_container_create_optional_param(local_vars)
        )

        # Get optional parameters for the container API
        container_create_request_params: Final[dict[str, object]] = (
            ContainerRequestUtils.get_optional_params_container_create(
                container_provider_config=container_provider_config,
                container_create_optional_params=container_create_optional_params,
            )
        )

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params=dict(container_create_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **container_create_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type for container creation
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.create_container.value

        container_obj = base_llm_http_handler.container_create_handler(
            name=name,
            container_create_request_params=container_create_request_params,
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
        )

        encode: Final = partial(
            ContainerRequestUtils.encode_container_id_in_response,
            custom_llm_provider=custom_llm_provider,
            litellm_metadata=_routing_metadata(kwargs.get("litellm_metadata")),
            extra_body=extra_body,
        )
        if isinstance(container_obj, ContainerObject):
            return encode(container_obj)

        return _encode_created_container_id(pending=container_obj, encode=encode)

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Container List #######################
@client
async def alist_containers(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerListResponse:
    """Asynchronously list containers.

    Parameters:
    - `after` (Optional[str]): A cursor for pagination
    - `limit` (Optional[int]): Number of items to return (1-100, default 20)
    - `order` (Optional[str]): Sort order ('asc' or 'desc', default 'desc')
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Literal["openai"]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (ContainerListResponse): The list of containers
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            list_containers,
            after=after,
            limit=limit,
            order=order,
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

@overload
def list_containers(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    alist_containers: Literal[True],
    **kwargs,
) -> Coroutine[object, object, ContainerListResponse]:
    ...


@overload
def list_containers(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    alist_containers: Literal[False] = False,
    **kwargs,
) -> ContainerListResponse:
    ...

# fmt: on


@client
def list_containers(
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerListResponse | Coroutine[object, object, ContainerListResponse]:
    """List containers using the OpenAI Container API.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = ContainerListResponse.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, ContainerListResponse))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params: Final = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )
        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"Container provider config not found for provider: {custom_llm_provider}")

        # Get container list request parameters
        container_list_optional_params: Final[ContainerListOptionalRequestParams] = (
            ContainerRequestUtils.get_requested_container_list_optional_param(local_vars)
        )

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params=dict(container_list_optional_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **container_list_optional_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Set the correct call type
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.list_containers.value

        return base_llm_http_handler.container_list_handler(
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            after=after,
            limit=limit,
            order=order,
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Container Retrieve #######################
@client
async def aretrieve_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerObject:
    """Asynchronously retrieve a container.

    Parameters:
    - `container_id` (str): The ID of the container to retrieve
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Literal["openai"]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (ContainerObject): The container object
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            retrieve_container,
            container_id=container_id,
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

@overload
def retrieve_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    aretrieve_container: Literal[True],
    **kwargs,
) -> Coroutine[object, object, ContainerObject]:
    ...


@overload
def retrieve_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    aretrieve_container: Literal[False] = False,
    **kwargs,
) -> ContainerObject:
    ...

# fmt: on


@client
def retrieve_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerObject | Coroutine[object, object, ContainerObject]:
    """Retrieve a container using the OpenAI Container API.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        resolved_custom_llm_provider: str = custom_llm_provider
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = ContainerObject.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, ContainerObject))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )

        # Decode container ID and extract provider info
        original_container_id, resolved_custom_llm_provider, litellm_params = decode_managed_container_id_for_request(
            container_id=container_id,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
        )
        # True when input was a LiteLLM-managed ID (any length); needed to re-encode output for routing affinity
        was_encoded: Final = original_container_id != container_id

        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(resolved_custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"Container provider config not found for provider: {resolved_custom_llm_provider}")

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params={},
            litellm_params={
                "litellm_call_id": litellm_call_id,
            },
            custom_llm_provider=resolved_custom_llm_provider,
        )

        # Set the correct call type
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.retrieve_container.value

        container_obj = base_llm_http_handler.container_retrieve_handler(
            container_id=original_container_id,  # Use decoded original ID
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
        )

        # Encode container_id with provider/model metadata for routing
        # If input was encoded, preserve encoding in output using the decoded model_id
        if isinstance(container_obj, ContainerObject):
            # If input was encoded, use model_id from decoded params
            litellm_metadata: object = kwargs.get("litellm_metadata", {})
            if was_encoded and litellm_params.get("model_id"):
                # Inject model_id from decoded container_id into litellm_metadata
                if not litellm_metadata:
                    litellm_metadata = {}
                if not json_contains(litellm_metadata, "model_info"):
                    set_item(litellm_metadata, "model_info", {})
                set_item(subscript(litellm_metadata, "model_info"), "id", litellm_params["model_id"])

            container_obj = ContainerRequestUtils.encode_container_id_in_response(
                response_obj=container_obj,
                custom_llm_provider=resolved_custom_llm_provider,
                litellm_metadata=_routing_metadata(litellm_metadata),
                extra_body=None,
            )

        return container_obj

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=resolved_custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Container Delete #######################
@client
async def adelete_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> DeleteContainerResult:
    """Asynchronously delete a container.

    Parameters:
    - `container_id` (str): The ID of the container to delete
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Literal["openai"]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (DeleteContainerResult): The deletion result
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            delete_container,
            container_id=container_id,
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

@overload
def delete_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    adelete_container: Literal[True],
    **kwargs,
) -> Coroutine[object, object, DeleteContainerResult]:
    ...


@overload
def delete_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    adelete_container: Literal[False] = False,
    **kwargs,
) -> DeleteContainerResult:
    ...

# fmt: on


@client
def delete_container(
    container_id: str,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> DeleteContainerResult | Coroutine[object, object, DeleteContainerResult]:
    """Delete a container using the OpenAI Container API.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        resolved_custom_llm_provider: str = custom_llm_provider
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = DeleteContainerResult.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, DeleteContainerResult))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )

        # Decode container ID and extract provider info
        original_container_id, resolved_custom_llm_provider, litellm_params = decode_managed_container_id_for_request(
            container_id=container_id,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
        )
        # True when input was a LiteLLM-managed ID (any length); needed to re-encode output for routing affinity
        was_encoded: Final = original_container_id != container_id

        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(resolved_custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"Container provider config not found for provider: {resolved_custom_llm_provider}")

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params={},
            litellm_params={
                "litellm_call_id": litellm_call_id,
            },
            custom_llm_provider=resolved_custom_llm_provider,
        )

        # Set the correct call type
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.delete_container.value

        delete_result = base_llm_http_handler.container_delete_handler(
            container_id=original_container_id,  # Use decoded original ID
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
        )

        # Encode container_id in response with provider/model metadata for routing
        # If input was encoded, preserve encoding in output using the decoded model_id
        if isinstance(delete_result, DeleteContainerResult):
            # If input was encoded, use model_id from decoded params
            litellm_metadata: object = kwargs.get("litellm_metadata", {})
            if was_encoded and litellm_params.get("model_id"):
                # Inject model_id from decoded container_id into litellm_metadata
                if not litellm_metadata:
                    litellm_metadata = {}
                if not json_contains(litellm_metadata, "model_info"):
                    set_item(litellm_metadata, "model_info", {})
                set_item(subscript(litellm_metadata, "model_info"), "id", litellm_params["model_id"])

            delete_result = ContainerRequestUtils.encode_container_id_in_response(
                response_obj=delete_result,
                custom_llm_provider=resolved_custom_llm_provider,
                litellm_metadata=_routing_metadata(litellm_metadata),
                extra_body=None,
            )

        return delete_result

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=resolved_custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Container Files List #######################
@client
async def alist_container_files(
    container_id: str,
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerFileListResponse:
    """Asynchronously list files in a container.

    Parameters:
    - `container_id` (str): The ID of the container
    - `after` (Optional[str]): A cursor for pagination
    - `limit` (Optional[int]): Number of items to return (1-100, default 20)
    - `order` (Optional[str]): Sort order ('asc' or 'desc', default 'desc')
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Literal["openai"]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (ContainerFileListResponse): The list of container files
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            list_container_files,
            container_id=container_id,
            after=after,
            limit=limit,
            order=order,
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

@overload
def list_container_files(
    container_id: str,
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    alist_container_files: Literal[True],
    **kwargs,
) -> Coroutine[object, object, ContainerFileListResponse]:
    ...


@overload
def list_container_files(
    container_id: str,
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    alist_container_files: Literal[False] = False,
    **kwargs,
) -> ContainerFileListResponse:
    ...

# fmt: on


@client
def list_container_files(
    container_id: str,
    after: str | None = None,
    limit: int | None = None,
    order: str | None = None,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerFileListResponse | Coroutine[object, object, ContainerFileListResponse]:
    """List files in a container using the OpenAI Container API.

    Currently supports OpenAI
    """
    local_vars: Final = locals()
    try:
        resolved_custom_llm_provider: str = custom_llm_provider
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = ContainerFileListResponse.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, ContainerFileListResponse))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )

        # Decode container ID and extract provider info
        original_container_id, resolved_custom_llm_provider, litellm_params = decode_managed_container_id_for_request(
            container_id=container_id,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
        )

        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(resolved_custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"Container provider config not found for provider: {resolved_custom_llm_provider}")

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params={
                "container_id": container_id,
                "after": after,
                "limit": limit,
                "order": order,
            },
            litellm_params={
                "litellm_call_id": litellm_call_id,
            },
            custom_llm_provider=resolved_custom_llm_provider,
        )

        # Set the correct call type
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.list_container_files.value

        return base_llm_http_handler.container_file_list_handler(
            container_id=original_container_id,  # Use decoded original ID
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            after=after,
            limit=limit,
            order=order,
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=resolved_custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


##### Container File Upload #######################
@client
async def aupload_container_file(
    container_id: str,
    file: FileTypes,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> ContainerFileObject:
    """Asynchronously upload a file to a container.

    This endpoint allows uploading files directly to a container session,
    supporting various file types like CSV, Excel, Python scripts, etc.

    Parameters:
    - `container_id` (str): The ID of the container to upload the file to
    - `file` (FileTypes): The file to upload. Can be:
        - A tuple of (filename, content, content_type)
        - A tuple of (filename, content)
        - A file-like object with read() method
        - Bytes
        - A string path to a file
    - `timeout` (int): Request timeout in seconds
    - `custom_llm_provider` (Literal["openai"]): The LLM provider to use
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `extra_query` (Optional[Dict[str, Any]]): Additional query parameters
    - `extra_body` (Optional[Dict[str, Any]]): Additional body parameters
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (ContainerFileObject): The uploaded file object

    Example:
    ```python
    import litellm

    # Upload a CSV file
    response = await litellm.aupload_container_file(
        container_id="container_abc123",
        file=("data.csv", open("data.csv", "rb").read(), "text/csv"),
        custom_llm_provider="openai",
    )
    print(response)
    ```
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["async_call"] = True

        func: Final = partial(
            upload_container_file,
            container_id=container_id,
            file=file,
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

@overload
def upload_container_file(
    container_id: str,
    file: FileTypes,
    timeout: float | httpx.Timeout = 600,
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    aupload_container_file: Literal[True],
    **kwargs,
) -> Coroutine[object, object, ContainerFileObject]:
    ...


@overload
def upload_container_file(
    container_id: str,
    file: FileTypes,
    timeout: float | httpx.Timeout = 600,
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    *,
    aupload_container_file: Literal[False] = False,
    **kwargs,
) -> ContainerFileObject:
    ...

# fmt: on


@client
def upload_container_file(
    container_id: str,
    file: FileTypes,
    timeout: float | httpx.Timeout = 600,  # default to 10 minutes
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
    custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    **kwargs: object,
) -> "ContainerEndpointResponse | Coroutine[object, object, ContainerEndpointResponse]":
    """Upload a file to a container using the OpenAI Container API.

    This endpoint allows uploading files directly to a container session,
    supporting various file types like CSV, Excel, Python scripts, JSON, etc.
    This is useful when /chat/completions or /responses sends files to the
    container but the input file type is limited to PDF. This endpoint lets
    you work with other file types.

    Currently supports OpenAI

    Example:
    ```python
    import litellm

    # Upload a CSV file
    response = litellm.upload_container_file(
        container_id="container_abc123",
        file=("data.csv", open("data.csv", "rb").read(), "text/csv"),
        custom_llm_provider="openai",
    )
    print(response)

    # Upload a Python script
    response = litellm.upload_container_file(
        container_id="container_abc123",
        file=("script.py", b"print('hello world')", "text/x-python"),
        custom_llm_provider="openai",
    )
    print(response)
    ```
    """
    from litellm.llms.custom_httpx.container_handler import generic_container_handler

    local_vars: Final = locals()
    try:
        resolved_custom_llm_provider: str = custom_llm_provider
        litellm_logging_obj: Final = kwargs.pop("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id")
        _is_async: Final = kwargs.pop("async_call", False) is True

        # Check for mock response first
        mock_response = kwargs.get("mock_response")
        if mock_response is not None:
            if isinstance(mock_response, str):
                mock_response = _DECODED_JSON.validate_python(json.loads(mock_response))

            response: Final = ContainerFileObject.model_validate(
                _MockResponseFields(**keyword_arguments(mock_response, ContainerFileObject))
            )
            return response

        # get llm provider logic
        # Pass credential params explicitly since they're named args, not in kwargs
        litellm_params = GenericLiteLLMParams(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            **kwargs,
        )

        # Decode container ID and extract provider info
        original_container_id, resolved_custom_llm_provider, litellm_params = decode_managed_container_id_for_request(
            container_id=container_id,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
        )

        # get provider config
        container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
            provider=litellm.LlmProviders(resolved_custom_llm_provider),
        )

        if container_provider_config is None:
            raise ValueError(f"Container provider config not found for provider: {resolved_custom_llm_provider}")

        # Pre Call logging
        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            optional_params={"container_id": container_id},
            litellm_params={
                "litellm_call_id": litellm_call_id,
            },
            custom_llm_provider=resolved_custom_llm_provider,
        )

        # Set the correct call type
        logging_obj_of(litellm_logging_obj).call_type = CallTypes.upload_container_file.value

        return generic_container_handler.handle(
            endpoint_name="upload_container_file",
            container_provider_config=container_provider_config,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            _is_async=_is_async,
            container_id=original_container_id,  # Use decoded original ID
            file=file,
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=resolved_custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )
