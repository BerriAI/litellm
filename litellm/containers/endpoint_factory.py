"""
Factory for generating container SDK functions from JSON config.

This module reads endpoints.json and dynamically generates SDK functions
that use the generic container handler.
"""

import asyncio
import contextvars
import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Final, Literal

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.constants import request_timeout as DEFAULT_REQUEST_TIMEOUT
from litellm.containers.utils import decode_managed_container_id_for_request
from litellm.litellm_core_utils.core_helpers import keyword_arguments
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.containers.transformation import BaseContainerConfig
from litellm.llms.custom_httpx.container_handler import EndpointConfig, generic_container_handler
from litellm.types.containers.main import (
    ContainerFileListResponse,
    ContainerFileObject,
    DeleteContainerFileResponse,
)
from litellm.types.generic_litellm_params import GenericLiteLLMParams
from litellm.utils import ProviderConfigManager, client

# Response type mapping
RESPONSE_TYPES: Final[
    Mapping[str, type[ContainerFileListResponse | ContainerFileObject | DeleteContainerFileResponse]]
] = {
    "ContainerFileListResponse": ContainerFileListResponse,
    "ContainerFileObject": ContainerFileObject,
    "DeleteContainerFileResponse": DeleteContainerFileResponse,
}
_ENDPOINTS_DOCUMENT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_ENDPOINT_RESULT: Final = TypeAdapter(object)
_ENDPOINT_KWARGS: Final = TypeAdapter(Mapping[str, object])


class _ContainerResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _load_endpoints_config() -> dict:
    """Load the endpoints configuration from JSON file."""
    config_path: Final = Path(__file__).parent / "endpoints.json"
    with open(config_path) as f:
        return _ENDPOINTS_DOCUMENT.validate_python(json.load(f))


def create_sync_endpoint_function(endpoint_config: EndpointConfig) -> Callable[..., object]:
    """
    Create a sync SDK function from endpoint config.

    Uses the generic container handler instead of individual handler methods.
    """
    endpoint_name: Final = endpoint_config["name"]
    response_type: Final = RESPONSE_TYPES.get(endpoint_config["response_type"])
    path_params: Final = endpoint_config.get("path_params", [])

    @client
    def endpoint_func(
        timeout: int = 600,
        custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        **kwargs,
    ):
        local_vars: Final = locals()
        try:
            resolved_custom_llm_provider: str = custom_llm_provider
            litellm_logging_obj: Final[LiteLLMLoggingObj] = kwargs.pop("litellm_logging_obj")
            litellm_call_id: Final[str | None] = kwargs.get("litellm_call_id")
            _is_async: Final = kwargs.pop("async_call", False) is True

            # Check for mock response
            mock_response = kwargs.get("mock_response")
            if mock_response is not None:
                mock_result: Final = _ENDPOINT_RESULT.validate_python(
                    json.loads(mock_response) if isinstance(mock_response, str) else mock_response
                )
                if response_type:
                    return response_type.model_validate(
                        _ContainerResponseFields(**keyword_arguments(mock_result, response_type))
                    )
                return mock_result

            # Get provider config
            litellm_params = GenericLiteLLMParams(**kwargs)
            # Strip LiteLLM-managed container IDs before calling the provider API
            # (OpenAI enforces max length 64 on container_id).
            if "container_id" in kwargs and isinstance(kwargs["container_id"], str):
                (
                    kwargs["container_id"],
                    resolved_custom_llm_provider,
                    litellm_params,
                ) = decode_managed_container_id_for_request(
                    container_id=kwargs["container_id"],
                    custom_llm_provider=resolved_custom_llm_provider,
                    litellm_params=litellm_params,
                )
            container_provider_config: BaseContainerConfig | None = ProviderConfigManager.get_provider_container_config(
                provider=litellm.LlmProviders(resolved_custom_llm_provider),
            )

            if container_provider_config is None:
                raise ValueError(f"Container provider config not found for: {resolved_custom_llm_provider}")

            # Build optional params for logging
            optional_params: Final[dict[str, object]] = {  # mutable-ok: kept as the logging object's own dict
                k: kwargs.get(k) for k in path_params if k in kwargs
            }

            # Pre-call logging
            litellm_logging_obj.update_from_kwargs(
                kwargs=_ENDPOINT_KWARGS.validate_python(kwargs),
                model="",
                optional_params=optional_params,
                litellm_params={"litellm_call_id": litellm_call_id},
                custom_llm_provider=resolved_custom_llm_provider,
            )

            # Use generic handler
            return generic_container_handler.handle(
                endpoint_name=endpoint_name,
                container_provider_config=container_provider_config,
                litellm_params=litellm_params,
                logging_obj=litellm_logging_obj,
                extra_headers=extra_headers,
                extra_query=extra_query,
                timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
                _is_async=_is_async,
                **kwargs,
            )

        except Exception as e:
            raise litellm.exception_type(
                model="",
                custom_llm_provider=resolved_custom_llm_provider,
                original_exception=e,
                completion_kwargs=local_vars,
                extra_kwargs=kwargs,
            )

    return endpoint_func


def create_async_endpoint_function(
    sync_func: Callable[..., object],
    endpoint_config: Mapping[str, object],
) -> Callable[..., object]:
    """Create an async SDK function that wraps the sync function."""

    @client
    async def async_endpoint_func(
        timeout: int = 600,
        custom_llm_provider: Literal["openai", "azure", "azure_text"] = "openai",
        extra_headers: dict[str, object] | None = None,
        extra_query: dict[str, object] | None = None,
        extra_body: dict[str, object] | None = None,
        **kwargs: object,
    ):
        local_vars: Final = locals()
        try:
            loop: Final = asyncio.get_event_loop()
            kwargs["async_call"] = True

            func: Final = partial(
                sync_func,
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
                response = _ENDPOINT_RESULT.validate_python(await init_response)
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

    return async_endpoint_func


def generate_container_endpoints() -> dict[str, Callable[..., object]]:
    """
    Generate all container endpoint functions from the JSON config.

    Returns a dict mapping function names to their implementations.
    """
    config: Final = _load_endpoints_config()
    endpoints: Final[dict[str, Callable[..., object]]] = {}

    for endpoint_config in config["endpoints"]:
        # Create sync function
        sync_func = create_sync_endpoint_function(endpoint_config)
        endpoints[endpoint_config["name"]] = sync_func

        # Create async function
        async_func = create_async_endpoint_function(sync_func, endpoint_config)
        endpoints[endpoint_config["async_name"]] = async_func

    return endpoints


def get_all_endpoint_names() -> list[str]:
    """Get all endpoint names (sync and async) from config."""
    config: Final = _load_endpoints_config()
    names: Final[list[str]] = []
    for endpoint in config["endpoints"]:
        names.append(endpoint["name"])
        names.append(endpoint["async_name"])
    return names


def get_async_endpoint_names() -> list[str]:
    """Get all async endpoint names for router registration."""
    config: Final = _load_endpoints_config()
    return [endpoint["async_name"] for endpoint in config["endpoints"]]


# Generate endpoints on module load
_generated_endpoints: Final = generate_container_endpoints()

# Export generated functions dynamically
list_container_files: Final = _generated_endpoints.get("list_container_files")
alist_container_files: Final = _generated_endpoints.get("alist_container_files")
upload_container_file: Final = _generated_endpoints.get("upload_container_file")
aupload_container_file: Final = _generated_endpoints.get("aupload_container_file")
retrieve_container_file: Final = _generated_endpoints.get("retrieve_container_file")
aretrieve_container_file: Final = _generated_endpoints.get("aretrieve_container_file")
delete_container_file: Final = _generated_endpoints.get("delete_container_file")
adelete_container_file: Final = _generated_endpoints.get("adelete_container_file")
retrieve_container_file_content: Final = _generated_endpoints.get("retrieve_container_file_content")
aretrieve_container_file_content: Final = _generated_endpoints.get("aretrieve_container_file_content")
