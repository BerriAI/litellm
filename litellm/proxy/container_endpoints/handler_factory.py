"""
Factory for generating container proxy endpoints from JSON config.

This module reads the endpoints.json config and dynamically creates
FastAPI route handlers for ALL container file endpoints.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, Depends, Request, Response
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.container_handler import EndpointsConfig
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.proxy.common_utils.openai_endpoint_utils import (
    get_custom_llm_provider_from_request_headers,
    get_custom_llm_provider_from_request_query,
)
from litellm.proxy.container_endpoints.ownership import (
    assert_user_can_access_container,
    get_container_forwarding_params,
)

_UPLOADED_FILE_FIELD: Final = TypeAdapter(object)
_ENDPOINTS_CONFIG: Final = TypeAdapter(EndpointsConfig)


def _load_endpoints_config() -> EndpointsConfig:
    """Load the endpoints configuration from JSON file."""
    config_path: Final = Path(__file__).parent.parent.parent / "containers" / "endpoints.json"
    with open(config_path) as f:
        return _ENDPOINTS_CONFIG.validate_python(json.load(f))


def get_all_route_types() -> list[str]:
    """Get all async route types for registration in route_llm_request.py"""
    config: Final = _load_endpoints_config()
    return [endpoint["async_name"] for endpoint in config["endpoints"]]


def _get_container_provider_config(custom_llm_provider: str):
    """Get the container provider config for the given provider."""
    if custom_llm_provider == "openai":
        from litellm.llms.openai.containers.transformation import OpenAIContainerConfig

        return OpenAIContainerConfig()
    elif custom_llm_provider in ("azure", "azure_text"):
        from litellm.llms.azure.containers.transformation import AzureContainerConfig

        return AzureContainerConfig()
    raise ValueError(f"Container API not supported for provider: {custom_llm_provider}")


def _create_handler_for_path_params(
    path_params: Sequence[str],
    route_type: str,
    returns_binary: bool = False,
    is_multipart: bool = False,
    query_param_names: Sequence[str] = (),
):
    """
    Dynamically create a handler with the correct path parameter signature.
    """
    # For binary content endpoints, use a different handler
    if returns_binary and path_params == ["container_id", "file_id"]:

        async def handler_binary_content(
            request: Request,
            container_id: str,
            file_id: str,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        ):
            return await _process_binary_request(
                request=request,
                fastapi_response=fastapi_response,
                container_id=container_id,
                file_id=file_id,
                user_api_key_dict=user_api_key_dict,
            )

        return handler_binary_content

    # For multipart file upload endpoints
    if is_multipart:

        async def handler_multipart_upload(
            request: Request,
            container_id: str,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        ):
            return await _process_multipart_upload_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                container_id=container_id,
            )

        return handler_multipart_upload

    # Create handlers for different path parameter combinations
    if path_params == ["container_id"]:

        async def handler_container_id(
            request: Request,
            container_id: str,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        ):
            return await _process_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                path_params={"container_id": container_id},
                query_param_names=query_param_names,
            )

        return handler_container_id

    elif path_params == ["container_id", "file_id"]:

        async def handler_container_file(
            request: Request,
            container_id: str,
            file_id: str,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        ):
            return await _process_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                path_params={"container_id": container_id, "file_id": file_id},
                query_param_names=query_param_names,
            )

        return handler_container_file

    else:
        # Fallback for no path params
        async def handler_no_params(
            request: Request,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        ):
            return await _process_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                path_params={},
                query_param_names=query_param_names,
            )

        return handler_no_params


async def _process_binary_request(
    request: Request,
    fastapi_response: Response,
    container_id: str,
    file_id: str,
    user_api_key_dict: UserAPIKeyAuth,
):
    """
    Process binary content requests through the standard proxy/router pipeline.

    Validate ownership before forwarding the provider-native container id through
    the standard proxy/router pipeline. This handler only adapts the byte
    response to FastAPI.
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or "openai"
    )

    original_container_id, resolved_provider = await assert_user_can_access_container(
        container_id=container_id,
        user_api_key_dict=user_api_key_dict,
        custom_llm_provider=custom_llm_provider,
    )
    data: Final[dict[str, object]] = {
        "file_id": file_id,
        **(
            await get_container_forwarding_params(
                container_id=container_id,
                original_container_id=original_container_id,
                custom_llm_provider=resolved_provider,
            )
        ),
    }
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)

    try:
        content: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="aretrieve_container_file_content",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        # Determine content type based on common file extensions in the file_id
        content_type = "application/octet-stream"
        file_id_lower: Final = file_id.lower()
        if ".png" in file_id_lower or file_id_lower.endswith("png"):
            content_type = "image/png"
        elif ".jpg" in file_id_lower or ".jpeg" in file_id_lower:
            content_type = "image/jpeg"
        elif ".gif" in file_id_lower:
            content_type = "image/gif"
        elif ".csv" in file_id_lower:
            content_type = "text/csv"
        elif ".json" in file_id_lower:
            content_type = "application/json"
        elif ".txt" in file_id_lower:
            content_type = "text/plain"
        elif ".pdf" in file_id_lower:
            content_type = "application/pdf"

        if not isinstance(content, bytes):
            raise TypeError(f"aretrieve_container_file_content expected bytes, got {type(content).__name__}")

        return Response(
            content=content,
            headers=dict(fastapi_response.headers),
            media_type=content_type,
        )

    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


async def _process_multipart_upload_request(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    route_type: str,
    container_id: str,
) -> object:
    """Process multipart file upload requests."""
    from litellm.proxy.common_utils.http_parsing_utils import (
        convert_upload_files_to_file_data,
        get_form_data,
    )
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    # Parse multipart form data and convert files
    form_data: Final = await get_form_data(request)
    data: Final = await convert_upload_files_to_file_data(form_data)

    if "file" not in data:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail="Missing required 'file' field")

    # convert_upload_files_to_file_data returns list of tuples, extract single file
    file_list: Final = _UPLOADED_FILE_FIELD.validate_python(data["file"])
    if isinstance(file_list, list) and len(file_list) > 0:
        data["file"] = file_list[0]

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or "openai"
    )

    original_container_id, resolved_provider = await assert_user_can_access_container(
        container_id=container_id,
        user_api_key_dict=user_api_key_dict,
        custom_llm_provider=custom_llm_provider,
    )

    data.update(
        await get_container_forwarding_params(
            container_id=container_id,
            original_container_id=original_container_id,
            custom_llm_provider=resolved_provider,
        )
    )

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type=route_type,
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


def _declared_query_params(query_params: Mapping[str, str], query_param_names: Sequence[str]) -> Mapping[str, str]:
    return MappingProxyType({name: query_params[name] for name in query_param_names if name in query_params})


async def _process_request(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    route_type: str,
    path_params: dict[str, str],
    query_param_names: Sequence[str] = (),
) -> object:
    """Common request processing logic."""
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    query_params: Final = dict(request.query_params)
    data: Final[dict[str, object]] = {
        "query_params": query_params,
        **_declared_query_params(query_params, query_param_names),
        **path_params,
    }

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or "openai"
    )

    # Validate container_id ownership if present in path_params.
    if "container_id" in path_params:
        (
            original_container_id,
            resolved_provider,
        ) = await assert_user_can_access_container(
            container_id=path_params["container_id"],
            user_api_key_dict=user_api_key_dict,
            custom_llm_provider=custom_llm_provider,
        )
        data.update(
            await get_container_forwarding_params(
                container_id=path_params["container_id"],
                original_container_id=original_container_id,
                custom_llm_provider=resolved_provider,
            )
        )
    else:
        data["custom_llm_provider"] = custom_llm_provider

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type=route_type,
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


def register_container_file_endpoints(router: APIRouter) -> None:
    """
    Register ALL container file endpoints from JSON config to the router.

    This single function registers all endpoints defined in endpoints.json,
    eliminating the need for manual endpoint definitions.
    """
    config: Final = _load_endpoints_config()

    for endpoint_config in config["endpoints"]:
        path = endpoint_config["path"]
        method = endpoint_config["method"].upper()
        path_params = endpoint_config.get("path_params", [])
        route_type = endpoint_config["async_name"]
        returns_binary = endpoint_config.get("returns_binary", False)
        is_multipart = endpoint_config.get("is_multipart", False)

        # Create handler with correct signature for path params
        handler = _create_handler_for_path_params(
            path_params,
            route_type,
            returns_binary,
            is_multipart,
            query_param_names=endpoint_config.get("query_params", ()),
        )

        # For binary endpoints, don't use MeteorJSONResponse
        if returns_binary:
            # Register both /v1/... and /... paths without JSON response class
            router.api_route(
                f"/v1{path}",
                methods=[method],
                dependencies=[Depends(user_api_key_auth)],
                tags=["containers"],
            )(handler)

            router.api_route(
                path,
                methods=[method],
                dependencies=[Depends(user_api_key_auth)],
                tags=["containers"],
            )(handler)
        else:
            # Register both /v1/... and /... paths with JSON response
            router.api_route(
                f"/v1{path}",
                methods=[method],
                dependencies=[Depends(user_api_key_auth)],
                response_class=MeteorJSONResponse,
                tags=["containers"],
            )(handler)

            router.api_route(
                path,
                methods=[method],
                dependencies=[Depends(user_api_key_auth)],
                response_class=MeteorJSONResponse,
                tags=["containers"],
            )(handler)
