"""
What is this?

Logging Pass-Through Endpoints
"""

"""
1. Create pass-through endpoints for any LITELLM_BASE_URL/langfuse/<endpoint> map to LANGFUSE_BASE_URL/<endpoint>
"""

import base64
import os
from base64 import b64encode
from typing import Final
from urllib.parse import unquote

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, status

import litellm
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.proxy._types import *
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    safe_get_request_headers,
)
from litellm.proxy.litellm_pre_call_utils import (  # noqa: F401  # legacy module exports
    IgnoredTeamCallbackSettings,
    _get_dynamic_logging_metadata,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_dynamic_logging_metadata,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
    resolve_dynamic_logging_metadata,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    create_pass_through_route,
)
from litellm.proxy.route_metadata import mark_provider_pass_through

router: Final = APIRouter()
default_vertex_config: Final = None
_DEFAULT_LANGFUSE_HOST: Final = "https://cloud.langfuse.com"


def create_request_copy(request: Request) -> dict[str, object]:
    return {
        "method": request.method,
        "url": str(request.url),
        "headers": safe_get_request_headers(request).copy(),
        "cookies": request.cookies,
        "query_params": dict(request.query_params),
    }


def _decode_to_convergence(value: str) -> str:
    previous = value
    while True:
        decoded = unquote(previous)
        if decoded == previous:
            return decoded
        previous = decoded


def _normalize_langfuse_base_url(base_target_url: str) -> str:
    if not (base_target_url.startswith("http://") or base_target_url.startswith("https://")):
        # Existing behavior allows host-only Langfuse settings.
        base_target_url = "http://" + base_target_url

    try:
        base_url: Final = httpx.URL(base_target_url)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid Langfuse host: {e}"},
        )

    if base_url.scheme not in ("http", "https") or not base_url.host:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid Langfuse host"},
        )

    if base_url.userinfo:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Langfuse host must not include credentials"},
        )

    return str(base_url)


def _validate_langfuse_proxy_path(endpoint: str) -> str:
    decoded_endpoint: Final = _decode_to_convergence(endpoint)
    if any(ord(char) < 32 for char in decoded_endpoint):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid Langfuse endpoint path"},
        )
    if "\\" in decoded_endpoint or decoded_endpoint.startswith("//"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid Langfuse endpoint path"},
        )

    endpoint_path: Final = "/" + decoded_endpoint.lstrip("/")
    if any(segment in (".", "..") for segment in endpoint_path.split("/")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid Langfuse endpoint path"},
        )
    return endpoint_path


def _has_langfuse_keys(settings: TeamCallbackMetadata | None) -> bool:
    callback_vars: Final = (settings.callback_vars if settings is not None else None) or {}
    return bool(callback_vars.get("langfuse_public_key")) and bool(callback_vars.get("langfuse_secret_key"))


def _get_langfuse_proxy_credentials(
    *,
    dynamic_host_supplied: bool,
    dynamic_langfuse_public_key: str | None,
    dynamic_langfuse_secret_key: str | None,
) -> tuple[object, object]:
    if dynamic_host_supplied:
        if not dynamic_langfuse_public_key or not dynamic_langfuse_secret_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "Dynamic Langfuse hosts must include dynamic Langfuse credentials"},
            )
        return dynamic_langfuse_public_key, dynamic_langfuse_secret_key

    return (
        dynamic_langfuse_public_key or litellm.utils.get_secret(secret_name="LANGFUSE_PUBLIC_KEY"),
        dynamic_langfuse_secret_key or litellm.utils.get_secret(secret_name="LANGFUSE_SECRET_KEY"),
    )


def _build_langfuse_proxy_target(
    *,
    endpoint: str,
    base_target_url: str,
    dynamic_host_supplied: bool,
) -> tuple[str, dict[str, str]]:
    endpoint_path: Final = _validate_langfuse_proxy_path(endpoint)
    base_url: Final = httpx.URL(_normalize_langfuse_base_url(base_target_url))
    updated_url: Final = base_url.copy_with(path=endpoint_path)
    custom_headers: Final[dict[str, str]] = {}

    if dynamic_host_supplied and getattr(litellm, "user_url_validation", True):
        try:
            target_url, host_header = validate_url(str(updated_url))
        except SSRFError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": f"Invalid Langfuse host: {e}"},
            )
        custom_headers["Host"] = host_header
        return target_url, custom_headers

    return str(updated_url), custom_headers


def _basic_auth_fields(authorization: str) -> tuple[str, ...]:
    try:
        return tuple(base64.b64decode(authorization.replace("Basic ", "")).decode("utf-8").split(":"))
    except ValueError:
        return ()


def _secret_key_from_basic_auth(authorization: str) -> str:
    fields: Final = _basic_auth_fields(authorization)
    if len(fields) < 2:
        raise ProxyException(
            message="Authentication Error, expected Basic credentials of base64(langfuse_public_key:litellm_api_key)",
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )
    return fields[1]


@router.api_route(
    "/langfuse/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Langfuse Pass-through", "pass-through"],
)
async def langfuse_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
):
    """
    Call Langfuse via LiteLLM proxy. Works with Langfuse SDK.

    [Docs](https://docs.litellm.ai/docs/pass_through/langfuse)
    """
    from litellm.proxy.proxy_server import proxy_config

    ## CHECK FOR LITELLM API KEY IN THE QUERY PARAMS - ?..key=LITELLM_API_KEY
    api_key: Final = _secret_key_from_basic_auth(request.headers.get("Authorization") or "")

    user_api_key_dict: Final = await user_api_key_auth(request=request, api_key=f"Bearer {api_key}")

    resolved_settings: Final = resolve_dynamic_logging_metadata(
        user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
    )
    if isinstance(resolved_settings, IgnoredTeamCallbackSettings) and not _has_langfuse_keys(
        resolved_settings.fallback
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "The team's callback settings are invalid, so its Langfuse credentials cannot be used"},
        )
    callback_settings_obj: Final = (
        resolved_settings.fallback if isinstance(resolved_settings, IgnoredTeamCallbackSettings) else resolved_settings
    )

    dynamic_langfuse_public_key: str | None = None
    dynamic_langfuse_secret_key: str | None = None
    dynamic_langfuse_host: str | None = None
    if callback_settings_obj is not None and callback_settings_obj.callback_vars is not None:
        for k, v in callback_settings_obj.callback_vars.items():
            if k == "langfuse_public_key":
                dynamic_langfuse_public_key = v
            elif k == "langfuse_secret_key":
                dynamic_langfuse_secret_key = v
            elif k == "langfuse_host":
                dynamic_langfuse_host = v

    dynamic_host_supplied: Final = dynamic_langfuse_host is not None
    base_target_url: Final[str] = (
        dynamic_langfuse_host or os.getenv("LANGFUSE_HOST", _DEFAULT_LANGFUSE_HOST) or _DEFAULT_LANGFUSE_HOST
    )
    langfuse_public_key, langfuse_secret_key = _get_langfuse_proxy_credentials(
        dynamic_host_supplied=dynamic_host_supplied,
        dynamic_langfuse_public_key=dynamic_langfuse_public_key,
        dynamic_langfuse_secret_key=dynamic_langfuse_secret_key,
    )
    target_url, target_headers = _build_langfuse_proxy_target(
        endpoint=endpoint,
        base_target_url=base_target_url,
        dynamic_host_supplied=dynamic_host_supplied,
    )

    langfuse_combined_key: Final = "Basic " + b64encode(f"{langfuse_public_key}:{langfuse_secret_key}".encode()).decode(
        "ascii"
    )
    target_headers["Authorization"] = langfuse_combined_key

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=target_url,
        custom_headers=target_headers,
        query_params=dict(request.query_params),
        validate_redirects=dynamic_host_supplied,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


mark_provider_pass_through(router)
