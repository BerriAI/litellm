"""
Contains utils used by OpenAI compatible endpoints
"""

from typing import Final
from urllib.parse import urlsplit, urlunsplit

from fastapi import Request

from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)

SENSITIVE_DATA_MASKER: Final = SensitiveDataMasker()


def strip_url_userinfo(url: str) -> str:
    """Drop the ``user:password@`` part of a URL so proxy credentials never leave the server."""
    parts: Final = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def remove_sensitive_info_from_deployment(
    deployment_dict: dict,
    excluded_keys: set[str] | None = None,
) -> dict[str, object]:
    """
    Removes sensitive information from a deployment dictionary.

    Args:
        deployment_dict (dict): The deployment dictionary to remove sensitive information from.
        excluded_keys (Optional[Set[str]]): Set of keys that should not be masked (exact match).

    Returns:
        dict: The modified deployment dictionary with sensitive information removed.
    """
    deployment_dict["litellm_params"].pop("api_key", None)
    deployment_dict["litellm_params"].pop("client_secret", None)
    deployment_dict["litellm_params"].pop("vertex_credentials", None)
    deployment_dict["litellm_params"].pop("vertex_ai_credentials", None)
    deployment_dict["litellm_params"].pop("aws_access_key_id", None)
    deployment_dict["litellm_params"].pop("aws_secret_access_key", None)
    litellm_params: Final = deployment_dict["litellm_params"]
    outbound_proxy: Final = litellm_params.get("outbound_proxy")
    shareable_params: Final = (
        {**litellm_params, "outbound_proxy": strip_url_userinfo(outbound_proxy)}
        if isinstance(outbound_proxy, str)
        else litellm_params
    )

    # Rate-limit config fields must never be masked — they are integers, not credentials.
    # The field names contain "key" which matches the masker's sensitive pattern, so we
    # explicitly exclude them here rather than widening the global non_sensitive_overrides.
    _rate_limit_config_keys: Final = {
        "default_api_key_tpm_limit",
        "default_api_key_rpm_limit",
    }
    _excluded: Final = (excluded_keys or set()) | _rate_limit_config_keys

    deployment_dict["litellm_params"] = SENSITIVE_DATA_MASKER.mask_dict(shareable_params, excluded_keys=_excluded)

    return deployment_dict


async def get_custom_llm_provider_from_request_body(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request body

    Safely reads the request body
    """
    request_body: Final[dict] = await read_request_body(request=request) or {}
    if "custom_llm_provider" in request_body:
        return request_body["custom_llm_provider"]
    return None


def get_custom_llm_provider_from_request_query(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request query parameters

    Safely reads the request query parameters
    """
    if "custom_llm_provider" in request.query_params:
        return request.query_params["custom_llm_provider"]
    return None


def get_custom_llm_provider_from_request_headers(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request header `custom-llm-provider`
    """
    if "custom-llm-provider" in request.headers:
        return request.headers["custom-llm-provider"]
    return None
