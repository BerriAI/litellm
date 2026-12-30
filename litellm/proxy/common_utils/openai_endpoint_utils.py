"""
Contains utils used by OpenAI compatible endpoints
"""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Final

from fastapi import Request

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)

SENSITIVE_DATA_MASKER: Final = SensitiveDataMasker(extra_sensitive_patterns=frozenset({"apikey"}))
MODEL_INFO_EXCLUDED_KEYS: Final = frozenset({"litellm_credential_name"})
_REMOVED_LITELLM_PARAMS: Final = frozenset(
    {
        "api_key",
        "client_secret",
        "vertex_credentials",
        "vertex_ai_credentials",
        "aws_access_key_id",
        "aws_secret_access_key",
    }
)
_RATE_LIMIT_CONFIG_KEYS: Final = frozenset({"default_api_key_tpm_limit", "default_api_key_rpm_limit"})
_HEADER_PARAMS: Final = frozenset({"extra_headers", "headers"})
_NOTHING: Final = object()


def masked_litellm_params(
    litellm_params: Mapping[str, object], excluded_keys: AbstractSet[str] = frozenset()
) -> dict[str, object]:
    kept: Final = {name: value for name, value in litellm_params.items() if name not in _REMOVED_LITELLM_PARAMS}
    masked: Final = (
        as_str_mapping(
            SENSITIVE_DATA_MASKER.mask_dict(kept, excluded_keys=set(excluded_keys | _RATE_LIMIT_CONFIG_KEYS))
        )
        or {}
    )
    return {
        name: SENSITIVE_DATA_MASKER.mask_value(value) if name in _HEADER_PARAMS and isinstance(value, str) else value
        for name, value in masked.items()
    }


def remove_sensitive_info_from_deployment(
    deployment_dict: Mapping[str, object],
    excluded_keys: set[str] | None = None,
) -> dict[str, object]:
    """
    Removes sensitive information from a deployment dictionary.

    Args:
        deployment_dict (dict): The deployment dictionary to remove sensitive information from.
        excluded_keys (Optional[Set[str]]): Set of keys that should not be masked (exact match).

    Returns:
        dict: A copy of the deployment dictionary with sensitive information removed.
    """
    return {
        **deployment_dict,
        "litellm_params": masked_litellm_params(
            as_str_mapping(deployment_dict["litellm_params"]) or {}, excluded_keys or frozenset()
        ),
    }


def _stored_where_masked_view_sent(sent: object, stored: object, shown: object, depth: int = 0) -> object:
    if sent == shown and shown != stored:
        return stored
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return sent
    sent_fields: Final = as_str_mapping(sent)
    stored_fields: Final = as_str_mapping(stored)
    shown_fields: Final = as_str_mapping(shown)
    if sent_fields is not None and stored_fields is not None and shown_fields is not None:
        return {
            key: _stored_where_masked_view_sent(
                value, stored_fields.get(key, _NOTHING), shown_fields.get(key, _NOTHING), depth + 1
            )
            for key, value in sent_fields.items()
        }
    sent_items: Final = as_object_list(sent) or ()
    stored_items: Final = as_object_list(stored) or ()
    shown_items: Final = as_object_list(shown) or ()
    if not sent_items or not len(sent_items) == len(stored_items) == len(shown_items):
        return sent
    return [
        _stored_where_masked_view_sent(item, stored_item, shown_item, depth + 1)
        for item, stored_item, shown_item in zip(sent_items, stored_items, shown_items)
    ]


def litellm_params_with_stored_secrets(
    sent: Mapping[str, object], stored: Mapping[str, object]
) -> Mapping[str, object]:
    shown: Final = masked_litellm_params(stored, MODEL_INFO_EXCLUDED_KEYS)
    return {
        name: _stored_where_masked_view_sent(value, stored.get(name, _NOTHING), shown.get(name, _NOTHING))
        for name, value in sent.items()
    }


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
