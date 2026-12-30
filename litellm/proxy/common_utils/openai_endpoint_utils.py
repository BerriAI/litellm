"""
Contains utils used by OpenAI compatible endpoints
"""

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import partial, reduce
from types import MappingProxyType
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
_HEADER_MASKER: Final = SensitiveDataMasker(extra_sensitive_patterns=frozenset({"apikey"}), split_camel_case=True)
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


def _masked_header_param(value: object, masked: object, excluded_keys: AbstractSet[str]) -> object:
    if isinstance(value, str):
        return SENSITIVE_DATA_MASKER.mask_value(value)
    headers: Final = as_str_mapping(value)
    if headers is None:
        return masked
    return _HEADER_MASKER.mask_dict(dict(headers), depth=1, excluded_keys=set(excluded_keys))


def masked_litellm_params(
    litellm_params: Mapping[str, object], excluded_keys: AbstractSet[str] = frozenset()
) -> dict[str, object]:
    kept: Final = {name: value for name, value in litellm_params.items() if name not in _REMOVED_LITELLM_PARAMS}
    excluded: Final = excluded_keys | _RATE_LIMIT_CONFIG_KEYS
    masked: Final = as_str_mapping(SENSITIVE_DATA_MASKER.mask_dict(kept, excluded_keys=set(excluded))) or {}
    return {
        name: _masked_header_param(kept[name], value, excluded) if name in _HEADER_PARAMS else value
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


@dataclass(frozen=True, slots=True)
class _RestoredItems:
    items: tuple[object, ...] = ()
    used: frozenset[int] = frozenset()


def _with_echoed_item_restored(
    stored_items: Sequence[object], shown_items: Sequence[object], restored: _RestoredItems, item: object
) -> _RestoredItems:
    match: Final = next(
        (
            index
            for index, shown_item in enumerate(shown_items)
            if index not in restored.used and item == shown_item and shown_item != stored_items[index]
        ),
        None,
    )
    if match is None:
        return _RestoredItems((*restored.items, item), restored.used)
    return _RestoredItems((*restored.items, stored_items[match]), restored.used | frozenset((match,)))


def _matching_key(key: str, fields: Mapping[str, object], ignore_case: bool) -> str:
    if key in fields or not ignore_case:
        return key
    return next((name for name in fields if name.lower() == key.lower()), key)


def _stored_where_masked_view_sent(
    sent: object,
    stored: object,
    shown: object,
    served_shown: object,
    depth: int = 0,
    header_names: bool = False,
) -> object:
    if stored is not _NOTHING and sent != stored and sent in (shown, served_shown):
        return stored
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return sent
    sent_fields: Final = as_str_mapping(sent)
    stored_fields: Final = as_str_mapping(stored)
    shown_fields: Final = as_str_mapping(shown)
    if sent_fields is not None and stored_fields is not None and shown_fields is not None:
        served_fields: Final = as_str_mapping(served_shown) or {}
        stored_keys: Final = MappingProxyType(
            {key: _matching_key(key, stored_fields, header_names) for key in sent_fields}
        )
        return {
            key: _stored_where_masked_view_sent(
                value,
                stored_fields.get(stored_keys[key], _NOTHING),
                shown_fields.get(stored_keys[key], _NOTHING),
                served_fields.get(stored_keys[key], _NOTHING),
                depth + 1,
            )
            for key, value in sent_fields.items()
        }
    sent_items: Final = as_object_list(sent) or ()
    stored_items: Final = as_object_list(stored) or ()
    shown_items: Final = as_object_list(shown) or ()
    if not sent_items or len(stored_items) != len(shown_items):
        return sent
    if len(sent_items) != len(stored_items):
        return list(
            reduce(partial(_with_echoed_item_restored, stored_items, shown_items), sent_items, _RestoredItems()).items
        )
    served_items: Final = as_object_list(served_shown) or ()
    served_at: Final = served_items if len(served_items) == len(stored_items) else (_NOTHING,) * len(stored_items)
    return [
        _stored_where_masked_view_sent(item, stored_item, shown_item, served_item, depth + 1)
        for item, stored_item, shown_item, served_item in zip(sent_items, stored_items, shown_items, served_at)
    ]


def litellm_params_with_stored_secrets(
    sent: Mapping[str, object], stored: Mapping[str, object], served: Mapping[str, object]
) -> Mapping[str, object]:
    shown: Final = masked_litellm_params(stored, MODEL_INFO_EXCLUDED_KEYS)
    served_shown: Final = masked_litellm_params(served, MODEL_INFO_EXCLUDED_KEYS)
    return {
        name: _stored_where_masked_view_sent(
            value,
            stored.get(name, _NOTHING),
            shown.get(name, _NOTHING),
            served_shown.get(name, _NOTHING),
            header_names=name in _HEADER_PARAMS,
        )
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
