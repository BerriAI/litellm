"""
Contains utils used by OpenAI compatible endpoints
"""

import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import partial, reduce
from itertools import chain
from typing import Final, TypeAlias

from fastapi import Request

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)

SENSITIVE_DATA_MASKER: Final = SensitiveDataMasker(extra_sensitive_patterns=frozenset({"apikey"}))
_HEADER_MASKER: Final = SensitiveDataMasker(
    extra_sensitive_patterns=frozenset({"apikey", "signature", "pass"}),
    split_camel_case=True,
    sensitive_suffixes=frozenset(
        {
            "apikey",
            "token",
            "secret",
            "secretkey",
            "accesskey",
            "passwd",
            "password",
            "credential",
            "credentials",
            "cookie",
        }
    ),
)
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
_MASKED_CONTAINER_TYPES: Final = frozenset((dict, list))
_CLASSIFIER_CONNECTION_CONFIGS: Final = frozenset({"opensource_classifier_config", "jev_classifier_config"})
_NOTHING: Final = object()
_MASK_SHAPE: Final = re.compile(r"\*{2,}|.{4}\*{3,}.{4}", re.DOTALL)


def _masked_header_param(value: object, masked: object, excluded_keys: AbstractSet[str]) -> object:
    if isinstance(value, str):
        return SENSITIVE_DATA_MASKER.mask_value(value)
    headers: Final = as_str_mapping(value)
    if headers is None:
        return masked
    return _HEADER_MASKER.mask_dict(dict(headers), depth=1, excluded_keys=set(excluded_keys))


def _fields_with_header_params_masked(
    original: Mapping[str, object], masked: Mapping[str, object], excluded_keys: AbstractSet[str], depth: int
) -> Mapping[str, object]:
    return {
        name: (
            _masked_header_param(original[name], value, excluded_keys)
            if name in _HEADER_PARAMS
            else (
                _with_header_params_masked(original[name], value, excluded_keys, depth + 1)
                if type(value) in _MASKED_CONTAINER_TYPES
                else value
            )
        )
        for name, value in masked.items()
    }


def _with_header_params_masked(original: object, masked: object, excluded_keys: AbstractSet[str], depth: int) -> object:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return masked
    original_fields: Final = as_str_mapping(original)
    masked_fields: Final = as_str_mapping(masked)
    if original_fields is not None and masked_fields is not None:
        return _fields_with_header_params_masked(original_fields, masked_fields, excluded_keys, depth)
    original_items: Final = as_object_list(original)
    masked_items: Final = as_object_list(masked)
    if original_items is None or masked_items is None or len(original_items) != len(masked_items):
        return masked
    return [
        _with_header_params_masked(original_item, masked_item, excluded_keys, depth + 1)
        for original_item, masked_item in zip(original_items, masked_items)
    ]


def masked_litellm_params(
    litellm_params: Mapping[str, object], excluded_keys: AbstractSet[str] = frozenset()
) -> Mapping[str, object]:
    kept: Final = {name: value for name, value in litellm_params.items() if name not in _REMOVED_LITELLM_PARAMS}
    excluded: Final = excluded_keys | _RATE_LIMIT_CONFIG_KEYS
    masked: Final = as_str_mapping(SENSITIVE_DATA_MASKER.mask_dict(kept, excluded_keys=set(excluded))) or {}
    return _fields_with_header_params_masked(kept, masked, excluded, 0)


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


def _matching_key(key: str, fields: Mapping[str, object], ignore_case: bool) -> str:
    if key in fields or not ignore_case:
        return key
    return next((name for name in fields if name.lower() == key.lower()), key)


def _field(tree: object, key: str, ignore_case: bool) -> object:
    fields: Final = as_str_mapping(tree)
    if fields is None:
        return _NOTHING
    return fields.get(_matching_key(key, fields, ignore_case), _NOTHING)


def _item(items: Sequence[object], index: int) -> object:
    return items[index] if index < len(items) else _NOTHING


def _masked_leaf_echoes(sent: object, stored: object, shown: object, depth: int) -> tuple[bool, ...]:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return ()
    stored_fields: Final = as_str_mapping(stored)
    shown_fields: Final = as_str_mapping(shown)
    if stored_fields is not None and shown_fields is not None:
        return tuple(
            chain.from_iterable(
                _masked_leaf_echoes(_field(sent, key, False), stored_fields.get(key, _NOTHING), value, depth + 1)
                for key, value in shown_fields.items()
            )
        )
    stored_items: Final = as_object_list(stored)
    shown_items: Final = as_object_list(shown)
    if stored_items is not None and shown_items is not None:
        sent_items: Final = as_object_list(sent) or ()
        return tuple(
            chain.from_iterable(
                _masked_leaf_echoes(_item(sent_items, index), stored_item, shown_item, depth + 1)
                for index, (stored_item, shown_item) in enumerate(zip(stored_items, shown_items))
            )
        )
    return (sent == shown,) if shown != stored else ()


@dataclass(frozen=True, slots=True)
class _SavedValue:
    stored: object
    shown: object
    served: object
    served_shown: object

    def echoed_by(self, sent: object) -> bool:
        served_view_masked: Final = self.served_shown != self.served
        return (
            self.stored is not _NOTHING
            and sent != self.stored
            and (sent == self.shown or (served_view_masked and sent == self.served_shown))
        )

    def field(self, key: str, ignore_case: bool) -> "_SavedValue":
        return _SavedValue(
            _field(self.stored, key, ignore_case),
            _field(self.shown, key, ignore_case),
            _field(self.served, key, ignore_case),
            _field(self.served_shown, key, ignore_case),
        )

    def items(self) -> tuple["_SavedValue", ...]:
        stored_items: Final = as_object_list(self.stored) or ()
        shown_items: Final = as_object_list(self.shown) or ()
        served_items: Final = as_object_list(self.served) or ()
        served_shown_items: Final = as_object_list(self.served_shown) or ()
        served_aligned: Final = len(served_items) == len(served_shown_items) == len(stored_items)
        return tuple(
            _SavedValue(
                stored_item,
                shown_item,
                served_items[index] if served_aligned else _NOTHING,
                served_shown_items[index] if served_aligned else _NOTHING,
            )
            for index, (stored_item, shown_item) in enumerate(zip(stored_items, shown_items))
        )

    def masked_leaves_echoed_by(self, sent: object, depth: int) -> bool:
        echoes: Final = _masked_leaf_echoes(sent, self.stored, self.shown, depth)
        return bool(echoes) and all(echoes)


@dataclass(frozen=True, slots=True)
class _EchoOf:
    saved: _SavedValue


@dataclass(frozen=True, slots=True)
class _EditOf:
    saved: _SavedValue


_Counterpart: TypeAlias = _EchoOf | _EditOf | None


@dataclass(frozen=True, slots=True)
class _ItemMatches:
    counterparts: tuple[_Counterpart, ...] = ()
    used: frozenset[int] = frozenset()


def _first_unused(
    saved_items: Sequence[_SavedValue], used: frozenset[int], matches: Callable[[_SavedValue], bool]
) -> int | None:
    return next(
        (position for position, saved in enumerate(saved_items) if position not in used and matches(saved)), None
    )


def _with_echo_match(saved_items: Sequence[_SavedValue], matches: _ItemMatches, item: object) -> _ItemMatches:
    index: Final = _first_unused(saved_items, matches.used, lambda saved: item == saved.shown)
    if index is None:
        return _ItemMatches((*matches.counterparts, None), matches.used)
    return _ItemMatches((*matches.counterparts, _EchoOf(saved_items[index])), matches.used | frozenset((index,)))


def _with_edit_match(
    saved_items: Sequence[_SavedValue], depth: int, matches: _ItemMatches, sent: tuple[object, _Counterpart]
) -> _ItemMatches:
    item, echo = sent
    index: Final = (
        None
        if echo is not None
        else _first_unused(saved_items, matches.used, lambda saved: saved.masked_leaves_echoed_by(item, depth))
    )
    if index is None:
        return _ItemMatches((*matches.counterparts, echo), matches.used)
    return _ItemMatches((*matches.counterparts, _EditOf(saved_items[index])), matches.used | frozenset((index,)))


def _counterparts(
    sent_items: Sequence[object], saved_items: Sequence[_SavedValue], depth: int
) -> tuple[_Counterpart, ...]:
    echoes: Final = reduce(partial(_with_echo_match, saved_items), sent_items, _ItemMatches())
    if len(sent_items) == len(saved_items):
        return tuple(echo or _EditOf(saved) for echo, saved in zip(echoes.counterparts, saved_items))
    return reduce(
        partial(_with_edit_match, saved_items, depth),
        zip(sent_items, echoes.counterparts),
        _ItemMatches(used=echoes.used),
    ).counterparts


def _restored_item(item: object, counterpart: _Counterpart, depth: int) -> object:
    match counterpart:
        case _EchoOf(saved=saved):
            return saved.stored
        case _EditOf(saved=saved):
            return _stored_where_masked_view_sent(item, saved, depth)
        case None:
            return item


def _restored_items(sent_items: Sequence[object], saved_items: Sequence[_SavedValue], depth: int) -> Sequence[object]:
    return [
        _restored_item(item, counterpart, depth)
        for item, counterpart in zip(sent_items, _counterparts(sent_items, saved_items, depth))
    ]


def _stored_where_masked_view_sent(
    sent: object, saved: _SavedValue, depth: int = 0, header_names: bool = False
) -> object:
    within_depth: Final = depth < DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
    sent_fields: Final = as_str_mapping(sent)
    if within_depth and sent_fields is not None and as_str_mapping(saved.stored) is not None:
        return {
            key: _stored_where_masked_view_sent(
                value, saved.field(key, header_names), depth + 1, header_names=key in _HEADER_PARAMS
            )
            for key, value in sent_fields.items()
        }
    sent_items: Final = as_object_list(sent)
    if within_depth and sent_items is not None:
        return _restored_items(sent_items, saved.items(), depth + 1)
    return saved.stored if saved.echoed_by(sent) else sent


def _without_echoed_fields(sent: object, saved: _SavedValue) -> object:
    fields: Final = as_str_mapping(sent)
    if fields is None:
        return sent
    return {key: value for key, value in fields.items() if not saved.field(key, False).echoed_by(value)}


def _without_echoed_classifier_connection(config: Mapping[str, object], saved: _SavedValue) -> Mapping[str, object]:
    return {
        key: _without_echoed_fields(value, saved.field(key, False)) if key in _CLASSIFIER_CONNECTION_CONFIGS else value
        for key, value in config.items()
    }


def _restored_param(name: str, sent: object, saved: _SavedValue) -> object:
    router_config: Final = as_str_mapping(sent) if name == "complexity_router_config" else None
    if router_config is None:
        return _stored_where_masked_view_sent(sent, saved, header_names=name in _HEADER_PARAMS)
    return _stored_where_masked_view_sent(_without_echoed_classifier_connection(router_config, saved), saved)


@dataclass(frozen=True, slots=True)
class MaskedValuesSent:
    paths: tuple[str, ...]


def _looks_masked(value: object) -> bool:
    return isinstance(value, str) and _MASK_SHAPE.fullmatch(value) is not None


def _masked_value_paths(sent: object, stored: object, path: str, depth: int, header_names: bool) -> tuple[str, ...]:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return ()
    sent_fields: Final = as_str_mapping(sent)
    if sent_fields is not None:
        return tuple(
            chain.from_iterable(
                _masked_value_paths(
                    value, _field(stored, key, header_names), f"{path}.{key}", depth + 1, key in _HEADER_PARAMS
                )
                for key, value in sent_fields.items()
            )
        )
    sent_items: Final = as_object_list(sent)
    if sent_items is not None:
        stored_items: Final = as_object_list(stored) or ()
        return tuple(
            chain.from_iterable(
                _masked_value_paths(item, _item(stored_items, index), f"{path}[{index}]", depth + 1, False)
                for index, item in enumerate(sent_items)
            )
        )
    return (path,) if _looks_masked(sent) and sent != stored else ()


def litellm_params_with_stored_secrets(
    sent: Mapping[str, object], stored: Mapping[str, object], served: Mapping[str, object]
) -> Mapping[str, object] | MaskedValuesSent:
    saved: Final = _SavedValue(
        stored,
        masked_litellm_params(stored, MODEL_INFO_EXCLUDED_KEYS),
        served,
        masked_litellm_params(served, MODEL_INFO_EXCLUDED_KEYS),
    )
    restored: Final = {name: _restored_param(name, value, saved.field(name, False)) for name, value in sent.items()}
    masked_paths: Final = tuple(
        chain.from_iterable(
            _masked_value_paths(value, stored.get(name, _NOTHING), f"litellm_params.{name}", 0, name in _HEADER_PARAMS)
            for name, value in restored.items()
        )
    )
    return MaskedValuesSent(masked_paths) if masked_paths else restored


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
