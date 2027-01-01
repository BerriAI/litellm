"""Put stored secrets back where a model update sends the masked values that the model info endpoints show."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.common_utils.openai_endpoint_utils import SENSITIVE_DATA_MASKER
from litellm.secret_managers.main import get_secret

_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class MaskedSecretWithoutStoredValue:
    param: str


def _is_masked(value: str) -> bool:
    return len(value) > 1 and SENSITIVE_DATA_MASKER.mask_value(value) == value


def _shown_as(stored: object, sent: str) -> bool:
    if stored is None:
        return False
    if SENSITIVE_DATA_MASKER.mask_value(str(stored)) == sent:
        return True
    if not isinstance(stored, str) or not stored.startswith("os.environ/") or not _is_masked(sent):
        return False
    resolved: Final = get_secret(stored)
    return resolved is not None and SENSITIVE_DATA_MASKER.mask_value(str(resolved)) == sent


def _restored(
    key: str, sent: object, stored: object, is_secret: bool, depth: int = 0
) -> object | MaskedSecretWithoutStoredValue:
    if sent == stored or depth >= DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER:
        return sent
    if isinstance(sent, str):
        if not is_secret:
            return sent
        if _shown_as(stored, sent):
            return stored
        return MaskedSecretWithoutStoredValue(key) if _is_masked(sent) else sent
    fields: Final = as_str_mapping(sent)
    if fields is not None:
        stored_fields: Final = as_str_mapping(stored) or _NO_FIELDS
        restored_fields: Final = {
            name: _restored(
                key, value, stored_fields.get(name), SENSITIVE_DATA_MASKER.is_sensitive_key(name), depth + 1
            )
            for name, value in fields.items()
        }
        return _first_refusal(restored_fields.values()) or restored_fields
    items: Final = as_object_list(sent)
    if items is None:
        return sent
    stored_items: Final = as_object_list(stored) or ()
    restored_items: Final = [
        _restored(key, item, stored_items[i] if i < len(stored_items) else None, is_secret, depth + 1)
        for i, item in enumerate(items)
    ]
    return _first_refusal(restored_items) or restored_items


def _first_refusal(values: Iterable[object]) -> MaskedSecretWithoutStoredValue | None:
    return next((value for value in values if isinstance(value, MaskedSecretWithoutStoredValue)), None)


def params_with_stored_secrets(
    sent: Mapping[str, object], stored: Mapping[str, object]
) -> Mapping[str, object] | MaskedSecretWithoutStoredValue:
    restored: Final = {
        name: _restored(name, value, stored.get(name), SENSITIVE_DATA_MASKER.is_sensitive_key(name))
        for name, value in sent.items()
    }
    return _first_refusal(restored.values()) or MappingProxyType(restored)
