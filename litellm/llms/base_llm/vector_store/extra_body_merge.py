from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_str_mapping


@dataclass(frozen=True, slots=True)
class NestedKeys:
    rules: Mapping[str, "ExtraBodyRule"]


@dataclass(frozen=True, slots=True)
class CombinedValues:
    combine: Callable[[object, object], object]


ExtraBodyRule: TypeAlias = NestedKeys | CombinedValues

_NO_RULES: Final[Mapping[str, ExtraBodyRule]] = MappingProxyType({})


def _spelling(key: str) -> str:
    return key.replace("_", "").lower()


def _merged_value(registered: object, requested: object, rule: ExtraBodyRule | None) -> object:
    if registered is None:
        return requested
    match rule:
        case CombinedValues(combine=combine):
            return combine(registered, requested)
        case NestedKeys(rules=rules):
            registered_keys: Final = as_str_mapping(registered)
            requested_keys: Final = as_str_mapping(requested)
            if registered_keys is not None and requested_keys is not None:
                return merged_extra_body(registered_keys, requested_keys, rules)
        case None:
            pass
        case _:
            assert_never(rule)
    return registered


def merged_extra_body(
    registered: Mapping[str, object],
    requested: Mapping[str, object],
    rules: Mapping[str, ExtraBodyRule] = _NO_RULES,
) -> Mapping[str, object]:
    registered_keys: Final = {_spelling(key): key for key in registered}
    added: Final = {key: value for key, value in requested.items() if _spelling(key) not in registered_keys}
    shared: Final = tuple(
        (registered_keys[_spelling(key)], value)
        for key, value in requested.items()
        if _spelling(key) in registered_keys
    )
    return {
        **added,
        **registered,
        **{key: _merged_value(registered[key], value, rules.get(key)) for key, value in shared},
    }
