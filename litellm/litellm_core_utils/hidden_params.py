from collections.abc import Iterator, Mapping, MutableMapping
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Final, Protocol, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, create_model

from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.types.llms.base import HiddenParams

_HIDDEN_PARAMS_ATTR: Final = "_hidden_params"
HIDDEN_PARAMS_ATTR: Final = _HIDDEN_PARAMS_ATTR


class _SupportsItemAssignment(Protocol):
    def __setitem__(self, key: str, value: object) -> None: ...


class HiddenParamsModelView(MutableMapping[str, object]):
    def __init__(self, hidden_params: HiddenParams) -> None:
        self._hidden_params = hidden_params

    def __getitem__(self, key: str) -> object:
        fields: Final = self._keys()
        if key not in fields:
            raise KeyError(key)
        try:
            return cast(object, getattr(self._hidden_params, key))
        except AttributeError as error:
            raise KeyError(key) from error

    def __setitem__(self, key: str, value: object) -> None:
        setattr(self._hidden_params, key, value)

    def __delitem__(self, key: str) -> None:
        fields: Final = self._keys()
        if key not in fields:
            raise KeyError(key)
        try:
            delattr(self._hidden_params, key)
        except AttributeError as error:
            raise KeyError(key) from error
        self._hidden_params.model_fields_set.discard(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys())

    def __len__(self) -> int:
        return len(self._keys())

    def _keys(self) -> frozenset[str]:
        return frozenset(self._hidden_params.model_fields_set) | frozenset(self._hidden_params.model_extra or {})


def stored_attribute(obj: object, name: str) -> object:
    if not isinstance(obj, BaseModel):
        return getattr(obj, name, None)
    values: Final[Mapping[str, object]] = MappingProxyType[str, object](vars(obj))
    if name in values:
        return values[name]
    extras: Final[Mapping[str, object]] = obj.__pydantic_extra__ or {}
    return extras.get(name)


@cache
def _assigned_extras_join_fields_set() -> bool:
    probe: Final = create_model("_ExtraAssignmentProbe", __config__=ConfigDict(extra="allow"))()
    setattr(probe, "assigned", None)
    return "assigned" in probe.model_fields_set


@lru_cache(maxsize=1024)
def _writes_plain_extra(model_class: type[BaseModel], name: str) -> bool:
    config: Final = model_class.model_config
    return (
        model_class.__setattr__ is BaseModel.__setattr__
        and config.get("extra") == "allow"
        and not config.get("frozen")
        and not config.get("validate_assignment")
        and not name.startswith("_")
        and name not in model_class.__pydantic_fields__
        and name not in model_class.__class_vars__
        and not hasattr(model_class, name)
        and _assigned_extras_join_fields_set()
    )


def set_extra_attribute(model: BaseModel, name: str, value: object) -> None:
    extras: Final = model.__pydantic_extra__
    if extras is None or not _writes_plain_extra(type(model), name):
        setattr(model, name, value)
        return
    extras[name] = value
    model.__pydantic_fields_set__.add(name)


def _get_hidden_params_storage(obj: object) -> object | None:
    if isinstance(obj, dict):
        return obj.get(_HIDDEN_PARAMS_ATTR)
    if isinstance(obj, BaseModel) and _HIDDEN_PARAMS_ATTR in type(obj).__private_attributes__:
        return getattr(obj, _HIDDEN_PARAMS_ATTR, None)
    return stored_attribute(obj, _HIDDEN_PARAMS_ATTR)


def get_hidden_params_storage(obj: object) -> dict[str, object] | HiddenParams | None:
    hidden_params: Final[object | None] = _get_hidden_params_storage(obj)
    if isinstance(hidden_params, dict):
        return cast(  # cast-ok: runtime dict validation preserves dynamically typed legacy storage
            dict[str, object], hidden_params
        )
    if isinstance(hidden_params, HiddenParams):
        return hidden_params
    return None


def _as_hidden_params_mapping(hidden_params: object | None) -> MutableMapping[str, object] | None:
    if isinstance(hidden_params, dict):
        return cast(  # cast-ok: runtime dict validation preserves dynamically typed legacy storage
            dict[str, object], hidden_params
        )
    if isinstance(hidden_params, HiddenParams):
        return HiddenParamsModelView(hidden_params)
    return None


def get_hidden_params(obj: object) -> MutableMapping[str, object] | None:
    hidden_params: Final[object | None] = _get_hidden_params_storage(obj)
    return _as_hidden_params_mapping(hidden_params)


_HIDDEN_FIELD_NAMES: Final = TypeAdapter(tuple[str, ...])


def hidden_field_names(obj: object, param: str) -> frozenset[str]:
    names: Final = (get_hidden_params(obj) or {}).get(param)
    return frozenset(_HIDDEN_FIELD_NAMES.validate_python(names)) if names is not None else frozenset()


_PROVIDER_HEADERS: Final = TypeAdapter(Mapping[str, object])
_FIREWORKS_ROUTER_HEADER_PREFIX: Final = "llm_provider-x-firerouter-"


def fireworks_provider_headers(obj: object) -> Mapping[str, object]:
    """The FireRouter response headers a translated route keeps from the response it was translated from."""
    headers: Final = (get_hidden_params(obj) or {}).get("additional_headers")
    if not isinstance(headers, Mapping):
        return {}
    return {
        name: value
        for name, value in _PROVIDER_HEADERS.validate_python(headers).items()
        if name.startswith(_FIREWORKS_ROUTER_HEADER_PREFIX)
    }


def fireworks_provider_headers_hidden_params(obj: object) -> Mapping[str, object]:
    headers: Final = fireworks_provider_headers(obj)
    return {"additional_headers": headers} if headers else {}


class PricedAtStreamEnd:
    """A translated stream whose cost and callback time are only known once it has been read."""


class RouterWrappedStream:
    """A translated stream the Router hands back inside ``HiddenParamsAsyncIteratorWrapper``, sharing its hidden params."""


def recorded_model_prefix(obj: object) -> str | None:
    prefix: Final = (get_hidden_params(obj) or {}).get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM)
    return prefix if isinstance(prefix, str) else None


def served_from_cache(obj: object) -> bool:
    hidden_params: Final = get_hidden_params(obj)
    return hidden_params is not None and hidden_params.get("cache_hit") is True


def set_hidden_params(obj: object, hidden_params: dict[str, object] | HiddenParams) -> None:
    if isinstance(obj, dict):
        obj[_HIDDEN_PARAMS_ATTR] = hidden_params
    else:
        setattr(obj, _HIDDEN_PARAMS_ATTR, hidden_params)


def set_hidden_param(obj: object, key: str, value: object) -> None:
    hidden_params: Final[object | None] = _get_hidden_params_storage(obj)
    if hidden_params is None:
        set_hidden_params(obj, {key: value})
        return
    if isinstance(hidden_params, dict):
        cast(  # cast-ok: runtime dict validation preserves dynamically typed legacy storage
            dict[str, object], hidden_params
        )[key] = value
        return
    if hasattr(hidden_params, "__setitem__"):
        cast(  # cast-ok: hasattr validates the legacy storage assignment protocol
            _SupportsItemAssignment, hidden_params
        )[key] = value
        return
    raise TypeError(f"unsupported hidden params storage: {type(hidden_params).__name__}")


def get_or_create_hidden_params(obj: object) -> MutableMapping[str, object]:
    hidden_params: Final[object | None] = _get_hidden_params_storage(obj)
    if hidden_params is None:
        created_hidden_params: Final[dict[str, object]] = {}
        set_hidden_params(obj, created_hidden_params)
        return created_hidden_params
    hidden_params_mapping: Final[MutableMapping[str, object] | None] = _as_hidden_params_mapping(hidden_params)
    if hidden_params_mapping is not None:
        return hidden_params_mapping
    raise TypeError(f"unsupported hidden params storage: {type(hidden_params).__name__}")
