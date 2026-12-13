"""Resolve the attributes of the modules in `LAZY_ATTRIBUTES` and `LAZY_MODULES` that are imported on first access."""

import importlib.util
import sys
from collections.abc import Callable, Mapping
from itertools import chain
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from ._lazy_imports_already_lazy import ALREADY_LAZY
from ._lazy_imports_registry import LAZY_ATTRIBUTES, LAZY_MODULES, LAZY_STAR_IMPORTS
from ._provider_install import import_provider_module

if TYPE_CHECKING:
    import httpx

    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


def get_default_encoding() -> "Tokenizer":
    from litellm.rust_bridge.tokenizer import get_encoding

    return get_encoding("cl100k_base")


_get_default_encoding = get_default_encoding


def _get_modified_max_tokens() -> "Callable[..., int | None]":
    from litellm.litellm_core_utils.token_counter import get_modified_max_tokens

    return get_modified_max_tokens


def get_token_counter_new() -> "Callable[..., int]":
    from litellm.litellm_core_utils.token_counter import token_counter

    return token_counter


_get_token_counter_new = get_token_counter_new


def get_messages_reach_token_count() -> "Callable[..., bool]":
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    return messages_reach_token_count


_get_messages_reach_token_count = get_messages_reach_token_count


def get_message_has_media() -> "Callable[[object], bool]":
    from litellm.litellm_core_utils.token_counter import message_has_media

    return message_has_media


_NOT_LOADED: Final = object()
_LAZY_ATTRIBUTE: Final = TypeAdapter(object)


def _cached(namespace: str, name: str) -> object:
    namespace_attributes: Final[Mapping[str, object]] = MappingProxyType(vars(importlib.import_module(namespace)))
    return namespace_attributes.get(name, _NOT_LOADED)


def _cache(namespace: str, name: str, value: object) -> object:
    setattr(importlib.import_module(namespace), name, value)
    return value


def _import(namespace: str, name: str, location: tuple[str, str]) -> object:
    cached: Final = _cached(namespace, name)
    if cached is not _NOT_LOADED:
        return cached
    module_path, attr_name = location
    module: Final[ModuleType] = import_provider_module(importlib.util.resolve_name(module_path, "litellm"))
    attribute: Final = _LAZY_ATTRIBUTE.validate_python(getattr(module, attr_name))
    return _cache(namespace, name, attribute)


def _instance_of(class_name: str) -> Callable[[], object]:
    def create() -> object:
        cls: Final = resolve_lazy_attribute("litellm", class_name)
        assert isinstance(cls, type)
        klass: Final[type[object]] = cls
        return klass()

    return create


def _submodule(module_path: str) -> Callable[[], object]:
    return lambda: import_provider_module(module_path)


def _request_timeout() -> "float | httpx.Timeout | None":
    import httpx

    timeout: Final = _cached("litellm", "request_timeout")
    return timeout if isinstance(timeout, (int, float, httpx.Timeout)) else None


def _module_level_aclient() -> object:
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client

    return get_async_httpx_client(
        llm_provider="litellm_module_level_client",
        params={"timeout": _request_timeout(), "client_alias": "module level aclient"},
    )


def _module_level_client() -> object:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    return HTTPHandler(timeout=_request_timeout())


def _provider_list() -> object:
    from litellm.types.utils import LlmProviders

    return list(LlmProviders)


_LITELLM_FACTORIES: Final[Mapping[str, Callable[[], object]]] = MappingProxyType(
    {
        "_key_management_settings": _instance_of("KeyManagementSettings"),
        "vertexAITextEmbeddingConfig": _instance_of("VertexAITextEmbeddingConfig"),
        "in_memory_llm_clients_cache": _instance_of("LLMClientCache"),
        "module_level_aclient": _module_level_aclient,
        "module_level_client": _module_level_client,
        "openaiOSeriesConfig": _instance_of("OpenAIOSeriesConfig"),
        "openAIGPTConfig": _instance_of("OpenAIGPTConfig"),
        "openAIGPTAudioConfig": _instance_of("OpenAIGPTAudioConfig"),
        "openAIGPT5Config": _instance_of("OpenAIGPT5Config"),
        "nvidiaNimConfig": _instance_of("NvidiaNimConfig"),
        "nvidiaNimEmbeddingConfig": _instance_of("NvidiaNimEmbeddingConfig"),
        "priority_reservation_settings": _instance_of("PriorityReservationSettings"),
        "logging_callback_manager": _instance_of("LoggingCallbackManager"),
        "provider_list": _provider_list,
        "proxy": _submodule("litellm.proxy"),
        "fine_tuning": _submodule("litellm.fine_tuning"),
        "guardrails": _submodule("litellm.guardrails"),
        "anthropic": _submodule("litellm.anthropic_interface"),
        "anthropic_interface": _submodule("litellm.anthropic_interface"),
        "messages": _submodule("litellm.messages"),
        # Importing `litellm.router` used to set these submodules as attributes of `litellm` as a side effect, so
        # they stay reachable as `litellm.router_utils` etc. after a bare `import litellm`
        "router": _submodule("litellm.router"),
        "router_api": _submodule("litellm.router_api"),
        "router_config": _submodule("litellm.router_config"),
        "router_core": _submodule("litellm.router_core"),
        "router_deprecated": _submodule("litellm.router_deprecated"),
        "router_host": _submodule("litellm.router_host"),
        "router_python_host": _submodule("litellm.router_python_host"),
        "router_rust": _submodule("litellm.router_rust"),
        "router_strategy": _submodule("litellm.router_strategy"),
        "router_utils": _submodule("litellm.router_utils"),
        "harness": _submodule("litellm.harness"),
        "_service_logger": _submodule("litellm._service_logger"),
    }
)


# Other hosts each module falls back to, cached on the host that owns the attribute. `litellm.utils` keeps resolving
# every `litellm` attribute, as it has since `litellm.utils.__getattr__` was added
_FALLBACK_HOSTS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"litellm": ("litellm.utils",), "litellm.utils": ("litellm",)}
)


def _star_import_source(module_name: str, name: str) -> str | None:
    return next((source for source in LAZY_STAR_IMPORTS.get(module_name, ()) if name in lazy_names(source)), None)


def _resolve_declared(module_name: str, name: str) -> object:
    """The name `module_name` declares itself, or raises AttributeError for one it only star imports or lacks."""
    hosts: Final = (module_name, *_FALLBACK_HOSTS.get(module_name, ()))
    for host in hosts:
        location = LAZY_ATTRIBUTES.get(host, {}).get(name)
        if location is not None:
            return _import(host, name, location)
    module_path: Final = LAZY_MODULES.get(module_name, {}).get(name)
    if module_path is not None:
        cached_module: Final = _cached(module_name, name)
        if cached_module is not _NOT_LOADED:
            return cached_module
        return _cache(module_name, name, import_provider_module(module_path))
    factory: Final = _LITELLM_FACTORIES.get(name) if module_name == "litellm" else None
    if factory is None:
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
    cached: Final = _cached("litellm", name)
    return cached if cached is not _NOT_LOADED else _cache("litellm", name, factory())


def _is_declared(module_name: str, name: str) -> bool:
    hosts: Final = (module_name, *_FALLBACK_HOSTS.get(module_name, ()))
    return name in LAZY_MODULES.get(module_name, {}) or any(name in LAZY_ATTRIBUTES.get(host, {}) for host in hosts)


def resolve_lazy_attribute(module_name: str, name: str) -> object:
    """Import, cache and return `name`, the way `module_name.__getattr__` would."""
    if _is_declared(module_name, name) or name.startswith("_"):
        return _resolve_declared(module_name, name)
    star_imported_from: Final = _star_import_source(module_name, name)
    if star_imported_from is None:
        return _resolve_declared(module_name, name)
    return _cache(module_name, name, _resolve_declared(star_imported_from, name))


def lazy_names(module_name: str) -> frozenset[str]:
    """Every name `module_name.__getattr__` resolves, for its `__dir__` and `__all__`."""
    factories: Final[frozenset[str]] = frozenset(_LITELLM_FACTORIES) if module_name == "litellm" else frozenset()
    hosts: Final = (module_name, *_FALLBACK_HOSTS.get(module_name, ()))
    return (
        frozenset(chain.from_iterable((*LAZY_ATTRIBUTES.get(host, ()), *LAZY_MODULES.get(host, ())) for host in hosts))
        | factories
    )


_ABSENT_SUBMODULES: Final[set[str]] = set()  # mutable-ok: remembers the submodule names that do not exist


def _is_importable(full_name: str) -> bool:
    try:
        return importlib.util.find_spec(full_name) is not None
    except ModuleNotFoundError:
        return False


class PackageWithLazySubmodules(ModuleType):
    """A package whose submodules are importable as attributes without an `import` statement, as they were when
    `import litellm` imported them all. A subpackage bound to it gets the same behavior."""

    def __getattr__(self, name: str) -> object:
        full_name: Final = f"{self.__name__}.{name}"
        if name.startswith("__") or full_name in _ABSENT_SUBMODULES:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        if not _is_importable(full_name):
            _ABSENT_SUBMODULES.add(full_name)
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        return import_provider_module(full_name)

    def __setattr__(self, name: str, value: object) -> None:
        _give_lazy_submodules(value, f"{self.__name__}.{name}")
        super().__setattr__(name, value)


def _give_lazy_submodules(value: object, full_name: str) -> None:
    if (
        isinstance(value, ModuleType)
        and type(value) is ModuleType
        and value.__name__ == full_name
        and hasattr(value, "__path__")
    ):
        value.__class__ = PackageWithLazySubmodules  # rebind-ok: a bound subpackage serves its submodules lazily too


class LitellmModule(PackageWithLazySubmodules):
    """The `litellm` package. A lazily exported attribute keeps its name when a submodule of the same name is
    imported, as `litellm.ocr` stays the function after `import litellm.ocr.dispatch`."""

    def __setattr__(self, name: str, value: object) -> None:
        full_name: Final = f"{self.__name__}.{name}"
        if isinstance(value, ModuleType) and value.__name__ == full_name and name in LAZY_ATTRIBUTES["litellm"]:
            _give_lazy_submodules(value, full_name)
            return
        super().__setattr__(name, value)


def load_all() -> None:
    """Resolve every lazy attribute, module and factory now, for LITELLM_DISABLE_LAZY_LOADING."""
    for host, attributes in LAZY_ATTRIBUTES.items():
        for name in attributes:
            _ = resolve_lazy_attribute(host, name)
    for host, modules in LAZY_MODULES.items():
        for name in modules:
            _ = resolve_lazy_attribute(host, name)
    for name in _LITELLM_FACTORIES:
        _ = resolve_lazy_attribute("litellm", name)


def load_names_that_were_eager() -> None:
    """Resolve every name that `import litellm` bound before it was registered here, leaving the rest for first use."""
    for host, attributes in LAZY_ATTRIBUTES.items():
        for name in attributes.keys() - ALREADY_LAZY.get(host, frozenset()):
            _ = resolve_lazy_attribute(host, name)
    for host, modules in LAZY_MODULES.items():
        for name in modules.keys() - ALREADY_LAZY.get(host, frozenset()):
            _ = resolve_lazy_attribute(host, name)
    for name in _LITELLM_FACTORIES.keys() - ALREADY_LAZY["litellm"]:
        _ = resolve_lazy_attribute("litellm", name)
    from litellm._providers import load_all_providers

    load_all_providers()


class BoundAttributes:
    """The names of the lazy registry module `registry_name` as the module `module_name` reads them. A name set
    on the reading module, as a test patching it does, wins over the registry's."""

    __slots__ = ("_module_attributes", "_registry_name")

    def __init__(self, module_name: str, registry_name: str) -> None:
        self._module_attributes: Final[Mapping[str, object]] = MappingProxyType(vars(sys.modules[module_name]))
        self._registry_name: Final = registry_name

    def __getattr__(self, name: str) -> object:
        if name in self._module_attributes:
            return self._module_attributes[name]
        value: Final[object] = getattr(sys.modules[self._registry_name], name)
        return value
