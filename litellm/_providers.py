"""The one place provider code is loaded: `providers.<name>` imports the module in `PROVIDER_ATTRIBUTES` on first use."""

import importlib
import threading
from typing import Final

from litellm._import_gc import paused_gc
from litellm._provider_guard import ProviderNotInstalledError as ProviderNotInstalledError
from litellm._provider_registry import PROVIDER_ATTRIBUTES


class _Providers:
    _lock: Final = threading.RLock()

    def __getattr__(self, name: str) -> object:
        try:
            kind, module_path, attr = PROVIDER_ATTRIBUTES[name]
        except KeyError:
            raise AttributeError(name) from None
        with self._lock:
            if name in self.__dict__:
                return self.__dict__[name]
            with paused_gc():
                module = importlib.import_module(module_path)
                try:
                    value = getattr(module, attr)
                except AttributeError:
                    value = importlib.import_module(f"{module_path}.{attr}")
            if kind == "instance":
                value = value()
            self.__dict__[name] = value
            return value

    def bound(self, module_globals: dict[str, object]) -> "_BoundProviders":
        return _BoundProviders(self, module_globals)


class _BoundProviders:
    """Per-module view: a name set on the importing module (e.g. by a test patch) wins over the shared provider."""

    __slots__ = ("_module_globals", "_providers")

    def __init__(self, providers: _Providers, module_globals: dict[str, object]) -> None:
        self._providers = providers
        self._module_globals = module_globals

    def __getattr__(self, name: str) -> object:
        try:
            return self._module_globals[name]
        except KeyError:
            return getattr(self._providers, name)


providers: Final = _Providers()
