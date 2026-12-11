"""The one place provider code is loaded: `providers.<name>` imports the module in `PROVIDER_ATTRIBUTES` on first use."""

import importlib
import threading
from typing import Final

from litellm._provider_registry import PROVIDER_ATTRIBUTES


class ProviderNotInstalledError(ImportError):
    pass


def _provider_of(module_path: str) -> str:
    parts: Final = module_path.split(".")
    return parts[2] if parts[:2] == ["litellm", "llms"] and len(parts) > 2 else module_path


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
            try:
                module = importlib.import_module(module_path)
            except ModuleNotFoundError as e:
                if e.name is not None and e.name.startswith("litellm.llms."):
                    provider = _provider_of(e.name)
                    raise ProviderNotInstalledError(
                        f"The '{provider}' provider is not installed. Install it with `pip install 'litellm-core[{provider}]'`"
                        " or install `litellm` for every provider."
                    ) from e
                raise
            try:
                value = getattr(module, attr)
            except AttributeError:
                value = importlib.import_module(f"{module_path}.{attr}")
            if kind == "instance":
                value = value()
            self.__dict__[name] = value
            return value


providers: Final = _Providers()
