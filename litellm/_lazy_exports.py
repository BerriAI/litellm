"""`__getattr__ = lazy_exports(__name__, {...})` in a package `__init__` loads each re-exported name on first use."""

import importlib
import sys
from collections.abc import Callable, Mapping


def lazy_exports(package: str, exports: Mapping[str, str]) -> Callable[[str], object]:
    def __getattr__(name: str) -> object:
        try:
            module_path = exports[name]
        except KeyError:
            raise AttributeError(f"module {package!r} has no attribute {name!r}") from None
        value = getattr(importlib.import_module(module_path, package), name)
        setattr(sys.modules[package], name, value)
        return value

    return __getattr__


def is_loaded_instance(value: object, module: str, name: str) -> bool:
    """`isinstance(value, module.name)` without importing `module`: an unloaded module has no instances."""
    loaded = sys.modules.get(module)
    return loaded is not None and isinstance(value, getattr(loaded, name))
