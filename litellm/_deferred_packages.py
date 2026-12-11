"""Defers a third-party package's `__init__` until something reads a name only that `__init__` defines.

Importing `pkg.sub.module` normally runs `pkg/__init__.py` first, which for the OpenAI SDK imports every type and client.
With the package deferred, `from openai._models import BaseModel` loads only that module and what it imports, and
`openai.BadRequestError` loads only the submodule that `openai/__init__.py` re-exports it from.
"""

import ast
import importlib
import os
import sys
import threading
import traceback
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from types import ModuleType
from typing import Final

_LOCK: Final = threading.RLock()
_LOADER_KEY: Final = "__deferred_loader__"
_REEXPORTS_KEY: Final = "__deferred_reexports__"
_TRACE: Final = os.environ.get("LITELLM_TRACE_DEFERRED_PACKAGES")


def _reexports(init_source: str) -> dict[str, tuple[str, str]]:
    """Maps each name a package `__init__` re-exports with `from .module import name` to (module, original name)."""
    return {
        alias.asname or alias.name: (node.module, alias.name)
        for node in ast.parse(init_source).body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        for alias in node.names
        if alias.name != "*"
    }


class _DeferredPackage(ModuleType):
    def __getattr__(self, name: str) -> object:
        if name.startswith("__") and name != "__all__":
            raise AttributeError(name)
        qualified: Final = f"{self.__name__}.{name}"
        if name != "__all__" and PathFinder.find_spec(qualified, self.__path__) is not None:
            return importlib.import_module(qualified)
        with _LOCK:
            if _REEXPORTS_KEY not in self.__dict__ and _LOADER_KEY in self.__dict__:
                self.__dict__[_REEXPORTS_KEY] = _reexports(self.__dict__[_LOADER_KEY].get_source(self.__name__) or "")
            origin = self.__dict__.get(_REEXPORTS_KEY, {}).get(name)
        if origin is not None:
            value = getattr(importlib.import_module(f"{self.__name__}.{origin[0]}"), origin[1])
            self.__dict__.setdefault(name, value)
            return self.__dict__[name]
        with _LOCK:
            loader = self.__dict__.pop(_LOADER_KEY, None)
            if loader is not None:
                if _TRACE:
                    sys.stderr.write(f"deferred package {self.__name__} loaded for {name!r} by:\n")
                    traceback.print_stack(limit=6)
                self.__class__ = ModuleType
                loader.exec_module(self)
        return getattr(self, name)


class _DeferredInitLoader(Loader):
    def __init__(self, loader: Loader) -> None:
        self._loader: Final = loader

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        module.__dict__[_LOADER_KEY] = self._loader
        module.__class__ = _DeferredPackage


class _DeferredPackageFinder(MetaPathFinder):
    def __init__(self, packages: frozenset[str], trees: tuple[str, ...]) -> None:
        self._packages: Final = packages
        self._trees: Final = trees

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname not in self._packages and not fullname.startswith(self._trees):
            return None
        spec: Final = PathFinder.find_spec(fullname, path)  # pyright: ignore[reportArgumentType]  # path is what the import system passed
        if spec is None or spec.loader is None or spec.submodule_search_locations is None:
            return spec
        spec.loader = _DeferredInitLoader(spec.loader)
        return spec


def defer(packages: frozenset[str], trees: tuple[str, ...] = ()) -> None:
    """Defer `__init__` of each package in `packages`, and of every package under each dotted prefix in `trees`."""
    if os.environ.get("LITELLM_EAGER_PACKAGES") or any(p in sys.modules for p in packages):
        return
    sys.meta_path.insert(0, _DeferredPackageFinder(packages, trees))
