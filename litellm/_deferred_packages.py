"""Defers a third-party package's `__init__` until something reads or sets a name only that `__init__` defines.

Importing pkg.sub.module normally runs pkg/__init__.py first, which for the OpenAI SDK imports every type and client.
With the package deferred, `from openai._models import BaseModel` loads only that module and what it imports, and
openai.BadRequestError loads only the submodule that openai/__init__.py re-exports it from. Anything else, such as
openai.OpenAI, `from openai import *` or assigning openai.api_key, runs the real `__init__` first.
"""

import ast
import importlib
import os
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import suppress
from functools import cached_property
from importlib.abc import InspectLoader, Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from itertools import chain
from types import ModuleType
from typing import Final

from typing_extensions import override

_LOCK: Final = threading.RLock()
_PENDING_KEY: Final = "__deferred_init__"
_NEEDS_INIT: Final = object()
_DISABLED: Final = os.getenv("LITELLM_DISABLE_LAZY_LOADING", "").lower() in ("1", "true", "yes", "on")


def _relative_imports(init_source: str) -> Iterator[tuple[str, tuple[str, str]]]:
    for node in ast.parse(init_source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            yield from ((alias.asname or alias.name, (node.module, alias.name)) for alias in node.names)


def _sets_module(node: ast.AST) -> bool:
    return isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Attribute) and target.attr == "__module__" for target in node.targets
    )


def _all_literal(node: ast.stmt) -> Iterator[str]:
    if not isinstance(node, ast.Assign) or not isinstance(node.value, (ast.List, ast.Tuple)):
        return
    if any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
        yield from (e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))


def _names_given_the_package_as_module(init_source: str) -> frozenset[str]:
    """The `__all__` names of an `__init__` that sets `__module__` on its exports, as the OpenAI SDK does."""
    tree: Final = ast.parse(init_source)
    if not any(map(_sets_module, ast.walk(tree))):
        return frozenset()
    return frozenset(chain.from_iterable(map(_all_literal, tree.body)))


class _PendingInit:
    def __init__(self, package: str, loader: Loader) -> None:
        self.loader: Final = loader
        self._package: Final = package

    @cached_property
    def reexports(self) -> Mapping[str, tuple[str, str]]:
        """Maps each name the package `__init__` re-exports with `from .module import name` to (module, name)."""
        source: Final = self.loader.get_source(self._package) if isinstance(self.loader, InspectLoader) else None
        return {name: origin for name, origin in _relative_imports(source or "") if origin[1] != "*"}

    @cached_property
    def names_given_the_package_as_module(self) -> frozenset[str]:
        source: Final = self.loader.get_source(self._package) if isinstance(self.loader, InspectLoader) else None
        return _names_given_the_package_as_module(source or "")


class _DeferredPackage(ModuleType):
    def _pending(self) -> _PendingInit | None:
        pending: Final[object] = self.__dict__.get(_PENDING_KEY)
        return pending if isinstance(pending, _PendingInit) else None

    def _run_init(self) -> None:
        with _LOCK:
            pending: Final = self._pending()
            if pending is None:
                return
            del self.__dict__[_PENDING_KEY]
            try:
                pending.loader.exec_module(self)
            except BaseException:
                self.__dict__[_PENDING_KEY] = pending
                raise
            if type(self) is _DeferredPackage:
                self.__class__ = ModuleType  # pyright: ignore[reportAttributeAccessIssue]  # a module may swap class

    def _reexported(self, origin: tuple[str, str]) -> object:
        """Returns `_NEEDS_INIT` when the module the name comes from itself reads names off the package."""
        try:
            return getattr(importlib.import_module(f"{self.__name__}.{origin[0]}"), origin[1])
        except ImportError:
            return _NEEDS_INIT

    def _give_package_as_module(self, pending: _PendingInit, submodule: str) -> None:
        loaded: Final = sys.modules[f"{self.__name__}.{submodule}"]
        for exported in pending.names_given_the_package_as_module:
            if (origin := pending.reexports.get(exported)) is not None and origin[0] == submodule:
                with suppress(TypeError, AttributeError):
                    getattr(loaded, origin[1]).__module__ = self.__name__

    def __getattr__(self, name: str) -> object:
        qualified: Final = f"{self.__name__}.{name}"
        if not name.startswith("__") and PathFinder.find_spec(qualified, self.__path__) is not None:
            return importlib.import_module(qualified)
        with _LOCK:
            pending: Final = self._pending()
            origin: Final = None if pending is None or name == "__all__" else pending.reexports.get(name)
        if origin is None and name.startswith("__") and name != "__all__":
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        if origin is not None and (value := self._reexported(origin)) is not _NEEDS_INIT:
            if pending is not None:
                self._give_package_as_module(pending, origin[0])
            return self.__dict__.setdefault(name, value)
        self._run_init()
        if name not in self.__dict__:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        found: Final[object] = self.__dict__[name]
        return found

    @override
    def __setattr__(self, name: str, value: object) -> None:
        if not name.startswith("__") and sys.modules.get(f"{self.__name__}.{name}", _NEEDS_INIT) is not value:
            self._run_init()
        ModuleType.__setattr__(self, name, value)

    @override
    def __dir__(self) -> tuple[str, ...]:
        self._run_init()
        return tuple(sorted(self.__dict__))


class _DeferredInitLoader(Loader):
    def __init__(self, loader: Loader) -> None:
        self._loader: Final = loader

    @override
    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    @override
    def exec_module(self, module: ModuleType) -> None:
        module.__dict__[_PENDING_KEY] = _PendingInit(module.__name__, self._loader)  # rebind-ok: loader protocol
        module.__class__ = _DeferredPackage  # rebind-ok: the import system owns this module object


class _DeferredPackageFinder(MetaPathFinder):
    def __init__(self, packages: frozenset[str], trees: tuple[str, ...]) -> None:
        self._packages: Final = packages
        self._trees: Final = trees

    @override
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname not in self._packages and not fullname.startswith(self._trees):
            return None
        search_path: Final = [entry for entry in path if isinstance(entry, str)] if isinstance(path, list) else None
        spec: Final = PathFinder.find_spec(fullname, search_path)
        if spec is None or spec.loader is None or spec.submodule_search_locations is None:
            return spec
        spec.loader = _DeferredInitLoader(spec.loader)
        return spec


def defer(packages: frozenset[str], trees: tuple[str, ...] = ()) -> None:
    """Defer `__init__` of each package in `packages`, and of every package under each dotted prefix in `trees`.

    Does nothing when LITELLM_DISABLE_LAZY_LOADING is set or any of `packages` is already imported.
    """
    if _DISABLED or any(package in sys.modules for package in packages):
        return
    sys.meta_path.insert(0, _DeferredPackageFinder(packages, trees))
