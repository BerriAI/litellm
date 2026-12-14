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
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from functools import cached_property
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from itertools import chain
from types import ModuleType
from typing import Final

from typing_extensions import Protocol, override, runtime_checkable


def _import_lock_internals() -> Mapping[str, object]:
    return vars(importlib.import_module("importlib._bootstrap"))


_import_locks: Final = _import_lock_internals()


def _import_lock_function(name: str) -> Callable[[str], object]:
    function: Final = _import_locks[name]
    if not callable(function):
        raise TypeError(f"importlib._bootstrap.{name} is not callable on this Python")
    return function


def _deadlock_error() -> type[Exception]:
    error: Final = _import_locks["_DeadlockError"]
    if not (isinstance(error, type) and issubclass(error, Exception)):
        raise TypeError("importlib._bootstrap._DeadlockError is not an exception on this Python")
    return error


_DeadlockError: Final = _deadlock_error()
_get_module_lock: Final = _import_lock_function("_get_module_lock")
_lock_unlock_module: Final = _import_lock_function("_lock_unlock_module")
_ModuleLockManager: Final = _import_lock_function("_ModuleLockManager")


@runtime_checkable
class _HeldImportLock(Protocol):
    def __enter__(self) -> object: ...

    def __exit__(self, *exc_info: object) -> object: ...


def _holding_import_lock(name: str) -> _HeldImportLock:
    manager: Final = _ModuleLockManager(name)
    if not isinstance(manager, _HeldImportLock):
        raise TypeError("importlib._bootstrap._ModuleLockManager is not a context manager on this Python")
    return manager


_PENDING_KEY: Final = "__deferred_init__"
_NEEDS_INIT: Final = object()
_INIT_ATTEMPTS: Final = 12
_FIRST_RETRY_DELAY_SECONDS: Final = 0.001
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
    def _source(self) -> str:
        """Read by name, since a loader an import hook wrapped forwards `get_source` without being an InspectLoader."""
        get_source: Final[object] = getattr(self.loader, "get_source", None)
        source: Final[object] = get_source(self._package) if callable(get_source) else None
        return source if isinstance(source, str) else ""

    @cached_property
    def reexports(self) -> Mapping[str, tuple[str, str]]:
        """Maps each name the package `__init__` re-exports with `from .module import name` to (module, name)."""
        return {name: origin for name, origin in _relative_imports(self._source) if origin[1] != "*"}

    @cached_property
    def names_given_the_package_as_module(self) -> frozenset[str]:
        return _names_given_the_package_as_module(self._source)


def _pending_init(module: ModuleType) -> _PendingInit | None:
    pending: Final[object] = module.__dict__.get(_PENDING_KEY)
    return pending if isinstance(pending, _PendingInit) else None


def _is_initializing(module: ModuleType) -> bool:
    return bool(getattr(module.__spec__, "_initializing", False))


def _set_initializing(module: ModuleType, value: bool) -> None:
    with suppress(AttributeError):
        setattr(module.__spec__, "_initializing", value)  # noqa: B010  # the import system's own private flag


def _become_plain_module(module: ModuleType) -> None:
    module.__class__ = ModuleType  # pyright: ignore[reportAttributeAccessIssue]  # rebind-ok: a module may swap class


def _run_pending_init(module: ModuleType) -> None:
    with _holding_import_lock(module.__name__):
        pending: Final = _pending_init(module)
        if pending is None:
            return
        del module.__dict__[_PENDING_KEY]  # rebind-ok: the import system owns this module object
        _set_initializing(module, True)
        try:
            pending.loader.exec_module(module)
        except BaseException:
            module.__dict__[_PENDING_KEY] = pending  # rebind-ok: the import system owns this module object
            raise
        finally:
            _set_initializing(module, False)
        if type(module) is _DeferredPackage:
            _become_plain_module(module)


def _half_loaded_by_another_thread(error: ImportError) -> bool:
    """Whether `error` is the init reading a submodule that another thread had not finished importing.

    The import system answers that lock cycle by handing the init the half-loaded submodule instead of raising
    its deadlock error.
    """
    if not error.name or error.name not in sys.modules:
        return False
    owner: Final[object] = getattr(_get_module_lock(error.name), "owner", None)
    return owner != threading.get_ident()


def _run_init(module: ModuleType) -> None:
    """Runs the real `__init__` under the import system's lock for the package, as a plain import would.

    A thread importing a submodule then waits for the package first. Where this thread and another each hold a lock
    the other needs, the import system raises its deadlock error in one of them instead of hanging. Raised inside
    the init, that leaves the init pending and frees the package for the other thread, so the init is run again
    once that thread has had time to take the package. The same holds when the init is handed a submodule the other
    thread has half loaded, and the init is then run again once that submodule is whole.
    Raised while waiting for the package, the other thread is running the init, so this one goes on without it.
    """
    for attempt in range(_INIT_ATTEMPTS):
        if _pending_init(module) is None and not _is_initializing(module):
            return
        try:
            return _run_pending_init(module)
        except _DeadlockError:
            if _pending_init(module) is None:
                return
            time.sleep(_FIRST_RETRY_DELAY_SECONDS * 2**attempt)
        except ImportError as error:
            if _pending_init(module) is None or not _half_loaded_by_another_thread(error):
                raise
            _lock_unlock_module(error.name or "")
    _run_pending_init(module)


def _reexported(module: ModuleType, origin: tuple[str, str]) -> object:
    """Returns `_NEEDS_INIT` when the module the name comes from itself reads names off the package."""
    try:
        return getattr(importlib.import_module(f"{module.__name__}.{origin[0]}"), origin[1])
    except ImportError:
        return _NEEDS_INIT


def _give_package_as_module(module: ModuleType, pending: _PendingInit, submodule: str) -> None:
    loaded: Final = sys.modules[f"{module.__name__}.{submodule}"]
    for exported in pending.names_given_the_package_as_module:
        if (origin := pending.reexports.get(exported)) is not None and origin[0] == submodule:
            with suppress(TypeError, AttributeError):
                getattr(loaded, origin[1]).__module__ = module.__name__


class _DeferredPackage(ModuleType):
    """Its methods call no other method of this class, since a thread can be inside one when the init swaps the class."""

    def __getattr__(self, name: str) -> object:
        qualified: Final = f"{self.__name__}.{name}"
        if not name.startswith("__") and PathFinder.find_spec(qualified, self.__path__) is not None:
            return importlib.import_module(qualified)
        pending: Final = _pending_init(self)
        origin: Final = None if pending is None or name == "__all__" else pending.reexports.get(name)
        if origin is None and name.startswith("__") and name != "__all__":
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        if origin is not None and (value := _reexported(self, origin)) is not _NEEDS_INIT:
            if pending is not None:
                _give_package_as_module(self, pending, origin[0])
            return self.__dict__.setdefault(name, value)
        _run_init(self)
        if name in self.__dict__:
            found: Final[object] = self.__dict__[name]
            return found
        module_getattr: Final[object] = self.__dict__.get("__getattr__")
        if callable(module_getattr):
            return module_getattr(name)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    @override
    def __setattr__(self, name: str, value: object) -> None:
        if not name.startswith("__") and sys.modules.get(f"{self.__name__}.{name}", _NEEDS_INIT) is not value:
            _run_init(self)
        ModuleType.__setattr__(self, name, value)

    @override
    def __dir__(self) -> tuple[str, ...]:
        _run_init(self)
        return tuple(sorted(self.__dict__))


class _DeferredInitLoader(Loader):
    def __init__(self, loader: Loader) -> None:
        self._loader: Final = loader

    def __getattr__(self, name: str) -> object:
        return getattr(self._loader, name)

    @override
    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    @override
    def exec_module(self, module: ModuleType) -> None:
        if not _is_initializing(module):
            module.__dict__.pop(_PENDING_KEY, None)
            self._loader.exec_module(module)
            if type(module) is _DeferredPackage:
                _become_plain_module(module)
            return
        module.__dict__[_PENDING_KEY] = _PendingInit(module.__name__, self._loader)  # rebind-ok: loader protocol
        module.__class__ = _DeferredPackage  # rebind-ok: the import system owns this module object


class _DeferredPackageFinder(MetaPathFinder):
    def __init__(self, packages: frozenset[str], trees: tuple[str, ...]) -> None:
        self._packages: Final = packages
        self._trees: Final = trees
        self._finding: Final = threading.local()

    def _spec_from_the_other_finders(self, fullname: str, path: object, target: object) -> ModuleSpec | None:
        """Asks the finders user code installed too.

        An import hook such as wrapt's or ddtrace's wraps the loader to patch names once the `__init__` has run, so a
        package whose loader is not the plain source loader is left to import in full.
        """
        for finder in tuple(sys.meta_path):
            find_spec = None if finder is self else getattr(finder, "find_spec", None)
            if find_spec is not None and (spec := find_spec(fullname, path, target)) is not None:
                return spec
        return None

    @override
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname not in self._packages and not fullname.startswith(self._trees):
            return None
        active: Final[frozenset[str]] = getattr(self._finding, "names", frozenset())
        if fullname in active:
            return None
        self._finding.names = active | {fullname}
        try:
            spec: Final = self._spec_from_the_other_finders(fullname, path, target)
        finally:
            self._finding.names = active
        if spec is None or spec.loader is None or spec.submodule_search_locations is None:
            return spec
        if type(spec.loader) is not SourceFileLoader:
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
