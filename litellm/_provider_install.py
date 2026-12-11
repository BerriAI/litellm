"""Import a module, raising one error that names the provider to install when that provider's code is absent."""

import importlib
import importlib.util
import os
import sys
import threading
import traceback
from types import ModuleType
from typing import Final

_PROVIDERS_PACKAGE: Final = "litellm.llms."
_CORE_DISTRIBUTION: Final = "litellm-core"


class ProviderNotInstalledError(ModuleNotFoundError):
    """The code of the provider a call resolved to is not part of this installation."""

    def __init__(self, provider: str, missing_module: str) -> None:
        self.provider: Final = provider
        super().__init__(
            f"The {provider!r} provider is not installed (no module {missing_module!r})."
            + f" Install it with `pip install '{_CORE_DISTRIBUTION}[{provider}]'`, or install `litellm` for every provider",
            name=missing_module,
        )


def provider_of(module_path: str) -> str | None:
    if not module_path.startswith(_PROVIDERS_PACKAGE):
        return None
    return module_path.removeprefix(_PROVIDERS_PACKAGE).partition(".")[0]


def _is_installed(provider: str) -> bool:
    try:
        return importlib.util.find_spec(f"{_PROVIDERS_PACKAGE}{provider}") is not None
    except ModuleNotFoundError:
        return False


class _FirstUseLock:
    __slots__ = ("_lock",)

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __enter__(self) -> None:
        _ = self._lock.acquire()

    def __exit__(self, *_: object) -> None:
        self._lock.release()

    def drop_owner_lost_in_fork(self) -> None:
        if self._lock.acquire(blocking=False):
            self._lock.release()
        else:
            self._lock = threading.RLock()


_first_use_lock: Final = _FirstUseLock()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_first_use_lock.drop_owner_lost_in_fork)


def _is_initializing(spec: object) -> bool:
    return bool(getattr(spec, "_initializing", False))


def _is_importing() -> bool:
    return any(
        frame.f_code.co_name == "<module>" and _is_initializing(frame.f_globals.get("__spec__"))
        for frame, _ in traceback.walk_stack(None)
    )


def import_on_first_use(module_path: str) -> ModuleType:
    """Import `module_path` for a lazy name, one thread at a time.

    Python locks each module separately, and a package that imports its own submodules is entered
    through whichever of them a thread asked for, so two threads starting the same modules cold from
    different ends fail on each other's half-initialized module. A thread that is already running a
    module body never waits here, because it holds module locks the owner of this lock may need.
    """
    loaded: Final = sys.modules.get(module_path)
    if loaded is not None and not _is_initializing(getattr(loaded, "__spec__", None)):
        return loaded
    if _is_importing():
        return importlib.import_module(module_path)
    with _first_use_lock:
        return importlib.import_module(module_path)


def import_provider_module(module_path: str) -> ModuleType:
    """Import `module_path`, naming the provider to install when its code is absent."""
    try:
        return import_on_first_use(module_path)
    except ModuleNotFoundError as error:
        provider: Final = provider_of(error.name or "")
        if provider is None or isinstance(error, ProviderNotInstalledError):
            raise
        if _is_installed(provider):
            raise
        raise ProviderNotInstalledError(provider, error.name or module_path) from error
