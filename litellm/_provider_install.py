"""Import a module, raising one error that names the provider to install when that provider's code is absent."""

import importlib
import importlib.util
import os
import sys
import threading
import traceback
from collections.abc import Mapping
from types import MappingProxyType, ModuleType
from typing import Final

_PROVIDERS_PACKAGE: Final = "litellm.llms."
_CORE_DISTRIBUTION: Final = "litellm-core"

_AWS: Final = ("boto3",)
_HUGGING_FACE: Final = ("tokenizers", "huggingface-hub")
PROVIDER_REQUIREMENTS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "aws_polly": _AWS,
        "bedrock": _AWS,
        "bedrock_mantle": _AWS,
        "huggingface": _HUGGING_FACE,
        "opensearch": _AWS,
        "s3_vectors": _AWS,
        "sagemaker": _AWS,
        "sagemaker_chat": _AWS,
        "sagemaker_nova": _AWS,
        "strands_decider": _AWS,
    }
)
_REQUIREMENT_MODULES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"boto3": ("boto3", "botocore"), "huggingface-hub": ("huggingface_hub",), "tokenizers": ("tokenizers",)}
)


class ProviderNotInstalledError(ModuleNotFoundError):
    """The provider a call resolved to needs code or a dependency that is not part of this installation."""

    def __init__(self, provider: str, missing_module: str) -> None:
        self.provider: Final = provider
        extra: Final = f"`pip install '{_CORE_DISTRIBUTION}[{provider}]'`"
        requirement: Final = _requirement_providing(missing_module)
        super().__init__(
            (
                f"The {provider!r} provider is not installed (no module {missing_module!r}). Install it with {extra}"
                if requirement is None
                else f"The {provider!r} provider needs {missing_module!r}, which is not installed."
                + f" Install it with {extra} or `pip install {requirement}`"
            )
            + ", or install `litellm` for every provider",
            name=missing_module,
        )


def _requirement_providing(module: str) -> str | None:
    return next((name for name, modules in _REQUIREMENT_MODULES.items() if module.partition(".")[0] in modules), None)


def provider_of(module_path: str) -> str | None:
    if not module_path.startswith(_PROVIDERS_PACKAGE):
        return None
    return module_path.removeprefix(_PROVIDERS_PACKAGE).partition(".")[0]


def _is_installed(provider: str) -> bool:
    try:
        return importlib.util.find_spec(f"{_PROVIDERS_PACKAGE}{provider}") is not None
    except ModuleNotFoundError:
        return False


def missing_provider_error(error: BaseException, provider: str | None = None) -> ProviderNotInstalledError | None:
    """The error naming the extra to install when `error` is an import that `provider` needs and this installation lacks."""
    if isinstance(error, ProviderNotInstalledError):
        return error
    if not isinstance(error, ModuleNotFoundError) or not error.name:
        return None
    absent_provider: Final = provider_of(error.name)
    if absent_provider is not None:
        return None if _is_installed(absent_provider) else ProviderNotInstalledError(absent_provider, error.name)
    if provider is None or _requirement_providing(error.name) not in PROVIDER_REQUIREMENTS.get(provider, ()):
        return None
    return ProviderNotInstalledError(provider, error.name)


class _FirstUseLock:
    __slots__ = ("_lock",)

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @property
    def held(self) -> threading.RLock:
        return self._lock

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
    with _first_use_lock.held:
        return importlib.import_module(module_path)


def import_provider_module(module_path: str) -> ModuleType:
    """Import `module_path`, naming the provider to install when its code is absent."""
    try:
        return import_on_first_use(module_path)
    except ModuleNotFoundError as error:
        missing: Final = missing_provider_error(error)
        if missing is None or missing is error:
            raise
        raise missing from error
