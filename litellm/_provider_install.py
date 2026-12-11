"""Import a module, raising one error that names the provider to install when that provider's code is absent."""

import importlib
import importlib.util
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


def import_provider_module(module_path: str) -> ModuleType:
    """Import `module_path`, naming the provider to install when its code is absent."""
    try:
        return importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        provider: Final = provider_of(error.name or "")
        if provider is None or isinstance(error, ProviderNotInstalledError):
            raise
        if _is_installed(provider):
            raise
        raise ProviderNotInstalledError(provider, error.name or module_path) from error
