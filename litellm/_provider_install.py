"""Import a module, raising one error that names the provider to install when that provider's code is absent."""

import importlib
import importlib.util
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


def import_provider_module(module_path: str) -> ModuleType:
    """Import `module_path`, naming the provider to install when its code is absent."""
    try:
        return importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        missing: Final = missing_provider_error(error)
        if missing is None or missing is error:
            raise
        raise missing from error
