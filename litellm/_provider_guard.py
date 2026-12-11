"""Turns an import of a provider package that is absent from this install into one clear error."""

import sys
from importlib.abc import MetaPathFinder
from typing import Final

_PREFIX: Final = "litellm.llms."


class ProviderNotInstalledError(ModuleNotFoundError):
    pass


class _MissingProviderFinder(MetaPathFinder):
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        provider: Final = fullname.removeprefix(_PREFIX)
        if not fullname.startswith(_PREFIX) or "." in provider:
            return None
        raise ProviderNotInstalledError(
            f"The '{provider}' provider is not installed. Install it with `pip install 'litellm-core[{provider}]'`"
            " or install `litellm` for every provider.",
            name=fullname,
        )


def install() -> None:
    if not any(isinstance(finder, _MissingProviderFinder) for finder in sys.meta_path):
        sys.meta_path.append(_MissingProviderFinder())
