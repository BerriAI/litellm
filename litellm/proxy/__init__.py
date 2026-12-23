import importlib
from types import ModuleType

from ._lazy_prisma_types import install_lazy_prisma_types

install_lazy_prisma_types()

from . import *  # noqa: E402  # prisma.types must be replaced before any proxy module imports prisma


def __getattr__(name: str) -> ModuleType:
    if name == "_types":
        return importlib.import_module("litellm.proxy._types")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
