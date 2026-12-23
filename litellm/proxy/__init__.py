import importlib
from types import ModuleType

from . import *
from ._lazy_prisma_types import defer_prisma_model_types

defer_prisma_model_types()


def __getattr__(name: str) -> ModuleType:
    if name == "_types":
        return importlib.import_module("litellm.proxy._types")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
