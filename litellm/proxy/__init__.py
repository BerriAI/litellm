import importlib
from types import ModuleType
from typing import Final

from . import *

try:
    _lazy_prisma_types: Final = importlib.import_module("litellm_proxy_extras.lazy_prisma_types")
except ImportError:
    pass
else:
    _lazy_prisma_types.defer_prisma_model_types()


def __getattr__(name: str) -> ModuleType:
    if name == "_types":
        return importlib.import_module("litellm.proxy._types")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
