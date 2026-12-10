import importlib
from types import ModuleType

from . import *


def __getattr__(name: str) -> ModuleType:
    submodule_name = f"{__name__}.{name}"
    try:
        return importlib.import_module(submodule_name)
    except ModuleNotFoundError as error:
        if error.name != submodule_name:
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
